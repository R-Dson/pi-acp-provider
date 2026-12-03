/**
 * Native Pi display for tool calls that an ACP agent runs itself.
 *
 * Pi only draws tool rows for tool calls in an assistant message. The provider
 * therefore ends each Pi message at an ACP `tool_call` with a `toolCall` block
 * for {@link ACP_TOOL_NAME}. Pi "executes" that mirror tool, which waits for the
 * agent's final report of the call and returns it, and then calls the provider
 * again, which continues the same ACP turn. The tool hides its own declaration
 * (`prepareLoadout`), so no model is ever offered it.
 *
 * WHY: a row Pi waits on is ended early, with the agent's report so far, when the agent calls one of
 * Pi's own tools meanwhile: Pi can only run that call once the row returns, and the agent waits on it.
 * Later reports of the call are not shown; the stored result says it was still running.
 */

import { generateDiffString, renderDiff } from "@earendil-works/pi-coding-agent";
import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import { isFinalStatus, isRecord } from "./acp.ts";
import type { AcpToolContent, AcpToolDiff, AcpToolLocation, ToolCallStatus } from "./acp.ts";

export const ACP_TOOL_NAME = "acp_tool";

/** Arguments of a mirrored call, as stored in the transcript. */
export interface AcpToolArgs {
	agent: string;
	title: string;
	kind?: string;
	locations?: Array<AcpToolLocation>;
	input?: unknown;
}

export type AcpToolDetails = {
	status: ToolCallStatus | "unknown";
	diffs: Array<{ path: string; diff: string; created: boolean }>;
	output: string;
	/** The row was ended before the agent finished the call, so Pi could run one of its own tools. */
	handedOff?: true;
};

/** What the agent last reported about one call. */
export interface AcpToolState {
	status: ToolCallStatus | undefined;
	content: AcpToolContent;
	rawOutput: unknown;
	/** Set when the row was ended early for a Pi tool call (see the header). */
	handedOff?: boolean;
}

/** Resolves a mirrored call: its final state once the agent reports one, streaming partial states before. */
export type AwaitTool = (
	toolCallId: string,
	signal: AbortSignal | undefined,
	onPartial: (state: AcpToolState) => void,
) => Promise<AcpToolState>;

const MAX_INPUT_CHARS = 4000;
const MAX_TITLE_CHARS = 4000;
const MAX_OUTPUT_CHARS = 64_000;
const COLLAPSED_LINES = 12;

const REDACTED = "[redacted]";
/** Keys whose values are credentials, whatever their shape. */
const SECRET_KEY = /(?:pass(?:word|wd|phrase)|secret|token|api[-_]?key|access[-_]?key|private[-_]?key|credentials?|authori[sz]ation|cookie|session[-_]?id)$|^(?:auth|pass)$/i;
/** Headers whose whole value is a credential. */
const SECRET_HEADER = String.raw`(?:proxy-)?authorization|(?:set-)?cookie|x-api-key|api-key|x-auth-token`;
/** A secret-looking key or `authorization` with its `=` or `:`, up to where the value starts. */
const SECRET_ASSIGNMENT = String.raw`\b(?:proxy-)?authorization\s*=\s*|(?:pass(?:word|wd)|secret|token|api[-_]?key|access[-_]?key|private[-_]?key|credentials?)["']?\s*[=:]\s*`;
/** Where an inline credential starts; `redactSecrets` finds where its value ends. */
// WARN: every pattern must stay linear in the text length: no unanchored repeated prefix before a literal
// (a `[\w-]*` before the key name made a long hex or base64url run take seconds), so a match starts at
// a literal and each repetition is followed by something it cannot also match.
const SECRET_START = new RegExp(
	[
		String.raw`(?<quotedHeader>["'](?:${SECRET_HEADER})\s*:\s*)`,
		String.raw`(?<header>(?<![\w'"-])(?:${SECRET_HEADER})\s*:\s*)`,
		String.raw`(?<assignment>${SECRET_ASSIGNMENT})`,
		String.raw`(?<bearer>\bbearer\s+)`,
		String.raw`(?<userinfo>\/\/[^/\s:@]+:)(?=[^@\s/]+@)`,
	].join("|"),
	"gi",
);
/** A quote at `lastIndex` that opens a credential's value rather than closing an earlier one. */
const OPENS_CREDENTIAL = new RegExp(String.raw`(?<=${SECRET_ASSIGNMENT})["']|["'](?=(?:${SECRET_HEADER})\s*:)`, "iy");
const BARE_VALUE = /[^\s"'&;,]+/y;
const SCHEME = /(bearer|basic)\s+/iy;
const BEARER_TOKEN = /[A-Za-z0-9._~+/=-]+/y;
const CREDENTIAL_AT = new RegExp(SECRET_START.source, "iy");
/** A character that starts a credential's value: not whitespace, a separator or more `=` padding. */
const VALUE_AT = /[^\s&;,=]/;
const USERINFO_PASSWORD = /[^@\s/]+/y;

/**
 * Index of the quote that closes the quoted value opened at `open`, or -1 when none does.
 * WHY: a quote that never closes is a typo or a cut text, and whatever follows it may be the value, so the value
 * runs to the end. A quote inside the value that opens another credential (`password="typo` and then
 * `KEY="body"` or `KEY='a"b'`) may start that credential instead, so the value runs on through that one's
 * value too: one of the same style takes over the scan, one of the other style is scanned whole before the
 * outer value's closing quote is looked for again. A single forward scan, so it stays linear.
 */
function quotedEnd(text: string, open: number): number {
	const quotes = [text.charAt(open)];
	for (let index = open + 1; index < text.length; index++) {
		const char = text[index];
		if (char === "\\") {
			index++;
			continue;
		}
		if (char !== '"' && char !== "'") {continue;}
		OPENS_CREDENTIAL.lastIndex = index;
		const innermost = quotes.at(-1);
		if (OPENS_CREDENTIAL.test(text)) {
			if (char !== innermost) {quotes.push(char);}
		} else if (char === innermost) {
			quotes.pop();
			if (quotes.length === 0) {return index;}
		}
	}
	return -1;
}

/** A letter, digit, mark or `_` in any script: what a quote right after it is part of (`O'Reilly`, `Ő'Brien`). */
const WORD_CHAR = /[\p{L}\p{M}\p{N}_]/u;

/** Index of the next unescaped quote after `open` of the same style, or -1 when none follows. */
function nextQuote(text: string, open: number): number {
	for (let index = open + 1; index < text.length; index++) {
		if (text[index] === "\\") {index++;}
		else if (text[index] === text[open]) {return index;}
	}
	return -1;
}

/** What a quoted value plausibly starts with: a word, an option, a variable or a path (`'hi'`, `'-n'`, `'$HOME'`, `'/tmp'`). */
const QUOTED_START = /[\p{L}\p{M}\p{N}_$/~-]/u;

/**
 * Whether another unescaped quote of the same style as the one at `at` follows it on the same line.
 * WARN: an escaped line break still ends the line; skipping it as an escape would take a quote on the next line
 * for the partner, and the header would end before the line it should redact.
 */
function pairedOnLine(text: string, at: number): boolean {
	for (let index = at + 1; index < text.length; index++) {
		const char = text.charAt(index);
		if (char === "\\") {index++;}
		if (text[index] === "\n" || text[index] === "\r") {return false;}
		if (char !== "\\" && char === text[at]) {return true;}
	}
	return false;
}

/**
 * Whether the quote at `at` can close a value: it does not open one (`echo 'hi'`) and is not inside a word (`it's`).
 * WHY: a quote after whitespace opens a value only when what follows can start one and a quote of its style closes
 * it on the same line; before a separator or closing bracket (`y ';`, `y '),`), or with no partner on its line
 * (`SECRET "c`), it closes, since taking it for an opening quote would leave the lines it closes visible. The
 * partner scan stops at the next quote of the style, which the caller scans from next, so the pass stays linear.
 */
function canClose(text: string, at: number): boolean {
	const before = text[at - 1] ?? "\n";
	const after = text[at + 1] ?? "";
	const opens = /\s/.test(before) && QUOTED_START.test(after) && pairedOnLine(text, at);
	const inWord = WORD_CHAR.test(before) && WORD_CHAR.test(after);
	return !opens && !inWord;
}

/**
 * End of a header value on its own line: the line, with any quoted part in it whole, even across lines.
 * WHY: a quote right after a word character may be a literal apostrophe (`name=O'Reilly`) or a quote that opens
 * a value mid-word (`key"a` and `b"` on the next line). It is taken as a quote whenever the next quote of its
 * style could close it, so a value is never cut short; that next quote cannot close it only when it opens
 * something (after a space or a line start, with text right after it: `echo 'hi'`) or sits inside a word
 * (`it's`). A quote elsewhere that never closes runs to the end, as in `quotedEnd`; so does a mid-word one in
 * `cut` text, whose closing quote may have been cut off. Each mid-word quote is scanned only up to the next
 * quote of its style, so the scans do not overlap and the pass stays linear.
 */
function headerEnd(text: string, from: number, cut: boolean): number {
	let index = from;
	while (index < text.length && text[index] !== "\n" && text[index] !== "\r") {
		const char = text.charAt(index);
		if (char !== '"' && char !== "'") {
			index++;
			continue;
		}
		if (index === from || !WORD_CHAR.test(text.charAt(index - 1))) {
			const close = quotedEnd(text, index);
			if (close === -1) {return text.length;}
			index = close + 1;
			continue;
		}
		const close = nextQuote(text, index);
		if (close === -1) {
			if (cut) {return text.length;}
			index++;
		} else if (canClose(text, close)) {index = close + 1;}
		else {index++;}
	}
	return index;
}

function stickyEnd(pattern: RegExp, text: string, from: number): number | undefined {
	pattern.lastIndex = from;
	return pattern.test(text) ? pattern.lastIndex : undefined;
}

/**
 * End of the token after an auth scheme (`Bearer abc`): where a bearer token ends (leading `-` included, up to
 * a closing shell quote), or else where a credential with a value starts inside it (`--token="x"`,
 * `api_key= "x"`), which the main scan then redacts whole. Returns `from` when that credential starts the
 * token after only hyphens, so they stay and no token is taken.
 * WHY: a key with no value after it (`fixturetoken=`, `xtoken==`) is the token's own padding, not a credential;
 * so is a key inside the token with a bare word after a space (`abctoken= --host`): only a quoted value, or a
 * key that starts the token, makes a spaced `=` an assignment. A key that starts the token with a spaced bare word
 * after it (`token= secret`, `token= --verbose`) may be a padded token or a key and its value, so the token runs
 * through that word and both are redacted; a scheme word or another credential's start there (`token= Bearer x`,
 * `token=` then `Cookie: x`) is left to the main scan.
 * Each start test reads at most a key name and the whitespace around its `=`, and whether the token is only
 * hyphens so far is tracked as the scan goes rather than rescanned, so this stays linear.
 */
function tokenEnd(text: string, from: number): number {
	const end = stickyEnd(BEARER_TOKEN, text, from);
	if (end === undefined) {return from;}
	let leading = true;
	for (let index = from; index < end; index++) {
		if (index > from && text[index - 1] !== "-") {leading = false;}
		CREDENTIAL_AT.lastIndex = index;
		const start = CREDENTIAL_AT.exec(text);
		if (!start) {continue;}
		const valueStart = index + start[0].length;
		const value = text[valueStart] ?? "";
		if (!VALUE_AT.test(value)) {continue;}
		const spacedBare = /\s/.test(text.charAt(valueStart - 1)) && value !== '"' && value !== "'";
		if (spacedBare && !leading) {continue;}
		// WARN: a word that starts another credential (`token=` then `Cookie: x` on the next line) is left to the
		// main scan, which redacts that credential's value; taking it as this token's would leave the value visible.
		const separate = stickyEnd(SCHEME, text, valueStart) !== undefined || stickyEnd(CREDENTIAL_AT, text, valueStart) !== undefined;
		if (spacedBare && start.groups?.assignment !== undefined && !separate) {
			return stickyEnd(BARE_VALUE, text, valueStart) ?? valueStart;
		}
		return leading ? from : index;
	}
	return end;
}

/**
 * End of a bare value that is an auth scheme and its token (`password=Bearer abc`), which would otherwise leave
 * the token; undefined when the value is no scheme. With no token (`tokenEnd`), the value is the scheme word.
 */
function schemeEnd(text: string, from: number): number | undefined {
	SCHEME.lastIndex = from;
	const scheme = SCHEME.exec(text);
	if (!scheme) {return undefined;}
	const tokenStart = from + scheme[0].length;
	const end = tokenEnd(text, tokenStart);
	return end === tokenStart ? from + (scheme[1] ?? "").length : end;
}

/**
 * `text` with inline credentials replaced: auth headers, bearer tokens, URL passwords, and `key=value` or
 * `key: value` pairs with a secret-looking key; a quoted value goes whole, across lines and escapes included.
 * WHY: one left-to-right pass, so a value already redacted is never matched again and no line-based header
 * replacement can remove the quote that closes a multi-line value before that value is found. Each value's
 * scan is consumed, so the pass stays linear.
 */
export function redactSecrets(text: string): string {
	return redact(text, false);
}

/** `redactSecrets`, for text that may have been `cut` short, so a quote left open may have lost its closing one. */
function redact(text: string, cut: boolean): string {
	let redacted = "";
	let copied = 0;
	SECRET_START.lastIndex = 0;
	for (let match = SECRET_START.exec(text); match; match = SECRET_START.exec(text)) {
		const valueStart = match.index + match[0].length;
		const groups = match.groups ?? {};
		let end: number | undefined;
		let replacement = REDACTED;
		if (groups.quotedHeader !== undefined) {
			const close = quotedEnd(text, match.index);
			end = close === -1 ? text.length : close;
		} else if (groups.header !== undefined) {end = headerEnd(text, valueStart, cut);}
		else if (groups.bearer !== undefined) {
			const token = tokenEnd(text, valueStart);
			end = token === valueStart ? undefined : token;
		}
		else if (groups.userinfo !== undefined) {end = stickyEnd(USERINFO_PASSWORD, text, valueStart);}
		// WHY: an assignment with no value before a line break (`password=` then `Cookie: ...`) must not take the
		// next line's credential start as its bare value, which would leave that credential's value exposed.
		else if (/[\r\n]/.test(match[0]) && stickyEnd(CREDENTIAL_AT, text, valueStart) !== undefined) {end = undefined;}
		else {
			const quote = text[valueStart];
			if (quote !== '"' && quote !== "'") {end = schemeEnd(text, valueStart) ?? stickyEnd(BARE_VALUE, text, valueStart);}
			else {
				const close = quotedEnd(text, valueStart);
				end = close === -1 ? text.length : close + 1;
				replacement = `${quote}${REDACTED}${quote}`;
			}
		}
		if (end === undefined) {
			SECRET_START.lastIndex = match.index + 1;
			continue;
		}
		redacted += text.slice(copied, valueStart) + replacement;
		copied = end;
		SECRET_START.lastIndex = end;
	}
	return redacted + text.slice(copied);
}

/** A URL's user and the start of its password at the end of a cut text, whose `@` was cut off. */
const CUT_USERINFO = /^\/\/[^/\s:@]+:(?=[^@\s/]+$)/;

/**
 * `text` cut to at most `length` UTF-16 units, with a URL password whose `@` the cut removed replaced.
 * WHY: the scan only knows `//user:pass` is a password by its `@`, so without this the password before the cut
 * would be kept. The cut never splits a surrogate pair, which would leave half a character in the title.
 */
function cutTitle(text: string, length: number): string {
	let end = length;
	const last = text.charCodeAt(end - 1);
	if (last >= 0xd8_00 && last <= 0xdb_ff) {end--;}
	const kept = text.slice(0, end);
	const authority = kept.lastIndexOf("//");
	if (authority === -1) {return kept;}
	const userinfo = CUT_USERINFO.exec(kept.slice(authority));
	return userinfo ? kept.slice(0, authority + userinfo[0].length) + REDACTED : kept;
}

/**
 * A tool title for the transcript and the reply: cut to a bounded length, then redacted like an input.
 * WHY: unlike an input, a title is kept whatever its size, so the cut bounds the redaction's cost on any title.
 */
export function redactTitle(title: string): string {
	const cut = title.length > MAX_TITLE_CHARS;
	return redact(cut ? `${cutTitle(title, MAX_TITLE_CHARS)}…` : title, cut);
}

/**
 * `rawInput` for the transcript: likely credentials redacted, dropped when too large to be worth keeping.
 * WHY: Pi saves tool-call arguments in its session file, and agent tool inputs (shell commands, env)
 * often carry tokens; the row only needs the input to show it expanded.
 */
export function compactInput<T>(rawInput: T): T | undefined {
	if (rawInput === undefined) {
		return undefined;
	}
	try {
		// WHY: an input too large to keep is dropped before redaction, so a huge input costs no regex time.
		const plain = JSON.stringify(rawInput);
		if (plain === undefined || plain.length > MAX_INPUT_CHARS) {return undefined;}
		const json = JSON.stringify(rawInput, (key, value: unknown) => {
			if (key && SECRET_KEY.test(key) && value !== null && value !== undefined && value !== "") {return REDACTED;}
			return typeof value === "string" ? redactSecrets(value) : value;
		});
		if (json === undefined || json.length > MAX_INPUT_CHARS) {return undefined;}
		// WHY: the round trip is the identity on the redacted value.
		// oxlint-disable-next-line typescript/no-unsafe-type-assertion
		return JSON.parse(json) as T;
	} catch {
		return undefined;
	}
}

function formatJson(value: unknown): string {
	try {
		const text = JSON.stringify(value, null, 2);
		return text ?? String(value);
	} catch {
		return String(value);
	}
}

function contentBlocksText(items: ReadonlyArray<unknown>): string {
	return items
		.flatMap((item) => {
			const block = isRecord(item) && item.type === "content" ? item.content : item;
			return isRecord(block) && block.type === "text" && typeof block.text === "string" ? [block.text] : [];
		})
		.join("\n");
}

function rawOutputText(rawOutput: unknown): string {
	if (rawOutput === undefined || rawOutput === null) {
		return "";
	}
	if (typeof rawOutput === "string" || typeof rawOutput === "number" || typeof rawOutput === "boolean") {
		return String(rawOutput);
	}
	if (Array.isArray(rawOutput)) {
		return rawOutput.length === 0 ? "" : contentBlocksText(rawOutput) || formatJson(rawOutput);
	}
	if (!isRecord(rawOutput)) {
		return "";
	}
	if (typeof rawOutput.output === "string") {
		return rawOutput.output;
	}
	if (typeof rawOutput.text === "string") {
		return rawOutput.text;
	}
	if (typeof rawOutput.stdout === "string" || typeof rawOutput.stderr === "string") {
		return [rawOutput.stdout, rawOutput.stderr].filter((part): part is string => typeof part === "string" && part.length > 0).join("\n");
	}
	if (typeof rawOutput.content === "string") {
		return rawOutput.content;
	}
	if (Array.isArray(rawOutput.content)) {
		const text = contentBlocksText(rawOutput.content);
		if (text) {
			return text;
		}
	}
	return Object.keys(rawOutput).length > 0 ? formatJson(rawOutput) : "";
}

function cap(text: string): string {
	return text.length > MAX_OUTPUT_CHARS ? `${text.slice(0, MAX_OUTPUT_CHARS)}\n… (output truncated)` : text;
}

function toDetailDiff(diff: AcpToolDiff): AcpToolDetails["diffs"][number] {
	return { path: diff.path, diff: generateDiffString(diff.oldText ?? "", diff.newText).diff, created: diff.oldText === null };
}

/** The tool result Pi stores: text for any model that later reads the transcript, details for the renderers. */
export function toToolResult(state: AcpToolState, partial = false) {
	const output = cap(state.content.text.join("\n") || rawOutputText(state.rawOutput));
	const stillRunning = !partial && state.handedOff === true && !isFinalStatus(state.status);
	const details: AcpToolDetails = {
		status: state.status ?? "unknown",
		diffs: state.content.diffs.map(toDetailDiff),
		output,
		...(stillRunning && { handedOff: true as const }),
	};
	const lines = [
		...state.content.diffs.map((diff) => `${diff.oldText === null ? "created" : "edited"} ${diff.path}`),
		...(output ? [output] : []),
		...(stillRunning ? [HANDED_OFF_NOTE] : []),
	];
	const failed = !partial && state.status === "failed";
	const text = lines.join("\n") || (failed ? "The agent reported this tool call as failed." : "Done.");
	return { content: [{ type: "text" as const, text }], details, ...(failed && { isError: true }) };
}

const HANDED_OFF_NOTE = "[The agent was still running this tool call when Pi took over to run one of its own tools; this is its output so far.]";

type Theme = Parameters<NonNullable<ToolDefinition["renderCall"]>>[1];

function clip(text: string, expanded: boolean, theme: Theme): string {
	const lines = text.split("\n");
	if (expanded || lines.length <= COLLAPSED_LINES) {
		return text;
	}
	const hidden = lines.length - COLLAPSED_LINES;
	return `${lines.slice(0, COLLAPSED_LINES).join("\n")}\n${theme.fg("muted", `… ${hidden} more lines (expand to see all)`)}`;
}

export function createAcpToolDefinition(awaitTool: AwaitTool) {
	const definition: ToolDefinition = {
		name: ACP_TOOL_NAME,
		label: "ACP agent tool",
		description: "Shows a tool call that an ACP agent ran itself. Never call this tool.",
		parameters: Type.Object({}, { additionalProperties: true }),
		prepareLoadout: () => ({ hiddenDeclarations: [ACP_TOOL_NAME] }),
		async execute(toolCallId, _params, signal, onUpdate) {
			const final = await awaitTool(toolCallId, signal, (state) => onUpdate?.(toToolResult(state, true)));
			return toToolResult(final);
		},
		renderCall(rawArgs, theme, context) {
			// The stored arguments of a mirror call, which `LiveTurn` wrote in this tool's shape.
			// oxlint-disable-next-line typescript/no-unsafe-type-assertion
			const args = rawArgs as AcpToolArgs;
			const kind = args.kind && args.kind !== "other" ? theme.fg("muted", `${args.kind} `) : "";
			let text = `${kind}${theme.fg("toolTitle", theme.bold(args.title || "tool"))}`;
			const paths = (args.locations ?? []).map((location) => (location.line ? `${location.path}:${location.line}` : location.path));
			const shownPaths = paths.filter((path) => !args.title?.includes(path));
			if (shownPaths.length > 0) {
				text += ` ${theme.fg("muted", shownPaths.join(", "))}`;
			}
			if (context.expanded && args.input !== undefined) {
				text += `\n${theme.fg("muted", formatJson(args.input))}`;
			}
			return new Text(text, 0, 0);
		},
		renderResult(result, { expanded, isPartial }, theme) {
			// `details` is what `toToolResult` returned for this call.
			// oxlint-disable-next-line typescript/no-unsafe-type-assertion
			const details = result.details as AcpToolDetails | undefined;
			if (!details) {
				return new Text("", 0, 0);
			}
			const parts: Array<string> = [];
			for (const diff of details.diffs) {
				parts.push(theme.fg("muted", `${diff.created ? "created" : "edited"} ${diff.path}`));
				if (diff.diff) {
					parts.push(clip(renderDiff(diff.diff), expanded, theme));
				}
			}
			if (details.output) {
				parts.push(theme.fg("toolOutput", clip(details.output.trimEnd(), expanded, theme)));
			}
			if (!isPartial && details.status === "failed" && parts.length === 0) {
				parts.push(theme.fg("error", "failed"));
			}
			if (!isPartial && details.handedOff) {
				parts.push(theme.fg("muted", "(still running when Pi took over)"));
			}
			return new Text(parts.join("\n"), 0, 0);
		},
	};
	return definition;
}
