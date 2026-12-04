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
	handedOff?: true;
}

/** Resolves a mirrored call: its final state once the agent reports one, streaming partial states before. */
export type AwaitTool = (
	toolCallId: string,
	signal: AbortSignal | undefined,
	onPartial: (state: AcpToolState) => void,
) => Promise<AcpToolState>;

const MAX_OUTPUT_CHARS = 64_000;
const COLLAPSED_LINES = 12;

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
