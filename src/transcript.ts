/**
 * Pi transcript ↔ ACP prompt conversions.
 *
 * An ACP agent keeps its own conversation, so the provider sends only what
 * the agent has not seen: the queued user messages, and, for a session that
 * missed part of Pi's history (a resumed or forked Pi session, a switch from
 * another model, a rewritten branch), a plain-text transcript of that part.
 *
 * The session's working directory is read here too: Pi names it in the
 * `cwd` section of its system prompt (`sessionWorkspace`).
 */

import { createHash } from "node:crypto";
import { statSync } from "node:fs";
import { isAbsolute } from "node:path";
import { getCurrentSystemMessage } from "@earendil-works/pi-ai";
import type { Message, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";

/** An ACP prompt `ContentBlock`. */
export type AcpContentBlock = { type: "text"; text: string } | { type: "image"; data: string; mimeType: string };

/** Cap for a rendered transcript; the oldest part is dropped first. */
const MAX_TRANSCRIPT_CHARS = 120_000;
const MAX_TOOL_TEXT_CHARS = 2000;

/** Messages that are conversation, not prompt or tool declarations. */
export function conversation(messages: ReadonlyArray<Message>): Array<Message> {
	return messages.filter((message) => message.role !== "system");
}

function isDirectory(path: string): boolean {
	try {
		return statSync(path).isDirectory();
	} catch {
		return false;
	}
}

/**
 * The working directory Pi names for the session, read from the `cwd` section of its system prompt; none
 * when the prompt names no usable one.
 * WHY: a host that shares one provider across its sessions (PI WEB) never runs `session_start`, and a request
 * itself carries no directory. Pi writes the session's directory into that section of every structured
 * system prompt. The section is read by name and in the exact shape Pi renders, so `<cwd>` text elsewhere
 * in the prompt cannot send the agent to another directory.
 * WARN: a forced system prompt has no sections, and a summary request carries a prompt of its own.
 */
export function sessionWorkspace(messages: ReadonlyArray<Message>): string | undefined {
	const section = getCurrentSystemMessage(messages)?.sections?.cwd;
	const path = section ? /^<cwd>\n([^\n]+)\n<\/cwd>$/u.exec(section)?.[1] : undefined;
	// WHY: the agent would report a directory that is not there as a failure of its own.
	return path !== undefined && isAbsolute(path) && isDirectory(path) ? path : undefined;
}

/** `JSON.stringify` for values it cannot handle: BigInt, and shared or cyclic references, each cycle cut at `seen`. */
export function stableJson(value: unknown): string {
	try {
		return JSON.stringify(value) ?? "";
	} catch {
		const seen = new WeakSet();
		return (
			JSON.stringify(value, (_key, item: unknown) => {
				if (typeof item === "bigint") {
					return item.toString();
				}
				if (typeof item === "object" && item !== null) {
					if (seen.has(item)) {
						return "[Circular]";
					}
					seen.add(item);
				}
				return item;
			}) ?? ""
		);
	}
}

/**
 * WHY: every request keys the whole history several times, and a digest of pasted images is costly.
 * WARN: a message is keyed once; Pi's context holds finished messages, which it does not change.
 */
const keys = new WeakMap<Message, string>();

/**
 * A collision-resistant identity of a message: role, timestamp and a digest of its content.
 * WHY: Pi messages carry no id; a rebuilt copy of a message must match it, and two messages that differ
 * only in text must not, or an undelivered user message counts as delivered.
 */
export function messageKey(message: Message): string {
	let key = keys.get(message);
	if (key === undefined) {
		const timestamp = "timestamp" in message ? message.timestamp : 0;
		const digest = createHash("sha256").update(stableJson(message.content)).digest("base64url");
		keys.set(message, (key = `${message.role}:${timestamp}:${digest}`));
	}
	return key;
}

/** User content as ACP blocks; images become a note when the agent cannot take them. */
export function userBlocks(message: UserMessage, images: boolean): Array<AcpContentBlock> {
	if (typeof message.content === "string") {
		return message.content ? [{ type: "text", text: message.content }] : [];
	}
	const blocks: Array<AcpContentBlock> = [];
	let dropped = 0;
	for (const block of message.content) {
		if (block.type === "text") {
			if (block.text) {
				blocks.push({ type: "text", text: block.text });
			}
		} else if (images) {
			blocks.push({ type: "image", data: block.data, mimeType: block.mimeType });
		} else {
			dropped++;
		}
	}
	if (dropped > 0) {
		blocks.push({ type: "text", text: `[${dropped} image attachment(s) could not be forwarded to the ACP agent]` });
	}
	return blocks;
}

function clip(text: string, max: number): string {
	return text.length > max ? `${text.slice(0, max)}… [${text.length - max} more characters]` : text;
}

function textOf(content: UserMessage["content"] | ToolResultMessage["content"]): string {
	if (typeof content === "string") {
		return content;
	}
	return content.map((block) => (block.type === "text" ? block.text : "[image]")).join("\n");
}

/** One message as transcript text; null for messages that carry nothing to show. */
function renderMessage(message: Message): string | null {
	switch (message.role) {
		case "user": {
			const text = textOf(message.content).trim();
			return text ? `[user]\n${text}` : null;
		}
		case "assistant": {
			const parts = message.content.flatMap((block) => {
				if (block.type === "text") {
					return block.text.trim() ? [block.text.trim()] : [];
				}
				if (block.type === "toolCall") {
					return [`(called tool ${block.name} ${clip(stableJson(block.arguments), 500)})`];
				}
				return [];
			});
			return parts.length > 0 ? `[assistant]\n${parts.join("\n")}` : null;
		}
		case "toolResult": {
			const text = clip(textOf(message.content).trim(), MAX_TOOL_TEXT_CHARS);
			return `[tool result: ${message.toolName}${message.isError ? ", error" : ""}]\n${text || "(no output)"}`;
		}
		default:
			return null;
	}
}

const omissionNote = (count: number): string => `[${count} earlier message(s) omitted]\n\n`;

const truncationNote = (leftOut: number): string => `[newest message truncated: ${leftOut} characters left out]`;

/**
 * The newest message cut to `room` characters, with a note that says how much went; its role label stays.
 * WARN: `room` must leave room for the label and the note, which the caller guarantees.
 */
function truncateNewest(text: string, room: number): string {
	if (text.length <= room) {
		return text;
	}
	const label = text.slice(0, text.indexOf("\n") + 1);
	const body = text.slice(label.length);
	// The note's length depends on the number it prints, so the cut is repeated until the note stops growing.
	let note = truncationNote(text.length - room);
	let kept = Math.max(0, room - label.length - note.length - 1);
	while (true) {
		const next = truncationNote(body.length - kept);
		if (next === note) {
			break;
		}
		note = next;
		kept = Math.max(0, room - label.length - note.length - 1);
	}
	return `${label}${note}\n${body.slice(0, kept)}`;
}

/** A plain-text transcript, and the messages it shows. */
export interface Transcript {
	text: string;
	shown: Array<Message>;
}

/** Plain-text transcript of `messages`, newest last, with the messages shown (omitting empty or dropped ones). */
export function transcriptOf(messages: ReadonlyArray<Message>): Transcript {
	const parts = messages.flatMap((message) => {
		const text = renderMessage(message);
		return text === null ? [] : [{ message, text }];
	});
	const newestPart = parts.at(-1);
	if (newestPart === undefined) {
		return { text: "", shown: [] };
	}
	const newest = newestPart.text;
	// Earlier messages are taken from the newest back, each while the text still fits with the whole newest message.
	let start = parts.length - 1;
	let earlier = 0;
	while (start > 0) {
		const header = start - 1 > 0 ? omissionNote(start - 1).length : 0;
		const length = earlier + (parts[start - 1]?.text.length ?? 0) + 2;
		if (header + length + newest.length > MAX_TRANSCRIPT_CHARS) {
			break;
		}
		earlier = length;
		start--;
	}
	const header = start > 0 ? omissionNote(start) : "";
	// WHY: the newest message is the one the reply most needs, so it is cut rather than dropped.
	const shown = parts.slice(start).map((part) => part.text);
	shown[shown.length - 1] = truncateNewest(newest, MAX_TRANSCRIPT_CHARS - header.length - earlier);
	return { text: header + shown.join("\n\n"), shown: parts.slice(start).map((part) => part.message) };
}

/** Wraps `body` in a tag so the agent can tell context Pi adds from what the user typed. */
export function tagged(tag: string, body: string, intro?: string): AcpContentBlock {
	// WHY: a closing tag inside the body would end the wrapper early, so the agent would read the rest as its own context.
	return { type: "text", text: `<${tag}>\n${intro ? `${intro}\n\n` : ""}${body.replaceAll(`</${tag}`, `<\\/${tag}`)}\n</${tag}>` };
}
