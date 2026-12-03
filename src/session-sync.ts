import type { AssistantMessage, Message, UserMessage } from "@earendil-works/pi-ai";
import { isRecord } from "./acp.ts";
import type { SystemPromptMode } from "./config.ts";
import { ACP_PROVIDER_ID } from "./models.ts";
import { messageKey, stableJson, tagged, transcriptOf, userBlocks } from "./transcript.ts";
import type { AcpContentBlock } from "./transcript.ts";

export type KeyOf = (message: Message) => string;

/** Per-turn memoizer so history messages are hashed once instead of repeatedly across sync checks. */
export function createKeyCache(): KeyOf {
	const cache = new Map<Message, string>();
	return (message) => {
		let key = cache.get(message);
		if (key === undefined) {
			cache.set(message, (key = messageKey(message)));
		}
		return key;
	};
}

export const MAX_STEER_REJECTIONS = 2;

export const LATE_STEER_NOTE = "Delivered late: the user sent the following earlier, and it did not reach you then.";

export interface SyncState {
	ownStamps: Set<number>;
	/** WARN: moves only to own replies found in Pi's history when a prompt is accepted, so it lags the newest reply; see `lastStreamed`. */
	anchor: number | undefined;
	/** WHY: compaction replaces the first message, so a changed key means the session's history is gone. */
	first: string | undefined;
	/** WHY: results of the session's own mirrored and Pi tool calls are not news to it, so they never go in a seed. */
	ours: Set<string>;
	delivered: Set<string>;
	/**
	 * WHY: kept apart from `anchor`, which moves only past the session's own replies, so a seed of foreign
	 * history is not sent again while no own reply follows it.
	 */
	seeded: Set<string>;
	/**
	 * WHY: unlike `anchor`, it covers the latest reply, so a fork that keeps an earlier one is still seen.
	 * `error` replies are left out because Pi omits a retried one from context; `aborted` ones it keeps.
	 */
	lastStreamed: number | undefined;
	/**
	 * WHY: a seed's transcript leaves out messages with nothing to show and ones its cap cuts; only the
	 * rendered ones were read, so only they may become `kept`.
	 */
	shown: Set<string>;
	/**
	 * WHY: a Pi `context` handler may add a message of any role for one request only, and nothing tells it
	 * from persisted history, so a message counts only once it is seen again. An edit that drops one before
	 * that goes unnoticed.
	 */
	kept: Set<string>;
	systemPrompt: string;
}

export const newSyncState = (systemPrompt: string): SyncState => ({
	ownStamps: new Set(),
	anchor: undefined,
	first: undefined,
	ours: new Set(),
	delivered: new Set(),
	seeded: new Set(),
	lastStreamed: undefined,
	shown: new Set(),
	kept: new Set(),
	systemPrompt,
});

export function tailStart(messages: ReadonlyArray<Message>): number {
	for (let index = messages.length - 1; index >= 0; index--) {
		if (messages[index]?.role === "assistant") {
			return index + 1;
		}
	}
	return 0;
}

/**
 * WHY: an assistant message that ended in `error` answered nothing, so the users before it still wait for a
 * reply; the ones the session already got are filtered out as delivered. An `aborted` one counts as an
 * answer: the user stopped that request, so it must not run again.
 */
function requestStart(messages: ReadonlyArray<Message>): number {
	for (let index = messages.length - 1; index >= 0; index--) {
		const candidate = messages[index];
		if (candidate?.role === "assistant" && candidate.stopReason !== "error") {
			return index + 1;
		}
	}
	return 0;
}

export function requestUsers(messages: ReadonlyArray<Message>): Array<UserMessage> {
	return messages.slice(requestStart(messages)).filter((candidate): candidate is UserMessage => candidate.role === "user");
}

function isOwnReply(state: SyncState, message: Message): boolean {
	return message.role === "assistant" && message.provider === ACP_PROVIDER_ID && state.ownStamps.has(message.timestamp);
}

function isOwn(state: SyncState, message: Message, key: string): boolean {
	if (isOwnReply(state, message) || state.seeded.has(key)) {
		return true;
	}
	if (message.role === "toolResult") {
		return state.ours.has(message.toolCallId);
	}
	return message.role === "user" && state.delivered.has(key);
}

export function diverged(state: SyncState, messages: ReadonlyArray<Message>, keyOf: KeyOf = messageKey): boolean {
	if (state.first !== undefined && messages[0] && keyOf(messages[0]) !== state.first) {
		return true;
	}
	const hasReply = (timestamp: number): boolean =>
		messages.some((candidate) => candidate.role === "assistant" && candidate.timestamp === timestamp);
	if (state.anchor !== undefined && !hasReply(state.anchor)) {
		return true;
	}
	if (state.lastStreamed !== undefined && !hasReply(state.lastStreamed)) {
		return true;
	}
	const keys = new Set(messages.map(keyOf));
	return [...state.kept].some((key) => !keys.has(key));
}

export function keepConfirmed(state: SyncState, messages: ReadonlyArray<Message>, keyOf: KeyOf = messageKey): void {
	for (const message of messages) {
		const key = keyOf(message);
		if (state.delivered.has(key) || state.shown.has(key)) {
			state.kept.add(key);
		}
	}
}

export function noteStreamed(state: SyncState | undefined, message: AssistantMessage): void {
	if (!state?.ownStamps.has(message.timestamp) || message.stopReason === "error") {
		return;
	}
	state.lastStreamed = message.timestamp;
}

export interface PendingSteer {
	message: UserMessage;
	key: string;
	rejections: number;
}

const isDropped = (steer: PendingSteer): boolean => steer.rejections >= MAX_STEER_REJECTIONS;

/** WHY: kept apart from any `SyncState`, so they outlive a replaced or re-seeded session and reach its next prompt. */
export class PendingSteers {
	readonly #byOwner = new Map<string, Array<PendingSteer>>();

	has(owner: string, key: string): boolean {
		return this.#byOwner.get(owner)?.some((steer) => steer.key === key) === true;
	}

	hold(owner: string, steers: ReadonlyArray<UserMessage>): void {
		const held = this.#byOwner.get(owner) ?? [];
		for (const message of steers) {
			const key = messageKey(message);
			if (!held.some((steer) => steer.key === key)) {
				held.push({ message, key, rejections: 0 });
			}
		}
		this.#byOwner.set(owner, held);
	}

	deliver(owner: string, state: SyncState | undefined, keys: ReadonlyArray<string>): void {
		for (const key of keys) {
			state?.delivered.add(key);
		}
		const held = this.#byOwner.get(owner);
		if (held) {
			this.#byOwner.set(owner, held.filter((steer) => !keys.includes(steer.key)));
		}
	}

	reject(owner: string, keys: ReadonlyArray<string>): Array<PendingSteer> {
		const dropped: Array<PendingSteer> = [];
		for (const steer of this.#byOwner.get(owner) ?? []) {
			if (!keys.includes(steer.key)) {
				continue;
			}
			steer.rejections++;
			if (steer.rejections === MAX_STEER_REJECTIONS) {
				dropped.push(steer);
			}
		}
		return dropped;
	}

	/** WARN: dropped steers stay listed, unsent, so that they stay out of history seeds as well. */
	recover(owner: string, messages: ReadonlyArray<Message>, state: SyncState, keyOf: KeyOf = messageKey): Array<PendingSteer> {
		const branch = new Set(messages.map(keyOf));
		const kept = (this.#byOwner.get(owner) ?? []).filter((steer) => branch.has(steer.key) && !state.delivered.has(steer.key));
		this.#byOwner.set(owner, kept);
		return kept;
	}

	clear(): void {
		this.#byOwner.clear();
	}
}

export interface PromptPart {
	blocks: Array<AcpContentBlock>;
	/** WHY: fixed before an `onPayload` hook can change the blocks, so `partsIn` can see a rewrite. */
	sent: Array<string>;
	record: () => void;
	omit: () => void;
	steer: string | undefined;
}

function promptPart(blocks: Array<AcpContentBlock>, record: () => void, options: { omit?: () => void; steer?: string } = {}): PromptPart {
	return { blocks, sent: blocks.map((block) => JSON.stringify(block)), record, omit: options.omit ?? (() => {}), steer: options.steer };
}

/**
 * WHY: an `onPayload` hook may keep, rebuild or rewrite blocks. A kept block is the same object and must
 * be unchanged; rebuilt ones are matched by value only when the payload has exactly as many copies of a
 * value as the prompt has blocks of it that were not kept, since a copy cannot tell which of several
 * identical blocks it stands for. When every copy survives, identical blocks are interchangeable.
 * WARN: a part a hook rewrote, or an ambiguous one, counts as not sent: wrongly sending again is
 * recoverable, wrongly recording delivery loses the content.
 */
export function partsIn(parts: ReadonlyArray<PromptPart>, payload: unknown): Array<PromptPart> {
	const prompt: Array<unknown> = isRecord(payload) && Array.isArray(payload.prompt) ? payload.prompt : [];
	return partsInSerialized(
		parts,
		prompt.map((block) => ({ block, text: stableJson(block) })),
	);
}

/**
 * `partsIn` over a prompt already serialized: each sent block's own object (if known) and the exact text the
 * agent got for it. WARN: `text` must come from the one serialization that was sent; a block serialized again
 * (a stateful `toJSON`) may read differently.
 */
export function partsInSerialized(
	parts: ReadonlyArray<PromptPart>,
	prompt: ReadonlyArray<{ block: unknown; text: string | undefined }>,
): Array<PromptPart> {
	const ours = new Set<unknown>(parts.flatMap((part) => part.blocks));
	// WHY: a kept block is unchanged only if every occurrence reads the same, so the first text and whether
	// any later one differs say as much as the full list, in time linear in the prompt.
	const kept = new Map<unknown, { text: string | undefined; same: boolean }>();
	const rebuilt = new Map<string | undefined, number>();
	for (const { block, text } of prompt) {
		if (!ours.has(block)) {rebuilt.set(text, (rebuilt.get(text) ?? 0) + 1);}
		else {
			const seen = kept.get(block);
			if (seen === undefined) {kept.set(block, { text, same: true });}
			else if (seen.text !== text) {seen.same = false;}
		}
	}
	const keptUnchanged = (block: AcpContentBlock, text: string): boolean => {
		const seen = kept.get(block);
		return seen !== undefined && seen.same && seen.text === text;
	};
	const missing = new Map<string, number>();
	for (const part of parts) {
		part.blocks.forEach((block, index) => {
			const text = part.sent[index] ?? "";
			if (!keptUnchanged(block, text)) {missing.set(text, (missing.get(text) ?? 0) + 1);}
		});
	}
	return parts.filter((part) =>
		part.blocks.length > 0 &&
		part.blocks.every((block, index) => {
			const text = part.sent[index] ?? "";
			if (kept.has(block)) {return keptUnchanged(block, text);}
			return rebuilt.get(text) === missing.get(text);
		}),
	);
}

export interface PromptInput {
	systemPromptMode: SystemPromptMode;
	systemPrompt: string;
	state: SyncState;
	/** WARN: system messages must be filtered out (`conversation`): they would move the first-message key and the tail. */
	messages: ReadonlyArray<Message>;
	/** WARN: must be what `steers.recover` returned for these `messages`, or off-branch or delivered steers are sent. */
	held: ReadonlyArray<PendingSteer>;
	images: boolean;
	replyTimestamp: number;
	steers: PendingSteers;
	owner: string;
	keyOf?: KeyOf;
}

export interface PromptBuild {
	parts: Array<PromptPart>;
	blocks: Array<AcpContentBlock>;
	/**
	 * WARN: run it only once the agent accepts the prompt, with the parts `partsIn` found in the sent
	 * payload; until then the build has changed no state, so a rejected prompt is retried in full.
	 */
	commit: (sent: ReadonlyArray<PromptPart>) => void;
}

export function buildPromptBlocks(input: PromptInput): PromptBuild | null {
	const { systemPromptMode, systemPrompt, state, messages, held, images, replyTimestamp, steers, owner } = input;
	const keyOf = input.keyOf ?? createKeyCache();
	const tail = messages.slice(tailStart(messages));
	const users = requestUsers(messages);
	const parts: Array<PromptPart> = [];
	if (systemPromptMode !== "off" && systemPrompt !== "" && state.systemPrompt !== systemPrompt) {
		const intro = state.systemPrompt
			? "Pi, the host application you run in, updated its instructions. They replace the earlier ones:"
			: "Instructions from Pi, the host application you run in. Follow them together with your own:";
		parts.push(promptPart([tagged("system-instructions", systemPrompt, intro)], () => (state.systemPrompt = systemPrompt)));
	}
	const heldKeys = new Set(held.map((steer) => steer.key));
	const isHeld = (candidate: Message): boolean => heldKeys.has(keyOf(candidate));
	// WHY: a steer or user with nothing to send (empty text) has no block to carry it, so it is never recorded as delivered.
	const late = held.filter((steer) => !isDropped(steer) && userBlocks(steer.message, images).length > 0);
	const requestUserSet = new Set<Message>(users);
	const history = messages.slice(0, messages.length - tail.length);
	const anchorIndex = state.anchor === undefined ? -1 : history.findLastIndex((candidate) => candidate.role === "assistant" && candidate.timestamp === state.anchor);
	// WHY: pending steers and the users of an unanswered request are requests the agent never got, so
	// they go as user blocks, never as history.
	const unseen = history.slice(anchorIndex + 1).filter((candidate) => {
		if (requestUserSet.has(candidate)) {
			return false;
		}
		const key = keyOf(candidate);
		return !heldKeys.has(key) && !isOwn(state, candidate, key);
	});
	let heldHistory = history.length;
	const { text: transcript, shown } = transcriptOf(unseen);
	const firstUnseen = unseen[0];
	if (transcript && firstUnseen !== undefined) {
		const intro = "Earlier messages of this Pi conversation that you have not seen, oldest first. Treat them as history, not as new requests:";
		parts.push(
			promptPart(
				[tagged("conversation-history", transcript, intro)],
				() => {
					for (const seen of unseen) {
						state.seeded.add(keyOf(seen));
					}
					for (const seen of shown) {
						state.shown.add(keyOf(seen));
					}
				},
				// WHY: the anchor must stay before history the session never got, or later prompts skip it.
				{ omit: () => (heldHistory = history.indexOf(firstUnseen)) },
			),
		);
	}
	if (late.length > 0) {
		parts.push(promptPart([{ type: "text", text: LATE_STEER_NOTE }], () => {}));
	}
	for (const steer of late) {
		const record = (): void => steers.deliver(owner, state, [steer.key]);
		parts.push(promptPart(userBlocks(steer.message, images), record, { steer: steer.key }));
	}
	const sendable = users.filter((user) => !isHeld(user) && userBlocks(user, images).length > 0);
	const fresh = sendable.filter((user) => !state.delivered.has(keyOf(user)));
	// WHY: with nothing new, the request is Pi retrying the last one; a recovered steer is new enough. It is
	// a retry only when the newest user, held steers included, was already delivered: a newer user with
	// nothing to send (empty text, or a dropped steer) is a new request, and must not replay the delivered
	// one, which may have had side effects.
	const newest = users.at(-1);
	const retried = newest !== undefined && !isHeld(newest) && state.delivered.has(keyOf(newest)) ? [newest] : [];
	const sentUsers = fresh.length > 0 || late.length > 0 ? fresh : retried;
	if (sentUsers.length === 0 && late.length === 0) {
		return null;
	}
	for (const user of sentUsers) {
		// WHY: once the agent answers, a user the hook left out falls behind the reply and would reach the
		// next prompt only as history; held, it goes as a late user block instead.
		const key = keyOf(user);
		const omit = (): void => steers.hold(owner, [user]);
		parts.push(promptPart(userBlocks(user, images), () => state.delivered.add(key), { omit }));
	}
	const commit = (sent: ReadonlyArray<PromptPart>): void => {
		for (const part of parts) {
			(sent.includes(part) ? part.record : part.omit)();
		}
		const newestOwn = history.slice(0, heldHistory).findLast((candidate) => isOwnReply(state, candidate));
		if (newestOwn) {
			state.anchor = newestOwn.timestamp;
		}
		state.first = messages[0] ? keyOf(messages[0]) : undefined;
		state.ownStamps.add(replyTimestamp);
	};
	return { parts, blocks: parts.flatMap((part) => part.blocks), commit };
}
