import { randomUUID } from "node:crypto";
import type { ToolCall, Usage, UserMessage } from "@earendil-works/pi-ai";
import { AcpRpcError } from "./acp-client.ts";
import type { AcpClient, PromptResult, SessionInstance } from "./acp-client.ts";
import { emptyToolContent, isFinalStatus, sameJson } from "./acp.ts";
import type { AcpAgentInfo, AcpSessionUpdate, AcpToolContent, JsonObject } from "./acp.ts";
import { PI_MCP_SERVER } from "./config.ts";
import type { AcpAgentConfig } from "./config.ts";
import { addUsage, failTurn, finishTurn, zeroUsage } from "./message-writer.ts";
import type { MessageWriter } from "./message-writer.ts";
import type { McpCallResult } from "./mcp-server.ts";
import { ACP_TOOL_NAME } from "./native-tools.ts";
import type { AcpToolArgs, AcpToolState, AwaitTool } from "./native-tools.ts";
import { compactInput, redactTitle } from "./redact.ts";
import { MAX_STEER_REJECTIONS, noteStreamed } from "./session-sync.ts";
import type { PendingSteers, SyncState } from "./session-sync.ts";

/**
 * Tool names and titles agents give calls to Pi's MCP server, as observed:
 * Claude `mcp__pi__read`, Codex `mcp.pi.read`, Vibe `mcp_pi.read`,
 * Antigravity `mcp_pi_read` (titled "Run mcp_pi_read"), and `pi/read`.
 */
const PI_TOOL_REF = new RegExp(`(?:^|[\\s:(\\[])(?:mcp(?:__|[._])${PI_MCP_SERVER}(?:__|[._/])|${PI_MCP_SERVER}/)([\\w-]+)`);
/** A whole structured tool name (never a title) for a tool of Pi's MCP server, in the namings above. */
export const PI_TOOL_NAME = new RegExp(`^(?:mcp(?:__|[._])${PI_MCP_SERVER}(?:__|[._/])|${PI_MCP_SERVER}/)(.+)$`);

/** The text of a user message, images left out. */
function plainText(message: UserMessage): string {
	if (typeof message.content === "string") {
		return message.content;
	}
	return message.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("\n");
}

/** First line of tool output, capped so huge outputs don't flood the transcript. */
function summarize(text: string, max = 200): string {
	const line = text.trim().split("\n", 1)[0] ?? "";
	return line.length > max ? `${line.slice(0, max)}…` : line;
}

function contentSummary(content: AcpToolContent | undefined): string {
	if (!content) {
		return "";
	}
	return [...content.text, ...content.diffs.map((diff) => `edited ${diff.path}`)].filter(Boolean).join("; ");
}

type TurnOutcome = { result: PromptResult } | { error: unknown; auth: AcpAgentInfo | null };

/** Whether the prompt ran to the agent's `end_turn`, so the turn may take its next prompt. */
const endedCleanly = (outcome: TurnOutcome | null): boolean =>
	outcome !== null && "result" in outcome && outcome.result.kind === "finished" && outcome.result.stopReason === "end_turn";

/** A Pi tool call the agent made over MCP, waiting for Pi's result. */
type PiToolEvent = { type: "pi_tool_call"; id: string; name: string; arguments: JsonObject };
type TurnEvent = AcpSessionUpdate | PiToolEvent;

interface ToolWaiter {
	resolve: (state: AcpToolState) => void;
	onPartial: (state: AcpToolState) => void;
}

interface ToolEntry {
	title: string | undefined;
	/** Enriched from updates until mirrored; emitted as a frozen snapshot so rendered rows stay stable. */
	args: AcpToolArgs | undefined;
	rawInput: unknown;
	/** Every structured identity the agent's reports of this call carried (`structuredToolIdentities`), never the title. */
	identities: Array<unknown>;
	/** The status the agent last reported; `state.status` can also be set by Pi's handoff of a call it runs. */
	reportedStatus: AcpToolState["status"];
	/** Whether a Pi message already shows this call as a tool row. */
	mirrored: boolean;
	/** A call to Pi's MCP server: Pi shows and runs it as its own tool call, so it is not mirrored. */
	piOwned: boolean;
	state: AcpToolState;
	waiters: Set<ToolWaiter>;
}

interface PiCall {
	name: string;
	settle: (result: McpCallResult) => void;
}

/** One `session/prompt` of a turn and what it delivers once the agent accepts it. */
interface TurnPrompt {
	payload: unknown;
	/**
	 * Records what the prompt delivered; runs once, on the first update attributed to the prompt or its
	 * `finished` result. WARN: nothing the prompt carries may be recorded before this: a rejected or
	 * aborted prompt must leave the sync state as it was, so the retry sends it all again.
	 */
	commit: () => void;
	/** Keys of the pending steers the prompt carries: rejected with it when the agent rejects it. */
	steers: ReadonlyArray<string>;
}

interface LiveTurnSetup {
	key: string;
	agent: AcpAgentConfig;
	modelId: string;
	acp: AcpClient;
	sessionId: string;
	instance: SessionInstance | undefined;
	controller: AbortController;
	native: boolean;
	steering: boolean;
	onRawUpdate: ((params: unknown) => void) | undefined;
}

/**
 * A Pi request continuing a live turn, linked to the one it took over from.
 * `done` once it stopped waiting, so that it is never handed the turn back.
 */
export class Continuation {
	readonly previous: Continuation | undefined;
	#done = false;

	constructor(previous: Continuation | undefined) {
		this.previous = previous;
	}

	get done(): boolean {
		return this.#done;
	}

	/** Marks the request as no longer waiting, whether it attached, was aborted or was superseded. */
	end(): void {
		this.#done = true;
	}
}

/** The `_session/steering` request a continuation has out, and whether the agent took its steers. */
interface SteeringRequest {
	readonly steers: ReadonlyArray<UserMessage>;
	readonly steered: Promise<boolean>;
}

interface TurnHost {
	pendingSteers: PendingSteers;
	syncOf: (turn: LiveTurn) => SyncState | undefined;
	reportedWindows: Map<string, number>;
	onFinish: (turn: LiveTurn) => void;
	log: ((message: string) => void) | undefined;
}

/** The Pi tool an agent tool call refers to, from its tool name or title, if it is one of Pi's. */
export function piToolRef(toolName: string | undefined, title: string | undefined): string | undefined {
	for (const text of [toolName, title]) {
		const match = text ? PI_TOOL_REF.exec(text) : null;
		if (match?.[1]) {
			return match[1];
		}
	}
	return undefined;
}

/** Whether a reported call names Pi's tool `name`, by a structured identity or its title. */
function namesTool(entry: ToolEntry, name: string): boolean {
	if (piToolRef(undefined, entry.title) === name) {
		return true;
	}
	return entry.identities.some((identity) => typeof identity === "string" && PI_TOOL_NAME.exec(identity)?.[1] === name);
}

/**
 * The one row an agent reported for this call under the tool's bare name (`echo`), with no structured identity.
 * WHY: such a report names no tool in a form `namesTool` knows; it is taken for the call only with equal, non-empty
 * arguments and when no other row qualifies, since input alone (`{}`, or a row with another title) matches unrelated rows.
 */
function plainReport(entries: ReadonlyArray<ToolEntry>, name: string, args: JsonObject): ToolEntry | undefined {
	if (Object.keys(args).length === 0) {
		return undefined;
	}
	const plain = entries.filter((entry) => entry.identities.length === 0 && entry.title?.trim() === name && sameJson(entry.rawInput, args));
	return plain.length === 1 ? plain[0] : undefined;
}

function notifyWaiters(entry: ToolEntry, force = false): void {
	const final = force || isFinalStatus(entry.state.status);
	// A copy: settling a waiter removes it from the set.
	for (const waiter of Array.from(entry.waiters)) {
		if (final) {
			entry.waiters.delete(waiter);
			waiter.resolve(entry.state);
		} else {
			waiter.onPartial(entry.state);
		}
	}
}

export class LiveTurn {
	/** `turnKey(agent id, Pi's StreamOptions.sessionId or "")`: the turn's slot in the turn store, `served` and `pendingSteers`. */
	readonly key: string;
	readonly agent: AcpAgentConfig;
	readonly modelId: string;
	readonly acp: AcpClient;
	readonly sessionId: string;
	/** The session instance the turn set up; its prompts are refused once that one ended. */
	readonly instance: SessionInstance | undefined;
	readonly controller: AbortController;
	readonly steering: boolean;

	readonly #native: boolean;
	readonly #onRawUpdate: ((params: unknown) => void) | undefined;
	readonly #host: TurnHost;
	/**
	 * Removes the listener that aborts the turn with the signal of the Pi message last attached.
	 * WARN: it must outlive that message: while Pi runs a Pi tool call between messages, it is the only
	 * link that cancels the ACP turn. Only a new `attach`, `#settleTurn` or `abandon` drops it.
	 */
	#unbindAbort: (() => void) | undefined = undefined;
	/** Events that arrived while no Pi message was attached (Pi was running tools). */
	#buffer: Array<TurnEvent> = [];
	#attached: { consume: (event: TurnEvent) => void; finish: (outcome: TurnOutcome) => void; displace: () => void } | null = null;
	#outcome: TurnOutcome | null = null;
	/** Whether a `session/prompt` of this turn is in flight. */
	#running = false;
	/**
	 * Whether the session's traffic belongs to this turn: false until its first prompt is sent,
	 * because until then the session may still be draining a cancelled prompt.
	 */
	#accepting = false;
	/** Prompts to send, in order, once the running one ends (steering the agent could not take mid-turn). */
	#queued: Array<TurnPrompt> = [];
	#tools = new Map<string, ToolEntry>();
	/**
	 * Mirrored calls by the id Pi knows them by: unique per call, since ACP ids are unique per session at
	 * best and Pi's tool results and `awaitTool` must find the one turn they belong to.
	 */
	#mirrors = new Map<string, ToolEntry>();
	/** Pi tool calls still waiting for Pi's result; the agent may cancel one or end the turn first. */
	#piCalls = new Map<string, PiCall>();
	/** Every Pi tool call this turn handed to Pi: Pi answers each, even once its MCP request is gone. */
	#issued = new Set<string>();
	#usage: Usage = zeroUsage();
	/** The agent's latest `usage_update.used`: what its context holds now. */
	#contextUsed: number | undefined = undefined;
	/** Told to the user when the turn ends in an error, after the error itself. */
	#notice: string | undefined = undefined;
	/** A token of the newest Pi request continuing this turn: only that one may attach once its awaits resume. */
	#continuation: Continuation | undefined = undefined;
	/** The `_session/steering` request a continuation has out, and whether the agent took its steers. */
	#steeringRequest: SteeringRequest | undefined = undefined;

	constructor(setup: LiveTurnSetup, host: TurnHost) {
		this.key = setup.key;
		this.agent = setup.agent;
		this.modelId = setup.modelId;
		this.acp = setup.acp;
		this.sessionId = setup.sessionId;
		this.instance = setup.instance;
		this.controller = setup.controller;
		this.steering = setup.steering;
		this.#native = setup.native;
		this.#onRawUpdate = setup.onRawUpdate;
		this.#host = host;
	}

	/** Whether a `session/prompt` of this turn is currently in flight. */
	get isRunning(): boolean {
		return this.#running;
	}

	/** Whether this turn is currently accepting MCP calls and Pi-tool permissions from its session. */
	get isAccepting(): boolean {
		return this.#accepting && this.#outcome === null && !this.controller.signal.aborted;
	}

	/** Whether `toolCallId` belongs to a Pi tool call or mirrored call emitted by this turn. */
	ownsToolCall(toolCallId: string): boolean {
		return this.#issued.has(toolCallId) || this.#mirrors.has(toolCallId);
	}

	/** Whether `toolCallId` is an outstanding Pi tool call waiting for Pi's result. */
	hasPiCall(toolCallId: string): boolean {
		return this.#piCalls.has(toolCallId);
	}

	/** How many Pi tool calls still wait for Pi's result. */
	get pendingPiCalls(): number {
		return this.#piCalls.size;
	}

	/** Whether the turn ended: its last prompt settled and no queued prompt took over. */
	get hasEnded(): boolean {
		return this.#outcome !== null;
	}

	/**
	 * Structured identities reported for an unfinished agent tool call of this turn, or `undefined`
	 * when no matching active call exists.
	 */
	activeToolIdentities(toolCallId: string): ReadonlyArray<unknown> | undefined {
		const entry = this.#tools.get(toolCallId);
		if (!entry || isFinalStatus(entry.reportedStatus)) {
			return undefined;
		}
		return entry.identities;
	}

	/**
	 * Registers a Pi request continuing this turn as the newest one.
	 * WHY: claimed before the steering await, so an older request that resumes after a newer one
	 * attached ends itself instead of displacing the newer writer.
	 */
	beginContinuation(): Continuation {
		const continuation = new Continuation(this.#continuation);
		this.#continuation = continuation;
		return continuation;
	}

	/** Whether `continuation` is the newest Pi request continuing this turn. */
	isNewestContinuation(continuation: Continuation): boolean {
		return this.#continuation === continuation;
	}

	/**
	 * Ends a continuation that `signal` aborted while it waited, before it handed anything over.
	 * WHY: only that request was aborted. An older one still waiting on the same steering answer takes
	 * the turn back and goes on with it; the turn is cancelled only when no request is left to continue it.
	 */
	abortContinuation(continuation: Continuation): void {
		continuation.end();
		if (this.#continuation === continuation) {
			let survivor = continuation.previous;
			while (survivor?.done) {
				survivor = survivor.previous;
			}
			this.#continuation = survivor;
		}
		if (this.#continuation === undefined) {
			this.controller.abort();
		}
	}

	/** The `_session/steering` request a continuation has out, if any. */
	get steeringRequest(): SteeringRequest | undefined {
		return this.#steeringRequest;
	}

	/**
	 * Sends `steers` with `send` as the turn's one outstanding steering request.
	 * WARN: the shared request is cleared when it settles, not when the continuation that sent it resumes:
	 * that one may be aborted meanwhile, and a request left out would wedge later continuations.
	 */
	startSteeringRequest(steers: ReadonlyArray<UserMessage>, send: () => Promise<boolean>): SteeringRequest {
		// WHY: the closure captures the request before it is constructed below, so it cannot take an initializer.
		// oxlint-disable-next-line prefer-const
		let request: SteeringRequest | undefined;
		const steered = (async () => {
			try {
				return await send();
			} finally {
				if (this.#steeringRequest === request) {
					this.#steeringRequest = undefined;
				}
			}
		})();
		request = { steers, steered };
		this.#steeringRequest = request;
		return request;
	}

	/**
	 * Sends `prompt` as the turn's next prompt: now if the agent finished, else once the running prompt ends.
	 * A turn that ended otherwise drops it; its steers stay pending for the next prompt.
	 */
	enqueuePrompt(prompt: TurnPrompt): void {
		if (!this.#running && endedCleanly(this.#outcome)) {
			this.#outcome = null;
			this.startPrompt(prompt);
		} else if (this.#running) {
			this.#queued.push(prompt);
		}
	}

	startPrompt(prompt: TurnPrompt): void {
		this.#running = true;
		let accepted = false;
		const accept = (): void => {
			if (accepted || this.controller.signal.aborted) {
				return;
			}
			accepted = true;
			prompt.commit();
		};
		this.acp
			.prompt({
				sessionId: this.sessionId,
				instance: this.instance,
				payload: prompt.payload,
				signal: this.controller.signal,
				onRawUpdate: this.#onRawUpdate,
				onSent: () => (this.#accepting = true),
				onUpdate: (update) => {
					accept();
					this.#dispatch(update);
				},
			})
			.then(
				(result) => {
					if (result.kind === "finished") {
						accept();
					}
					this.#settleTurn({ result });
				},
				(error: unknown) => {
					if (!accepted && error instanceof AcpRpcError) {
						this.#rejectPrompt(prompt);
					}
					this.#settleTurn({ error, auth: this.acp.info });
				},
			);
	}

	/** Hands an authenticated MCP `tools/call` to Pi as a tool call in this turn. */
	handoffPiCall(name: string, args: JsonObject, signal: AbortSignal): Promise<McpCallResult> {
		const cancelled: McpCallResult = { content: [{ type: "text", text: "The tool call was cancelled." }], isError: true };
		if (signal.aborted) {
			return Promise.resolve(cancelled);
		}
		// The agent's own report of this call is shown by Pi's tool row instead.
		// WARN: only a row that names this tool may be claimed; input alone (often `{}`) matches unrelated rows.
		const open = [...this.#tools.values()].reverse().filter((entry) => !entry.piOwned && !isFinalStatus(entry.state.status));
		const naming = open.filter((entry) => namesTool(entry, name));
		const report = naming.find((entry) => sameJson(entry.rawInput, args)) ?? naming[0] ?? plainReport(open, name, args);
		if (report) {
			report.piOwned = true;
		}
		// A mirrored row Pi is waiting on would block it from running this call, which the agent waits on.
		for (const entry of this.#tools.values()) {
			if (entry.waiters.size === 0) {
				continue;
			}
			if (entry.piOwned) {
				entry.state = { ...entry.state, status: "completed", content: { ...emptyToolContent(), text: [`Handed to Pi as ${name}.`] } };
			} else {
				entry.state.handedOff = true;
			}
			notifyWaiters(entry, true);
		}
		const id = `pi_${randomUUID()}`;
		this.#issued.add(id);
		this.#host.syncOf(this)?.ours.add(id);
		return new Promise<McpCallResult>((resolve) => {
			const onAbort = (): void => {
				this.settlePiCall(id, cancelled);
			};
			signal.addEventListener("abort", onAbort, { once: true });
			this.#piCalls.set(id, {
				name,
				settle: (result) => {
					signal.removeEventListener("abort", onAbort);
					resolve(result);
				},
			});
			this.#dispatch({ type: "pi_tool_call", id, name, arguments: args });
		});
	}

	/** Settles one pending Pi tool call, removing it and detaching its abort listener. */
	settlePiCall(id: string, result: McpCallResult): boolean {
		const call = this.#piCalls.get(id);
		if (!call) {
			return false;
		}
		this.#piCalls.delete(id);
		call.settle(result);
		return true;
	}

	/** Detaches the turn's abort binding and settles any pending Pi tool calls with an error result. */
	abandon(): void {
		this.#bindAbort(undefined);
		this.#settleAllPiCalls("The turn ended before Pi ran this tool.");
	}

	/** Streams the turn into one Pi message until the next tool call or the end of the turn. */
	attach(writer: MessageWriter, signal: AbortSignal | undefined): void {
		// WHY: only one Pi message streams a turn; one it replaces would otherwise never end.
		this.#attached?.displace();
		this.#bindAbort(this.#outcome ? undefined : signal);
		// WARN: a request aborted before it attaches (after its last await, before this call) ends here, with a running
		// turn cancelled above: draining the buffer first could end it at a tool call buffered while Pi ran tools. A turn
		// that already ended is dropped as `finish` would, so a retry of the same results cannot replay its buffer.
		if (signal?.aborted) {
			if (this.#outcome) {
				this.#buffer.length = 0;
				this.#host.onFinish(this);
			}
			writer.fail("aborted", "Request was aborted");
			return;
		}
		let ended = false;
		const endAt = (toolCall: ToolCall): void => {
			ended = true;
			this.#attached = null;
			writer.toolUse(toolCall);
			noteStreamed(this.#host.syncOf(this), writer.message);
		};
		const consume = (event: TurnEvent): void => {
			if (ended) {
				return;
			}
			if (event.type === "agent_message_chunk") {
				writer.append("text", event.text);
			} else if (event.type === "agent_thought_chunk") {
				writer.append("thinking", event.text);
			} else if (event.type === "pi_tool_call") {
				if (!this.#piCalls.has(event.id)) {
					return;
				}
				endAt({ type: "toolCall", id: event.id, name: event.name, arguments: event.arguments });
			} else if (event.type === "tool_call" || event.type === "tool_call_update") {
				const entry = this.#tools.get(event.toolCallId);
				if (!entry || entry.piOwned) {
					return;
				}
				if (!this.#native) {
					// WHY: agents often title a shell call with its whole command line, credentials included.
					const title = redactTitle(entry.title ?? "tool");
					if (event.type === "tool_call") {
						writer.append("text", `\n⚙️ Executing [${title}]...\n`);
					}
					if (isFinalStatus(event.status)) {
						const summary = summarize(contentSummary(event.content));
						writer.append("text", `${event.status === "completed" ? "✓" : "✗"} ${title}${summary ? `: ${summary}` : ""}\n`);
					}
					return;
				}
				if (entry.mirrored) {
					return;
				}
				entry.mirrored = true;
				const id = `acp_${randomUUID()}`;
				this.#mirrors.set(id, entry);
				this.#host.syncOf(this)?.ours.add(id);
				const args: AcpToolArgs = entry.args
					? {
							...entry.args,
							...(entry.args.locations && { locations: entry.args.locations.map((location) => ({ ...location })) }),
						}
					: { agent: this.agent.id, title: redactTitle(entry.title ?? "tool") };
				endAt({
					type: "toolCall",
					id,
					name: ACP_TOOL_NAME,
					// Built from parsed wire data, so JSON at runtime; `AcpToolArgs` only spells out its known fields.
					// oxlint-disable-next-line quality/no-chained-type-assertions typescript/no-unsafe-type-assertion
					arguments: args as unknown as ToolCall["arguments"],
				});
			}
		};
		const finish = (outcome: TurnOutcome): void => {
			if (ended) {
				return;
			}
			ended = true;
			this.#attached = null;
			this.#host.onFinish(this);
			if ("error" in outcome) {
				failTurn(writer, outcome.error, {
					aborted: this.controller.signal.aborted,
					agent: this.agent,
					auth: outcome.auth,
					notice: this.#notice,
				});
			} else if (outcome.result.kind === "aborted") {
				writer.fail("aborted", "Request was aborted");
			} else {
				finishTurn(writer, this.agent, outcome.result.stopReason, this.#usage);
			}
			noteStreamed(this.#host.syncOf(this), writer.message);
		};
		const displace = (): void => {
			if (ended) {
				return;
			}
			ended = true;
			this.#attached = null;
			writer.fail("aborted", "Another request continued this ACP turn.");
		};
		for (let event = this.#buffer.shift(); event !== undefined && !ended; event = this.#buffer.shift()) {
			consume(event);
		}
		if (ended) {
			return;
		}
		if (this.#outcome) {
			finish(this.#outcome);
			return;
		}
		this.#attached = { consume, finish, displace };
	}

	/** Waits for a mirrored tool call owned by this turn, or returns `undefined` if `toolCallId` is not owned here. */
	awaitMirror(toolCallId: string, signal: AbortSignal | undefined, onPartial: (state: AcpToolState) => void): Promise<AcpToolState> | undefined {
		const entry = this.#mirrors.get(toolCallId);
		if (!entry) {
			return undefined;
		}
		if (this.#outcome || isFinalStatus(entry.state.status)) {
			return Promise.resolve(entry.state);
		}
		// A Pi tool call already waits behind this row; end the row so Pi gets to it.
		if (this.#buffer.some((event) => event.type === "pi_tool_call")) {
			return Promise.resolve({ ...entry.state, handedOff: true });
		}
		return new Promise((resolve, reject) => {
			const waiter: ToolWaiter = {
				resolve: (state) => {
					signal?.removeEventListener("abort", onAbort);
					resolve(state);
				},
				onPartial,
			};
			const onAbort = (): void => {
				entry.waiters.delete(waiter);
				this.controller.abort();
				reject(new Error("Request was aborted"));
			};
			if (signal?.aborted) {
				onAbort();
				return;
			}
			signal?.addEventListener("abort", onAbort, { once: true });
			entry.waiters.add(waiter);
		});
	}

	/** Counts the agent's rejection of `prompt` against its steers; tells the user about the ones dropped. */
	#rejectPrompt(prompt: TurnPrompt): void {
		const dropped = this.#host.pendingSteers.reject(this.key, prompt.steers);
		if (dropped.length === 0) {
			return;
		}
		const quoted = dropped.map((steer) => `"${summarize(plainText(steer.message), 80)}"`).join(", ");
		this.#notice = `Pi dropped ${dropped.length} steering message(s) that ${this.agent.name} rejected ${MAX_STEER_REJECTIONS} times: ${quoted}. Send again what still matters.`;
		this.#host.log?.(`${this.agent.id}: ${this.#notice}`);
	}

	/** Records an update, then hands it to the attached message or buffers it for the next one. */
	#dispatch(event: TurnEvent): void {
		if (event.type === "usage_update") {
			this.#contextUsed = event.used;
			if (event.size !== undefined) {
				this.#host.reportedWindows.set(this.modelId, event.size);
			}
			return;
		}
		if (event.type === "tool_call" || event.type === "tool_call_update") {
			let entry = this.#tools.get(event.toolCallId);
			if (!entry) {
				entry = {
					title: undefined,
					args: undefined,
					rawInput: undefined,
					identities: [],
					reportedStatus: undefined,
					mirrored: false,
					piOwned: false,
					state: { status: undefined, content: emptyToolContent(), rawOutput: undefined },
					waiters: new Set(),
				};
				this.#tools.set(event.toolCallId, entry);
			}
			if (event.title) {
				entry.title = event.title;
			}
			if (event.status) {
				entry.state.status = entry.reportedStatus = event.status;
			}
			if (event.content) {
				entry.state.content = event.content;
			}
			if (event.rawOutput !== undefined) {
				entry.state.rawOutput = event.rawOutput;
			}
			if (event.rawInput !== undefined) {
				entry.rawInput = event.rawInput;
			}
			for (const identity of event.toolIdentities) {
				const text = JSON.stringify(identity);
				if (!entry.identities.some((known) => JSON.stringify(known) === text)) {
					entry.identities.push(identity);
				}
			}
			if (!entry.mirrored && piToolRef(event.toolName, entry.title)) {
				entry.piOwned = true;
			}
			if (!entry.mirrored) {
				const args: AcpToolArgs = entry.args ?? { agent: this.agent.id, title: redactTitle(entry.title ?? "tool") };
				if (event.title) {
					args.title = redactTitle(event.title);
				}
				if (event.kind) {
					args.kind = event.kind;
				}
				if (event.locations?.length) {
					args.locations = event.locations;
				}

				const input = compactInput(event.rawInput);
				if (input !== undefined) {
					args.input = input;
				}
				entry.args = args;
			}
			if (entry.mirrored) {
				notifyWaiters(entry);
			}
		}
		if (this.#attached) {
			this.#attached.consume(event);
		} else {
			this.#buffer.push(event);
		}
	}

	#settleAllPiCalls(message: string): void {
		const result: McpCallResult = { content: [{ type: "text", text: message }], isError: true };
		// A copy: settling a call removes it from the map.
		for (const id of Array.from(this.#piCalls.keys())) {
			this.settlePiCall(id, result);
		}
	}

	/** Makes `signal` abort the turn, in place of the signal it was bound to. */
	#bindAbort(signal: AbortSignal | undefined): void {
		this.#unbindAbort?.();
		this.#unbindAbort = undefined;
		if (signal?.aborted) {
			this.controller.abort();
		}
		if (!signal || signal.aborted) {
			return;
		}
		const onAbort = (): void => this.controller.abort();
		signal.addEventListener("abort", onAbort, { once: true });
		this.#unbindAbort = () => signal.removeEventListener("abort", onAbort);
	}

	#settleTurn(outcome: TurnOutcome): void {
		this.#running = false;
		if ("result" in outcome && outcome.result.kind === "finished") {
			addUsage(this.#usage, outcome.result.usage, this.#contextUsed);
		}
		const next = this.#queued.shift();
		if (next && endedCleanly(outcome) && !this.controller.signal.aborted) {
			this.startPrompt(next);
			return;
		}
		// Their steers stay in `pendingSteers`, for the next prompt.
		this.#queued.length = 0;
		this.#bindAbort(undefined);
		this.#outcome = outcome;
		// Mirrored calls the agent never finalized end with what it last reported.
		for (const entry of this.#tools.values()) {
			notifyWaiters(entry, true);
		}
		this.#settleAllPiCalls("The turn ended before Pi ran this tool.");
		if (this.#attached) {
			this.#attached.finish(outcome);
		} else if (this.controller.signal.aborted) {
			// WHY: a cancelled turn is never continued, and with no request attached to report its end it would
			// stay in the store until a later request for its key. One that ended on its own stays for that request.
			this.#host.onFinish(this);
		}
	}
}

/** Owns the live turns and setup claims for every conversation key. */
export function createTurnStore(deps: Omit<TurnHost, "onFinish">) {
	const lives = new Map<string, LiveTurn>();
	/** Setup/turn abort controller per conversation key; aborting it supersedes setup or the live turn. */
	const claims = new Map<string, AbortController>();
	const host: TurnHost = {
		...deps,
		onFinish: (turn) => {
			if (lives.get(turn.key) === turn) {
				lives.delete(turn.key);
			}
			if (claims.get(turn.key) === turn.controller) {
				claims.delete(turn.key);
			}
		},
	};
	return {
		get: (key: string) => lives.get(key),
		find(predicate: (turn: LiveTurn) => boolean): LiveTurn | undefined {
			for (const turn of lives.values()) {
				if (predicate(turn)) {
					return turn;
				}
			}
			return undefined;
		},
		clear(key: string): void {
			lives.get(key)?.abandon();
			lives.delete(key);
			claims.get(key)?.abort();
			claims.delete(key);
		},
		claim(key: string): AbortController {
			const controller = new AbortController();
			claims.set(key, controller);
			return controller;
		},
		releaseClaim(key: string, controller: AbortController): void {
			if (claims.get(key) === controller) {
				claims.delete(key);
			}
		},
		/** Keys with a live turn or a setup claim: what may still refer to a served tool list. */
		keysInUse: (): Set<string> => new Set([...lives.keys(), ...claims.keys()]),
		publish(setup: LiveTurnSetup): LiveTurn {
			const turn = new LiveTurn(setup, host);
			lives.set(setup.key, turn);
			return turn;
		},
		abortAll(): void {
			for (const turn of lives.values()) {
				turn.abandon();
			}
			for (const claim of claims.values()) {
				claim.abort();
			}
			claims.clear();
			lives.clear();
		},
		awaitTool: ((toolCallId, signal, onPartial) => {
			for (const turn of lives.values()) {
				const pending = turn.awaitMirror(toolCallId, signal, onPartial);
				if (pending) {
					return pending;
				}
			}
			return Promise.resolve({ status: "failed", content: { ...emptyToolContent(), text: ["This ACP turn is no longer running."] }, rawOutput: undefined });
		}) satisfies AwaitTool,
	};
}
