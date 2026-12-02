/**
 * The `acp` provider: a Pi `Provider` whose models delegate the whole agent
 * loop to configured ACP agents.
 *
 * Each agent is the model `acp/<agent id>`, which runs with the agent's own
 * default model. Models the agent offers are discovered by opening a session
 * (`refreshModels`) and listed as `acp/<agent id>/<model id>`; picking one
 * switches the session to it before the prompt is sent. Pi's thinking level
 * maps onto the agent's `thought_level` setting when it has one.
 *
 * ACP agents execute their own tools and keep conversation history
 * server-side, so each Pi model turn sends only the newest user message and
 * streams back thought chunks, tool notices, and the reply text. ACP reports
 * no per-turn token usage, so usage is zero.
 */

import { randomUUID } from "node:crypto";
import {
	createAssistantMessageEventStream,
	type Api,
	type AssistantMessage,
	type AssistantMessageEventStream,
	type Model,
	type ModelThinkingLevel,
	type Provider,
	type RefreshModelsContext,
	type SimpleStreamOptions,
	type StreamOptions,
	type ThinkingLevelMap,
	type ToolCall,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import { AcpClient, AcpRpcError, type PromptResult, type ServerRequest } from "./acp-client.ts";
import {
	ACP_AUTH_REQUIRED,
	RPC_INVALID_PARAMS,
	RPC_METHOD_NOT_FOUND,
	autoApprove,
	parsePermissionRequest,
	type AcpAgentInfo,
	type AcpCommand,
	type AcpPermissionOutcome,
	type AcpPermissionRequest,
	type AcpSelect,
	type AcpSessionConfig,
	type AcpSessionUpdate,
	type AcpStopReason,
} from "./acp.ts";
import type { AcpAgentConfig, AcpProviderConfig } from "./config.ts";
import { ACP_TOOL_NAME, compactInput, type AcpToolArgs, type AcpToolState, type AwaitTool } from "./native-tools.ts";

export const ACP_PROVIDER_ID = "acp";
const ACP_API = "acp";

const PI_THINKING_LEVELS: readonly ModelThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
/** Agent values that also mean "off". */
const OFF_ALIASES = ["off", "none", "disabled"];

/**
 * Maps Pi thinking levels onto the agent's `thought_level` values by name
 * (case-insensitive); levels the agent lacks are marked unsupported.
 */
function thinkingLevelMap(thoughtLevel: AcpSelect): ThinkingLevelMap {
	const find = (names: string[]) =>
		thoughtLevel.choices.find((choice) => names.includes(choice.value.toLowerCase()))?.value ?? null;
	return Object.fromEntries(
		PI_THINKING_LEVELS.map((level) => [level, find(level === "off" ? OFF_ALIASES : [level])]),
	) as ThinkingLevelMap;
}

function toModel(agentId: string, id: string, name: string, thinking: ThinkingLevelMap | undefined): Model<typeof ACP_API> {
	return {
		id,
		name,
		api: ACP_API,
		provider: ACP_PROVIDER_ID,
		baseUrl: `stdio://${agentId}`, // Unused: the transport is a child process.
		reasoning: thinking !== undefined,
		...(thinking ? { thinkingLevelMap: thinking } : {}),
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 16_384,
	};
}

/** The agent's default model, then one model per model its session offers. */
function agentModels(agent: AcpAgentConfig, config?: AcpSessionConfig): Model<typeof ACP_API>[] {
	const thinking = config?.thoughtLevel && thinkingLevelMap(config.thoughtLevel);
	return [
		toModel(agent.id, agent.id, agent.name, thinking),
		...(config?.model?.choices ?? []).map((choice) =>
			toModel(agent.id, `${agent.id}/${choice.value}`, `${choice.name} (${agent.name})`, thinking),
		),
	];
}

/** Splits `<agent id>/<model id>`; a bare agent id selects the agent's default model. */
function parseModelId(id: string, agents: ReadonlyMap<string, AcpAgentConfig>) {
	const agent = agents.get(id);
	if (agent) return { agent, modelId: undefined };
	const slash = id.indexOf("/");
	if (slash < 0) return undefined;
	const owner = agents.get(id.slice(0, slash));
	return owner ? { agent: owner, modelId: id.slice(slash + 1) } : undefined;
}

const zeroUsage = (): Usage => ({
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
});

/** Decides a `session/request_permission`; `signal` aborts when the turn is cancelled. */
export type PermissionPolicy = (
	request: AcpPermissionRequest,
	context: { agent: AcpAgentConfig; signal: AbortSignal | undefined },
) => Promise<AcpPermissionOutcome>;

export interface AcpProviderOptions {
	config: AcpProviderConfig;
	/** Defaults to auto-approval. */
	permissionPolicy?: PermissionPolicy;
	log?: ((message: string) => void) | undefined;
	/**
	 * Whether to show agent tool calls as native Pi tool rows (see `native-tools.ts`). Checked when a
	 * prompt starts; it needs the mirror tool to be active. Otherwise tool activity is inline text.
	 */
	nativeTools?: () => boolean;
}

export interface AcpProviderHandle {
	provider: Provider;
	/** Starts fresh ACP sessions in `cwd` on the next prompt (a new Pi session). */
	resetSession(cwd: string): void;
	/** Id of the agent that serves `modelId` (`<agent id>` or `<agent id>/<model id>`), if any. */
	agentFor(modelId: string): string | undefined;
	/** Slash commands the agent's current session advertised; empty until it has started. */
	commands(agentId: string): Promise<AcpCommand[]>;
	/** Resolves a mirrored tool call once its agent reports a final status (the mirror tool's `execute`). */
	awaitTool: AwaitTool;
	/** Kills all agent processes; the provider respawns them if used again. */
	dispose(): void;
}

const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error));

/** Text of the newest user message; images are noted since prompts here are text-only. */
function latestUserPrompt(messages: TranscriptContext["messages"]): string | null {
	const message = messages.findLast((candidate) => candidate.role === "user");
	if (!message) return null;
	if (typeof message.content === "string") return message.content.trim() ? message.content : null;
	const texts = message.content.flatMap((block) => (block.type === "text" ? [block.text] : []));
	const images = message.content.length - texts.length;
	if (images > 0) texts.push(`[${images} image attachment(s) could not be forwarded to the ACP agent]`);
	const text = texts.join("\n");
	return text.trim() ? text : null;
}

/** First line of tool output, capped so huge outputs don't flood the transcript. */
function summarize(text: string, max = 200): string {
	const line = text.trim().split("\n", 1)[0] ?? "";
	return line.length > max ? `${line.slice(0, max)}…` : line;
}

/**
 * Builds the streamed `AssistantMessage`: keeps one text or thinking block
 * open at a time and emits balanced start/delta/end events for it.
 */
function createMessageWriter(stream: AssistantMessageEventStream, message: AssistantMessage) {
	/** The block being streamed and its content so far. */
	let open: { type: "text" | "thinking"; contentIndex: number; content: string } | null = null;

	const close = (): void => {
		if (!open) return;
		const { type, contentIndex, content } = open;
		stream.push({ type: `${type}_end`, contentIndex, content, partial: message });
		open = null;
	};

	const append = (type: "text" | "thinking", delta: string): void => {
		if (!delta) return;
		if (open?.type !== type) {
			close();
			open = { type, contentIndex: message.content.length, content: "" };
			message.content.push(type === "text" ? { type, text: "" } : { type, thinking: "" });
			stream.push({ type: `${type}_start`, contentIndex: open.contentIndex, partial: message });
		}
		open.content += delta;
		const block = message.content[open.contentIndex];
		if (block?.type === "text") block.text = open.content;
		else if (block?.type === "thinking") block.thinking = open.content;
		stream.push({ type: `${type}_delta`, contentIndex: open.contentIndex, delta, partial: message });
	};

	let settled = false;
	/** Closes the open block and ends the stream; later calls are ignored. */
	const settle = (push: () => void): void => {
		if (settled) return;
		settled = true;
		close();
		push();
		stream.end(message);
	};
	/** Ends the message at a tool call Pi shows as a tool row; the ACP turn goes on in the next message. */
	const toolUse = (toolCall: ToolCall): void =>
		settle(() => {
			close();
			const contentIndex = message.content.length;
			message.content.push(toolCall);
			stream.push({ type: "toolcall_start", contentIndex, partial: message });
			stream.push({ type: "toolcall_end", contentIndex, toolCall, partial: message });
			message.stopReason = "toolUse";
			stream.push({ type: "done", reason: "toolUse", message });
		});
	const done = (reason: "stop" | "length"): void =>
		settle(() => {
			message.stopReason = reason;
			stream.push({ type: "done", reason, message });
		});
	const fail = (reason: "error" | "aborted", error: string): void =>
		settle(() => {
			message.stopReason = reason;
			message.errorMessage = error;
			stream.push({ type: "error", reason, error: message });
		});

	return { append, toolUse, done, fail };
}

type MessageWriter = ReturnType<typeof createMessageWriter>;

type TurnOutcome = { result: PromptResult } | { error: unknown; auth: AcpAgentInfo | null };

interface ToolWaiter {
	resolve: (state: AcpToolState) => void;
	onPartial: (state: AcpToolState) => void;
}

interface ToolEntry {
	title: string | undefined;
	/** Enriched from updates until mirrored; emitted as a frozen snapshot so rendered rows stay stable. */
	args: AcpToolArgs | undefined;
	/** Whether a Pi message already shows this call as a tool row. */
	mirrored: boolean;
	state: AcpToolState;
	waiters: Set<ToolWaiter>;
}

interface LiveTurn {
	agent: AcpAgentConfig;
	controller: AbortController;
	/** Updates that arrived while no Pi message was attached (Pi was running the mirror tools). */
	buffer: AcpSessionUpdate[];
	attached: { consume: (update: AcpSessionUpdate) => void; finish: (outcome: TurnOutcome) => void } | null;
	abortBinding: { signal: AbortSignal; listener: () => void } | null;
	outcome: TurnOutcome | null;
	tools: Map<string, ToolEntry>;
	mirrorIds: Set<string>;
	settled: Promise<void>;
	markSettled: () => void;
}

/** Renders tool activity as short inline notices in the reply text. */
function createToolRenderer(append: (text: string) => void) {
	const titles = new Map<string, string>();
	return (update: Extract<AcpSessionUpdate, { type: "tool_call" | "tool_call_update" }>): void => {
		if (update.title) titles.set(update.toolCallId, update.title);
		const title = titles.get(update.toolCallId) ?? "tool";
		if (update.type === "tool_call") append(`\n⚙️ Executing [${title}]...\n`);
		if (update.status !== "completed" && update.status !== "failed") return;
		const mark = update.status === "completed" ? "✓" : "✗";
		const summary = summarize(update.summary);
		append(`${mark} ${title}${summary ? `: ${summary}` : ""}\n`);
	};
}

/** Explains `auth_required`, listing the methods the agent advertised. */
function authHint(agent: AcpAgentConfig, info: AcpAgentInfo | null): string {
	const methods = info?.authMethods ?? [];
	if (methods.length === 0) return `${agent.name} requires authentication. Sign in with the agent's own CLI, then retry.`;
	const list = methods
		.map((method) => `'${method.id}' (${method.name}${method.description ? `: ${method.description}` : ""})`)
		.join(", ");
	return agent.authMethod
		? `${agent.name} still requires authentication after trying method '${agent.authMethod}'. Available methods: ${list}.`
		: `${agent.name} requires authentication. Sign in with the agent's own CLI, or set "authMethod" for this agent in ~/.pi/agent/settings.json to one of: ${list}.`;
}

/** Ends the message according to the agent's `stopReason`. */
function finishTurn(writer: MessageWriter, agent: AcpAgentConfig, stopReason: AcpStopReason): void {
	switch (stopReason) {
		case "end_turn":
			writer.done("stop");
			return;
		case "max_tokens":
		case "max_turn_requests":
			writer.done("length");
			return;
		case "refusal":
			writer.fail("error", `${agent.name} refused to continue this turn.`);
			return;
		case "cancelled":
			writer.fail("aborted", `${agent.name} cancelled the turn.`);
			return;
		default: {
			const _exhaustive: never = stopReason;
			void _exhaustive;
		}
	}
}

export function createAcpProvider(options: AcpProviderOptions): AcpProviderHandle {
	const { log } = options;
	const policy: PermissionPolicy = options.permissionPolicy ?? (async (request) => autoApprove(request));
	const agents = new Map(options.config.agents.map((agent) => [agent.id, agent]));
	/** Each agent's models from discovery (or the persisted catalog); default model only until then. */
	const discovered = new Map<string, Model<Api>[]>();
	const buildModels = () =>
		options.config.agents.flatMap((agent) => discovered.get(agent.id) ?? agentModels(agent));
	let models = buildModels();
	let cwd = process.cwd();
	/** One client (and agent process) per agent, spawned on first use. */
	const clients = new Map<string, AcpClient>();

	const answerServerRequest = async (
		agent: AcpAgentConfig,
		{ method, params, signal }: ServerRequest,
	): Promise<unknown> => {
		if (method !== "session/request_permission") {
			throw new AcpRpcError(`pi-acp-provider does not support '${method}'`, RPC_METHOD_NOT_FOUND);
		}
		const request = parsePermissionRequest(params);
		if (!request) throw new AcpRpcError("Malformed session/request_permission params", RPC_INVALID_PARAMS);
		// A cancelled turn must answer every pending permission request with `cancelled`.
		if (signal?.aborted) return { outcome: { outcome: "cancelled" } };
		const outcome = await policy(request, { agent, signal });
		return { outcome: signal?.aborted ? { outcome: "cancelled" } : outcome };
	};

	const getClient = (agent: AcpAgentConfig): AcpClient => {
		let client = clients.get(agent.id);
		if (!client) {
			client = new AcpClient({
				agent,
				cwd,
				handshakeTimeoutMs: options.config.handshakeTimeoutMs,
				onServerRequest: (request) => answerServerRequest(agent, request),
				log: log && ((message) => log(`${agent.id}: ${message}`)),
			});
			clients.set(agent.id, client);
		}
		return client;
	};

	async function runTurn(
		stream: AssistantMessageEventStream,
		model: Model<Api>,
		context: TranscriptContext,
		streamOptions: StreamOptions | undefined,
	): Promise<void> {
		const signal = streamOptions?.signal;
		const message: AssistantMessage = {
			role: "assistant",
			content: [],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: zeroUsage(),
			stopReason: "pending",
			timestamp: Date.now(),
		};
		const writer = createMessageWriter(stream, message);
		const target = parseModelId(model.id, agents);
		if (!target) {
			writer.fail("error", `Unknown ACP agent '${model.id}'. Configure it under "acp.agents" in ~/.pi/agent/settings.json.`);
			return;
		}
			const { agent } = target;
			const active = lives.get(agent.id);
			const lastMessage = context.messages.at(-1);
			if (
				active &&
				lastMessage?.role === "toolResult" &&
				active.mirrorIds.has(lastMessage.toolCallId)
			) {
				stream.push({ type: "start", partial: message });
				attach(active, writer, signal);
				return;
			}
			const promptText = latestUserPrompt(context.messages);
			if (promptText === null) {
				writer.fail("error", `No user message found to send to ${agent.name}.`);
				return;
			}
			const acp = getClient(agent);
			const abortedOrError = (error: unknown): void => {
				if (signal?.aborted) writer.fail("aborted", "Request was aborted");
				else if (error instanceof AcpRpcError && error.code === ACP_AUTH_REQUIRED) writer.fail("error", authHint(agent, acp.info));
				else writer.fail("error", errorMessage(error));
			};

			// Setup failures (spawn, handshake, session) end the stream before `start`.
			let sessionId: string;
			try {
				await waitForSettlement(agent.id, signal);
				sessionId = await acp.ensureSession({ signal });
				await applySettings(acp, agent, sessionId, target.modelId, model, streamOptions);
			} catch (error) {
				abortedOrError(error);
				return;
			}

			stream.push({ type: "start", partial: message });
			const onProviderStreamEvent = streamOptions?.onProviderStreamEvent;
			const onRawUpdate =
				onProviderStreamEvent &&
				((params: unknown) => {
					Promise.resolve(onProviderStreamEvent(params, model)).catch((error: unknown) =>
						log?.(`onProviderStreamEvent failed: ${errorMessage(error)}`),
					);
				});
			let payload: unknown;
			try {
				const defaultPayload = { sessionId, prompt: [{ type: "text", text: promptText }] };
				payload = (await streamOptions?.onPayload?.(defaultPayload, model)) ?? defaultPayload;
				await waitForSettlement(agent.id, signal);
			} catch (error) {
				abortedOrError(error);
				return;
			}

			if (options.nativeTools?.()) {
				let markSettled!: () => void;
				const settled = new Promise<void>((resolve) => {
					markSettled = resolve;
				});
				const turn: LiveTurn = {
					agent,
					controller: new AbortController(),
					buffer: [],
					attached: null,
					abortBinding: null,
					outcome: null,
					tools: new Map(),
					mirrorIds: new Set(),
					settled,
					markSettled,
				};
				lives.set(agent.id, turn);
				acp
					.prompt({
						sessionId,
						payload,
						signal: turn.controller.signal,
						onRawUpdate,
						onUpdate: (update) => dispatch(turn, update),
					})
					.then(
						(result) => settleTurn(turn, { result }),
						(error: unknown) => settleTurn(turn, { error, auth: acp.info }),
					);
				attach(turn, writer, signal);
				return;
			}

			const renderTool = createToolRenderer((text) => writer.append("text", text));
			try {
				const result = await acp.prompt({
					sessionId,
					payload,
					signal,
					onRawUpdate,
					onUpdate: (update) => {
						if (update.type === "agent_message_chunk") writer.append("text", update.text);
						else if (update.type === "agent_thought_chunk") writer.append("thinking", update.text);
						else renderTool(update);
					},
				});
				if (result.kind === "aborted") writer.fail("aborted", "Request was aborted");
				else finishTurn(writer, agent, result.stopReason);
			} catch (error) {
				abortedOrError(error);
			}
		}

		/** Live ACP turns being shown with native tool rows, keyed by agent id; each spans several Pi messages. */
		const lives = new Map<string, LiveTurn>();
		/** Turns aborted to make way for a replacement prompt, keyed by agent id, until their `acp.prompt()` settles. */
		const settling = new Map<string, Promise<void>>();
		/** Mirrored tool calls keyed by Pi `toolCall.id`, independent of which turn is active. */
		const mirrors = new Map<string, { turn: LiveTurn; entry: ToolEntry }>();

		function unbindAbort(turn: LiveTurn): void {
			if (!turn.abortBinding) return;
			turn.abortBinding.signal.removeEventListener("abort", turn.abortBinding.listener);
			turn.abortBinding = null;
		}

		function bindAbort(turn: LiveTurn, signal: AbortSignal | undefined): void {
			unbindAbort(turn);
			if (!signal) return;
			if (signal.aborted) {
				turn.controller.abort();
				return;
			}
			const listener = (): void => turn.controller.abort();
			signal.addEventListener("abort", listener, { once: true });
			turn.abortBinding = { signal, listener };
		}

		function releaseMirrors(turn: LiveTurn): void {
			for (const id of turn.mirrorIds) mirrors.delete(id);
			turn.mirrorIds.clear();
		}

		async function waitForSettlement(agentId: string, signal: AbortSignal | undefined): Promise<void> {
			const previous = lives.get(agentId);
			if (previous) {
				lives.delete(agentId);
				unbindAbort(previous);
				const done = previous.settled.then(() => releaseMirrors(previous));
				settling.set(agentId, done);
				previous.controller.abort();
			}
			while (true) {
				const pending = settling.get(agentId);
				if (!pending) return;
				if (signal?.aborted) throw new Error("Request was aborted");
				await new Promise<void>((resolve, reject) => {
					const onAbort = (): void => reject(new Error("Request was aborted"));
					signal?.addEventListener("abort", onAbort, { once: true });
					pending.then(() => {
						signal?.removeEventListener("abort", onAbort);
						resolve();
					});
				});
				if (settling.get(agentId) === pending) settling.delete(agentId);
			}
		}

		/** Records an update, then hands it to the attached message or buffers it for the next one. */
		function dispatch(turn: LiveTurn, update: AcpSessionUpdate): void {
			if (update.type === "tool_call" || update.type === "tool_call_update") {
				let entry = turn.tools.get(update.toolCallId);
				if (!entry) {
					entry = {
						title: undefined,
						args: undefined,
						mirrored: false,
						state: { status: undefined, content: { text: [], diffs: [], terminals: [] }, rawOutput: undefined },
						waiters: new Set(),
					};
					turn.tools.set(update.toolCallId, entry);
				}
				if (update.title) entry.title = update.title;
				if (update.status) entry.state.status = update.status;
				if (update.content) entry.state.content = update.content;
				if (update.rawOutput !== undefined) entry.state.rawOutput = update.rawOutput;
				if (!entry.mirrored) {
					const args: AcpToolArgs = entry.args ?? { agent: turn.agent.id, title: entry.title ?? "tool" };
					if (update.title) args.title = update.title;
					if (update.kind) args.kind = update.kind;
					if (update.locations?.length) args.locations = update.locations;
					const input = compactInput(update.rawInput);
					if (input !== undefined) args.input = input;
					entry.args = args;
				}
				if (entry.mirrored) notifyWaiters(entry);
			}
			if (turn.attached) turn.attached.consume(update);
			else turn.buffer.push(update);
		}

		function notifyWaiters(entry: ToolEntry, force = false): void {
			const final = force || entry.state.status === "completed" || entry.state.status === "failed";
			for (const waiter of [...entry.waiters]) {
				if (final) {
					entry.waiters.delete(waiter);
					waiter.resolve(entry.state);
				} else waiter.onPartial(entry.state);
			}
		}

		/** Streams the turn into one Pi message until the next new tool call or the end of the turn. */
		function attach(turn: LiveTurn, writer: MessageWriter, signal: AbortSignal | undefined): void {
			bindAbort(turn, signal);
			let ended = false;
			const consume = (update: AcpSessionUpdate): void => {
				if (ended) return;
				if (update.type === "agent_message_chunk") writer.append("text", update.text);
				else if (update.type === "agent_thought_chunk") writer.append("thinking", update.text);
				else {
					const entry = turn.tools.get(update.toolCallId);
					if (!entry || entry.mirrored) return;
					entry.mirrored = true;
					ended = true;
					turn.attached = null;
					unbindAbort(turn);
					const mirrorId = `acp_${randomUUID()}`;
					turn.mirrorIds.add(mirrorId);
					mirrors.set(mirrorId, { turn, entry });
					const args: AcpToolArgs = entry.args
						? {
								...entry.args,
								...(entry.args.locations ? { locations: entry.args.locations.map((location) => ({ ...location })) } : {}),
							}
						: { agent: turn.agent.id, title: entry.title ?? "tool" };
					writer.toolUse({
						type: "toolCall",
						id: mirrorId,
						name: ACP_TOOL_NAME,
						arguments: args as unknown as ToolCall["arguments"],
					});
				}
			};
			const finish = (outcome: TurnOutcome): void => {
				if (ended) return;
				ended = true;
				turn.attached = null;
				unbindAbort(turn);
				if (lives.get(turn.agent.id) === turn) lives.delete(turn.agent.id);
				releaseMirrors(turn);
				if ("error" in outcome) {
					if (turn.controller.signal.aborted) writer.fail("aborted", "Request was aborted");
					else if (outcome.error instanceof AcpRpcError && outcome.error.code === ACP_AUTH_REQUIRED)
						writer.fail("error", authHint(turn.agent, outcome.auth));
					else writer.fail("error", errorMessage(outcome.error));
				} else if (outcome.result.kind === "aborted") writer.fail("aborted", "Request was aborted");
				else finishTurn(writer, turn.agent, outcome.result.stopReason);
			};
			while (turn.buffer.length > 0 && !ended) consume(turn.buffer.shift()!);
			if (ended) return;
			if (turn.outcome) {
				finish(turn.outcome);
				return;
			}
			turn.attached = { consume, finish };
		}

		function settleTurn(turn: LiveTurn, outcome: TurnOutcome): void {
			turn.outcome = outcome;
			// Mirrored calls the agent never finalized end with what it last reported.
			for (const entry of turn.tools.values()) notifyWaiters(entry, true);
			turn.attached?.finish(outcome);
			unbindAbort(turn);
			turn.markSettled();
		}

		const awaitTool: AwaitTool = (toolCallId, signal, onPartial) => {
			const target = mirrors.get(toolCallId);
			if (!target) {
				return Promise.resolve({ status: "failed", content: { text: ["This ACP turn is no longer running."], diffs: [], terminals: [] }, rawOutput: undefined });
			}
			const { turn, entry } = target;
			if (turn.outcome || entry.state.status === "completed" || entry.state.status === "failed") {
				mirrors.delete(toolCallId);
				return Promise.resolve(entry.state);
			}
			return new Promise((resolve, reject) => {
				const waiter: ToolWaiter = {
					resolve: (state) => {
						signal?.removeEventListener("abort", onAbort);
						mirrors.delete(toolCallId);
						resolve(state);
					},
					onPartial,
				};
				const onAbort = (): void => {
					entry.waiters.delete(waiter);
					mirrors.delete(toolCallId);
					turn.controller.abort();
					reject(new Error("Request was aborted"));
				};
				if (signal?.aborted) return onAbort();
				signal?.addEventListener("abort", onAbort, { once: true });
				entry.waiters.add(waiter);
			});
		};

	/** Switches the session to the chosen model and Pi's thinking level, when the agent supports them. */
	async function applySettings(
		acp: AcpClient,
		agent: AcpAgentConfig,
		sessionId: string,
		modelId: string | undefined,
		model: Model<Api>,
		streamOptions: StreamOptions | undefined,
	): Promise<void> {
		const signal = streamOptions?.signal;
		const select = acp.sessionConfig(sessionId)?.model;
		if (modelId !== undefined) {
			if (!select) throw new Error(`${agent.name} does not support choosing a model over ACP.`);
			if (!select.choices.some((choice) => choice.value === modelId)) {
				const offered = select.choices.map((choice) => choice.value).join(", ");
				throw new Error(`${agent.name} does not offer model '${modelId}'. Available: ${offered || "none"}.`);
			}
		}
		// The bare `acp/<agent id>` model means the model the session started with.
		const wantedModel = modelId ?? acp.initialModel(sessionId);
		if (select && wantedModel !== undefined) await acp.setSessionSetting(sessionId, "model", wantedModel, signal);

		// Re-read: switching models can change the offered reasoning levels.
		const thoughtLevel = acp.sessionConfig(sessionId)?.thoughtLevel;
		if (!thoughtLevel) return;
		const level: ModelThinkingLevel = (streamOptions as SimpleStreamOptions | undefined)?.reasoning ?? "off";
		const value = model.thinkingLevelMap?.[level] ?? thinkingLevelMap(thoughtLevel)[level];
		if (typeof value !== "string" || !thoughtLevel.choices.some((choice) => choice.value === value)) {
			log?.(`${agent.id}: no thought_level value for thinking level '${level}'; keeping the agent's setting`);
			return;
		}
		await acp.setSessionSetting(sessionId, "thoughtLevel", value, signal);
	}

	/** Lists one agent's models from a (possibly new) session, without interactive sign-in. */
	async function discoverAgent(agent: AcpAgentConfig, signal: AbortSignal): Promise<void> {
		const acp = getClient(agent);
		const sessionId = await acp.ensureSession({ signal, authenticate: false });
		discovered.set(agent.id, agentModels(agent, acp.sessionConfig(sessionId)));
	}

	/** Restores the persisted catalog, then rediscovers every agent; failed agents keep their old list. */
	const refreshModels = async (context: RefreshModelsContext): Promise<void> => {
		const restored = new Map<string, Model<Api>[]>();
		for (const model of context.stored?.models ?? []) {
			const owner = parseModelId(model.id, agents)?.agent.id;
			if (!owner || discovered.has(owner)) continue;
			const list = restored.get(owner) ?? [];
			list.push(model as Model<Api>);
			restored.set(owner, list);
		}
		for (const [owner, list] of restored) discovered.set(owner, list);
		if (context.allowNetwork) {
			await Promise.all(
				options.config.agents.map((agent) =>
					discoverAgent(agent, context.signal).catch((error: unknown) =>
						log?.(`${agent.id}: model discovery failed: ${errorMessage(error)}`),
					),
				),
			);
		}
		const next = buildModels();
		await context.publish({ persist: { models: next, checkedAt: Date.now() }, update: () => (models = next) });
	};

	const stream = (
		model: Model<Api>,
		context: TranscriptContext,
		streamOptions?: StreamOptions,
	): AssistantMessageEventStream => {
		const events = createAssistantMessageEventStream();
		runTurn(events, model, context, streamOptions).catch((error: unknown) =>
			log?.(`stream crashed: ${errorMessage(error)}`),
		);
		return events;
	};

	const provider: Provider = {
		id: ACP_PROVIDER_ID,
		name: "ACP agents",
		auth: {
			apiKey: {
				// Ambient: each agent manages its own credentials, so there is no
				// key for Pi to store and the provider always reads as configured.
				name: "Agent-managed authentication",
				resolve: async () => ({ auth: {}, source: "ACP agent" }),
			},
		},
		getModels: () => models,
		refreshModels,
		stream,
		streamSimple: stream,
	};

		return {
			provider,
			resetSession(nextCwd: string): void {
				cwd = nextCwd;
				for (const [agentId, active] of lives) {
					lives.delete(agentId);
					unbindAbort(active);
					settling.set(agentId, active.settled.then(() => releaseMirrors(active)));
					active.controller.abort();
				}
				for (const client of clients.values()) client.resetSession(nextCwd);
			},
			agentFor: (modelId) => parseModelId(modelId, agents)?.agent.id,
			awaitTool,
			commands: async (agentId) => (await clients.get(agentId)?.currentCommands()) ?? [],
			dispose(): void {
				for (const [agentId, active] of lives) {
					lives.delete(agentId);
					unbindAbort(active);
					active.controller.abort();
					releaseMirrors(active);
				}
				lives.clear();
				settling.clear();
				mirrors.clear();
				for (const client of clients.values()) client.dispose();
				clients.clear();
			},
		};
}
