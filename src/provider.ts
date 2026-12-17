/**
 * The `acp` provider: a Pi `Provider` whose models delegate the agent loop
 * to configured ACP agents.
 *
 * Each agent is the model `acp/<agent id>`, which runs with the agent's own
 * default model. Models the agent offers are discovered by opening a session
 * (`refreshModels`) and listed as `acp/<agent id>/<model id>`; picking one
 * switches the session to it before the prompt is sent. Pi's thinking level
 * maps onto the agent's `thought_level` setting when it has one.
 *
 * Pi's side of the session:
 * - Tools: Pi's current tools are served to the agent over MCP (see
 *   `mcp-server.ts`). A call becomes a real Pi tool call: the provider ends
 *   the Pi message there, Pi runs the tool with its own approvals, hooks and
 *   display, and the result goes back to the agent's waiting MCP request.
 *   The agent's own tool calls are shown as `acp_tool` rows (or inline text).
 *   One ACP turn therefore spans several Pi messages.
 * - System prompt: sent once per ACP session, on `session/new` when the agent
 *   supports it, else in front of the first prompt; a later change is sent
 *   with the next prompt.
 * - History: the agent keeps its own conversation, so each prompt carries only
 *   what it has not seen. A session that missed part of Pi's history (a
 *   resumed or forked Pi session, a model switch, a rewritten branch) gets a
 *   transcript of that part first.
 * - Queue: every queued user message is sent. A steering message that arrives
 *   while the agent works goes into the running turn with `_session/steering`
 *   when the agent supports it, else with the next Pi tool result it is
 *   waiting on, else as the next prompt once the running one ends. A steer
 *   that prompt never delivered goes with the next prompt Pi sends.
 * - Isolated requests (compaction and branch summaries, `cacheRetention:
 *   "none"`) run in a separate, throwaway agent process.
 * - Workspace: each Pi session's agent sessions work in the directory
 *   `session_start` named, or else the one Pi's system prompt names for it; a
 *   request with neither is refused (see `requireWorkspace`).
 */

import { createAssistantMessageEventStream, getCurrentSystemPrompt } from "@earendil-works/pi-ai";
import type { Api, AssistantMessage, AssistantMessageEventStream, Message, Model, Provider, StreamOptions, ToolResultMessage, TranscriptContext, UserMessage } from "@earendil-works/pi-ai";
import { AcpClient, AcpRpcError, abortable } from "./acp-client.ts";
import type { ServerRequest, SessionInstance, SessionSetup } from "./acp-client.ts";
import { RPC_INVALID_PARAMS, RPC_METHOD_NOT_FOUND, autoApprove, autoReject, errorMessage, isRecord, parsePermissionRequest } from "./acp.ts";
import type { AcpAgentInfo, AcpCommand, AcpPermissionOutcome, AcpPermissionRequest, JsonValue } from "./acp.ts";
import { deepMerge } from "./config.ts";
import type { AcpAgentConfig, AcpProviderConfig } from "./config.ts";
import { addUsage, createMessageWriter, failTurn, finishTurn, zeroUsage } from "./message-writer.ts";
import type { MessageWriter } from "./message-writer.ts";
import { ACP_PROVIDER_ID, createModelCatalog, parseModelId } from "./models.ts";
import type { McpCallResult, McpContent } from "./mcp-server.ts";
import type { AwaitTool } from "./native-tools.ts";
import { PendingSteers, buildPromptBlocks, diverged, keepConfirmed, newSyncState, partsInSerialized, requestUsers, tailStart } from "./session-sync.ts";
import type { PromptPart, SentBlock, SyncState } from "./session-sync.ts";
import { createTurnStore } from "./live-turn.ts";
import type { Continuation, LiveTurn } from "./live-turn.ts";
import { createPiToolBridge } from "./pi-tool-bridge.ts";
import { conversation, messageKey, sessionWorkspace, tagged, transcriptOf, userBlocks } from "./transcript.ts";
import type { AcpContentBlock } from "./transcript.ts";

export { piToolRef } from "./live-turn.ts";
export { ACP_PROVIDER_ID } from "./models.ts";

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
	/** How long a cancelled prompt gets to answer before its ACP session is replaced (default 5 s). */
	cancelGraceMs?: number;
	/** Maximum byte length of a single JSON-RPC line from an agent's stdout (default 64 MiB). */
	maxLineBytes?: number;
	/** Records of the persisted catalogue, listed from registration instead of after Pi's first model refresh. */
	storedModels?: ReadonlyArray<unknown> | undefined;
	/**
	 * Refuse each request until a workspace is known, instead of starting the agent in the process directory.
	 * Until `resetSession` names one, the `cwd` section of the request's system prompt has to; a summary
	 * carries a prompt of its own, without that section, so it is refused there. Model discovery still opens
	 * its session in the process directory.
	 * WHY: a host that shares one provider across its sessions (PI WEB) may never tell this instance a
	 * session's workspace, and its process directory is not one (#8).
	 */
	requireWorkspace?: boolean;
}

export interface AcpProviderHandle {
	provider: Provider;
	/** Starts fresh ACP sessions in `cwd` on the next prompt (a new Pi session). */
	resetSession(cwd: string): void;
	/** Id of the agent that serves `modelId` (`<agent id>` or `<agent id>/<model id>`), if any. */
	agentFor(modelId: string): string | undefined;
	/** Slash commands the agent's current session advertised; empty until it has started. */
	commands(agentId: string): Promise<Array<AcpCommand>>;
	/** Resolves a mirrored tool call once its agent reports a final status (the mirror tool's `execute`). */
	awaitTool: AwaitTool;
	/** Kills all agent processes; the provider respawns them if used again. */
	dispose(): void;
}

/** One key from an agent id and a conversation or session id. */
const turnKey = (agentId: string, id: string): string => `${agentId}\u0000${id}`;

/** Pi tool result content for the agent's MCP request. */
function toMcpResult(message: ToolResultMessage): McpCallResult {
	const content: Array<McpContent> = message.content.map((block) =>
		block.type === "text" ? { type: "text", text: block.text } : { type: "image", data: block.data, mimeType: block.mimeType },
	);
	if (content.length === 0) {
		content.push({ type: "text", text: message.isError ? "The tool failed." : "Done." });
	}
	return message.isError ? { content, isError: true } : { content };
}

/** The hook payload's serialized form and what each sent block was serialized from. */
type SerializedPayload = { wire: unknown; prompt: Array<SentBlock> };

/** What became of a request that waited to continue a turn: it handed everything over, or it stopped waiting. */
type Continued = "continued" | "aborted" | "superseded";

/**
 * A hook's payload as the agent gets it, serialized exactly once, with the value each sent prompt block was
 * serialized from and the text it produced in that same pass.
 * WHY: a block serialized twice can read differently (a stateful `toJSON`), so delivery is judged only on the
 * text that was sent, and a block counts as the prompt's own object only when that very object was serialized.
 */
function serializePayload(hooked: unknown): SerializedPayload {
	let root: unknown;
	let promptArray: unknown;
	const sources = new Map<number, unknown>();
	const json = JSON.stringify(hooked, function (this: unknown, key: string, value: unknown) {
		if (key === "" && root === undefined) {
			root = value;
		} else if (this === root && key === "prompt" && Array.isArray(value)) {
			promptArray = value;
		} else if (this === promptArray && promptArray !== undefined && !sources.has(Number(key))) {
			// WARN: `value`, never `this[key]`: a getter can answer a second read with another object. A block with a
			// `toJSON` arrives here as its result, matches none of the prompt's own blocks, and is counted by value.
			// Only the first visit of an index is the prompt's own: the array is serialized as `prompt` before any
			// later reference to it (from metadata), whose reads may answer differently.
			sources.set(Number(key), value);
		}
		return value;
	});
	const wire: unknown = JSON.parse(json ?? "null");
	const sent = isRecord(wire) && Array.isArray(wire.prompt) ? wire.prompt : [];
	return { wire, prompt: sent.map((block, index) => ({ block: sources.get(index), text: JSON.stringify(block) })) };
}

/** Whether `turn`'s session is still the one its agent client holds under that id. */
const isCurrent = (turn: LiveTurn): boolean => turn.instance !== undefined && turn.instance === turn.acp.instance(turn.sessionId);

/**
 * `session/new` params for an isolated request: no Pi tools, and the agent's own tools off whenever it has
 * a switch for them, whatever `piTools` says, because a summary needs no tools (fail closed).
 * WARN: agents without `ownToolsOffMeta` (Codex) get the bare params isolated sessions always had, without
 * `sessionMeta`, and keep their built-in tools; ACP has no generic switch. Their permission requests are
 * still rejected in `answerServerRequest`, but a tool the agent runs without asking is not stopped.
 */
function isolatedSetup(agent: AcpAgentConfig): SessionSetup {
	return {
		key: "isolated",
		params: () => (agent.ownToolsOffMeta ? { _meta: deepMerge(agent.sessionMeta ?? {}, agent.ownToolsOffMeta) } : {}),
	};
}

export function createAcpProvider(options: AcpProviderOptions): AcpProviderHandle {
	const { log } = options;
	const policy: PermissionPolicy = options.permissionPolicy ?? (async (request) => autoApprove(request));
	const agents = new Map(options.config.agents.map((agent) => [agent.id, agent]));
	const { reportedWindows, getModels, refreshModels, applySettings } = createModelCatalog({
		storedModels: options.storedModels,
		agents,
		getClient: (agent) => getClient(agent),
		log,
	});
	let cwd = process.cwd();
	/** Whether `cwd` is a workspace the host named; see `requireWorkspace`. */
	let workspaceKnown = options.requireWorkspace !== true;
	/** One client (and agent process) per agent, spawned on first use. */
	const clients = new Map<string, AcpClient>();
	/** What each ACP session has seen, by `turnKey(agent id, session id)`: session ids collide across agents. */
	const sync = new Map<string, SyncState>();
	const pendingSteers = new PendingSteers();
	// WARN: session ids repeat once an agent respawns, and a turn parked at a Pi tool call outlives its
	// process; routing and sync lookups must match the session instance, never the id alone.
	const syncOf = (turn: LiveTurn): SyncState | undefined => (isCurrent(turn) ? sync.get(turnKey(turn.agent.id, turn.sessionId)) : undefined);
	const turns = createTurnStore({ pendingSteers, syncOf, reportedWindows, log });
	const bridge = createPiToolBridge({ findLive: (predicate) => turns.find(predicate), isCurrent, keysInUse: () => turns.keysInUse(), log });
	const { isPiToolPermission, mcpServer, updateServedTools, sessionSetup } = bridge;

	const answerServerRequest = async (
		agent: AcpAgentConfig,
		client: AcpClient,
		isolated: boolean,
		{ method, params, sessionId, signal }: ServerRequest,
	): Promise<JsonValue> => {
		if (method !== "session/request_permission") {
			throw new AcpRpcError(`pi-acp-provider does not support '${method}'`, RPC_METHOD_NOT_FOUND);
		}
		const request = parsePermissionRequest(params);
		if (!request) {
			throw new AcpRpcError("Malformed session/request_permission params", RPC_INVALID_PARAMS);
		}
		// A cancelled turn must answer every pending permission request with `cancelled`.
		if (signal?.aborted) {
			return { outcome: { outcome: "cancelled" } };
		}
		// WHY: a summary needs no tools and Pi shows none of an isolated session's calls, so nothing there is
		// granted (fail closed); this is the only guard for agents without `ownToolsOffMeta` (Codex).
		if (isolated) {
			return { outcome: autoReject(request) };
		}
		// Pi's own tools pass Pi's approval when Pi runs them, so the agent's check is redundant.
		if (isPiToolPermission(agent, client, sessionId, params)) {
			return { outcome: autoApprove(request) };
		}
		// WHY: with `piTools: "pi"` nothing but a verified call of a Pi tool is granted (fail closed). That
		// covers agents without `ownToolsOffMeta` and a built-in tool that still asks. A request that looks
		// like a Pi tool but fails the check above is rejected here as well, since the provider cannot tell
		// it from the agent's own tool.
		if (agent.piTools === "pi") {
			return { outcome: autoReject(request) };
		}
		const outcome = await policy(request, { agent, signal });
		return { outcome: signal?.aborted ? { outcome: "cancelled" } : outcome };
	};

	const newClient = (
		agent: AcpAgentConfig,
		clientCwd: string,
		role: { isolated: true } | { onSessionEnd: (sessionId: string) => void },
	): AcpClient => {
		const isolated = "isolated" in role;
		const client: AcpClient = new AcpClient({
			agent,
			cwd: clientCwd,
			handshakeTimeoutMs: options.config.handshakeTimeoutMs,
			cancelGraceMs: options.cancelGraceMs,
			maxLineBytes: options.maxLineBytes,
			onServerRequest: (request) => answerServerRequest(agent, client, isolated, request),
			onSessionEnd: "onSessionEnd" in role ? role.onSessionEnd : undefined,
			log: log && ((message) => log(`${agent.id}: ${message}`)),
		});
		return client;
	};

	const getClient = (agent: AcpAgentConfig): AcpClient => {
		let client = clients.get(agent.id);
		if (!client) {
			// WARN: only the main client reports ended sessions: session ids are unique per process at
			// best, so an isolated client's ended session could share an id with a live main one.
			client = newClient(agent, cwd, {
				onSessionEnd: (sessionId) => {
					sync.delete(turnKey(agent.id, sessionId));
					bridge.revokeSessionNonces(agent, sessionId);
				},
			});
			clients.set(agent.id, client);
		}
		return client;
	};

	async function openSession(request: {
		agent: AcpAgentConfig;
		acp: AcpClient;
		key: string;
		conversationId: string;
		workspace: string;
		modelId: string | undefined;
		model: Model<Api>;
		streamOptions: StreamOptions | undefined;
		messages: ReadonlyArray<Message>;
		systemPrompt: string;
		signal: AbortSignal;
	}): Promise<{ sessionId: string; instance: SessionInstance | undefined; state: SyncState; info: AcpAgentInfo }> {
		const { agent, acp, key, conversationId, workspace, modelId, model, streamOptions, messages, systemPrompt, signal } = request;
		const server = await mcpServer(agent);
		signal.throwIfAborted();
		let promptInSession = false;
		const setup = sessionSetup(agent, acp, server, key, systemPrompt, () => (promptInSession = true));
		let sessionId = await acp.ensureSession({ signal, setup, conversation: conversationId, cwd: workspace });
		let known = sync.get(turnKey(agent.id, sessionId));
		// WHY: the client keeps a used session whatever its key, so one opened while Pi's MCP server was
		// down would never gain Pi's tools; a new session seeded from Pi's history does.
		const rewired = acp.sessionSetupKey(sessionId) !== setup.key;
		if (rewired || (known && diverged(known, messages))) {
			log?.(
				rewired
					? `${agent.id}: session ${sessionId} lacks Pi's tool wiring (${setup.key}); starting a new session`
					: `${agent.id}: Pi history diverged from session ${sessionId}; starting a new session`,
			);
			sync.delete(turnKey(agent.id, sessionId));
			acp.resetSession(cwd, conversationId);
			promptInSession = false;
			sessionId = await acp.ensureSession({ signal, setup, conversation: conversationId, cwd: workspace });
			known = undefined;
		}
		const state = known ?? newSyncState(promptInSession ? systemPrompt : "");
		sync.set(turnKey(agent.id, sessionId), state);
		keepConfirmed(state, messages);
		const info = acp.info ?? (await acp.ensureReady(signal));
		const instance = acp.instance(sessionId);
		await applySettings(acp, agent, sessionId, modelId, model, streamOptions, signal, instance);
		signal.throwIfAborted();
		return { sessionId, instance, state, info };
	}

	function rawUpdateHook(streamOptions: StreamOptions | undefined, model: Model<Api>): ((params: unknown) => void) | undefined {
		const onProviderStreamEvent = streamOptions?.onProviderStreamEvent;
		return (
			onProviderStreamEvent &&
			((params: unknown) => {
				Promise.resolve(onProviderStreamEvent(params, model)).catch((error: unknown) =>
					log?.(`onProviderStreamEvent failed: ${errorMessage(error)}`),
				);
			})
		);
	}

	async function runTurn(
		stream: AssistantMessageEventStream,
		writer: MessageWriter,
		message: AssistantMessage,
		model: Model<Api>,
		context: TranscriptContext,
		streamOptions: StreamOptions | undefined,
	): Promise<void> {
		const signal = streamOptions?.signal;
		const target = parseModelId(model.id, agents);
		if (!target) {
			writer.fail("error", `Unknown ACP agent '${model.id}'. Configure it under "acp.agents" in ~/.pi/agent/settings.json.`);
			return;
		}
		const { agent } = target;
		const extra = streamOptions as (StreamOptions & { disableContinuation?: boolean }) | undefined;
		// A cache-warming request: ACP agents keep their own cache, so there is nothing to warm.
		if (extra?.disableContinuation === true && extra.maxTokens === 1) {
			stream.push({ type: "start", partial: message });
			writer.done("stop");
			return;
		}
		// WHY: read on every request, so a Pi session that moved to another directory is noticed.
		const workspace = workspaceKnown ? cwd : sessionWorkspace(context.messages);
		// WHY: ahead of the isolated branch too: a summary names no workspace, so its agent would be started in
		// the host process's directory, where an agent without `ownToolsOffMeta` keeps its built-in tools.
		// WARN: the text names no directory: Pi retries a failed summary whose error reads as transient (`timeout`,
		// `500`, ...), and a directory can contain such a word.
		if (workspace === undefined) {
			writer.fail(
				"error",
				`${agent.name} was not started: Pi has not told the ACP provider which workspace this session uses, and it will not run the agent in the host process's directory. See https://github.com/R-Dson/pi-acp-provider/issues/8.`,
			);
			return;
		}
		if (streamOptions?.cacheRetention === "none") {
			await runIsolated({ stream, writer, message, agent, modelId: target.modelId, model, context, streamOptions, workspace });
			return;
		}
		const conversationId = streamOptions?.sessionId ?? "";
		const key = turnKey(agent.id, conversationId);
		updateServedTools(agent, key, context);

		const messages = conversation(context.messages);
		const tail = messages.slice(tailStart(messages));
		const live = turns.get(key);
		if (live && !live.controller.signal.aborted && tail.some((candidate) => candidate.role === "toolResult" && live.ownsToolCall(candidate.toolCallId))) {
			const continuation = live.beginContinuation();
			syncOf(live)?.ownStamps.add(message.timestamp);
			stream.push({ type: "start", partial: message });
			const stopped = await continueTurn(live, tail, continuation, signal);
			if (stopped === "aborted") {
				live.abortContinuation(continuation);
				// WHY: an aborted request never attaches: attaching would first stream the events buffered while Pi
				// ran tools, and could end this request at a buffered tool call instead of as aborted.
				writer.fail("aborted", "Request was aborted");
				return;
			}
			if (stopped === "superseded") {
				writer.fail("aborted", "A newer request continued this ACP turn.");
				return;
			}
			continuation.end();
			live.attach(writer, signal);
			return;
		}

		turns.clear(key);
		if (requestUsers(messages).length === 0) {
			writer.fail("error", `No user message found to send to ${agent.name}.`);
			return;
		}
		// WHY: claimed before the first await, so a later request for the key aborts this one even while
		// it is still setting up, and this one can never publish a turn over the later one's.
		const claim = turns.claim(key);
		const setupSignal = signal ? AbortSignal.any([signal, claim.signal]) : claim.signal;
		const acp = getClient(agent);
		const abortedOrError = (error: unknown): void => {
			turns.releaseClaim(key, claim);
			failTurn(writer, error, { aborted: setupSignal.aborted, agent, auth: acp.info });
		};

		const systemPrompt = getCurrentSystemPrompt(context.messages);
		let opened: Awaited<ReturnType<typeof openSession>>;
		try {
			opened = await openSession({ agent, acp, key, conversationId, workspace, modelId: target.modelId, model, streamOptions, messages, systemPrompt, signal: setupSignal });
			// WHY: the request can be superseded while this await resumes, after openSession's own check; it
			// must then end before it prunes pending steers or starts the stream.
			setupSignal.throwIfAborted();
		} catch (error) {
			abortedOrError(error);
			return;
		}
		const { sessionId, instance, state, info } = opened;

		const prompt = buildPromptBlocks({
			systemPromptMode: agent.systemPrompt,
			systemPrompt,
			state,
			messages,
			held: pendingSteers.recover(key, messages, state),
			images: info.capabilities.image,
			replyTimestamp: message.timestamp,
			steers: pendingSteers,
			owner: key,
		});
		if (!prompt) {
			turns.releaseClaim(key, claim);
			writer.fail("error", `No user message left to send to ${agent.name}.`);
			return;
		}

		stream.push({ type: "start", partial: message });
		const onRawUpdate = rawUpdateHook(streamOptions, model);
		let payload: unknown;
		let sent: Array<PromptPart>;
		try {
			const defaultPayload = { sessionId, prompt: prompt.blocks };
			// WHY: a superseded request must end now, not once its hook returns.
			payload = (await abortable(Promise.resolve(streamOptions?.onPayload?.(defaultPayload, model)), setupSignal)) ?? defaultPayload;
			const hooked = payload;
			// WHY: the turn, its routing and its sync state belong to `sessionId`; a payload naming another
			// session would put this prompt into a conversation that never asked for it.
			// WARN: checked on the serialized form, which is what reaches the agent: a hook's object can read
			// one sessionId and serialize another (`toJSON`). Only that checked record is sent.
			const { wire, prompt: sentPrompt } = serializePayload(hooked);
			if (!isRecord(wire) || wire.sessionId !== sessionId) {
				throw new Error(`An onPayload hook changed the ACP sessionId of ${agent.name}'s prompt; the request was not sent.`);
			}
			payload = wire;
			sent = partsInSerialized(prompt.parts, sentPrompt);
			setupSignal.throwIfAborted();
			// WHY: checked before the turn is published: while the hook ran, the agent may have restarted
			// and handed this session id to another conversation's new session.
			if (acp.instance(sessionId) !== instance) {
				throw new Error(`${agent.name} session ${sessionId} ended while the request was being prepared; send the message again.`);
			}
		} catch (error) {
			abortedOrError(error);
			return;
		}
		const sentSteers = sent.flatMap((part) => (part.steer === undefined ? [] : [part.steer]));

		const turn = turns.publish({
			key,
			agent,
			modelId: model.id,
			acp,
			sessionId,
			instance,
			controller: claim,
			native: options.nativeTools?.() === true,
			steering: info.capabilities.steering,
			onRawUpdate,
		});
		turn.startPrompt({ payload, commit: () => prompt.commit(sent), steers: sentSteers });
		turn.attach(writer, signal);
	}

	/**
	 * Hands Pi's tool results to the agent's waiting MCP requests and delivers
	 * the steering messages Pi queued after them. Returns true when `signal` aborted it while it waited on a
	 * steering answer, before it handed anything over.
	 */
	async function continueTurn(
		turn: LiveTurn,
		tail: ReadonlyArray<Message>,
		continuation: Continuation,
		signal: AbortSignal | undefined,
	): Promise<Continued> {
		const state = syncOf(turn);
		// WARN: a continuation that stops waiting, aborted or superseded, is marked done in the same step, before
		// its caller resumes: a newer one aborted in between would otherwise hand the turn back to it, and it would
		// attach without having handed over the tool results or queued the fallback it skipped.
		const stop = (reason: "aborted" | "superseded"): "aborted" | "superseded" => {
			continuation.end();
			return reason;
		};
		const isNewest = (): boolean => turn.isNewestContinuation(continuation);
		const results = tail.filter(
			(candidate): candidate is ToolResultMessage => candidate.role === "toolResult" && turn.hasPiCall(candidate.toolCallId),
		);
		// WHY: an older continuation's steering request may still be out with steers this tail carries too. They
		// stay held meanwhile, so they are not sent twice; this one waits for the answer before it hands the tool
		// results over, so the agent has the steer first, and if the agent refused it, falls back for them.
		// WHY: a continuation aborted while it waits on a steering request stops waiting at once and lets the
		// caller end it; the request itself goes on, and its own cleanup runs when it settles.
		// WARN: each wait is followed by a check of `signal` with no await between it and the handoff: the signal can
		// abort after the answer settled the wait and before this resumes, and a request aborted then must not hand
		// anything over, so its caller can still give the turn back to an older waiter or cancel it.
		const waitFor = (steered: Promise<boolean>): Promise<boolean | undefined> => abortable(steered, signal).catch(() => undefined);
		let refused: Array<UserMessage> = [];
		const out = turn.steeringRequest;
		if (out) {
			const steered = await waitFor(out.steered);
		if (steered === undefined || signal?.aborted) {
			return stop("aborted");
		}
		if (!isNewest()) {
			return stop("superseded");
		}
			const inTail = new Set(tail.map(messageKey));
			if (!steered) {
				refused = out.steers.filter((steer) => inTail.has(messageKey(steer)) && !state?.delivered.has(messageKey(steer)));
			}
		}
		const steers = [
			...refused,
			...tail.filter(
				(candidate): candidate is UserMessage =>
					candidate.role === "user" && !state?.delivered.has(messageKey(candidate)) && !pendingSteers.has(turn.key, messageKey(candidate)),
			),
		];
		const steerKeys = steers.map(messageKey);
		const image = turn.acp.info?.capabilities.image === true;
		const steerBlocks = steers.flatMap((steer) => userBlocks(steer, image));
		// Nothing to steer with counts as delivered: the results below go out on their own.
		let steerDelivered = steerBlocks.length === 0;
		const deliver = (): void => {
			steerDelivered = true;
			pendingSteers.deliver(turn.key, state, steerKeys);
		};

		// The steer goes first, so the agent has it queued before it reads the tool results.
		if (!steerDelivered && refused.length === 0 && turn.steering && turn.isRunning) {
			pendingSteers.hold(turn.key, steers);
			// WARN: the answer is recorded when the request settles, not when this continuation resumes: it may be
			// aborted meanwhile.
			const request = turn.startSteeringRequest(steers, async () => {
				const delivered = await steerOnce(turn, steerBlocks);
				if (delivered) {
					deliver();
				}
				return delivered;
			});
			const delivered = await waitFor(request.steered);
			// WHY: a newer request continued the turn meanwhile; it waited for this answer and handles this tail's results and steers.
		if (delivered === undefined || signal?.aborted) {
			return stop("aborted");
		}
		if (!isNewest()) {
			return stop("superseded");
		}
			steerDelivered = delivered;
		}
		for (const [index, result] of results.entries()) {
			if (!turn.hasPiCall(result.toolCallId)) {
				continue;
			}
			const reply = toMcpResult(result);
			if (!steerDelivered && index === results.length - 1) {
				// WHY: MCP results carry images whatever the agent's prompt capabilities say.
				const blocks = steers.flatMap((steer) => userBlocks(steer, true));
				const texts = blocks.flatMap((block) => (block.type === "text" ? [block.text] : []));
				const images = blocks.flatMap((block) => (block.type === "image" ? [block] : []));
				const attached = images.length > 0 ? `\n[${images.length} image(s) attached after this message]` : "";
				const steerBlock = tagged(
					"user-message",
					`${texts.join("\n")}${attached}`,
					"The user sent this while the tool ran. Take it into account now:",
				);
				reply.content.push(steerBlock, ...images);
				deliver();
			}
			turn.settlePiCall(result.toolCallId, reply);
		}
		if (steerDelivered) {
			return "continued";
		}
		pendingSteers.hold(turn.key, steers);
		turn.enqueuePrompt({
			payload: { sessionId: turn.sessionId, prompt: steerBlocks },
			commit: () => pendingSteers.deliver(turn.key, syncOf(turn), steerKeys),
			steers: steerKeys,
		});
		return "continued";
	}

	/** Whether the agent took `blocks` as a steer of its running turn; a failed request counts as refused. */
	async function steerOnce(turn: LiveTurn, blocks: Array<unknown>): Promise<boolean> {
		try {
			return (await turn.acp.steer(turn.sessionId, blocks)) === "steered";
		} catch (error) {
			try {
				log?.(`${turn.agent.id}: _session/steering failed, falling back: ${errorMessage(error)}`);
			} catch { /* the fallback runs even if the log does not */ }
			return false;
		}
	}

	/** Runs a request outside the conversation (a summary) in a throwaway agent process. */
	async function runIsolated(request: {
		stream: AssistantMessageEventStream;
		writer: MessageWriter;
		message: AssistantMessage;
		agent: AcpAgentConfig;
		modelId: string | undefined;
		model: Model<Api>;
		context: TranscriptContext;
		streamOptions: StreamOptions;
		workspace: string;
	}): Promise<void> {
		const { stream, writer, message, agent, modelId, model, context, streamOptions, workspace } = request;
		const signal = streamOptions.signal;
		const client = newClient(agent, workspace, { isolated: true });
		try {
			const sessionId = await client.ensureSession({ signal, setup: isolatedSetup(agent) });
			await applySettings(client, agent, sessionId, modelId, model, streamOptions);
			const info = client.info ?? (await client.ensureReady(signal));
			const blocks: Array<AcpContentBlock> = [];
			const systemPrompt = getCurrentSystemPrompt(context.messages);
			if (systemPrompt) {
				blocks.push(tagged("system-instructions", systemPrompt, "Instructions for this request:"));
			}
			const messages = conversation(context.messages);
			const users = messages.filter((candidate): candidate is UserMessage => candidate.role === "user");
			const others = messages.filter((candidate) => candidate.role !== "user");
			if (others.length > 0) {
				blocks.push(tagged("conversation-history", transcriptOf(messages).text, "The conversation:"));
			} else {
				for (const user of users) {
					blocks.push(...userBlocks(user, info.capabilities.image));
				}
			}
			stream.push({ type: "start", partial: message });
			let contextUsed: number | undefined;
			const result = await client.prompt({
				sessionId,
				payload: { sessionId, prompt: blocks },
				signal,
				onUpdate: (update) => {
					if (update.type === "agent_message_chunk") {
						writer.append("text", update.text);
					} else if (update.type === "usage_update") {
						contextUsed = update.used;
						if (update.size !== undefined) {
							reportedWindows.set(model.id, update.size);
						}
					}
				},
			});
			if (result.kind === "aborted") {
				writer.fail("aborted", "Request was aborted");
			} else {
				const usage = zeroUsage();
				addUsage(usage, result.usage, contextUsed);
				finishTurn(writer, agent, result.stopReason, usage);
			}
		} catch (error) {
			failTurn(writer, error, { aborted: signal?.aborted ?? false, agent });
		} finally {
			client.dispose();
		}
	}

	const stream = (
		model: Model<Api>,
		context: TranscriptContext,
		streamOptions?: StreamOptions,
	): AssistantMessageEventStream => {
		const events = createAssistantMessageEventStream();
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
		const writer = createMessageWriter(events, message);
		// WARN: Pi waits for `done` or `error`, so whatever runTurn throws must still end the stream, first;
		// neither an unprintable error nor a throwing logger may stop that or escape as an unhandled rejection.
		runTurn(events, writer, message, model, context, streamOptions).catch((error: unknown) => {
			let text = "The request failed.";
			try {
				text = errorMessage(error);
			} catch { /* the generic message stands if naming the error fails */ }
			writer.fail("error", `pi-acp-provider failed: ${text}`);
			try {
				log?.(`stream crashed: ${text}`);
			} catch { /* the failure report has already gone out */ }
		});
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
		getModels,
		refreshModels,
		stream,
		streamSimple: stream,
	};

	return {
		provider,
		resetSession(nextCwd: string): void {
			cwd = nextCwd;
			workspaceKnown = true;
			turns.abortAll();
			pendingSteers.clear();
			for (const client of clients.values()) {
				client.resetSession(nextCwd);
			}
		},
		agentFor: (modelId) => parseModelId(modelId, agents)?.agent.id,
		awaitTool: turns.awaitTool,
		commands: async (agentId) => (await clients.get(agentId)?.currentCommands()) ?? [],
		dispose(): void {
			turns.abortAll();
			for (const client of clients.values()) {
				client.dispose();
			}
			clients.clear();
			sync.clear();
			pendingSteers.clear();
			bridge.dispose();
		},
	};
}
