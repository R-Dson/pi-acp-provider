import { getCurrentTools } from "@earendil-works/pi-ai";
import type { TranscriptContext } from "@earendil-works/pi-ai";
import type { AcpClient, SessionInstance, SessionSetup } from "./acp-client.ts";
import { errorMessage, isRecord, sameJson, structuredToolIdentities } from "./acp.ts";
import type { JsonObject } from "./acp.ts";
import { PI_MCP_SERVER, deepMerge } from "./config.ts";
import type { AcpAgentConfig } from "./config.ts";
import { PiMcpServer, toMcpTool } from "./mcp-server.ts";
import type { McpCall, McpCallResult, McpTool } from "./mcp-server.ts";
import { ACP_TOOL_NAME } from "./native-tools.ts";
import { PI_TOOL_NAME } from "./live-turn.ts";
import type { LiveTurn } from "./live-turn.ts";

export function createPiToolBridge(deps: {
	findLive: (predicate: (turn: LiveTurn) => boolean) => LiveTurn | undefined;
	isCurrent: (turn: LiveTurn) => boolean;
	/** Conversations with a live turn or a request setting one up; their tool lists must outlive a session reset. */
	keysInUse: () => Iterable<string>;
	log: ((message: string) => void) | undefined;
}) {
	const { findLive, isCurrent, keysInUse, log } = deps;
	/** The tools served to each agent in each conversation, by `LiveTurn.key`, from that conversation's latest Pi context. */
	const served = new Map<string, Array<McpTool>>();
	/** Minted MCP nonces: their `served` key and, once `session/new` settles, the ACP session they belong to. */
	const nonces = new Map<string, { servedKey: string; session?: { agentId: string; sessionId: string; instance: SessionInstance | undefined } }>();
	/** The MCP nonce minted for each `session/new` params object, until the session is bound or fails. */
	const mintedNonces = new WeakMap<JsonObject, string>();
	let mcp: PiMcpServer | null = null;

	const revokeNonce = (nonce: string): void => {
		nonces.delete(nonce);
		mcp?.revoke(nonce);
		pruneServed();
	};
	/** Drops the tool lists no request, live turn or MCP nonce refers to any longer. */
	const pruneServed = (keep?: string): void => {
		const used = new Set<string>([...[...nonces.values()].map((entry) => entry.servedKey), ...keysInUse()]);
		if (keep !== undefined) {
			used.add(keep);
		}
		for (const key of served.keys()) {
			if (!used.has(key)) {
				served.delete(key);
			}
		}
	};
	/** The current turn of the session the MCP nonce is bound to, if any. */
	const turnOfNonce = (nonce: string): LiveTurn | undefined => {
		const owner = nonces.get(nonce)?.session;
		return owner && findLive((candidate) => candidate.agent.id === owner.agentId && candidate.instance === owner.instance && isCurrent(candidate));
	};

	/**
	 * Whether a permission request is for a call of Pi's own tool, judged by structure only: it
	 * comes from the main client on the live turn's session, which holds a bound MCP nonce, and names a
	 * tool call the agent reported and has not reported finished; every structured identity of the request
	 * and of the call's reports names one and the same tool Pi serves.
	 * WARN: titles, `piOwned`, `mirrored` and `state` are display state an agent or a tool's input can steer;
	 * never use them here.
	 */
	function isPiToolPermission(agent: AcpAgentConfig, client: AcpClient, sessionId: string | undefined, params: unknown): boolean {
		const turn = findLive((candidate) => candidate.acp === client && candidate.sessionId === sessionId && isCurrent(candidate));
		if (!turn || turn.agent.id !== agent.id || !turn.isAccepting) {
			return false;
		}
		const bound = [...nonces.values()].some(
			({ session }) => session?.agentId === agent.id && session.sessionId === sessionId && session.instance === turn.instance,
		);
		if (!bound) {
			return false;
		}
		const toolCall = isRecord(params) && isRecord(params.toolCall) ? params.toolCall : undefined;
		const id = typeof toolCall?.toolCallId === "string" ? toolCall.toolCallId : undefined;
		const identities = id === undefined ? undefined : turn.activeToolIdentities(id);
		if (!toolCall || !identities) {
			return false;
		}
		const tools = new Set(
			[...structuredToolIdentities(toolCall), ...identities].map((identity) =>
				typeof identity === "string" ? (PI_TOOL_NAME.exec(identity)?.[1] ?? null) : null,
			),
		);
		const [tool, ...others] = tools;
		return (
			typeof tool === "string" &&
			others.length === 0 &&
			(served.get(turn.key) ?? []).some((candidate) => candidate.name === tool)
		);
	}

	function revokeSessionNonces(agent: AcpAgentConfig, sessionId: string): void {
		for (const [nonce, entry] of nonces) {
			if (entry.session?.agentId === agent.id && entry.session.sessionId === sessionId) {
				revokeNonce(nonce);
			}
		}
	}

	/**
	 * Pi's MCP server for `agent`'s next session, started on first use; null when the agent does not take
	 * Pi's tools, or when the server cannot start and the agent may go on with its own (`piTools: "both"`).
	 * A failed start is retried on the next turn.
	 * WARN: a `piTools: "pi"` agent throws instead (fail closed): its own tools are switched off in favour of
	 * Pi's, and starting it without them would fall back to built-ins Pi neither approves nor shows.
	 */
	async function mcpServer(agent: AcpAgentConfig): Promise<PiMcpServer | null> {
		if (agent.piTools === "off") {
			return null;
		}
		mcp ??= new PiMcpServer({
			tools: (_agentId, nonce) => served.get(nonces.get(nonce)?.servedKey ?? "") ?? [],
			call: handleMcpCall,
			admit: (_agentId, nonce) => turnOfNonce(nonce) ?? null,
			log,
		});
		try {
			await mcp.start();
			return mcp;
		} catch (error) {
			log?.(`Pi's MCP server failed to start: ${errorMessage(error)}`);
			if (agent.piTools === "pi") {
				throw new Error(
					`Pi's tool server (MCP server "${PI_MCP_SERVER}") failed to start: ${errorMessage(error)}. ${agent.name} works with Pi's tools only, so this turn stops instead of using its built-in tools. Send the message again to retry.`, { cause: error },
				);
			}
			return null;
		}
	}

	/** Pi's current tools as served to `agent` in the conversation `servedKey`; tells connected agents when the list changed. */
	function updateServedTools(agent: AcpAgentConfig, servedKey: string, context: TranscriptContext): void {
		if (agent.piTools === "off") {
			return;
		}
		const tools = getCurrentTools(context.messages).flatMap((tool) => {
			if (tool.name === ACP_TOOL_NAME) {
				return [];
			}
			const mcpTool = toMcpTool(tool);
			if (!mcpTool) {
				log?.(`${agent.id}: tool '${tool.name}' has no object schema and is not offered over MCP`);
			}
			return mcpTool ? [mcpTool] : [];
		});
		const previous = served.get(servedKey);
		served.set(servedKey, tools);
		pruneServed(servedKey);
		if (previous && !sameJson(previous, tools)) {
			mcp?.notifyToolsChanged(agent.id);
		}
	}

	/**
	 * `session/new` params for Pi's tools and system prompt, chosen from what the agent advertises; the
	 * session's MCP nonce serves the tools of the conversation `servedKey`.
	 */
	function sessionSetup(
		agent: AcpAgentConfig,
		client: AcpClient,
		server: PiMcpServer | null,
		servedKey: string,
		systemPrompt: string,
		onPrompt: () => void,
	): SessionSetup {
		const key = `pi:mcp=${server && agent.piTools !== "off" ? agent.mcpTransport : "none"}`;
		return {
			key,
			params: (info) => {
				const params: JsonObject = {};
				const piOnly = agent.piTools === "pi" && agent.ownToolsOffMeta !== undefined;
				if (server && agent.piTools !== "off") {
					const transport = agent.mcpTransport === "http" && info.capabilities.mcpHttp ? "http" : "stdio";
					const nonce = server.mint(agent.id);
					mintedNonces.set(params, nonce);
					nonces.set(nonce, { servedKey });
					params.mcpServers = [server.serverFor(agent.id, transport, nonce)];
				}
				if (agent.systemPrompt === "session" && info.capabilities.systemPrompt && systemPrompt) {
					params.systemPrompt = { mode: "append", content: [{ type: "text", text: systemPrompt }] };
					onPrompt();
				}
				const meta =
					piOnly && params.mcpServers
						? deepMerge(agent.sessionMeta ?? {}, agent.ownToolsOffMeta ?? {})
						: agent.sessionMeta;
				if (meta && Object.keys(meta).length > 0) {
					params._meta = meta;
				}
				return params;
			},
			settled: (params, sessionId) => {
				const nonce = mintedNonces.get(params);
				if (nonce === undefined) {
					return;
				}
				mintedNonces.delete(params);
				if (sessionId === undefined) {
					revokeNonce(nonce);
				} else {
					const entry = nonces.get(nonce);
					if (entry) {
						entry.session = { agentId: agent.id, sessionId, instance: client.instance(sessionId) };
					}
				}
			},
		};
	}

	/** An MCP `tools/call` from the agent: becomes a Pi tool call in the running turn. */
	function handleMcpCall(call: McpCall): Promise<McpCallResult> {
		const turn = turnOfNonce(call.nonce);
		if (
			!turn ||
			// WHY: a call admitted in an earlier turn (or between turns) belongs to that turn's context, not this one's.
			turn !== call.admission ||
			turn.agent.id !== call.agentId ||
			!turn.isAccepting
		) {
			return Promise.reject(new Error("Pi is not running a turn for this agent, so its tools are unavailable."));
		}
		if (!(served.get(turn.key) ?? []).some((tool) => tool.name === call.name)) {
			return Promise.reject(new Error(`Pi has no tool named '${call.name}'.`));
		}
		return turn.handoffPiCall(call.name, call.arguments, call.signal);
	}

	return {
		isPiToolPermission,
		revokeSessionNonces,
		mcpServer,
		updateServedTools,
		sessionSetup,
		dispose(): void {
			nonces.clear();
			served.clear();
			mcp?.dispose();
			mcp = null;
		},
	};
}
