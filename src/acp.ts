/**
 * ACP (Agent Client Protocol) v1 wire types and boundary parsers.
 *
 * Everything that crosses the stdio pipe is `unknown`; these parsers narrow it
 * exactly once, at the boundary, into the small domain types the provider
 * uses. Unknown fields and update kinds are ignored for forward compatibility.
 * Reference: https://agentclientprotocol.com/protocol/schema
 */

export const ACP_PROTOCOL_VERSION = 1;

/** ACP `auth_required` error code, returned by `session/new` or `session/prompt`. */
export const ACP_AUTH_REQUIRED = -32_000;

export const RPC_METHOD_NOT_FOUND = -32_601;
export const RPC_INVALID_PARAMS = -32_602;
export const RPC_INTERNAL_ERROR = -32_603;

/** A JSON object: what every ACP and MCP payload is until one of the parsers below narrows it. */
export type JsonObject = { [key: string]: JsonValue };
export type JsonValue = null | boolean | number | string | ReadonlyArray<JsonValue> | JsonObject;

/** `value` is a JSON object and not an array. The values inside stay `JsonValue` until read through a parser. */
export function isRecord(value: unknown): value is JsonObject {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

export const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : String(error));

const UNSAFE_KEYS = new Set(["__proto__", "constructor", "prototype"]);
export const isUnsafeKey = (key: string): boolean => UNSAFE_KEYS.has(key);

export function sameJson(left: unknown, right: unknown): boolean {
	try {
		return JSON.stringify(left) === JSON.stringify(right);
	} catch {
		return false;
	}
}

/**
 * Splits a readable stream into UTF-8 lines synchronously per chunk, stripping trailing `\r`.
 * Calls `onOverflow` without decoding or parsing once a line exceeds `limit()` bytes.
 * `options.onStart` runs when the first byte of a line arrives, before that line reaches `onLine`.
 */
export function readLines(
	stream: NodeJS.ReadableStream,
	limit: () => number,
	onLine: (line: string) => void,
	onOverflow: (cap: number) => void,
	options: { active?: () => boolean; flushOnEnd?: boolean; onStart?: () => void } = {},
): void {
	const active = options.active ?? (() => true);
	let pending: Array<Buffer> = [];
	let pendingBytes = 0;
	/** Whether `onStart` ran for the line being assembled. */
	let started = false;
	const take = (): string => {
		// A lone chunk is decoded in place; copying it would cost a second buffer per line.
		const only = pending.length === 1 ? pending.at(0) : undefined;
		const raw = only ?? Buffer.concat(pending);
		pending = [];
		pendingBytes = 0;
		started = false;
		return (raw.at(-1) === 0x0d ? raw.subarray(0, -1) : raw).toString("utf8");
	};
	stream.on("data", (chunk: Buffer) => {
		let start = 0;
		while (active()) {
			const newline = chunk.indexOf(0x0a, start);
			const end = newline === -1 ? chunk.length : newline;
			if (!started && end > start) {
				started = true;
				options.onStart?.();
			}
			pendingBytes += end - start;
			const cap = limit();
			if (pendingBytes > cap) {
				pending = [];
				pendingBytes = 0;
				started = false;
				return onOverflow(cap);
			}
			pending.push(chunk.subarray(start, end));
			if (newline === -1) {
				return;
			}
			start = newline + 1;
			onLine(take());
		}
	});
	if (options.flushOnEnd) {
		stream.on("end", () => active() && pendingBytes > 0 && onLine(take()));
	}
}

const optionalString = (value: unknown): string | undefined => (typeof value === "string" ? value : undefined);

/** `value` if it is one of `allowed`, else undefined. */
export function oneOf<T extends string>(allowed: ReadonlyArray<T>, value: unknown): T | undefined {
	return allowed.find((option) => option === value);
}

// --- JSON-RPC envelopes ------------------------------------------------------

/** JSON-RPC ids sent by the agent may be numbers or strings; ours are numbers. */
export type RpcId = number | string;

export interface RpcError {
	code: number;
	message: string;
}

/** Incoming JSON-RPC message, classified by shape. */
export type RpcIncoming =
	| { kind: "response"; id: RpcId; outcome: { ok: true; result: JsonValue } | { ok: false; error: RpcError } }
	| { kind: "request"; id: RpcId; method: string; params: JsonValue | undefined }
	| { kind: "notification"; method: string; params: JsonValue | undefined };

const isRpcId = (value: unknown): value is RpcId => typeof value === "number" || typeof value === "string";

export function parseRpcMessage(value: unknown): RpcIncoming | null {
	if (!isRecord(value)) {
		return null;
	}
	const { id, method } = value;
	if (typeof method === "string") {
		return isRpcId(id)
			? { kind: "request", id, method, params: value.params }
			: { kind: "notification", method, params: value.params };
	}
	if (!isRpcId(id)) {
		return null;
	}
	const error = value.error;
	if (isRecord(error)) {
		return {
			kind: "response",
			id,
			outcome: {
				ok: false,
				error: {
					code: typeof error.code === "number" ? error.code : RPC_INTERNAL_ERROR,
					message: optionalString(error.message) ?? "Unknown agent error",
				},
			},
		};
	}
	const { result } = value;
	return result !== undefined ? { kind: "response", id, outcome: { ok: true, result } } : null;
}

// --- session/update ----------------------------------------------------------

const TOOL_CALL_STATUSES = ["pending", "in_progress", "completed", "failed"] as const;
export type ToolCallStatus = (typeof TOOL_CALL_STATUSES)[number];

export const isFinalStatus = (status: ToolCallStatus | undefined): status is "completed" | "failed" =>
	status === "completed" || status === "failed";

/** The `session/update` variants the provider renders; everything else is dropped. */
export type AcpSessionUpdate =
	| { type: "agent_message_chunk"; text: string }
	| { type: "agent_thought_chunk"; text: string }
	| {
			/** `tool_call` announces a call; `tool_call_update` reports on it. Either may carry a final status. */
			type: "tool_call" | "tool_call_update";
			toolCallId: string;
			title: string | undefined;
			/** The agent's internal tool name, when it sends one (`name`, or Claude's `_meta.claudeCode.toolName`). */
			toolName: string | undefined;
			/** Every structured identity the update carries, for authorization (see `structuredToolIdentities`). */
			toolIdentities: Array<unknown>;
			status: ToolCallStatus | undefined;
			/** ACP `ToolKind` (read, edit, execute, ...), when the agent sends one. */
			kind: string | undefined;
			/** Text output and file diffs of `content`; `undefined` when the update omits `content`. */
			content: AcpToolContent | undefined;
			locations: Array<AcpToolLocation> | undefined;
			rawInput: unknown;
			rawOutput: unknown;
	  }
	| {
			/** `usage_update`: tokens the session's context holds now, and its window when known. */
			type: "usage_update";
			used: number;
			size: number | undefined;
	  };

export interface AcpToolDiff {
	path: string;
	/** `null` for a new file. */
	oldText: string | null;
	newText: string;
}

export interface AcpToolContent {
	text: Array<string>;
	diffs: Array<AcpToolDiff>;
}

export const emptyToolContent = (): AcpToolContent => ({ text: [], diffs: [] });

export interface AcpToolLocation {
	path: string;
	line: number | undefined;
}

export interface AcpCommand {
	name: string;
	description: string;
	/** Describes the command's arguments, when it takes any. */
	hint: string | undefined;
}

/** The `update` object of `session/update` params (`{ sessionId, update: { sessionUpdate, ... } }`). */
const updateOf = (params: unknown): JsonObject | undefined =>
	isRecord(params) && isRecord(params.update) ? params.update : undefined;

/** `available_commands_update`'s full command list, or null for other updates. */
export function parseAvailableCommands(params: unknown): Array<AcpCommand> | null {
	const update = updateOf(params);
	if (update?.sessionUpdate !== "available_commands_update" || !Array.isArray(update.availableCommands)) {
		return null;
	}
	return update.availableCommands.flatMap((command): Array<AcpCommand> =>
		isRecord(command) && typeof command.name === "string"
			? [
					{
						name: command.name,
						description: optionalString(command.description) ?? "",
						hint: isRecord(command.input) ? optionalString(command.input.hint) : undefined,
					},
				]
			: [],
	);
}

/** Text of a `ContentBlock`; non-text blocks (images, resources) render as nothing. */
function contentBlockText(block: unknown): string {
	return isRecord(block) && block.type === "text" ? (optionalString(block.text) ?? "") : "";
}

function parseToolContent(content: unknown): AcpToolContent | undefined {
	if (!Array.isArray(content)) {
		return undefined;
	}
	const parsed = emptyToolContent();
	for (const item of content) {
		if (!isRecord(item)) {
			continue;
		}
		if (item.type === "content") {
			const text = contentBlockText(item.content);
			if (text) {
				parsed.text.push(text);
			}
		} else if (item.type === "diff" && typeof item.path === "string" && typeof item.newText === "string") {
			parsed.diffs.push({ path: item.path, oldText: typeof item.oldText === "string" ? item.oldText : null, newText: item.newText });
		}
	}
	return parsed;
}

function parseLocations(locations: unknown): Array<AcpToolLocation> | undefined {
	if (!Array.isArray(locations)) {
		return undefined;
	}
	return locations.flatMap((location): Array<AcpToolLocation> =>
		isRecord(location) && typeof location.path === "string" && location.path.length > 0
			? [
					{
						path: location.path,
						line:
							typeof location.line === "number" && Number.isSafeInteger(location.line) && location.line > 0
								? location.line
								: undefined,
					},
				]
			: [],
	);
}

/**
 * Every structured tool identity a tool call record carries, whatever its type: ACP `name` and Claude's
 * `_meta.claudeCode.toolName`, in that order, each when present.
 * WARN: authorization must check all of them; picking one lets a conflicting other field go unseen.
 */
export function structuredToolIdentities(record: JsonObject): Array<unknown> {
	const meta = isRecord(record._meta) && isRecord(record._meta.claudeCode) ? record._meta.claudeCode : undefined;
	return [record.name, meta?.toolName].filter((identity) => identity !== undefined);
}

export function parseSessionUpdate(params: unknown): AcpSessionUpdate | null {
	const update = updateOf(params);
	switch (update?.sessionUpdate) {
		case "agent_message_chunk":
		case "agent_thought_chunk":
			return { type: update.sessionUpdate, text: contentBlockText(update.content) };
		case "tool_call":
		case "tool_call_update": {
			if (typeof update.toolCallId !== "string") {
				return null;
			}
			const toolIdentities = structuredToolIdentities(update);
			return {
				type: update.sessionUpdate,
				toolCallId: update.toolCallId,
				title: optionalString(update.title),
				toolName: toolIdentities.find((identity): identity is string => typeof identity === "string"),
				toolIdentities,
				status: oneOf(TOOL_CALL_STATUSES, update.status),
				kind: optionalString(update.kind),
				content: parseToolContent(update.content),
				locations: parseLocations(update.locations),
				rawInput: update.rawInput,
				rawOutput: update.rawOutput,
			};
		}
		case "usage_update":
			if (typeof update.used !== "number" || !Number.isFinite(update.used) || update.used < 0) {
				return null;
			}
			return {
				type: "usage_update",
				used: update.used,
				size: typeof update.size === "number" && Number.isSafeInteger(update.size) && update.size > 0 ? update.size : undefined,
			};
		default:
			return null;
	}
}

// --- session/request_permission ---------------------------------------------

const PERMISSION_KINDS = ["allow_once", "allow_always", "reject_once", "reject_always"] as const;
export type PermissionOptionKind = (typeof PERMISSION_KINDS)[number];

export interface AcpPermissionOption {
	optionId: string;
	name: string;
	kind: PermissionOptionKind;
}

export interface AcpPermissionRequest {
	/** Title of the tool call asking for permission, for display. */
	title: string;
	options: Array<AcpPermissionOption>;
}

export type AcpPermissionOutcome = { outcome: "selected"; optionId: string } | { outcome: "cancelled" };

export function parsePermissionRequest(params: unknown): AcpPermissionRequest | null {
	if (!isRecord(params) || !Array.isArray(params.options)) {
		return null;
	}
	const options: Array<AcpPermissionOption> = [];
	for (const option of params.options) {
		if (!isRecord(option) || typeof option.optionId !== "string") {
			continue;
		}
		const kind = oneOf(PERMISSION_KINDS, option.kind);
		if (!kind) {
			continue;
		}
		options.push({ optionId: option.optionId, name: optionalString(option.name) ?? option.optionId, kind });
	}
	const title = (isRecord(params.toolCall) && optionalString(params.toolCall.title)) || "tool";
	return { title, options };
}

/** Selects the first offered option of the given kinds, in preference order. */
function selectOption(request: AcpPermissionRequest, kinds: Array<PermissionOptionKind>): AcpPermissionOutcome {
	for (const kind of kinds) {
		const option = request.options.find((candidate) => candidate.kind === kind);
		if (option) {
			return { outcome: "selected", optionId: option.optionId };
		}
	}
	return { outcome: "cancelled" };
}

/** Allows once (never "always", so the agent's own permission memory stays untouched). */
export const autoApprove = (request: AcpPermissionRequest): AcpPermissionOutcome =>
	selectOption(request, ["allow_once", "allow_always"]);

/** Rejects once; used when no UI can ask the user. */
export const autoReject = (request: AcpPermissionRequest): AcpPermissionOutcome =>
	selectOption(request, ["reject_once", "reject_always"]);

// --- Responses ----------------------------------------------------------------

export interface AcpAuthMethod {
	id: string;
	name: string;
	description: string | undefined;
}

export interface AcpAgentInfo {
	/** Negotiated protocol version from the `initialize` response. */
	protocolVersion: number;
	name: string;
	version: string;
	/** Methods the client may pass to `authenticate` when the agent reports `auth_required`. */
	authMethods: Array<AcpAuthMethod>;
	capabilities: AcpAgentCapabilities;
}

export interface AcpAgentCapabilities {
	/** MCP over HTTP; stdio is supported by every agent. */
	mcpHttp: boolean;
	image: boolean;
	/** `session/new` accepts `systemPrompt` (append mode). */
	systemPrompt: boolean;
	/** `_session/steering` injects a message into the running turn. */
	steering: boolean;
}

function parseCapabilities(record: JsonObject): AcpAgentCapabilities {
	const caps = isRecord(record.agentCapabilities) ? record.agentCapabilities : {};
	const mcp = isRecord(caps.mcpCapabilities) ? caps.mcpCapabilities : {};
	const prompt = isRecord(caps.promptCapabilities) ? caps.promptCapabilities : {};
	const session = isRecord(caps.sessionCapabilities) ? caps.sessionCapabilities : {};
	const meta = isRecord(record._meta) ? record._meta : {};
	return {
		mcpHttp: mcp.http === true,
		image: prompt.image === true,
		systemPrompt: isRecord(session.systemPrompt),
		steering: isRecord(meta.steering) && meta.steering.supported === true,
	};
}

function parseAuthMethods(value: unknown): Array<AcpAuthMethod> {
	if (!Array.isArray(value)) {
		return [];
	}
	return value.flatMap((method): Array<AcpAuthMethod> =>
		isRecord(method) && typeof method.id === "string"
			? [{ id: method.id, name: optionalString(method.name) ?? method.id, description: optionalString(method.description) }]
			: [],
	);
}

export function parseInitializeResult(result: unknown): AcpAgentInfo {
	const record = isRecord(result) ? result : {};
	const info = isRecord(record.agentInfo) ? record.agentInfo : {};
	return {
		protocolVersion: typeof record.protocolVersion === "number" ? record.protocolVersion : ACP_PROTOCOL_VERSION,
		name: optionalString(info.name) ?? "unknown-agent",
		version: optionalString(info.version) ?? "0.0.0",
		authMethods: parseAuthMethods(record.authMethods),
		capabilities: parseCapabilities(record),
	};
}

// --- Session configuration (models, reasoning level) -------------------------

export interface AcpChoice {
	value: string;
	name: string;
	description: string | undefined;
}

/** A selectable session setting and how to change it. */
export interface AcpSelect {
	/**
	 * `configId` for `session/set_config_option`; null for the legacy
	 * `models` API, which uses `session/set_model`.
	 */
	configId: string | null;
	currentValue: string | undefined;
	choices: Array<AcpChoice>;
}

/** The session settings the provider maps onto Pi; both are absent when the agent offers none. */
export interface AcpSessionConfig {
	model: AcpSelect | undefined;
	/** `thought_level` config option: the agent's reasoning effort. */
	thoughtLevel: AcpSelect | undefined;
}

const emptySessionConfig = (): AcpSessionConfig => ({ model: undefined, thoughtLevel: undefined });

function parseChoice(record: JsonObject, value: string): AcpChoice {
	return { value, name: optionalString(record.name) ?? value, description: optionalString(record.description) };
}

/** Flattens a select option's `options`, which may be flat or grouped. */
function parseChoices(value: unknown): Array<AcpChoice> {
	if (!Array.isArray(value)) {
		return [];
	}
	return value.flatMap((item): Array<AcpChoice> => {
		if (!isRecord(item)) {
			return [];
		}
		if (Array.isArray(item.options)) {
			return parseChoices(item.options);
		}
		if (typeof item.value !== "string") {
			return [];
		}
		return [parseChoice(item, item.value)];
	});
}

/** The `select` config option of `category`, from a `configOptions` array. */
function findSelect(configOptions: unknown, category: string): AcpSelect | undefined {
	if (!Array.isArray(configOptions)) {
		return undefined;
	}
	const option: unknown = configOptions.find(
		(candidate) => isRecord(candidate) && candidate.category === category && candidate.type === "select",
	);
	if (!isRecord(option) || typeof option.id !== "string") {
		return undefined;
	}
	return { configId: option.id, currentValue: optionalString(option.currentValue), choices: parseChoices(option.options) };
}

/** Legacy (pre-config-options) `models: { availableModels, currentModelId }`. */
function parseLegacyModels(value: unknown): AcpSelect | undefined {
	if (!isRecord(value) || !Array.isArray(value.availableModels)) {
		return undefined;
	}
	const choices = value.availableModels.flatMap((model): Array<AcpChoice> =>
		isRecord(model) && typeof model.modelId === "string"
			? [parseChoice(model, model.modelId)]
			: [],
	);
	return { configId: null, currentValue: optionalString(value.currentModelId), choices };
}

/**
 * Reads models and reasoning level from a `session/new` or
 * `session/set_config_option` result (or a `config_option_update`).
 * `configOptions` wins over the legacy `models` field when both are present.
 */
export function parseSessionConfig(result: unknown, previous: AcpSessionConfig = emptySessionConfig()): AcpSessionConfig {
	if (!isRecord(result)) {
		return previous;
	}
	const hasConfigOptions = Array.isArray(result.configOptions);
	// A legacy model list only changes through `session/set_model`, so a
	// configOptions snapshot without a model option leaves it in place.
	const keptModel = !hasConfigOptions || previous.model?.configId === null ? previous.model : undefined;
	return {
		model: findSelect(result.configOptions, "model") ?? parseLegacyModels(result.models) ?? keptModel,
		// Mistral Vibe names the category "thinking" instead of the spec's "thought_level".
		thoughtLevel: hasConfigOptions
			? (findSelect(result.configOptions, "thought_level") ?? findSelect(result.configOptions, "thinking"))
			: previous.thoughtLevel,
	};
}

/** The session settings after a `config_option_update`, or null for other updates. */
export function parseConfigOptionUpdate(params: unknown, previous: AcpSessionConfig): AcpSessionConfig | null {
	const update = updateOf(params);
	return update?.sessionUpdate === "config_option_update" ? parseSessionConfig(update, previous) : null;
}

/** What `session/new` answered: the new session's id and the settings it started with. */
export interface NewSession {
	sessionId: string;
	config: AcpSessionConfig;
}

export function parseNewSessionResult(result: unknown): NewSession {
	if (!isRecord(result) || typeof result.sessionId !== "string" || result.sessionId.length === 0) {
		throw new Error("session/new did not return a sessionId");
	}
	return { sessionId: result.sessionId, config: parseSessionConfig(result) };
}

const STOP_REASONS = ["end_turn", "max_tokens", "max_turn_requests", "refusal", "cancelled"] as const;
export type AcpStopReason = (typeof STOP_REASONS)[number];

/** Unknown or missing reasons count as `end_turn`. */
export function parseStopReason(result: unknown): AcpStopReason {
	return oneOf(STOP_REASONS, isRecord(result) ? result.stopReason : undefined) ?? "end_turn";
}

/** Token counts of a turn, from the (unstable) `usage` of a `session/prompt` result. */
export interface AcpUsage {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
}

/** A token count as the agent reported it when positive and finite, else 0. */
const tokenCount = (value: unknown): number => (typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0);

export function parsePromptUsage(result: unknown): AcpUsage | undefined {
	const usage = isRecord(result) && isRecord(result.usage) ? result.usage : undefined;
	if (!usage) {
		return undefined;
	}
	return {
		input: tokenCount(usage.inputTokens),
		output: tokenCount(usage.outputTokens),
		cacheRead: tokenCount(usage.cachedReadTokens),
		cacheWrite: tokenCount(usage.cachedWriteTokens),
	};
}

/**
 * `_session/steering` result: whether the agent took the message, into the running turn (`injected`)
 * or by starting a turn with it (`startedNewTurn`).
 * WHY: any other answer takes the fallback, since a steer wrongly counted as delivered is lost while
 * one sent again is merely repeated.
 */
export function parseSteerOutcome(result: unknown): "steered" | "promptRequired" {
	const taken = isRecord(result) && (result.outcome === "injected" || result.outcome === "startedNewTurn");
	return taken ? "steered" : "promptRequired";
}
