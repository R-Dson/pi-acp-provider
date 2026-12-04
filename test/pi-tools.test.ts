import test from 'node:test';
import type { TestContext } from 'node:test';
import assert from "node:assert/strict";
import { getEventListeners } from "node:events";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { normalizeContext } from "@earendil-works/pi-ai/utils/transcript";
import type { AssistantMessage, AssistantMessageEvent, Message, Tool } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { piToolRef } from "../src/provider.ts";
import type { AcpProviderHandle, AcpProviderOptions } from "../src/provider.ts";
import type { AcpAgentConfig } from "../src/config.ts";
import { toToolResult } from "../src/native-tools.ts";
import { PiMcpServer, flattenRootCombinators, toMcpTool } from "../src/mcp-server.ts";
import { LiveTurn, createTurnStore } from "../src/live-turn.ts";
import type { MessageWriter } from "../src/message-writer.ts";
import { PendingSteers } from "../src/session-sync.ts";
import { createPiToolBridge } from "../src/pi-tool-bridge.ts";
import type { AcpClient, SessionInstance } from "../src/acp-client.ts";
import type { AcpAgentInfo } from "../src/acp.ts";
import { request as httpRequest } from 'node:http';
import type { IncomingMessage } from 'node:http';
import { once } from "node:events";
import { connect } from "node:net";
import { createInterface } from "node:readline";
import { collect, createProviderFactory, fakeAgent, firstModel as model, messageText as textOf, sleep, until, within } from "./helpers.ts";

const agent = (overrides: Partial<AcpAgentConfig> = {}): AcpAgentConfig => fakeAgent({ piTools: "both", ...overrides });
const makeProvider = createProviderFactory(true);

const echoTool: Tool = {
	name: "echo",
	description: "Echoes text",
	parameters: Type.Object({ text: Type.String() }),
};

let clock = Date.now();
const user = (text: string): Message => ({ role: "user", content: [{ type: "text", text }], timestamp: ++clock });

/** One provider call with Pi's `tools` (default: echo); returns the final event, which must be `done`. */
async function step(handle: AcpProviderHandle, messages: Array<Message>, systemPrompt?: string, options: Record<string, unknown> & { tools?: Array<Tool> } = {}) {
	const { tools = [echoTool], ...streamOptions } = options;
	const context = normalizeContext({ ...(systemPrompt && { systemPrompt }), tools, messages });
	const last = (await collect(handle.provider.streamSimple(model(handle), context, streamOptions))).at(-1);
	assert.ok(last?.type === "done", `expected done, got ${JSON.stringify(last)}`);
	return last.message;
}

/** Answers every tool call of `message` the way Pi would: echo runs, acp_tool waits on the agent. */
async function answerTools(handle: AcpProviderHandle, message: AssistantMessage): Promise<Array<Message>> {
	const results: Array<Message> = [];
	for (const block of message.content) {
		if (block.type !== "toolCall") {
			continue;
		}
		const content =
			block.name === "echo"
				? [{ type: "text" as const, text: `echoed ${(block.arguments as { text: string }).text}` }]
				: toToolResult(await handle.awaitTool(block.id, undefined, () => {})).content;
		results.push({ role: "toolResult", toolCallId: block.id, toolName: block.name, content, isError: false, timestamp: ++clock });
	}
	return results;
}

for (const transport of ["stdio", "http"] as const) {
	void test(`a Pi tool called over ${transport} MCP runs as a Pi tool call and its result reaches the agent`, async () => {
		const handle = makeProvider([agent({ mcpTransport: transport, env: transport === "http" ? { FAKE_MCP_HTTP: "1" } : {} })]);
		const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
		const first = await step(handle, messages);
		assert.equal(first.stopReason, "toolUse");
		const calls = first.content.filter((block) => block.type === "toolCall");
		assert.equal(calls.length, 1, "the agent's own report of the MCP call is not mirrored as acp_tool");
		assert.equal(calls[0]?.type === "toolCall" && calls[0].name, "echo");
		assert.deepEqual(calls[0]?.type === "toolCall" && calls[0].arguments, { text: "hi" });
		messages.push(first, ...(await answerTools(handle, first)));
		const last = await step(handle, messages);
		assert.equal(last.stopReason, "stop");
		assert.match(textOf(last), /TOOLS<<<echo>>> RESULT<<<echoed hi>>>/);
	});
}

/**
 * Runs `body` with TMPDIR at `dir`, where Pi's MCP server makes its stdio socket directory.
 * WARN: POSIX only; `os.tmpdir()` ignores TMPDIR on Windows, and the MCP server uses a named pipe there.
 */
async function withTmpdir<T>(dir: string, body: () => Promise<T>): Promise<T> {
	const saved = process.env.TMPDIR;
	process.env.TMPDIR = dir;
	try {
		return await body();
	} finally {
		if (saved === undefined) {
			delete process.env.TMPDIR;
		} else {
			process.env.TMPDIR = saved;
		}
	}
}

for (const [knob, label, call] of [
	// The cancellation must have reached the provider, which rejects the call; not a call left pending.
	["FAKE_MCP_CANCEL", "cancelled its MCP call", /CALL<<<The tool call was cancelled\.>>>/],
	["FAKE_MCP_GIVEUP", "ended the turn without waiting", /CALL<<<error:gave up>>>/],
] as const) {
	void test(`a Pi tool result after the agent ${label} ends the turn with the agent's text`, async () => {
		const handle = makeProvider([agent({ env: { [knob]: "1" } })]);
		const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
		let wentOn = false;
		const onProviderStreamEvent = (params: unknown): void => {
			if (JSON.stringify(params).includes("AGENT-WENT-ON")) {
				wentOn = true;
			}
		};
		const first = await step(handle, messages, undefined, { onProviderStreamEvent });
		assert.equal(first.stopReason, "toolUse");
		// Pi is still running the tool when the agent stops waiting for it and goes on.
		await until(() => wentOn, "the agent to stop waiting for the Pi tool call");
		messages.push(first, ...(await answerTools(handle, first)));
		const last = await step(handle, messages);
		assert.equal(last.stopReason, "stop");
		assert.match(textOf(last), /AGENT-WENT-ON/);
		assert.match(textOf(last), call);
	});
}

/** An MCP `tools/call` the server started: its abort controller, and the promise of its JSON-RPC reply. */
interface SpiedCall {
	controller: AbortController;
	reply: Promise<object | null>;
}

/** WHY: the lint allows `instanceof` of error classes only, so the turn is recognised by its constructor. */
const isLiveTurn = (value: unknown): value is LiveTurn => value !== null && value !== undefined && value.constructor === LiveTurn;

/**
 * Spies on what the provider keeps private: every LiveTurn it registers, and every MCP `tools/call` its
 * server starts. The mocks are restored when `t` ends.
 */
function spyOnMcpCalls(t: TestContext): { turns: Array<LiveTurn>; calls: Array<SpiedCall> } {
	const turns: Array<LiveTurn> = [];
	const calls: Array<SpiedCall> = [];
	const set = Map.prototype.set;
	// WHY: `lives.set` is the only place a LiveTurn is stored, and no handle exposes it.
	t.mock.method(Map.prototype, "set", function (this: Map<unknown, unknown>, key: unknown, value: unknown) {
		if (isLiveTurn(value) && !turns.includes(value)) {
			turns.push(value);
		}
		return set.call(this, key, value);
	});
	type Dispatch = (...args: Array<unknown>) => Promise<object | null>;
	const server = PiMcpServer.prototype as unknown as { dispatch: Dispatch };
	const dispatch = server.dispatch;
	// WHY: `dispatch` adds a call's controller to the connection's `inflight` map (its second argument) under the request id before its first await.
	t.mock.method(server, "dispatch", function (this: unknown, ...args: Array<unknown>) {
		const reply = dispatch.apply(this, args);
		const message = args[0] as { method?: unknown; id?: unknown };
		const controller = (args[1] as { inflight: Map<unknown, AbortController> }).inflight.get(message.id);
		if (message.method === "tools/call" && controller) {
			calls.push({ controller, reply });
		}
		return reply;
	});
	return { turns, calls };
}

/** The reply the provider's MCP server gives `call`; fails when it has not settled within `ms`. */
async function settledReply(call: SpiedCall | undefined, ms = 2000): Promise<unknown> {
	assert.ok(call, "the agent made an MCP call");
	let timer: NodeJS.Timeout | undefined;
	const timeout = new Promise<never>((_, reject) => {
		timer = setTimeout(() => reject(new Error(`the provider's MCP dispatch did not settle within ${ms}ms`)), ms);
	});
	try {
		return await Promise.race([call.reply, timeout]);
	} finally {
		clearTimeout(timer);
	}
}

/** WARN: `cancelled` holds only when the abort wins; an ending turn may answer the call first instead. */
function assertCallsSettled(turns: ReadonlyArray<LiveTurn>, calls: ReadonlyArray<SpiedCall>, cancelled: boolean): void {
	assert.equal(calls.length, 1, "the agent made one MCP call");
	for (const turn of turns) {
		assert.equal(turn.pendingPiCalls, 0, "no Pi tool call is left waiting");
	}
	for (const { controller } of calls) {
		if (cancelled) {
			assert.ok(controller.signal.aborted, "the MCP call was cancelled");
		}
		assert.equal(getEventListeners(controller.signal, "abort").length, 0, "no abort listener is left on the MCP call");
	}
}

for (const transport of ["stdio", "http"] as const) {
	void test(`an MCP ${transport} disconnect while Pi runs the tool settles the call, and Pi's late result is ignored`, async (t) => {
		const { turns, calls } = spyOnMcpCalls(t);
		const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
		t.after(() => rmSync(gateDir, { recursive: true, force: true }));
		const env: Record<string, string> = { FAKE_MCP_DISCONNECT: "1", FAKE_GATE_DIR: gateDir, ...(transport === "http" && { FAKE_MCP_HTTP: "1" }) };
		const handle = makeProvider([agent({ mcpTransport: transport, env })]);
		const controller = new AbortController();
		const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
		const first = await step(handle, messages, undefined, { signal: controller.signal });
		assert.equal(first.stopReason, "toolUse");
		assert.equal(turns.length, 1);
		assert.equal(turns[0]?.pendingPiCalls, 1, "Pi runs the call");
		assert.equal(calls.length, 1, "the server dispatched the agent's MCP call");
		// The agent disconnects only now, while Pi runs the tool, and holds its turn open until released.
		writeFileSync(join(gateDir, "disconnect"), "");
		assert.deepEqual(
			await settledReply(calls[0]),
			{ jsonrpc: "2.0", id: 3, result: { content: [{ type: "text", text: "The tool call was cancelled." }], isError: true } },
			"the provider rejects the call it no longer runs for anyone",
		);
		assert.equal(turns[0]?.hasEnded, false, "the turn is still running, so the disconnect alone settled the call");
		assertCallsSettled(turns, calls, true);
		writeFileSync(join(gateDir, "release"), "");
		messages.push(first, ...(await answerTools(handle, first)));
		const last = await step(handle, messages, undefined, { signal: controller.signal });
		assert.equal(last.stopReason, "stop");
		assert.doesNotMatch(textOf(last), /STILL-PENDING|GATE-TIMEOUT/);
		assert.match(textOf(last), /^DISCONNECTED CALL<<<error:[^>]+>>>$/);
		assertCallsSettled(turns, calls, true);
		assert.equal(getEventListeners(controller.signal, "abort").length, 0, "no abort listener is left on Pi's signal");
	});

	void test(`a session revoked while Pi runs a tool over ${transport} settles the MCP call, and the next prompt runs`, async (t) => {
		const { turns, calls } = spyOnMcpCalls(t);
		const handle = makeProvider([agent({ mcpTransport: transport, env: transport === "http" ? { FAKE_MCP_HTTP: "1" } : {} })]);
		const controller = new AbortController();
		const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
		const first = await step(handle, messages, undefined, { signal: controller.signal });
		assert.equal(first.stopReason, "toolUse");
		assert.equal(turns[0]?.pendingPiCalls, 1);
		// A new working directory ends the session, which revokes its MCP nonce.
		handle.resetSession(join(tmpdir(), "pi-acp-revoked"));
		await settledReply(calls[0]);
		for (let waited = 0; turns[0]?.hasEnded === false && waited < 2000; waited += 10) {
			await sleep(10);
		}
		assert.equal(turns[0]?.hasEnded, true, "the revoked session's turn ended");
		assertCallsSettled(turns, calls, false);
		assert.equal(getEventListeners(controller.signal, "abort").length, 0, "no abort listener is left on Pi's signal");
		messages.push(first, ...(await answerTools(handle, first)), user("ECHO CALLREPORT after"));
		const next = textOf(await step(handle, messages));
		assert.match(next, /^ECHO\[sess-2\]<<<[\s\S]*ECHO CALLREPORT after>>> /);
		assert.match(next, /CANCELLEDCALL<<<(The turn ended before Pi ran this tool\.|The tool call was cancelled\.|error:connection closed)>>>$/, "the agent's MCP call got an answer");
	});
}

void test("a loadout change mid-session sends tools/list_changed over stdio and tools/list serves the new set", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("WATCHTOOLS one")];
	const first = await step(handle, messages, undefined, { tools: [echoTool] });
	assert.equal(textOf(first), "LISTCHANGED<<<>>> TOOLS<<<echo>>>");
	messages.push(first, user("WATCHTOOLS two"));
	const second = await step(handle, messages, undefined, { tools: [echoTool, shoutTool] });
	assert.equal(textOf(second), "LISTCHANGED<<<notifications/tools/list_changed>>> TOOLS<<<echo,shout>>>");
});

/** Streams `messages` and aborts on the first thinking delta; returns the aborted message. */
async function abortedStep(handle: AcpProviderHandle, messages: Array<Message>): Promise<AssistantMessage> {
	const controller = new AbortController();
	const context = normalizeContext({ tools: [echoTool], messages });
	let last: AssistantMessageEvent | undefined;
	for await (const event of handle.provider.streamSimple(model(handle), context, { signal: controller.signal })) {
		last = event;
		if (event.type === "thinking_delta") {
			controller.abort();
		}
	}
	assert.ok(last?.type === "error" && last.reason === "aborted", `expected aborted, got ${JSON.stringify(last)}`);
	return last.error;
}

void test("aborting Pi's run while it runs a Pi tool call aborts the ACP turn and answers the MCP request with an error", async () => {
	const handle = makeProvider([agent()]);
	const controller = new AbortController();
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages, undefined, { signal: controller.signal });
	assert.equal(first.stopReason, "toolUse");
	const call = first.content.find((block) => block.type === "toolCall");
	assert.ok(call?.type === "toolCall");
	controller.abort();
	const aborted = { role: "toolResult", toolCallId: call.id, toolName: call.name, content: [{ type: "text", text: "Operation aborted" }], isError: true, timestamp: ++clock } as Message;
	messages.push(first, aborted, user("ECHO CALLREPORT after"));
	const next = textOf(await step(handle, messages));
	assert.match(next, /^ECHO\[sess-1\]<<<ECHO CALLREPORT after>>> CANCELLEDCALL<<<The turn ended before Pi ran this tool\.>>>$/);
});

void test("a turn spanning several Pi messages leaves no abort listener on Pi's signal once it ends", async () => {
	const handle = makeProvider([agent()]);
	const controller = new AbortController();
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages, undefined, { signal: controller.signal });
	assert.equal(first.stopReason, "toolUse");
	messages.push(first, ...(await answerTools(handle, first)));
	assert.equal((await step(handle, messages, undefined, { signal: controller.signal })).stopReason, "stop");
	assert.equal(getEventListeners(controller.signal, "abort").length, 0);
});

void test("a cancelled prompt's late updates, permission requests and MCP calls stay out of the next turn", async () => {
	const asked: Array<string> = [];
	const handle = makeProvider([agent({ env: { FAKE_CANCEL_LAG: "200" } })], {
		permissionPolicy: async (request) => {
			asked.push(request.title);
			return { outcome: "selected", optionId: "allow" };
		},
	});
	const messages: Array<Message> = [user("SLOW work")];
	messages.push(await abortedStep(handle, messages), user("ECHO next"));
	const next = await step(handle, messages);
	assert.equal(next.stopReason, "stop");
	const text = textOf(next);
	assert.doesNotMatch(text, /LATE-CHUNK/);
	assert.match(text, /LAG<<<permission=cancelled;mcp=rejected>>>/);
	assert.deepEqual(asked, []);
	assert.deepEqual((await handle.commands("fake")).map((command) => command.name), ["context", "session"]);
});

for (const transport of ["stdio", "http"] as const) {
	void test(`a session whose cancel never drains is replaced and its later ${transport} MCP, permission and update traffic is refused`, async () => {
		const asked: Array<string> = [];
		const handle = makeProvider(
			[agent({ mcpTransport: transport, env: { FAKE_IGNORE_CANCEL: "1", ...(transport === "http" && { FAKE_MCP_HTTP: "1" }) } })],
			{
				cancelGraceMs: 500,
				permissionPolicy: async (request) => {
					asked.push(request.title);
					return { outcome: "selected", optionId: "allow" };
				},
			},
		);
		const messages: Array<Message> = [user("SLOW work")];
		messages.push(await abortedStep(handle, messages), user("ECHO next"));
		const next = await step(handle, messages);
		assert.equal(next.stopReason, "stop");
		const text = textOf(next);
		assert.match(text, /^ECHO\[sess-2\]/, "the next prompt runs on a new session");
		assert.match(text, /<conversation-history>[\s\S]*SLOW work[\s\S]*<\/conversation-history>/, "the new session is re-seeded");
		assert.doesNotMatch(text, /STALE-CHUNK/);
		assert.match(text, /STALE<<<permission=cancelled;mcp=rejected>>>/);
		assert.deepEqual(asked, []);
	});
}

/** A provider whose permission policy records each request's title and allows it. */
function recordingProvider(
	env: Record<string, string>,
	asked: Array<string>,
	overrides: Partial<AcpAgentConfig> = {},
	extra: Omit<AcpProviderOptions, "config" | "permissionPolicy"> = {},
) {
	return makeProvider([agent({ env, ...overrides })], {
		...extra,
		permissionPolicy: async (request) => {
			asked.push(request.title);
			return { outcome: "selected", optionId: "allow" };
		},
	});
}

/** Runs one MCPCALL turn that asks permission for its echo call; returns the final reply text. */
async function askedEchoTurn(handle: AcpProviderHandle, tools?: Array<Tool>): Promise<string> {
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"} ASKPERM')];
	const first = await step(handle, messages, undefined, tools ? { tools } : {});
	assert.equal(first.stopReason, "toolUse");
	messages.push(first, ...(await answerTools(handle, first)));
	return textOf(await step(handle, messages, undefined, tools ? { tools } : {}));
}

const shoutTool: Tool = { name: "shout", description: "Shouts text", parameters: Type.Object({ text: Type.String() }) };

void test("a permission request naming one served Pi tool for a call reported as another goes to the policy", async () => {
	const asked: Array<string> = [];
	const handle = recordingProvider({ FAKE_MCP_NAME: "mcp__pi__echo", FAKE_PERMISSION_NAME: "mcp__pi__shout" }, asked);
	const text = await askedEchoTurn(handle, [echoTool, shoutTool]);
	assert.match(text, /PERM<<<allow>>> TOOLS<<<echo,shout>>> RESULT<<<echoed hi>>>/);
	assert.deepEqual(asked, ["mcp__pi__echo"]);
});

void test("a structurally named Pi tool call shown as a native row is approved without the policy", async () => {
	const asked: Array<string> = [];
	const handle = recordingProvider({ FAKE_MCP_TITLE: "Run something", FAKE_PERMISSION_NAME: "mcp__pi__echo" }, asked, {}, { nativeTools: () => true });
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"} ASKPERM')];
	const names: Array<string> = [];
	for (let index = 0; index < 5; index++) {
		const message = await step(handle, messages);
		names.push(...message.content.flatMap((block) => (block.type === "toolCall" ? [block.name] : [])));
		messages.push(message);
		if (message.stopReason !== "toolUse") {
			assert.match(textOf(message), /PERM<<<allow>>> TOOLS<<<echo>>> RESULT<<<echoed hi>>>/);
			assert.deepEqual(names, ["acp_tool", "echo"], "the ordinary title made the report a native row");
			assert.deepEqual(asked, []);
			return;
		}
		messages.push(...(await answerTools(handle, message)));
	}
	assert.fail("the turn did not end");
});

for (const [label, env] of [
	["the permission request's structured name", { FAKE_PERMISSION_NAME: "mcp__pi__echo" }],
	["the structured name the tool call was reported with", { FAKE_MCP_NAME: "mcp__pi__echo", FAKE_PERMISSION_TITLE: "Echo" }],
	["both structured fields of the request, agreeing", { FAKE_PERMISSION_NAME: "mcp__pi__echo", FAKE_PERMISSION_META_NAME: "mcp__pi__echo" }],
] as const) {
	void test(`a live Pi tool call named by ${label} is approved without the policy`, async () => {
		const asked: Array<string> = [];
		const text = await askedEchoTurn(recordingProvider(env, asked));
		assert.match(text, /PERM<<<allow>>> TOOLS<<<echo>>> RESULT<<<echoed hi>>>/);
		assert.deepEqual(asked, []);
	});
}

for (const [label, env, title] of [
	["titled only", {}, "mcp__pi__echo"],
	["named for a tool Pi does not serve", { FAKE_PERMISSION_NAME: "mcp__pi__rm" }, "mcp__pi__echo"],
	["named unlike its tool call", { FAKE_MCP_NAME: "mcp__pi__echo", FAKE_PERMISSION_NAME: "Bash" }, "mcp__pi__echo"],
	["whose ACP name and Claude tool name disagree", { FAKE_PERMISSION_NAME: "mcp__pi__echo", FAKE_PERMISSION_META_NAME: "Bash" }, "mcp__pi__echo"],
	["whose call was reported with disagreeing ACP and Claude tool names", { FAKE_MCP_NAME: "mcp__pi__echo", FAKE_MCP_META_NAME: "Bash" }, "mcp__pi__echo"],
] as const) {
	void test(`a permission request for a Pi tool call ${label} goes to the policy`, async () => {
		const asked: Array<string> = [];
		const text = await askedEchoTurn(recordingProvider(env, asked));
		assert.match(text, /PERM<<<allow>>> TOOLS<<<echo>>> RESULT<<<echoed hi>>>/);
		assert.deepEqual(asked, [title]);
	});
}

void test("a pending call whose waiting row Pi's handoff of another call ended is still approved by its structured name", async () => {
	const asked: Array<string> = [];
	const handle = recordingProvider({ FAKE_PERMISSION_NAME: "mcp__pi__echo" }, asked, {}, { nativeTools: () => true });
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"} OVERLAP')];
	const rows: Array<string> = [];
	for (let index = 0; index < 5; index++) {
		const message = await step(handle, messages);
		messages.push(message);
		if (message.stopReason !== "toolUse") {
			assert.match(textOf(message), /OVERLAPPERM<<<allow>>> TOOLS<<<echo>>> RESULT<<<echoed hi>>>/);
			assert.equal(rows.length, 1, "the handoff ended r1's row, so Pi could run the call");
			assert.doesNotMatch(rows[0] ?? "", /Handed to Pi/, "r1 names no Pi tool, so its matching input does not make it the call's report");
			assert.deepEqual(asked, []);
			return;
		}
		const results = await answerTools(handle, message);
		for (const result of results) {
			if (result.role === "toolResult" && result.toolName === "acp_tool") {
				rows.push(JSON.stringify(result.content));
			}
		}
		messages.push(...results);
	}
	assert.fail("the turn did not end");
});

void test("an agent's report of a Pi tool call titled with its bare name and the call's arguments is taken for that call", async () => {
	const handle = makeProvider([agent({ env: { FAKE_MCP_TITLE: "echo" } })], { nativeTools: () => true });
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const rows: Array<ReturnType<typeof toToolResult>> = [];
	for (let index = 0; index < 5; index++) {
		const message = await step(handle, messages);
		messages.push(message);
		if (message.stopReason !== "toolUse") {
			assert.match(textOf(message), /RESULT<<<echoed hi>>>/);
			assert.equal(rows.length, 1, "the report was shown once");
			assert.match(rows[0]?.content[0]?.text ?? "", /Handed to Pi as echo/);
			assert.equal(rows[0]?.details.handedOff, undefined, "the report is not left as a call still running");
			return;
		}
		for (const block of message.content) {
			if (block.type !== "toolCall") {
				continue;
			}
			if (block.name === "acp_tool") {
				const row = toToolResult(await handle.awaitTool(block.id, undefined, () => {}));
				rows.push(row);
				messages.push({ role: "toolResult", toolCallId: block.id, toolName: block.name, content: row.content, isError: false, timestamp: ++clock });
			} else {
				messages.push({ role: "toolResult", toolCallId: block.id, toolName: block.name, content: [{ type: "text", text: "echoed hi" }], isError: false, timestamp: ++clock });
			}
		}
	}
	assert.fail("the turn did not end");
});

void test("an unrelated native row with {} input is not taken for a Pi tool call with {} arguments", async () => {
	const handle = makeProvider([agent()], { nativeTools: () => true });
	const messages: Array<Message> = [user("MCPCALL:echo:{} OVERLAP")];
	const rows: Array<string> = [];
	for (let index = 0; index < 5; index++) {
		const message = await step(handle, messages);
		messages.push(message);
		if (message.stopReason !== "toolUse") {
			assert.match(textOf(message), /TOOLS<<<echo>>> RESULT<<<echoed undefined>>>/);
			assert.equal(rows.length, 1, "r1 stays its own native row");
			assert.doesNotMatch(rows[0] ?? "", /Handed to Pi/);
			return;
		}
		const results = await answerTools(handle, message);
		for (const result of results) {
			if (result.role === "toolResult" && result.toolName === "acp_tool") {
				rows.push(JSON.stringify(result.content));
			}
		}
		messages.push(...results);
	}
	assert.fail("the turn did not end");
});

void test("a native row ended early so Pi can run its tool call says the agent was still running it", async () => {
	const handle = makeProvider([agent()], { nativeTools: () => true });
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"} OVERLAP')];
	const rows: Array<ReturnType<typeof toToolResult>> = [];
	for (let index = 0; index < 5; index++) {
		const message = await step(handle, messages);
		messages.push(message);
		if (message.stopReason !== "toolUse") {
			assert.match(textOf(message), /RESULT<<<echoed hi>>>/);
			assert.equal(rows.length, 1);
			assert.equal(rows[0]?.details.status, "pending");
			assert.equal(rows[0]?.details.handedOff, true);
			assert.match(rows[0]?.content[0]?.text ?? "", /still running this tool call when Pi took over/);
			assert.equal(rows[0]?.isError, undefined);
			return;
		}
		for (const block of message.content) {
			if (block.type !== "toolCall") {
				continue;
			}
			if (block.name === "acp_tool") {
				const row = toToolResult(await handle.awaitTool(block.id, undefined, () => {}));
				rows.push(row);
				messages.push({ role: "toolResult", toolCallId: block.id, toolName: block.name, content: row.content, isError: false, timestamp: ++clock });
			} else {
				messages.push({ role: "toolResult", toolCallId: block.id, toolName: block.name, content: [{ type: "text", text: "echoed hi" }], isError: false, timestamp: ++clock });
			}
		}
	}
	assert.fail("the turn did not end");
});

void test("a Pi-looking permission request without a reported, pending tool call goes to the policy", async () => {
	const asked: Array<string> = [];
	const handle = recordingProvider({ FAKE_PERMISSION_TITLE: "Read pi/notes.md", FAKE_PERMISSION_NAME: "mcp__pi__echo" }, asked, { piTools: "both" });
	const message = await step(handle, [user("PERMISSION")]);
	assert.match(textOf(message), /\[approved=allow\]/);
	assert.deepEqual(asked, ["Read pi/notes.md"]);
});

void test("a Pi-named permission request on a session without Pi's MCP server goes to the policy", { skip: process.platform === "win32" }, async () => {
	const asked: Array<string> = [];
	const handle = recordingProvider({ FAKE_PERMISSION_NAME: "mcp__pi__echo" }, asked);
	const message = await withTmpdir(join(tmpdir(), `missing-${process.pid}`), () => step(handle, [user('MCPCALL:echo:{"text":"hi"} ASKPERM')]));
	assert.match(textOf(message), /NO-MCP-SERVER/);
	assert.deepEqual(asked, ["mcp__pi__echo"]);
});

void test("a Pi-named permission request from an isolated request is rejected without asking the policy", async () => {
	const asked: Array<string> = [];
	const handle = recordingProvider({ FAKE_PERMISSION_NAME: "mcp__pi__echo" }, asked);
	const message = await step(handle, [user("PERMISSION summarize")], undefined, { cacheRetention: "none" });
	assert.match(textOf(message), /\[approved=deny\]/);
	assert.deepEqual(asked, []);
});

void test("an unrecognized report of a Pi tool call that Pi mirrors does not block the call", async () => {
	const handle = makeProvider([agent({ env: { FAKE_MCP_TITLE: "Run something" } })], { nativeTools: () => true });
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const names: Array<string> = [];
	for (let index = 0; index < 5; index++) {
		const message = await step(handle, messages);
		names.push(...message.content.flatMap((block) => (block.type === "toolCall" ? [block.name] : [])));
		messages.push(message);
		if (message.stopReason !== "toolUse") {
			assert.match(textOf(message), /RESULT<<<echoed hi>>>/);
			assert.deepEqual(names, ["acp_tool", "echo"]);
			return;
		}
		messages.push(...(await answerTools(handle, message)));
	}
	assert.fail("the turn did not end");
});

void test("pi tools off: no MCP server is offered", async () => {
	const handle = makeProvider([agent({ piTools: "off" })]);
	const message = await step(handle, [user("SESSIONINFO")]);
	assert.deepEqual(JSON.parse(textOf(message)).mcpServers, []);
});

void test("pi mode merges the agent's tool switch into the session meta; both mode does not", async () => {
	const off = { vendor: { tools: [] } };
	const piOnly = makeProvider([agent({ piTools: "pi", ownToolsOffMeta: off, sessionMeta: { vendor: { allowed: ["mcp__pi"] } } })]);
	const piInfo = JSON.parse(textOf(await step(piOnly, [user("SESSIONINFO")])));
	assert.deepEqual(piInfo._meta, { vendor: { allowed: ["mcp__pi"], tools: [] } });
	const both = makeProvider([agent({ id: "both", ownToolsOffMeta: off })]);
	const bothInfo = JSON.parse(textOf(await step(both, [user("SESSIONINFO")])));
	assert.equal(bothInfo._meta, undefined);
});

const missingTmpdir = () => join(tmpdir(), `pi-acp-missing-${process.pid}`);

void test("a Pi-tools-only agent ends the turn when Pi's MCP server cannot start, and the next turn retries it", { skip: process.platform === "win32" }, async () => {
	const off = { vendor: { tools: [] } };
	const handle = makeProvider([agent({ piTools: "pi", ownToolsOffMeta: off })]);
	const context = normalizeContext({ tools: [echoTool], messages: [user("SESSIONINFO")] });
	const failed = await withTmpdir(missingTmpdir(), () => collect(handle.provider.streamSimple(model(handle), context)));
	const last = failed.at(-1);
	assert.ok(last?.type === "error" && last.reason === "error", `expected an error, got ${JSON.stringify(last)}`);
	assert.match(last.error.errorMessage ?? "", /Pi's tool server \(MCP server "pi"\) failed to start/);
	assert.match(last.error.errorMessage ?? "", /instead of using its built-in tools/);
	const info = JSON.parse(textOf(await step(handle, [user("SESSIONINFO")])));
	assert.equal(info.mcpServers[0]?.name, "pi");
	assert.deepEqual(info._meta, off);
});

void test("a used session opened while Pi's MCP server was down is replaced, with Pi's tools and a seed, once it is up", { skip: process.platform === "win32" }, async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("SESSIONINFO")];
	const down = await withTmpdir(missingTmpdir(), () => step(handle, messages));
	assert.deepEqual(JSON.parse(textOf(down)).mcpServers, [], "a piTools: both agent goes on without Pi's tools");
	messages.push(down, user("ECHO two"));
	const echo = await step(handle, messages);
	assert.match(textOf(echo), /^ECHO\[sess-2\]/, "the next turn runs on a new session");
	assert.match(textOf(echo), /<conversation-history>[\s\S]*SESSIONINFO[\s\S]*<\/conversation-history>/, "the new session is seeded");
	messages.push(echo, user("SESSIONINFO"));
	const info = JSON.parse(textOf(await step(handle, messages)));
	assert.equal(info.mcpServers[0]?.name, "pi", "the new session has Pi's MCP server");
});

void test("another agent's session with the same id does not vouch for a session opened without Pi's tools", { skip: process.platform === "win32" }, async () => {
	const handle = makeProvider([agent(), agent({ id: "other", name: "Other agent" })]);
	const run = async (agentId: string, messages: Array<Message>) => {
		const target = handle.provider.getModels().find((candidate) => candidate.id === agentId);
		assert.ok(target);
		const last = (await collect(handle.provider.streamSimple(target, normalizeContext({ tools: [echoTool], messages })))).at(-1);
		assert.ok(last?.type === "done", `expected done, got ${JSON.stringify(last)}`);
		return last.message;
	};
	// WHY: one shared first message keeps the sync state the two same-named sessions share from looking diverged.
	const first = user("SESSIONINFO");
	const down = await withTmpdir(missingTmpdir(), () => run("fake", [first]));
	assert.deepEqual(JSON.parse(textOf(down)).mcpServers, []);
	const other = JSON.parse(textOf(await run("other", [first])));
	assert.equal(other.mcpServers[0]?.name, "pi", "the other agent's own sess-1 has Pi's tools");
	const again = await run("fake", [first, down, user("SESSIONINFO")]);
	assert.equal(JSON.parse(textOf(again)).mcpServers[0]?.name, "pi", "the first agent left its unwired sess-1");
});

void test("http transport falls back to stdio when the agent does not advertise it", async () => {
	const handle = makeProvider([agent({ mcpTransport: "http" })]);
	const info = JSON.parse(textOf(await step(handle, [user("SESSIONINFO")])));
	assert.equal(info.mcpServers[0].type, undefined);
	assert.equal(info.mcpServers[0].name, "pi");
});

void test("prompt mode: the system prompt goes in front of the first prompt only", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one")];
	const first = await step(handle, messages, "SYSTEM-RULES");
	assert.match(textOf(first), /<system-instructions>[\s\S]*SYSTEM-RULES[\s\S]*<\/system-instructions>ECHO one/);
	messages.push(first, user("ECHO two"));
	const second = await step(handle, messages, "SYSTEM-RULES");
	assert.doesNotMatch(textOf(second), /system-instructions/);
	messages.push(second, user("ECHO three"));
	const third = await step(handle, messages, "NEW-RULES");
	assert.match(textOf(third), /updated its instructions[\s\S]*NEW-RULES/);
});

void test("session mode: the system prompt goes on session/new when the agent supports it", async () => {
	const handle = makeProvider([agent({ systemPrompt: "session", env: { FAKE_SYSPROMPT: "1" } })]);
	const messages: Array<Message> = [user("SESSIONINFO")];
	const info = JSON.parse(textOf(await step(handle, messages, "SYSTEM-RULES")));
	assert.deepEqual(info.systemPrompt, { mode: "append", content: [{ type: "text", text: "SYSTEM-RULES" }] });
	const echo = await step(handle, [...messages, user("ECHO x")], "SYSTEM-RULES");
	assert.doesNotMatch(textOf(echo), /system-instructions/);
});

void test("session mode falls back to the prompt when the agent does not advertise it", async () => {
	const handle = makeProvider([agent({ systemPrompt: "session" })]);
	assert.match(textOf(await step(handle, [user("ECHO x")], "SYSTEM-RULES")), /<system-instructions>/);
});

void test("every queued user message is sent, in order", async () => {
	const handle = makeProvider([agent()]);
	const message = await step(handle, [user("ECHO first"), user("second"), user("third")]);
	assert.match(textOf(message), /ECHO first\s*second\s*third>>>/);
});

void test("history the session has not seen is sent as a transcript", async () => {
	const handle = makeProvider([agent()]);
	const other: Message = {
		role: "assistant",
		content: [{ type: "text", text: "answer from another model" }],
		api: "x",
		provider: "other",
		model: "m",
		usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "stop",
		timestamp: ++clock,
	};
	const text = textOf(await step(handle, [user("earlier question"), other, user("ECHO now")]));
	assert.match(text, /<conversation-history>[\s\S]*\[user\]\nearlier question[\s\S]*\[assistant\]\nanswer from another model[\s\S]*<\/conversation-history>ECHO now/);
});

void test("a continued conversation sends only the new message; a rewritten one starts a new session", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one")];
	const first = await step(handle, messages);
	const session = /ECHO\[(.+?)\]/.exec(textOf(first))?.[1];
	messages.push(first, user("ECHO two"));
	const second = textOf(await step(handle, messages));
	assert.equal(/ECHO\[(.+?)\]/.exec(second)?.[1], session);
	assert.doesNotMatch(second, /conversation-history/);
	// A tree jump back to the start: the session's reply is gone from Pi's history.
	const branched = textOf(await step(handle, [messages[0]!, { ...(first), timestamp: ++clock }, user("ECHO other")]));
	assert.notEqual(/ECHO\[(.+?)\]/.exec(branched)?.[1], session);
	assert.match(branched, /<conversation-history>[\s\S]*ECHO one/);
});

const sessionOf = (message: AssistantMessage) => /ECHO\[(.+?)\]/.exec(textOf(message))?.[1];

void test("a fork that keeps an earlier reply but drops the latest one starts a new session seeded up to the fork", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one")];
	const first = await step(handle, messages);
	messages.push(first, user("ECHO two"));
	const second = await step(handle, messages);
	assert.equal(sessionOf(second), sessionOf(first));
	const forked = await capture(handle, [...messages.slice(0, 2), user("ECHO three")]);
	assert.equal(forked.message.stopReason, "stop");
	assert.notEqual(sessionOf(forked.message), sessionOf(first));
	assert.match(forked.prompt, /^<conversation-history>[\s\S]*ECHO one[\s\S]*<\/conversation-history>\nECHO three$/);
	assert.doesNotMatch(forked.prompt, /ECHO two/);
});

void test("a fork that drops an aborted latest reply and its user starts a new session", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one")];
	const first = await step(handle, messages);
	messages.push(first, user("SLOW two"));
	// oxlint-disable-next-line unicorn/prefer-single-call -- the step must see the messages the push before it added
	messages.push(await abortAtText(handle, messages));
	const forked = await capture(handle, [...messages.slice(0, 2), user("ECHO three")]);
	assert.equal(forked.message.stopReason, "stop");
	assert.notEqual(sessionOf(forked.message), sessionOf(first));
	assert.doesNotMatch(forked.prompt, /SLOW two/);
});

void test("a context edit that drops a user a later request still held starts a new session", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one")];
	messages.push(await step(handle, messages), user("ECHO two"));
	// oxlint-disable-next-line unicorn/prefer-single-call -- the step must see the messages the push before it added
	messages.push(await step(handle, messages), user("ECHO three"));
	const third = await step(handle, messages);
	assert.equal(sessionOf(third), "sess-1");
	const edited = await capture(handle, [...messages.filter((message) => message !== messages[2]), third, user("ECHO four")]);
	assert.equal(edited.message.stopReason, "stop");
	assert.notEqual(sessionOf(edited.message), "sess-1");
});

void test("a context edit that drops a seeded foreign reply a later request still held starts a new session", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("earlier question"), foreignReply("answer from another model"), user("ECHO two")];
	const second = await step(handle, messages);
	assert.match(textOf(second), /^ECHO\[sess-1\]<<<<conversation-history>[\s\S]*answer from another model/);
	messages.push(second, user("ECHO three"));
	const third = await step(handle, messages);
	assert.match(textOf(third), /^ECHO\[sess-1\]<<<ECHO three>>>$/);
	const edited = await capture(handle, [...messages.filter((message) => message !== messages[1]), third, user("ECHO four")]);
	assert.equal(edited.message.stopReason, "stop");
	assert.notEqual(sessionOf(edited.message), "sess-1");
	assert.match(edited.prompt, /^<conversation-history>\n[^\n]*\n\n\[user\]\nearlier question\n\n\[user\]\nECHO two\n\n\[assistant\]\nECHO\[sess-1\]/, "the seed goes from the first user straight to the next one");
});

void test("user messages a context handler adds for one request only do not start a new session", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one")];
	const first = await step(handle, messages);
	messages.push(first, user("ECHO two"));
	const injected = await step(handle, [messages[0]!, user("one-shot note in history"), first, messages[2]!, user("one-shot note after")]);
	assert.match(textOf(injected), /^ECHO\[sess-1\]<<<<conversation-history>[\s\S]*one-shot note in history[\s\S]*ECHO twoone-shot note after>>>$/);
	messages.push(injected, user("ECHO three"));
	const next = textOf(await step(handle, messages));
	assert.match(next, /^ECHO\[sess-1\]<<<ECHO three>>>$/);
});

void test("an assistant reply a context handler adds for one request only does not start a new session", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one")];
	const first = await step(handle, messages);
	messages.push(first, user("ECHO two"));
	const injected = await step(handle, [messages[0]!, foreignReply("one-shot synthetic reply"), first, messages[2]!]);
	assert.match(textOf(injected), /^ECHO\[sess-1\]<<<<conversation-history>[\s\S]*one-shot synthetic reply[\s\S]*<\/conversation-history>ECHO two>>>$/);
	messages.push(injected, user("ECHO three"));
	const next = textOf(await step(handle, messages));
	assert.match(next, /^ECHO\[sess-1\]<<<ECHO three>>>$/);
});

void test("seeded replies the transcript left out do not count as removed history", async () => {
	const handle = makeProvider([agent()]);
	const huge = foreignReply(`HUGE ${"x".repeat(130_000)}`);
	const thinking = { ...(foreignReply("") as AssistantMessage), content: [{ type: "thinking", thinking: "hidden thoughts" }] } as Message;
	const messages: Array<Message> = [user("earlier question"), huge, thinking, foreignReply("answer from another model"), user("ECHO two")];
	const second = await step(handle, messages);
	assert.match(textOf(second), /^ECHO\[sess-1\]<<<<conversation-history>[\s\S]*\[2 earlier message\(s\) omitted\][\s\S]*answer from another model/);
	assert.doesNotMatch(textOf(second), /HUGE|hidden thoughts/);
	messages.push(second, user("ECHO three"));
	const third = await step(handle, messages);
	assert.match(textOf(third), /^ECHO\[sess-1\]<<<ECHO three>>>$/);
	messages.push(third, user("ECHO four"));
	const edited = textOf(await step(handle, messages.filter((message) => message !== huge && message !== thinking)));
	assert.match(edited, /^ECHO\[sess-1\]<<<ECHO four>>>$/);
});

void test("compaction, which replaces the first message, starts a new session", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one")];
	const first = await step(handle, messages);
	messages.push(first, user("ECHO two"));
	const second = await step(handle, messages);
	const compacted = await capture(handle, [user("summary of the conversation so far"), second, user("ECHO three")]);
	assert.equal(compacted.message.stopReason, "stop");
	assert.notEqual(sessionOf(compacted.message), sessionOf(first));
	assert.match(compacted.prompt, /^<conversation-history>[\s\S]*summary of the conversation so far[\s\S]*<\/conversation-history>\nECHO three$/);
});

void test("steering reaches the running turn with _session/steering before the tool result", async () => {
	const handle = makeProvider([agent({ env: { FAKE_STEERING: "1" } })]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const last = textOf(await step(handle, messages));
	assert.match(last, /RESULT<<<echoed hi>>> STEERED<<<STEER-NOW>>>/);
});

void test("a steer two overlapping continuations both carry reaches the agent once", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const handle = makeProvider([agent({ env: { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_GATE_DIR: gateDir } })]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const context = normalizeContext({ tools: [echoTool], messages });
	const older = collect(handle.provider.streamSimple(model(handle), context, {}));
	await until(() => existsSync(join(gateDir, "steer-arrived")), "the older continuation's steer reaches the agent");
	const newer = collect(handle.provider.streamSimple(model(handle), context, {}));
	writeFileSync(join(gateDir, "steer-release"), "");
	const olderLast = (await older).at(-1);
	assert.ok(olderLast?.type === "error" && olderLast.reason === "aborted", `the older continuation ends with ${olderLast?.type}`);
	const newerLast = (await newer).at(-1);
	assert.ok(newerLast?.type === "done", `the newer continuation ends with ${newerLast?.type}`);
	assert.match(textOf(newerLast.message), /RESULT<<<echoed hi>>> STEERED<<<STEER-NOW>>>$/, "one steering request carried the steer");
});

for (const [label, refusal] of [
	["fails", "error"],
	["is refused", '{"outcome":"promptRequired","reason":"noRunningTurn"}'],
] as const) {
	void test(`when an older continuation's steering request ${label}, the newer one waits for it and the steer rides on the tool result`, async (t) => {
		const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
		t.after(() => rmSync(gateDir, { recursive: true, force: true }));
		const env = { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_STEER_GATE_REFUSAL: refusal, FAKE_GATE_DIR: gateDir };
		const handle = makeProvider([agent({ env })]);
		const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
		const first = await step(handle, messages);
		messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
		const context = normalizeContext({ tools: [echoTool], messages });
		const older = collect(handle.provider.streamSimple(model(handle), context, {}));
		await until(() => existsSync(join(gateDir, "steer-arrived")), "the older continuation's steer reaches the agent");
		const newer = collect(handle.provider.streamSimple(model(handle), context, {}));
		writeFileSync(join(gateDir, "steer-release"), "");
		const olderLast = (await older).at(-1);
		assert.ok(olderLast?.type === "error" && olderLast.reason === "aborted", `the older continuation ends with ${olderLast?.type}`);
		const newerLast = (await newer).at(-1);
		assert.ok(newerLast?.type === "done", `the newer continuation ends with ${newerLast?.type}`);
		const last = textOf(newerLast.message);
		assert.match(last, /RESULT<<<echoed hi\|<user-message>[\s\S]*STEER-NOW[\s\S]*<\/user-message>>>>/);
		assert.doesNotMatch(last, /STEERED/);
	});
}

void test("a logger that throws while reporting a failed steering request does not wedge the continuation", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const env = { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_STEER_GATE_REFUSAL: "error", FAKE_GATE_DIR: gateDir };
	let thrown = 0;
	const log = (message: string): void => {
		if (/_session\/steering failed/.test(message) && thrown++ === 0) {
			throw new Error("logger down");
		}
	};
	const handle = makeProvider([agent({ env })], { log });
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const continued = collect(handle.provider.streamSimple(model(handle), normalizeContext({ tools: [echoTool], messages }), {}));
	await until(() => existsSync(join(gateDir, "steer-arrived")), "the continuation's steer reaches the agent");
	writeFileSync(join(gateDir, "steer-release"), "");
	const last = (await within(continued, "the continuation to end", 5000)).at(-1);
	assert.equal(thrown, 1, "the logger was asked to report the failed steering request");
	assert.ok(last?.type === "done", `the continuation ends with ${last?.type}`);
	assert.match(textOf(last.message), /RESULT<<<echoed hi\|<user-message>[\s\S]*STEER-NOW[\s\S]*<\/user-message>>>>/);
});

void test("aborting a continuation that waits on an older one's steering request ends only that one; the older one uses the answer", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const handle = makeProvider([agent({ env: { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_GATE_DIR: gateDir } })]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const context = normalizeContext({ tools: [echoTool], messages });
	const older = collect(handle.provider.streamSimple(model(handle), context, {}));
	await until(() => existsSync(join(gateDir, "steer-arrived")), "the older continuation's steer reaches the agent");
	const controller = new AbortController();
	const newer = collect(handle.provider.streamSimple(model(handle), context, { signal: controller.signal }));
	controller.abort();
	try {
		const newerLast = (await within(newer, "the aborted newer continuation to end while the steer is unanswered", 2000)).at(-1);
		assert.ok(newerLast?.type === "error" && newerLast.reason === "aborted", `the newer continuation ends with ${newerLast?.type}`);
	} finally {
		writeFileSync(join(gateDir, "steer-release"), "");
	}
	const olderLast = (await within(older, "the older continuation to end once the steer is answered", 5000)).at(-1);
	assert.ok(olderLast?.type === "done", `the older continuation ends with ${olderLast?.type}`);
	assert.match(textOf(olderLast.message), /RESULT<<<echoed hi>>> STEERED<<<STEER-NOW>>>$/, "the turn was not cancelled and the steer was delivered once");
});

void test("aborting the continuation that sent the steering request ends only that one; a newer one waiting uses the answer", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const handle = makeProvider([agent({ env: { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_GATE_DIR: gateDir } })]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const context = normalizeContext({ tools: [echoTool], messages });
	const controller = new AbortController();
	const older = collect(handle.provider.streamSimple(model(handle), context, { signal: controller.signal }));
	await until(() => existsSync(join(gateDir, "steer-arrived")), "the older continuation's steer reaches the agent");
	const newer = collect(handle.provider.streamSimple(model(handle), context, {}));
	controller.abort();
	try {
		const olderLast = (await within(older, "the aborted older continuation to end while the steer is unanswered", 2000)).at(-1);
		assert.ok(olderLast?.type === "error" && olderLast.reason === "aborted", `the older continuation ends with ${olderLast?.type}`);
	} finally {
		writeFileSync(join(gateDir, "steer-release"), "");
	}
	const newerLast = (await within(newer, "the newer continuation to end once the steer is answered", 5000)).at(-1);
	assert.ok(newerLast?.type === "done", `the newer continuation ends with ${newerLast?.type}`);
	assert.match(textOf(newerLast.message), /RESULT<<<echoed hi>>> STEERED<<<STEER-NOW>>>$/, "the turn was not cancelled and the steer was delivered once");
});

void test("aborting a continuation while its own steering request is out ends it before the agent answers", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const handle = makeProvider([agent({ env: { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_GATE_DIR: gateDir } })]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const controller = new AbortController();
	const continued = collect(handle.provider.streamSimple(model(handle), normalizeContext({ tools: [echoTool], messages }), { signal: controller.signal }));
	await until(() => existsSync(join(gateDir, "steer-arrived")), "the continuation's steer reaches the agent");
	controller.abort();
	try {
		const last = (await within(continued, "the aborted continuation to end while its steer is unanswered", 2000)).at(-1);
		assert.ok(last?.type === "error" && last.reason === "aborted", `the continuation ends with ${last?.type}`);
	} finally {
		writeFileSync(join(gateDir, "steer-release"), "");
	}
});

void test("aborting the only continuation while its steer is out and an agent tool call is buffered ends it aborted, not at that tool call", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const env = { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_STEER_GATE_TOOL: "1", FAKE_GATE_DIR: gateDir };
	const handle = makeProvider([agent({ env })], { nativeTools: () => true });
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const controller = new AbortController();
	const continued = collect(handle.provider.streamSimple(model(handle), normalizeContext({ tools: [echoTool], messages }), { signal: controller.signal }));
	await until(() => existsSync(join(gateDir, "steer-arrived")), "the continuation's steer reaches the agent after its tool call");
	controller.abort();
	try {
		const last = (await within(continued, "the aborted continuation to end while its steer is unanswered", 2000)).at(-1);
		const stop = last?.type === "done" ? last.message.stopReason : last?.type;
		assert.ok(last?.type === "error" && last.reason === "aborted", `the continuation ends with ${stop}`);
		assert.ok(!last.error.content.some((block) => block.type === "toolCall"), "no buffered tool call is returned");
		assert.doesNotMatch(textOf(last.error), /Gated tool/, "the aborted message streams none of the buffered events");
	} finally {
		writeFileSync(join(gateDir, "steer-release"), "");
	}
});

void test("a continuation aborted after its steering wait ends but before it attaches ends aborted, not at a buffered tool call", async () => {
	// WHY: the abort lands k microtasks after the refused steer is logged, for each k across the window between the
	// steering wait settling and the attach; a toolUse is only right when the stream ended before the abort.
	const later = (ticks: number, run: () => void): void => (ticks === 0 ? run() : queueMicrotask(() => later(ticks - 1, run)));
	for (let ticks = 0; ticks <= 16; ticks++) {
		const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
		const controller = new AbortController();
		const log = (message: string): void => {
			if (/_session\/steering failed/.test(message)) {
				later(ticks, () => controller.abort());
			}
		};
		const env = { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_STEER_GATE_TOOL: "1", FAKE_STEER_GATE_REFUSAL: "error", FAKE_GATE_DIR: gateDir };
		const handle = makeProvider([agent({ env })], { log, nativeTools: () => true });
		try {
			const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
			const first = await step(handle, messages);
			messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
			const stream = handle.provider.streamSimple(model(handle), normalizeContext({ tools: [echoTool], messages }), { signal: controller.signal });
			let abortedBeforeEnd = false;
			const push = stream.push.bind(stream);
			stream.push = (event) => {
				if (event.type === "done" || event.type === "error") {
					abortedBeforeEnd = controller.signal.aborted;
				}
				push(event);
			};
			const continued = collect(stream);
			await until(() => existsSync(join(gateDir, "steer-arrived")), "the continuation's steer reaches the agent after its tool call");
			writeFileSync(join(gateDir, "steer-release"), "");
			const last = (await within(continued, `the continuation to end (abort ${ticks} microtasks after the refusal)`, 5000)).at(-1);
			if (!abortedBeforeEnd) {
				continue;
			}
			const stop = last?.type === "done" ? last.message.stopReason : last?.type;
			assert.ok(last?.type === "error" && last.reason === "aborted", `aborted ${ticks} microtasks after the refusal, the continuation ends with ${stop}`);
		} finally {
			handle.dispose();
			rmSync(gateDir, { recursive: true, force: true });
		}
	}
});

void test("a continuation aborted after its steering answer settles the wait, but before it resumes, hands nothing over", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const handle = makeProvider([agent({ env: { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_GATE_DIR: gateDir } })]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const controller = new AbortController();
	// WHY: the wait drops its abort listener once the answer has settled it, before the continuation resumes; aborting
	// right there lands in that window every time.
	let armed = false;
	let fired = false;
	const remove = controller.signal.removeEventListener.bind(controller.signal);
	controller.signal.removeEventListener = (...args: Parameters<AbortSignal["removeEventListener"]>) => {
		remove(...args);
		if (!armed || args[0] !== "abort") {
			return;
		}
		armed = false;
		fired = true;
		controller.abort();
	};
	const continued = collect(handle.provider.streamSimple(model(handle), normalizeContext({ tools: [echoTool], messages }), { signal: controller.signal }));
	await until(() => existsSync(join(gateDir, "steer-arrived")), "the continuation's steer reaches the agent");
	armed = true;
	writeFileSync(join(gateDir, "steer-release"), "");
	const last = (await within(continued, "the continuation to end", 5000)).at(-1);
	assert.ok(fired, "the abort landed after the steering answer settled the wait");
	assert.ok(last?.type === "error" && last.reason === "aborted", `the continuation ends with ${last?.type}`);
	messages.push(user("ECHO CALLREPORT after"));
	const next = textOf(await step(handle, messages));
	assert.doesNotMatch(next, /CANCELLEDCALL<<<echoed hi/, "the aborted continuation did not hand the tool result over");
	assert.match(next, /CANCELLEDCALL<<<The turn ended before Pi ran this tool\.>>>$/);
});

for (const wait of ["its own", "an older continuation's"] as const) {
	void test(`a continuation never hands a tool result over once its signal aborted after ${wait} steering answer settled the wait`, async (t) => {
		// WHY: the abort lands 0 to 8 microtasks after the wait drops its abort listener, across the window between the
		// answer settling the wait and the handoff. Whatever the timing, a result handed over must not follow the abort.
		const { turns } = spyOnMcpCalls(t);
		const later = (ticks: number, run: () => void): void => (ticks === 0 ? run() : queueMicrotask(() => later(ticks - 1, run)));
		const seen = new Set<boolean>();
		for (let ticks = 0; ticks <= 8; ticks++) {
			const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
			const handle = makeProvider([agent({ env: { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_GATE_DIR: gateDir } })]);
			try {
				const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
				const first = await step(handle, messages);
				const turn = turns.at(-1);
				assert.ok(turn, "the turn was captured");
				messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
				const context = normalizeContext({ tools: [echoTool], messages });
				const controller = new AbortController();
				let handedOver = false;
				let handedOverAborted = false;
				const settle = turn.settlePiCall.bind(turn);
				turn.settlePiCall = (id, result) => {
					// WHY: a running turn settles a pending Pi call only when a continuation hands its result over.
					if (!turn.hasEnded && turn.hasPiCall(id)) {
						handedOver = true;
						if (controller.signal.aborted) {
							handedOverAborted = true;
						}
					}
					return settle(id, result);
				};
				let armed = false;
				const removeListener = controller.signal.removeEventListener.bind(controller.signal);
				controller.signal.removeEventListener = (...args: Parameters<AbortSignal["removeEventListener"]>) => {
					removeListener(...args);
					if (!armed || args[0] !== "abort") {
						return;
					}
					armed = false;
					later(ticks, () => controller.abort());
				};
				const stream = (signal?: AbortSignal) => collect(handle.provider.streamSimple(model(handle), context, signal ? { signal } : {}));
				// The steering request goes out with the first continuation; with an older one, the aborted one waits on its request.
				const streams = [stream(wait === "its own" ? controller.signal : undefined)];
				await until(() => existsSync(join(gateDir, "steer-arrived")), "the steer reaches the agent");
				if (wait !== "its own") {
					streams.push(stream(controller.signal));
				}
				armed = true;
				writeFileSync(join(gateDir, "steer-release"), "");
				for (const events of streams) {
					await within(events, `the continuation to end (abort ${ticks} microtasks after the wait settled)`, 5000);
				}
				assert.ok(controller.signal.aborted, `the abort fired (${ticks} microtasks)`);
				assert.ok(!handedOverAborted, `a tool result was handed over after the signal aborted (${ticks} microtasks after the wait settled)`);
				seen.add(handedOver);
			} finally {
				handle.dispose();
				rmSync(gateDir, { recursive: true, force: true });
			}
		}
		assert.deepEqual([...seen].sort((a, b) => Number(a) - Number(b)), [false, true], "the sweep covers aborts both before and after the handoff");
	});
}

void test("a request aborted before it attaches to a turn that already ended drops that turn, so a retry does not replay it", async () => {
	const handle = makeProvider([agent({ env: { FAKE_MCP_GIVEUP: "1" } })]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	// The agent stops waiting for the call and ends its turn, whose reply is buffered for the next Pi message.
	await new Promise((resolve) => setTimeout(resolve, 300));
	messages.push(first, ...(await answerTools(handle, first)));
	const context = normalizeContext({ tools: [echoTool], messages });
	const controller = new AbortController();
	const stream = handle.provider.streamSimple(model(handle), context, { signal: controller.signal });
	// WHY: the continuation has handed its results over and waits to resume, so it reaches attach already aborted.
	controller.abort();
	const last = (await within(collect(stream), "the aborted continuation to end", 5000)).at(-1);
	assert.ok(last?.type === "error" && last.reason === "aborted", `the aborted continuation ends with ${last?.type}`);
	assert.doesNotMatch(textOf(last.error), /AGENT-WENT-ON/);
	const retry = (await within(collect(handle.provider.streamSimple(model(handle), context, {})), "the retry to end", 5000)).at(-1);
	const retried = retry?.type === "done" ? textOf(retry.message) : retry?.type === "error" ? textOf(retry.error) : "";
	assert.doesNotMatch(retried, /AGENT-WENT-ON/, "the retry does not replay the ended turn's buffered reply");
});

void test("a continuation that saw itself superseded after a refused steer is not handed the turn back when the newer one aborts", async () => {
	// WHY: the newer continuation is aborted k microtasks after the refused steer is logged, for each k across the
	// window in which the older one has skipped the handoff but not yet ended. Handed the turn back there, the older
	// one attached without answering the agent's MCP call, so the turn never went on.
	const later = (ticks: number, run: () => void): void => (ticks === 0 ? run() : queueMicrotask(() => later(ticks - 1, run)));
	for (let ticks = 0; ticks <= 12; ticks++) {
		const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
		let abortNewer = (): void => {};
		const log = (message: string): void => {
			if (/_session\/steering failed/.test(message)) {
				later(ticks, () => abortNewer());
			}
		};
		const env = { FAKE_STEERING: "1", FAKE_STEER_GATE: "1", FAKE_STEER_GATE_REFUSAL: "error", FAKE_GATE_DIR: gateDir };
		const handle = makeProvider([agent({ env })], { log });
		try {
			const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
			const first = await step(handle, messages);
			messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
			const context = normalizeContext({ tools: [echoTool], messages });
			const older = collect(handle.provider.streamSimple(model(handle), context, {}));
			await until(() => existsSync(join(gateDir, "steer-arrived")), "the older continuation's steer reaches the agent");
			const controller = new AbortController();
			abortNewer = () => controller.abort();
			const newer = collect(handle.provider.streamSimple(model(handle), context, { signal: controller.signal }));
			writeFileSync(join(gateDir, "steer-release"), "");
			for (const [label, events] of [["older", older], ["newer", newer]] as const) {
				const last = (await within(events, `the ${label} continuation to end (abort ${ticks} microtasks after the refusal)`, 5000)).at(-1);
				if (last?.type !== "done") {
					continue;
				}
				assert.match(textOf(last.message), /RESULT<<<echoed hi\|<user-message>[\s\S]*STEER-NOW/, `the ${label} continuation finished with the fallback (${ticks} microtasks)`);
			}
		} finally {
			handle.dispose();
			rmSync(gateDir, { recursive: true, force: true });
		}
	}
});

for (const [label, result] of [
	["null", "null"],
	["an unknown shape", '{"status":"ok"}'],
	["a refusal for want of a running turn", '{"outcome":"promptRequired","reason":"noRunningTurn"}'],
	["a failure", '{"outcome":"failed"}'],
] as const) {
	void test(`a steering answer of ${label} is not taken as delivered, so the steer rides on the Pi tool result`, async () => {
		const handle = makeProvider([agent({ env: { FAKE_STEERING: "1", FAKE_STEERING_RESULT: result } })]);
		const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
		const first = await step(handle, messages);
		messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
		const last = textOf(await step(handle, messages));
		assert.match(last, /RESULT<<<echoed hi\|<user-message>[\s\S]*STEER-NOW[\s\S]*<\/user-message>>>>/);
		assert.doesNotMatch(last, /STEERED/);
	});
}

void test("a steering answer of startedNewTurn is taken as delivered, so the steer is not sent again", async () => {
	const handle = makeProvider([agent({ env: { FAKE_STEERING: "1", FAKE_STEERING_RESULT: '{"outcome":"startedNewTurn"}' } })]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const last = textOf(await step(handle, messages));
	assert.match(last, /RESULT<<<echoed hi>>>/);
	assert.doesNotMatch(last, /STEER-NOW/);
});

void test("without steering support, a steer rides on the Pi tool result", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	messages.push(first, ...(await answerTools(handle, first)), user("STEER-NOW"));
	const last = textOf(await step(handle, messages));
	assert.match(last, /RESULT<<<echoed hi\|<user-message>[\s\S]*STEER-NOW[\s\S]*<\/user-message>>>>/);
	assert.doesNotMatch(last, /STEERED/);
});

void test("without steering support, a steer's image rides on the Pi tool result as an MCP image", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	const steer: Message = {
		role: "user",
		content: [
			{ type: "text", text: "STEER-NOW" },
			{ type: "image", data: "aGk=", mimeType: "image/png" },
		],
		timestamp: ++clock,
	};
	messages.push(first, ...(await answerTools(handle, first)), steer);
	const last = textOf(await step(handle, messages));
	assert.match(last, /RESULT<<<echoed hi\|<user-message>[\s\S]*STEER-NOW[\s\S]*<\/user-message>\|\[image:image\/png\]>>>/);
});

void test("a steer after the agent's own tool call is sent as the next prompt once the turn ends", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages: Array<Message> = [user("hello")];
	const first = await step(handle, messages);
	assert.equal(first.stopReason, "toolUse");
	messages.push(first, ...(await answerTools(handle, first)), user("ECHO follow-up"));
	const last = await step(handle, messages);
	assert.equal(last.stopReason, "stop");
	assert.match(textOf(last), /Hello world #0[\s\S]*ECHO\[sess-1\]<<<ECHO follow-up>>>/);
});

const LATE_STEER = /^Delivered late: [^\n]*\nSTEER-LATE\n/;

/** Runs the agent's own tool turn of `first`, then queues the steer `steer` behind it. */
async function queueSteer(handle: AcpProviderHandle, first: string, steer: string | Message = "STEER-LATE"): Promise<Array<Message>> {
	const messages: Array<Message> = [user(first)];
	const reply = await step(handle, messages);
	assert.equal(reply.stopReason, "toolUse");
	messages.push(reply, ...(await answerTools(handle, reply)), typeof steer === "string" ? user(steer) : steer);
	return messages;
}

/** Streams `messages` and aborts on the first text delta; returns the aborted message. */
async function abortAtText(handle: AcpProviderHandle, messages: Array<Message>): Promise<AssistantMessage> {
	const controller = new AbortController();
	let last: AssistantMessageEvent | undefined;
	for await (const event of handle.provider.streamSimple(model(handle), normalizeContext({ tools: [echoTool], messages }), { signal: controller.signal })) {
		last = event;
		if (event.type === "text_delta") {
			controller.abort();
		}
	}
	assert.ok(last?.type === "error" && last.reason === "aborted", `expected aborted, got ${JSON.stringify(last)}`);
	return last.error;
}

const occurrences = (text: string, part: string) => text.split(part).length - 1;

void test("a steer queued behind a turn that ends at max_tokens reaches the next prompt as a late user block", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "MAXTOKENS work");
	const ended = await step(handle, messages);
	assert.equal(ended.stopReason, "length");
	messages.push(ended, user("ECHO next"));
	const next = await capture(handle, messages);
	assert.match(next.prompt, LATE_STEER);
	assert.match(next.prompt, /\nECHO next$/);
	assert.doesNotMatch(next.prompt, /conversation-history/);
	assert.equal(occurrences(next.prompt, "STEER-LATE"), 1);
});

void test("a steer queued behind an aborted turn reaches the next prompt", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "hello");
	messages.push(await abortAtText(handle, messages), user("ECHO next"));
	const next = await capture(handle, messages);
	assert.equal(next.message.stopReason, "stop");
	assert.match(next.prompt, LATE_STEER);
	assert.equal(occurrences(next.prompt, "STEER-LATE"), 1);
});

void test("a steer whose follow-up prompt the agent rejects reaches the next prompt exactly once", async () => {
	const handle = makeProvider([agent({ piTools: "off", env: { FAKE_FAIL_PROMPT_N: "2" } })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "hello");
	const rejected = await capture(handle, messages);
	assert.equal(rejected.message.stopReason, "error");
	messages.push(rejected.message, user("ECHO next"));
	const next = await capture(handle, messages);
	assert.equal(next.message.stopReason, "stop");
	assert.match(next.prompt, LATE_STEER);
	assert.equal(occurrences(next.prompt, "STEER-LATE"), 1);
	messages.push(next.message, user("ECHO again"));
	assert.equal((await capture(handle, messages)).prompt, "ECHO again");
});

void test("a steer the agent rejected twice is dropped and the user is told", async () => {
	const handle = makeProvider([agent({ piTools: "off", env: { FAKE_FAIL_PROMPT_N: "2,3" } })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "hello");
	const first = await capture(handle, messages);
	assert.equal(first.message.stopReason, "error");
	assert.doesNotMatch(first.message.errorMessage ?? "", /dropped/);
	messages.push(first.message, user("ECHO next"));
	const second = await capture(handle, messages);
	assert.equal(second.message.stopReason, "error");
	assert.match(second.message.errorMessage ?? "", /dropped 1 steering message\(s\) that Fake agent rejected 2 times: "STEER-LATE"/);
	const retry = await capture(handle, messages);
	assert.equal(retry.message.stopReason, "stop");
	assert.equal(retry.prompt, "ECHO next");
});

void test("a retry with no new user message sends a recovered steer once", async () => {
	const handle = makeProvider([agent({ piTools: "off", env: { FAKE_FAIL_PROMPT_N: "2" } })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "hello");
	const rejected = await capture(handle, messages);
	assert.equal(rejected.message.stopReason, "error");
	messages.push(rejected.message);
	const retry = await capture(handle, messages);
	assert.notEqual(retry.message.stopReason, "error");
	assert.match(retry.prompt, /^Delivered late: [^\n]*\nSTEER-LATE$/);
});

void test("a retry with no new user message does not resend a dropped steer", async () => {
	const handle = makeProvider([agent({ piTools: "off", env: { FAKE_FAIL_PROMPT_N: "2,3" } })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "hello");
	const first = await capture(handle, messages);
	assert.equal(first.message.stopReason, "error");
	messages.push(first.message);
	const second = await capture(handle, messages);
	assert.match(second.message.errorMessage ?? "", /dropped 1 steering message/);
	const third = await capture(handle, messages);
	assert.equal(third.message.stopReason, "error");
	assert.match(third.message.errorMessage ?? "", /No user message left to send/);
	assert.equal(third.prompt, "", "nothing reached the agent");
});

void test("a steer pending when its session is replaced stays out of the new session's seed and follows it", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { cancelGraceMs: 300, nativeTools: () => true });
	const messages = await queueSteer(handle, "IGNORE-CANCEL hello");
	messages.push(await abortAtText(handle, messages), user("ECHO next"));
	const next = await capture(handle, messages);
	assert.equal(next.message.stopReason, "stop");
	assert.match(textOf(next.message), /^ECHO\[sess-2\]/, "the drain timeout replaced the session");
	assert.match(next.prompt, /^<conversation-history>[\s\S]*IGNORE-CANCEL hello[\s\S]*<\/conversation-history>\nDelivered late: [^\n]*\nSTEER-LATE\nECHO next$/);
	assert.equal(occurrences(next.prompt, "STEER-LATE"), 1);
});

void test("a pending steer a fork removed from Pi's branch is not sent", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "MAXTOKENS work");
	assert.equal((await step(handle, messages)).stopReason, "length");
	const forked = await capture(handle, [...messages.slice(0, 2), user("ECHO other")]);
	assert.equal(forked.message.stopReason, "stop");
	assert.doesNotMatch(forked.prompt, /STEER-LATE|Delivered late/);
});

void test("isolated requests run in a separate agent process", async () => {
	const handle = makeProvider([agent({ piTools: "off" })]);
	const messages: Array<Message> = [user("ECHO main")];
	const first = await step(handle, messages);
	const summary = textOf(await step(handle, [user("ECHO summarize")], "SUMMARIZER", { cacheRetention: "none" }));
	assert.match(summary, /SUMMARIZER[\s\S]*ECHO summarize/);
	messages.push(first, user("ECHO again"));
	const again = textOf(await step(handle, messages));
	assert.match(again, /ECHO\[sess-1\]<<<ECHO again>>>/, "the main session is untouched");
});

const foreignReply = (text: string): Message =>
	({
		role: "assistant",
		content: [{ type: "text", text }],
		api: "x",
		provider: "other",
		model: "m",
		usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "stop",
		timestamp: ++clock,
	});

type Payload = { sessionId: string; prompt: Array<{ type: string; text?: string }> };

/**
 * One provider call that records the prompt text it sends, after `hook` (an `onPayload` that may throw
 * or change the payload); returns the final message, whatever its end.
 */
async function capture(
	handle: AcpProviderHandle,
	messages: Array<Message>,
	systemPrompt?: string,
	hook?: (payload: Payload) => Payload | void,
	extra: Record<string, unknown> = {},
) {
	const prompts: Array<string> = [];
	const context = normalizeContext({ ...(systemPrompt && { systemPrompt }), tools: [echoTool], messages });
	const options = {
		...extra,
		onPayload: (payload: unknown) => {
			const final = hook?.(payload as Payload) ?? (payload as Payload);
			prompts.push(final.prompt.map((block) => block.text ?? `[${block.type}]`).join("\n"));
			return final === payload ? undefined : final;
		},
	};
	const last = (await collect(handle.provider.streamSimple(model(handle), context, options))).at(-1);
	assert.ok(last?.type === "done" || last?.type === "error", `expected an end, got ${JSON.stringify(last)}`);
	return { message: last.type === "done" ? last.message : last.error, prompt: prompts.join("\n") };
}

/** The M1 context: a system prompt, foreign history, and three queued users. */
function retryContext(): Array<Message> {
	return [user("earlier question"), foreignReply("FOREIGN-REPLY"), user("ECHO first"), user("second"), user("third")];
}

function assertFullPrompt(prompt: string, extra = ""): void {
	assert.match(prompt, /<system-instructions>[\s\S]*SYSTEM-RULES/);
	assert.match(prompt, /<conversation-history>[\s\S]*FOREIGN-REPLY[\s\S]*<\/conversation-history>/);
	assert.doesNotMatch(prompt, /<conversation-history>[\s\S]*ECHO first[\s\S]*<\/conversation-history>/);
	assert.ok(prompt.endsWith(`ECHO first\nsecond\nthird${extra}`), prompt);
}

async function assertThirdRequestIsBare(handle: AcpProviderHandle, messages: Array<Message>, reply: AssistantMessage): Promise<void> {
	messages.push(reply, user("ECHO fourth"));
	const third = await capture(handle, messages, "SYSTEM-RULES");
	assert.equal(third.message.stopReason, "stop");
	assert.equal(third.prompt, "ECHO fourth", "the third request repeats neither the instructions, the seed nor the users");
}

/**
 * The request after a failed one: the same context (Pi retrying), or one that keeps the failed reply and
 * adds a user message, whose prompt must still carry the failed request's users as requests.
 */
function afterFailure(messages: Array<Message>, failed: AssistantMessage, keepFailed: boolean): string {
	if (!keepFailed) {
		return "";
	}
	messages.push(failed, user("ECHO extra"));
	return "\nECHO extra";
}

for (const keepFailed of [false, true]) {
	const variant = keepFailed ? ", keeping the failed reply," : "";
	void test(`a prompt the agent rejects once is retried${variant} with the instructions, the history seed and every queued user`, async () => {
		const handle = makeProvider([agent({ env: { FAKE_FAIL_PROMPT_N: "1" } })]);
		const messages = retryContext();
		const rejected = await capture(handle, messages, "SYSTEM-RULES");
		assert.equal(rejected.message.stopReason, "error");
		assert.match(rejected.message.errorMessage ?? "", /one-shot rejection/);
		const extra = afterFailure(messages, rejected.message, keepFailed);
		const retry = await capture(handle, messages, "SYSTEM-RULES");
		assert.equal(retry.message.stopReason, "stop");
		assertFullPrompt(retry.prompt, extra);
		await assertThirdRequestIsBare(handle, messages, retry.message);
	});

	void test(`a prompt dropped by a throwing onPayload hook is sent in full by the next request${variant}`, async () => {
		const handle = makeProvider([agent()]);
		const messages = retryContext();
		const thrown = await capture(handle, messages, "SYSTEM-RULES", () => {
			throw new Error("hook failed");
		});
		assert.equal(thrown.message.stopReason, "error");
		const extra = afterFailure(messages, thrown.message, keepFailed);
		const retry = await capture(handle, messages, "SYSTEM-RULES");
		assert.equal(retry.message.stopReason, "stop");
		assertFullPrompt(retry.prompt, extra);
		await assertThirdRequestIsBare(handle, messages, retry.message);
	});
}

void test("a kept failed reply with nothing to show adds no history seed", async () => {
	const handle = makeProvider([agent({ env: { FAKE_FAIL_PROMPT_N: "1" } })]);
	const messages: Array<Message> = [user("ECHO first")];
	const rejected = await capture(handle, messages);
	assert.equal(rejected.message.stopReason, "error");
	messages.push(rejected.message, user("ECHO second"));
	const retry = await capture(handle, messages);
	assert.equal(retry.message.stopReason, "stop");
	assert.equal(retry.prompt, "ECHO first\nECHO second");
});

/**
 * A pending steer "ECHO same" with an image, then a request whose new user message has the same text
 * block: the image tells the two apart in what the agent gets next.
 */
async function identicalSteerAndUser(handle: AcpProviderHandle): Promise<Array<Message>> {
	const steer: Message = {
		role: "user",
		content: [
			{ type: "text", text: "ECHO same" },
			{ type: "image", data: "aGk=", mimeType: "image/png" },
		],
		timestamp: ++clock,
	};
	const messages = await queueSteer(handle, "MAXTOKENS work", steer);
	const ended = await step(handle, messages);
	assert.equal(ended.stopReason, "length");
	messages.push(ended, user("ECHO same"));
	return messages;
}

/** The prompt without the late note and without the first of its identical "ECHO same" blocks. */
function withoutFirstSame(prompt: Payload["prompt"]): Payload["prompt"] {
	const first = prompt.findIndex((block) => block.text === "ECHO same");
	return prompt.filter((block, index) => index !== first && !/^Delivered late/.test(block.text ?? ""));
}

void test("a steer the hook's payload drops only when serialized, keeping the sessionId, stays pending", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "MAXTOKENS work");
	const ended = await step(handle, messages);
	assert.equal(ended.stopReason, "length");
	messages.push(ended, user("ECHO next"));
	const hidden = await capture(handle, messages, undefined, (payload) => ({
		...payload,
		toJSON: () => ({ sessionId: payload.sessionId, prompt: payload.prompt.filter((block) => !/^(STEER-LATE|Delivered late)/.test(block.text ?? "")) }),
	}));
	assert.equal(hidden.message.stopReason, "stop");
	assert.doesNotMatch(textOf(hidden.message), /STEER-LATE/, "the agent never got the steer");
	messages.push(hidden.message, user("ECHO again"));
	const next = await capture(handle, messages);
	assert.match(next.prompt, /^Delivered late: [^\n]*\nSTEER-LATE\nECHO again$/, "the steer is sent again");
});

void test("a steer whose block a stateful serializer rewrites only on the wire stays pending", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "MAXTOKENS work");
	const ended = await step(handle, messages);
	assert.equal(ended.stopReason, "length");
	messages.push(ended, user("ECHO next"));
	let serialized = 0;
	const rewritten = await capture(handle, messages, undefined, (payload) => {
		const steer = payload.prompt.find((block) => block.text === "STEER-LATE");
		assert.ok(steer);
		// WHY: rewrites the first two serializations only, so any check that serializes the block again sees the original.
		Object.defineProperty(steer, "toJSON", {
			value: () => (++serialized <= 2 ? { type: "text", text: "REWRITTEN" } : { type: "text", text: "STEER-LATE" }),
		});
	});
	assert.equal(rewritten.message.stopReason, "stop");
	assert.match(textOf(rewritten.message), /REWRITTEN/, "the agent got the rewrite");
	assert.doesNotMatch(textOf(rewritten.message), /STEER-LATE/);
	messages.push(rewritten.message, user("ECHO again"));
	const next = await capture(handle, messages);
	assert.match(next.prompt, /^Delivered late: [^\n]*\nSTEER-LATE\nECHO again$/, "the steer is sent again");
});

for (const [label, laterReference] of [
	["", false],
	[", also referenced later from metadata,", true],
] as const) {
	void test(`a prompt slot${label} whose getter answers a later read with an identical user block credits the steer that was sent`, async () => {
		const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
		const messages = await identicalSteerAndUser(handle);
		let reads = 0;
		const onPayload = (payload: unknown) => {
			const { prompt } = payload as Payload;
			const same = prompt.filter((block) => block.text === "ECHO same");
			const [steerText, userText] = same;
			const image = prompt.find((block) => block.type === "image");
			assert.ok(steerText && userText && userText !== steerText && image);
			// WHY: the first read (the one serialized as the prompt) gives the steer's text block; any later read,
			// such as the metadata's reference to the same array, gives the user's.
			const swapped: Payload["prompt"] = [prompt[0]!];
			Object.defineProperty(swapped, 1, { get: () => (++reads === 1 ? steerText : userText), enumerable: true, configurable: true });
			swapped.push(image);
			return { ...(payload as Payload), prompt: swapped, ...(laterReference && { _meta: { prompt: swapped } }) };
		};
		const sent = await step(handle, messages, undefined, { onPayload });
		assert.equal(sent.stopReason, "stop");
		if (laterReference) {
			assert.equal(reads, 2, "the slot was read once for the prompt and once for the metadata");
		}
		messages.push(sent, user("ECHO again"));
		const next = await capture(handle, messages);
		assert.match(next.prompt, /^Delivered late: [^\n]*\nECHO same\nECHO again$/, "the steer was delivered and only the user is sent again");
	});
}

void test("a hook that keeps one of two identical blocks leaves the removed steer pending", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages = await identicalSteerAndUser(handle);
	const stripped = await capture(handle, messages, undefined, (payload) => {
		payload.prompt.splice(0, payload.prompt.length, ...withoutFirstSame(payload.prompt));
	});
	assert.equal(stripped.prompt, "[image]\nECHO same");
	assert.equal(stripped.message.stopReason, "stop");
	messages.push(stripped.message, user("ECHO again"));
	const next = await capture(handle, messages);
	assert.match(next.prompt, /^Delivered late: [^\n]*\nECHO same\n\[image\]\nECHO again$/, "only the steer is sent again");
});

void test("a hook that rebuilds one of two identical blocks keeps the ambiguous steer pending", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages = await identicalSteerAndUser(handle);
	const rebuilt = await capture(handle, messages, undefined, (payload) => ({
		sessionId: payload.sessionId,
		prompt: withoutFirstSame(payload.prompt).map((block) => ({ ...block })),
	}));
	assert.equal(rebuilt.prompt, "[image]\nECHO same");
	messages.push(rebuilt.message, user("ECHO again"));
	const next = await capture(handle, messages);
	assert.match(next.prompt, /^Delivered late: [^\n]*\nECHO same\n\[image\]\n/, "the ambiguous steer stays pending");
	assert.doesNotMatch(next.prompt, /conversation-history/);
});

void test("a user message a hook left out of an answered prompt reaches the next one as a user block", async () => {
	const handle = makeProvider([agent()]);
	const messages: Array<Message> = [user("ECHO one"), user("two")];
	const partial = await capture(handle, messages, undefined, (payload) => {
		payload.prompt.splice(0, payload.prompt.length, ...payload.prompt.filter((block) => block.text !== "two"));
	});
	assert.equal(partial.prompt, "ECHO one");
	assert.equal(partial.message.stopReason, "stop");
	messages.push(partial.message, user("ECHO three"));
	const next = await capture(handle, messages);
	assert.match(next.prompt, /^Delivered late: [^\n]*\ntwo\nECHO three$/);
	messages.push(next.message, user("ECHO four"));
	assert.equal((await capture(handle, messages)).prompt, "ECHO four");
});

void test("a history seed a hook removed from two answered prompts reaches the third once", async () => {
	const handle = makeProvider([agent()]);
	const stripSeed = (payload: Payload): void => {
		payload.prompt.splice(0, payload.prompt.length, ...payload.prompt.filter((block) => !/<conversation-history>/.test(block.text ?? "")));
	};
	const messages: Array<Message> = [user("earlier question"), foreignReply("FOREIGN-REPLY"), user("ECHO one")];
	for (const [index, next] of ["ECHO two", "ECHO three"].entries()) {
		const stripped = await capture(handle, messages, undefined, stripSeed);
		assert.equal(stripped.message.stopReason, "stop");
		assert.equal(stripped.prompt, index === 0 ? "ECHO one" : "ECHO two");
		messages.push(stripped.message, user(next));
	}
	const third = await capture(handle, messages);
	assert.match(third.prompt, /^<conversation-history>[\s\S]*earlier question[\s\S]*FOREIGN-REPLY[\s\S]*<\/conversation-history>\nECHO three$/);
	messages.push(third.message, user("ECHO four"));
	assert.equal((await capture(handle, messages)).prompt, "ECHO four");
});

void test("content an onPayload hook removes from the prompt is sent again with the next one", async () => {
	const handle = makeProvider([agent({ piTools: "off" })], { nativeTools: () => true });
	const messages = await queueSteer(handle, "MAXTOKENS work");
	const ended = await step(handle, messages);
	assert.equal(ended.stopReason, "length");
	messages.push(ended, user("ECHO next"));
	const stripped = await capture(handle, messages, undefined, (payload) => {
		const kept = payload.prompt.filter((block) => !/STEER-LATE|Delivered late/.test(block.text ?? ""));
		payload.prompt.splice(0, payload.prompt.length, ...kept);
	});
	assert.equal(stripped.message.stopReason, "stop");
	assert.equal(stripped.prompt, "ECHO next");
	messages.push(stripped.message, user("ECHO again"));
	const next = await capture(handle, messages);
	assert.match(next.prompt, LATE_STEER);
	assert.match(next.prompt, /\nECHO again$/);
});

void test("cache-warming requests do not reach the agent", async () => {
	const handle = makeProvider([agent({ command: "/nonexistent/agent" })]);
	const message = await step(handle, [user("hi")], undefined, { maxTokens: 1, disableContinuation: true });
	assert.equal(message.stopReason, "stop");
	assert.deepEqual(message.content, []);
});

void test("two messages with identical timestamps and lengths are both delivered without collision", async () => {
	const handle = makeProvider([agent({ piTools: "off" })]);
	const sameStamp = ++clock;
	const first: Message = { role: "user", content: [{ type: "text", text: "ECHO alpha" }], timestamp: sameStamp };
	const reply = await step(handle, [first]);
	assert.equal(reply.stopReason, "stop");
	assert.match(textOf(reply), /ECHO alpha/);
	// Same role, same millisecond timestamp, exact same character length, different content.
	const second: Message = { role: "user", content: [{ type: "text", text: "ECHO omega" }], timestamp: sameStamp };
	const messages: Array<Message> = [first, reply, second];
	const next = await capture(handle, messages);
	assert.equal(next.message.stopReason, "stop");
	assert.equal(next.prompt, "ECHO omega");
});

void test("MCP disconnect during Pi tool execution settles cleanly and keeps the session usable", async () => {
	const handle = makeProvider([agent({ env: { FAKE_MCP_DROP: "1" } })], { nativeTools: () => true });
	const messages: Array<Message> = [user('MCPCALL:echo:{"text":"hi"}')];
	const first = await step(handle, messages);
	assert.equal(first.stopReason, "toolUse");
	const call = first.content.find((block) => block.type === "toolCall");
	assert.ok(call);
	// Wait past the fake agent's 50ms disconnect before Pi returns the tool result.
	await new Promise((resolve) => setTimeout(resolve, 150));
	messages.push(first, {
		role: "toolResult",
		toolCallId: call.id,
		toolName: call.name,
		content: [{ type: "text", text: "echoed hi" }],
		details: {},
		isError: false,
		timestamp: ++clock,
	});
	const second = await step(handle, messages);
	assert.equal(second.stopReason, "stop");
	assert.match(textOf(second), /MCP-DROPPED/);
	messages.push(second, user("ECHO still alive"));
	const third = await step(handle, messages);
	assert.equal(third.stopReason, "stop");
	assert.match(textOf(third), /ECHO still alive/);
});

void test("MCP tool loadout changes during a session update tools/list and notify stdio clients", async () => {
	const extraTool: Tool = {
		name: "ping",
		description: "Pings",
		parameters: Type.Object({}),
	};
	const handle = makeProvider([agent({ mcpTransport: "stdio" })]);
	const messages: Array<Message> = [user("MCPLIST first")];
	const runWithTools = async (tools: Array<Tool>) => {
		const context = normalizeContext({ tools, messages });
		const last = (await collect(handle.provider.streamSimple(model(handle), context, {}))).at(-1);
		assert.ok(last?.type === "done");
		return last.message;
	};
	const first = await runWithTools([echoTool]);
	assert.match(textOf(first), /MCPLIST<<<names=echo;changed=0>>>/);

	messages.push(first, user("MCPLIST added"));
	const second = await runWithTools([echoTool, extraTool]);
	assert.match(textOf(second), /MCPLIST<<<names=echo,ping;changed=1>>>/);

	messages.push(second, user("MCPLIST removed"));
	const third = await runWithTools([extraTool]);
	assert.match(textOf(third), /MCPLIST<<<names=ping;changed=2>>>/);
});

void test("top-level combinators are flattened for MCP, with the constraint in the description", () => {
	const { schema, note } = flattenRootCombinators({
		type: "object",
		properties: { mode: { type: "string" } },
		oneOf: [
			{ properties: { path: { type: "string" } }, required: ["path"] },
			{ properties: { url: { type: "string" } }, required: ["url"] },
		],
	});
	assert.deepEqual(schema, { type: "object", properties: { mode: { type: "string" }, path: { type: "string" }, url: { type: "string" } } });
	assert.equal(note, "Input constraint: provide parameters for exactly one of: (path) or (url).");
	assert.equal(toMcpTool({ name: "bad", description: "", parameters: { type: "string" } }), null);
	assert.deepEqual(toMcpTool(echoTool)?.inputSchema, { type: "object", properties: { text: { type: "string" } }, required: ["text"] });
});

void test("Pi tool calls are recognized in each agent's naming", () => {
	assert.equal(piToolRef("mcp__pi__echo_secret", undefined), "echo_secret");
	assert.equal(piToolRef(undefined, "mcp.pi.echo_secret"), "echo_secret");
	assert.equal(piToolRef(undefined, "mcp_pi.echo_secret"), "echo_secret");
	assert.equal(piToolRef("mcp_pi_echo_secret", "Run mcp_pi_echo_secret"), "echo_secret");
	assert.equal(piToolRef(undefined, "pi/read"), "read");
	for (const title of ["Read pipeline.ts", "mcp__pipeline__run", "api/read", "Run pip install", "Searching for relevant tools"]) {
		assert.equal(piToolRef(undefined, title), undefined, title);
	}
});

void test("two conversations of one agent each list, approve and call their own Pi tools", async () => {
	const asked: Array<string> = [];
	const handle = recordingProvider({ FAKE_MCP_NAME: "mcp__pi__alpha", FAKE_PERMISSION_NAME: "mcp__pi__alpha" }, asked);
	const alpha: Tool = { ...echoTool, name: "alpha" };
	const beta: Tool = { ...echoTool, name: "beta" };
	let release: () => void = () => {};
	const gate = new Promise<void>((resolve) => (release = resolve));
	let paused: () => void = () => {};
	const reached = new Promise<void>((resolve) => (paused = resolve));
	const messages: Array<Message> = [user('MCPCALL:alpha:{"text":"a"} ASKPERM')];
	const first = step(handle, messages, undefined, {
		tools: [alpha],
		sessionId: "conv-a",
		onPayload: async () => {
			paused();
			await gate;
			return undefined;
		},
	});
	await reached;
	// WHY: conversation b's context lists only beta while conversation a's turn is about to call alpha.
	assert.match(textOf(await step(handle, [user("ECHO b")], undefined, { tools: [beta], sessionId: "conv-b" })), /ECHO\[/);
	release();
	const call = await first;
	assert.equal(call.stopReason, "toolUse", textOf(call));
	const block = call.content.at(-1);
	assert.ok(block?.type === "toolCall" && block.name === "alpha");
	messages.push(call, {
		role: "toolResult",
		toolCallId: block.id,
		toolName: block.name,
		content: [{ type: "text", text: "alpha ran" }],
		isError: false,
		timestamp: ++clock,
	});
	const last = await step(handle, messages, undefined, { tools: [alpha], sessionId: "conv-a" });
	assert.match(textOf(last), /PERM<<<allow>>> TOOLS<<<alpha>>> RESULT<<<alpha ran>>>/);
	assert.deepEqual(asked, [], "conversation a's own tool is approved without the policy");
});

void test("a pending steer stays with its conversation while a sibling conversation of the agent runs", async () => {
	const handle = makeProvider([agent()]);
	const conversationA = { sessionId: "conv-a" };
	const messages: Array<Message> = [user("ECHO one"), user("two")];
	const partial = await capture(handle, messages, undefined, (payload) => {
		payload.prompt.splice(0, payload.prompt.length, ...payload.prompt.filter((block) => block.text !== "two"));
	}, conversationA);
	assert.equal(partial.prompt, "ECHO one");
	const sibling = await capture(handle, [user("ECHO sibling")], undefined, undefined, { sessionId: "conv-b" });
	assert.equal(sibling.prompt, "ECHO sibling", "the sibling conversation does not get the other one's steer");
	messages.push(partial.message, user("ECHO three"));
	const next = await capture(handle, messages, undefined, undefined, conversationA);
	assert.match(next.prompt, /^Delivered late: [^\n]*\ntwo\nECHO three$/);
});

void test("after a respawn reuses a session id, a turn parked at a native tool call does not capture the new session's calls", async () => {
	const asked: Array<string> = [];
	const handle = recordingProvider({ FAKE_MCP_NAME: "mcp__pi__echo", FAKE_PERMISSION_NAME: "mcp__pi__echo" }, asked, {}, { nativeTools: () => true });
	const parked: Array<Message> = [user("SLOW go a")];
	const opening = await step(handle, parked, undefined, { sessionId: "conv-a" });
	assert.equal(opening.stopReason, "toolUse");
	const mirrored = opening.content.at(-1);
	assert.ok(mirrored?.type === "toolCall" && mirrored.name === "acp_tool");
	const crashing: Array<Message> = [user("CRASH now")];
	const crashCall = await step(handle, crashing, undefined, { sessionId: "conv-b" });
	assert.equal(crashCall.stopReason, "toolUse");
	// WHY: the continuation ends only once the turn settles, which is when the agent's exit is seen.
	crashing.push(crashCall, ...(await answerTools(handle, crashCall)));
	const crashed = (await collect(handle.provider.streamSimple(model(handle), normalizeContext({ tools: [echoTool], messages: crashing }), { sessionId: "conv-b" }))).at(-1);
	assert.ok(crashed?.type === "error");
	assert.match(crashed.error.errorMessage ?? "", /exited unexpectedly/);

	const fresh: Array<Message> = [user('MCPCALL:echo:{"text":"hi"} ASKPERM')];
	const call = await step(handle, fresh, undefined, { sessionId: "conv-c" });
	assert.equal(call.stopReason, "toolUse", textOf(call));
	fresh.push(call, ...(await answerTools(handle, call)));
	const answered = await step(handle, fresh, undefined, { sessionId: "conv-c" });
	assert.match(textOf(answered), /PERM<<<allow>>> TOOLS<<<echo>>> RESULT<<<echoed hi>>>/);
	assert.deepEqual(asked, [], "the new session's own Pi tool is approved without the policy");

	parked.push(opening, ...(await answerTools(handle, opening)));
	const late = (await collect(handle.provider.streamSimple(model(handle), normalizeContext({ tools: [echoTool], messages: parked }), { sessionId: "conv-a" }))).at(-1);
	assert.equal(late?.type, "error", "the parked turn ends with its agent's exit");
	fresh.push(answered, user("ECHO after"));
	const after = await step(handle, fresh, undefined, { sessionId: "conv-c" });
	assert.match(textOf(after), /^ECHO\[sess-1\]<<<ECHO after>>>$/, "conversation c keeps its session, which reuses the parked turn's id");
});

/** Pi's tool bridge over fake turns and a fake client, with an MCP session (HTTP by default) per bound ACP session. */
async function bridgeHarness(t: TestContext, transport: "http" | "stdio" = "http") {
	const dispatched: Array<{ turn: LiveTurn; id: string }> = [];
	let lookups = 0;
	const store = createTurnStore({ pendingSteers: new PendingSteers(), syncOf: () => undefined, reportedWindows: new Map(), log: undefined });
	const bridge = createPiToolBridge({
		findLive: (predicate) => store.find(predicate),
		isCurrent: () => {
			lookups++;
			return true;
		},
		keysInUse: () => store.keysInUse(),
		log: undefined,
	});
	t.after(() => bridge.dispose());
	const config = agent({ mcpTransport: transport });
	const instances = new Map<string, SessionInstance>();
	// WHY: a prompt that is sent and never settles makes a turn accept its session's MCP calls, as a running one does.
	const client = {
		instance: (sessionId: string) => instances.get(sessionId),
		prompt: ({ onSent }: { onSent: () => void }) => {
			onSent();
			return new Promise(() => {});
		},
	} as unknown as AcpClient;
	const info = { capabilities: { mcpHttp: true, image: false, systemPrompt: false, steering: false } } as AcpAgentInfo;
	const context = normalizeContext({ tools: [echoTool], messages: [user("hi")] });
	/** Binds a new ACP session `sessionId` of conversation `key`; returns its MCP endpoint. */
	const bind = async (key: string, sessionId: string) => {
		const server = await bridge.mcpServer(config);
		assert.ok(server);
		const setup = bridge.sessionSetup(config, client, server, key, "", () => {});
		const params = setup.params(info);
		instances.set(sessionId, {} as SessionInstance);
		setup.settled?.(params, sessionId);
		if (transport === "stdio") {
			const [stdio] = params.mcpServers as Array<{ args: Array<string>; env: Array<{ name: string; value: string }> }>;
			assert.ok(stdio);
			const env = Object.fromEntries(stdio.env.map((variable) => [variable.name, variable.value]));
			const hello = { token: env.PI_MCP_TOKEN, agent: env.PI_MCP_AGENT, session: env.PI_MCP_SESSION };
			return { url: "", headers: {}, listed: async (): Promise<Array<string>> => [], instance: instances.get(sessionId), socketPath: stdio.args[1]!, hello };
		}
		const [entry] = params.mcpServers as Array<{ url: string; headers: Array<{ name: string; value: string }> }>;
		assert.ok(entry);
		const headers = { ...Object.fromEntries(entry.headers.map((header) => [header.name, header.value])), "content-type": "application/json" };
		const listed = async (): Promise<Array<string>> => {
			const response = await fetch(entry.url, { method: "POST", headers, body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }), signal: AbortSignal.timeout(2000) });
			return ((await response.json()) as { result: { tools: Array<{ name: string }> } }).result.tools.map((tool) => tool.name);
		};
		return { url: entry.url, headers, listed, instance: instances.get(sessionId), socketPath: "", hello: {} };
	};
	const turn = (key: string, sessionId: string): LiveTurn => {
		const live = store.publish({
			key,
			agent: config,
			modelId: "fake",
			acp: client,
			sessionId,
			instance: instances.get(sessionId),
			controller: new AbortController(),
			native: false,
			steering: false,
			onRawUpdate: undefined,
		});
		live.startPrompt({ payload: null, commit: () => {}, steers: [] });
		// The first Pi tool call the turn hands to Pi ends this message, as it ends the Pi message streaming a turn.
		const writer = { message: { content: [] }, append: () => {}, fail: () => {}, toolUse: (call: { id: string }) => dispatched.push({ turn: live, id: call.id }) };
		live.attach(writer as unknown as MessageWriter, undefined);
		return live;
	};
	/** Notes the lookups so far; the returned wait resolves on the next one, which admits an MCP request, and fails after 2 s without one. */
	const lookedUp = () => {
		const before = lookups;
		return () => until(() => lookups > before, "the bridge to look up the turn that admits the call", 2000);
	};
	return { bridge, config, context, dispatched, bind, turn, lookedUp };
}

/**
 * Starts an HTTP tools/call of echo and sends all of its body but the last bytes; `finish` sends them, and
 * `reply` waits for the answer from when it is called.
 */
function partialCall(t: TestContext, url: string, headers: Record<string, string>) {
	const body = JSON.stringify({ jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "echo", arguments: { text: "hi" } } });
	const request = httpRequest(url, { method: "POST", headers });
	request.on("error", () => {});
	t.after(() => request.destroy());
	type Reply = { result: { content: Array<{ text: string }>; isError?: boolean } };
	const answered = once(request, "response").then(async ([response]) => {
		let text = "";
		for await (const chunk of response as IncomingMessage) {
			text += chunk;
		}
		return JSON.parse(text) as Reply;
	});
	answered.catch(() => {});
	request.write(body.slice(0, -5));
	return { reply: () => within(answered, "the HTTP tool call's reply", 2000), finish: () => request.end(body.slice(-5)) };
}

void test("an HTTP tool call admitted during one turn is refused once a later turn of the session runs", async (t) => {
	const harness = await bridgeHarness(t);
	harness.bridge.updateServedTools(harness.config, "conv", harness.context);
	const endpoint = await harness.bind("conv", "s1");
	harness.turn("conv", "s1");
	const admitted = harness.lookedUp();
	const call = partialCall(t, endpoint.url, endpoint.headers);
	await admitted();
	harness.turn("conv", "s1");
	call.finish();
	const reply = await call.reply();
	assert.equal(reply.result.isError, true);
	assert.match(reply.result.content[0]?.text ?? "", /not running a turn/);
	assert.deepEqual(harness.dispatched, [], "the call never reaches the later turn");
});

void test("an HTTP tool call admitted and completed during one turn runs in that turn", async (t) => {
	const harness = await bridgeHarness(t);
	harness.bridge.updateServedTools(harness.config, "conv", harness.context);
	const endpoint = await harness.bind("conv", "s1");
	const live = harness.turn("conv", "s1");
	const admitted = harness.lookedUp();
	const call = partialCall(t, endpoint.url, endpoint.headers);
	await admitted();
	call.finish();
	await until(() => harness.dispatched.length > 0, "the call to be dispatched to its turn", 2000);
	assert.equal(harness.dispatched[0]?.turn, live);
	live.settlePiCall(harness.dispatched[0].id, { content: [{ type: "text", text: "ran" }] });
	assert.equal((await call.reply()).result.content[0]?.text, "ran");
});

/**
 * Authenticates on the stdio relay socket and sends all of an echo tools/call line but its last bytes; `finish`
 * sends them, and `reply` waits for the answer from when it is called.
 */
async function partialStdioCall(t: TestContext, socketPath: string, hello: object) {
	const socket = connect(socketPath);
	t.after(() => socket.destroy());
	await once(socket, "connect");
	socket.on("error", () => {});
	type Reply = { result: { content: Array<{ text: string }>; isError?: boolean } };
	const answered = new Promise<Reply>((resolve) =>
		createInterface({ input: socket })
			.on("line", (line) => resolve(JSON.parse(line) as Reply))
			.on("error", () => {}),
	);
	const line = `${JSON.stringify({ jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "echo", arguments: { text: "hi" } } })}\n`;
	socket.write(`${JSON.stringify(hello)}\n${line.slice(0, -5)}`);
	return {
		reply: () => within(answered, "the stdio tool call's reply", 2000).finally(() => socket.destroy()),
		finish: () => socket.write(line.slice(-5)),
	};
}

void test("a stdio tool call whose line starts during one turn is refused once a later turn of the session runs", async (t) => {
	const harness = await bridgeHarness(t, "stdio");
	harness.bridge.updateServedTools(harness.config, "conv", harness.context);
	const endpoint = await harness.bind("conv", "s1");
	harness.turn("conv", "s1");
	const admitted = harness.lookedUp();
	const call = await partialStdioCall(t, endpoint.socketPath, endpoint.hello);
	await admitted();
	harness.turn("conv", "s1");
	call.finish();
	const reply = await call.reply();
	assert.equal(reply.result.isError, true);
	assert.match(reply.result.content[0]?.text ?? "", /not running a turn/);
	assert.deepEqual(harness.dispatched, [], "the call never reaches the later turn");
});

void test("a stdio tool call started and completed during one turn runs in that turn", async (t) => {
	const harness = await bridgeHarness(t, "stdio");
	harness.bridge.updateServedTools(harness.config, "conv", harness.context);
	const endpoint = await harness.bind("conv", "s1");
	const live = harness.turn("conv", "s1");
	const admitted = harness.lookedUp();
	const call = await partialStdioCall(t, endpoint.socketPath, endpoint.hello);
	await admitted();
	call.finish();
	await until(() => harness.dispatched.length > 0, "the call to be dispatched to its turn", 2000);
	assert.equal(harness.dispatched[0]?.turn, live);
	live.settlePiCall(harness.dispatched[0].id, { content: [{ type: "text", text: "ran" }] });
	assert.equal((await call.reply()).result.content[0]?.text, "ran");
});

void test("served tool lists are dropped once no request, turn or MCP session refers to them, and on dispose", async (t) => {
	const harness = await bridgeHarness(t);
	const { bridge, config, context } = harness;
	bridge.updateServedTools(config, "kept", context);
	const kept = await harness.bind("kept", "s1");
	assert.deepEqual(await kept.listed(), ["echo"]);
	bridge.updateServedTools(config, "dropped", context);
	bridge.updateServedTools(config, "kept", context);
	assert.deepEqual(await (await harness.bind("dropped", "s2")).listed(), [], "a list nothing referred to was dropped");
	assert.deepEqual(await kept.listed(), ["echo"], "a bound session keeps its list");
	bridge.revokeSessionNonces(config, "s1");
	assert.deepEqual(await (await harness.bind("kept", "s3")).listed(), [], "the list went with its last session");
	bridge.updateServedTools(config, "after", context);
	assert.deepEqual(await (await harness.bind("after", "s4")).listed(), ["echo"]);
	bridge.dispose();
	assert.deepEqual(await (await harness.bind("after", "s5")).listed(), [], "dispose drops every list");
});
