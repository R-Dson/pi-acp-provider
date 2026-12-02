import test from "node:test";
import assert from "node:assert/strict";
import { getEventListeners } from "node:events";
import { fileURLToPath } from "node:url";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { normalizeContext } from "@earendil-works/pi-ai/utils/transcript";
import { isContextOverflow } from "@earendil-works/pi-ai";
import type {
	AssistantMessage,
	AssistantMessageEvent,
	AssistantMessageEventStream,
	Message,
	Model,
	Api,
} from "@earendil-works/pi-ai";
import { createAcpProvider, type AcpProviderOptions, type AcpProviderHandle } from "../src/provider.ts";
import { AGENT_PRESETS, type AcpAgentConfig } from "../src/config.ts";
import { compactInput, createAcpToolDefinition, redactSecrets, redactTitle, toToolResult, type AcpToolDetails } from "../src/native-tools.ts";
import { emptyToolContent, parseSessionUpdate } from "../src/acp.ts";
import { createTurnLifecycle } from "../src/live-turn.ts";
import { PendingSteers } from "../src/session-sync.ts";
import type { AcpClient } from "../src/acp-client.ts";
import { until } from "./helpers.ts";

const fakePath = fileURLToPath(new URL("./fake-agent.mjs", import.meta.url));

function fakeAgent(overrides: Partial<AcpAgentConfig> = {}): AcpAgentConfig {
	return {
		id: "fake",
		name: "Fake agent",
		command: process.execPath,
		args: [fakePath],
		env: {},
		authMethod: undefined,
		piTools: "off",
		mcpTransport: "stdio",
		systemPrompt: "prompt",
		sessionMeta: undefined,
		ownToolsOffMeta: undefined,
		...overrides,
	};
}

const handles: AcpProviderHandle[] = [];
test.afterEach(() => {
	for (const handle of handles.splice(0)) handle.dispose();
});

function makeProvider(
	agents: AcpAgentConfig[] = [fakeAgent()],
	extra: Omit<AcpProviderOptions, "config"> = {},
): AcpProviderHandle {
	const handle = createAcpProvider({ config: { agents, autoApproveTools: true, handshakeTimeoutMs: 8000, debug: false, nativeTools: false }, ...extra });
	handles.push(handle);
	return handle;
}

function firstModel(handle: AcpProviderHandle): Model<Api> {
	const model = handle.provider.getModels()[0];
	assert.ok(model);
	return model;
}

function userContext(text: string) {
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text }], timestamp: Date.now() }];
	return normalizeContext({ messages });
}

async function collect(stream: AssistantMessageEventStream): Promise<AssistantMessageEvent[]> {
	const events: AssistantMessageEvent[] = [];
	for await (const event of stream) events.push(event);
	return events;
}

async function lastEvent(handle: AcpProviderHandle, text: string, model = firstModel(handle)) {
	return (await collect(handle.provider.streamSimple(model, userContext(text), {}))).at(-1);
}

function messageText(message: AssistantMessage): string {
	return message.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("");
}

test("each configured agent is a model of the acp provider", () => {
	const handle = makeProvider([fakeAgent(), fakeAgent({ id: "other", name: "Other agent" })]);
	assert.equal(handle.provider.id, "acp");
	assert.deepEqual(
		handle.provider.getModels().map((model) => [model.provider, model.id, model.name]),
		[
			["acp", "fake", "Fake agent"],
			["acp", "other", "Other agent"],
		],
	);
});

test("happy path: ordered events, balanced blocks, zero usage", async () => {
	const handle = makeProvider();
	const events = await collect(handle.provider.streamSimple(firstModel(handle), userContext("hello there"), {}));
	const types = events.map((event) => event.type);

	assert.equal(types[0], "start");
	assert.equal(types.filter((type) => type === "start" || type === "done" || type === "error").length, 2);
	for (const kind of ["text", "thinking"] as const) {
		assert.equal(
			types.filter((type) => type === `${kind}_start`).length,
			types.filter((type) => type === `${kind}_end`).length,
			`unbalanced ${kind} blocks`,
		);
	}
	const last = events.at(-1);
	assert.equal(last?.type, "done");
	if (last?.type !== "done") return;
	assert.equal(last.message.stopReason, "stop");
	assert.equal(last.message.usage.totalTokens, 0);
	assert.ok(last.message.content.some((block) => block.type === "thinking" && block.thinking.includes("Considering")));
	const text = messageText(last.message);
	assert.match(text, /⚙️ Executing \[grep for secrets\]/);
	assert.match(text, /✓ grep for secrets: 3 matches\n/);
	assert.doesNotMatch(text, /second line/, "tool output is summarized to its first line");
	assert.match(text, /Hello world #\d+/);
});

test("context size comes from usage_update, not the turn's summed usage", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "USAGE please");
	assert.ok(last?.type === "done");
	const { usage } = last.message;
	assert.equal(usage.totalTokens, 1234);
	assert.equal(usage.output, 20);
	assert.equal(usage.input + usage.cacheRead + usage.cacheWrite, 1234);
});

for (const [label, options] of [
	["a live turn", {}],
	["an isolated request", { cacheRetention: "none" }],
] as const) {
	test(`a long tool loop's summed usage is not a context overflow (${label})`, async () => {
		const handle = makeProvider();
		const model = firstModel(handle);
		const events = await collect(handle.provider.streamSimple(model, userContext("LONGLOOP please"), options));
		const last = events.at(-1);
		assert.ok(last?.type === "done");
		const { usage } = last.message;
		assert.equal(usage.totalTokens, 100000);
		assert.equal(usage.output, 9000);
		assert.ok(usage.input + usage.cacheRead + usage.cacheWrite <= 100000);
		assert.ok(usage.input + usage.cacheRead <= model.contextWindow);
		assert.equal(isContextOverflow(last.message, model.contextWindow), false);
	});
}

async function refreshOffline(handle: AcpProviderHandle, stored?: Model<Api>[]): Promise<Model<Api>[]> {
	let published: Model<Api>[] = [];
	await handle.provider.refreshModels?.({
		allowNetwork: false,
		signal: new AbortController().signal,
		...(stored ? { stored: { models: stored, checkedAt: 0 } } : {}),
		publish: async ({ persist, update }) => {
			published = (persist?.models ?? []) as Model<Api>[];
			update?.();
			return true;
		},
	});
	return published;
}

for (const [label, options] of [
	["a live turn", {}],
	["an isolated request", { cacheRetention: "none" }],
] as const) {
	test(`the refreshed catalogue takes the window the agent reported (${label})`, async () => {
		const handle = makeProvider([fakeAgent(), fakeAgent({ id: "other", name: "Other agent" })]);
		const model = firstModel(handle);
		assert.equal(model.contextWindow, 128_000);
		const last = (await collect(handle.provider.streamSimple(model, userContext("USAGE please"), options))).at(-1);
		assert.ok(last?.type === "done");
		const published = await refreshOffline(handle);
		assert.deepEqual(published.map((entry) => [entry.id, entry.contextWindow]), [["fake", 200_000], ["other", 128_000]]);
		assert.deepEqual(handle.provider.getModels().map((entry) => entry.contextWindow), [200_000, 128_000]);
	});
}

test("a window reported for one of the agent's models applies to that model only", async () => {
	const handle = makeProvider([fakeAgent({ env: { FAKE_MODELS: "config" } })]);
	await handle.provider.refreshModels?.({ allowNetwork: true, signal: new AbortController().signal, publish: async ({ update }) => (update?.(), true) });
	const smart = handle.provider.getModels().find((entry) => entry.id === "fake/smart");
	assert.ok(smart);
	assert.ok((await lastEvent(handle, "USAGE please", smart))?.type === "done");
	const published = await refreshOffline(handle);
	assert.deepEqual(
		published.map((entry) => [entry.id, entry.contextWindow]),
		[["fake", 128_000], ["fake/fast", 128_000], ["fake/smart", 200_000]],
	);
});

test("a persisted reported window survives rediscovery", async () => {
	const handle = makeProvider();
	const stored = handle.provider.getModels().map((entry) => ({ ...entry, contextWindow: 200_000 }));
	await handle.provider.refreshModels?.({
		allowNetwork: true,
		signal: new AbortController().signal,
		stored: { models: stored, checkedAt: 0 },
		publish: async ({ update }) => (update?.(), true),
	});
	assert.equal(firstModel(handle).contextWindow, 200_000);
});

for (const size of ["1e999", "0", "-5", "12.5", '"200000"', "null"]) {
	test(`a reported size of ${size} keeps the configured window`, async () => {
		const handle = makeProvider([fakeAgent({ env: { FAKE_USAGE_SIZE: size } })]);
		assert.ok((await lastEvent(handle, "USAGE please"))?.type === "done");
		const published = await refreshOffline(handle);
		assert.deepEqual(published.map((entry) => [entry.id, entry.contextWindow]), [["fake", 128_000]]);
		assert.equal(JSON.parse(JSON.stringify(published))[0].contextWindow, 128_000);
	});
}

test("a persisted window that is not a positive integer is not restored", async () => {
	const handle = makeProvider();
	const stored = handle.provider.getModels().map((entry) => ({ ...entry, contextWindow: null as unknown as number }));
	const published = await refreshOffline(handle, stored);
	assert.deepEqual(published.map((entry) => [entry.id, entry.contextWindow]), [["fake", 128_000]]);
});

async function isolatedSessionParams(agent: AcpAgentConfig) {
	const handle = makeProvider([agent]);
	const last = (await collect(handle.provider.streamSimple(firstModel(handle), userContext("SESSIONINFO"), { cacheRetention: "none" }))).at(-1);
	assert.ok(last?.type === "done");
	return JSON.parse(messageText(last.message)) as { mcpServers: unknown[]; _meta?: unknown };
}

test("an isolated request runs with the agent's own tools off when its preset can turn them off", async () => {
	const claude = AGENT_PRESETS["claude-agent-acp"];
	assert.ok(claude?.ownToolsOffMeta && claude.sessionMeta);
	const params = await isolatedSessionParams(
		fakeAgent({ piTools: "pi", sessionMeta: claude.sessionMeta, ownToolsOffMeta: claude.ownToolsOffMeta }),
	);
	assert.deepEqual(params.mcpServers, []);
	assert.deepEqual(params._meta, {
		claudeCode: { options: { allowedTools: ["mcp__pi"], tools: [], strictMcpConfig: true } },
	});
});

test("an isolated request keeps the session params of an agent without a tools switch", async () => {
	const codex = AGENT_PRESETS["codex-acp"];
	assert.ok(codex && codex.ownToolsOffMeta === undefined);
	const params = await isolatedSessionParams(
		fakeAgent({ piTools: codex.piTools ?? "both", sessionMeta: { vendor: { option: true } }, ownToolsOffMeta: codex.ownToolsOffMeta }),
	);
	assert.deepEqual(params.mcpServers, []);
	assert.equal(params._meta, undefined);
});

test("without usage_update the turn's summed usage is reported unchanged", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "LONGLOOP NOUPDATE please");
	assert.ok(last?.type === "done");
	const { usage } = last.message;
	assert.deepEqual([usage.input, usage.output, usage.cacheRead, usage.cacheWrite], [2000, 9000, 4869752, 120000]);
	assert.equal(usage.totalTokens, 5000752);
});

test("agents run as separate processes with separate sessions", async () => {
	const handle = makeProvider([fakeAgent(), fakeAgent({ id: "other", name: "Other agent" })]);
	const [fake, other] = handle.provider.getModels();
	assert.ok(fake && other);
	const first = await lastEvent(handle, "one", fake);
	const second = await lastEvent(handle, "two", other);
	assert.ok(first?.type === "done" && second?.type === "done");
	// Each fake process counts its own turns, so both start at #0.
	assert.match(messageText(first.message), /#0/);
	assert.match(messageText(second.message), /#0/);
	assert.equal(second.message.model, "other");
});

/** Streams a SLOW prompt with `first`, and once it is under way an ECHO prompt with `second`; both to completion. */
async function overlapping(
	handle: AcpProviderHandle,
	first: { model: Model<Api>; sessionId?: string },
	second: { model: Model<Api>; sessionId?: string },
) {
	let started: () => void = () => {};
	const underWay = new Promise<void>((resolve) => (started = resolve));
	const slow = (async () => {
		const events: AssistantMessageEvent[] = [];
		for await (const event of handle.provider.streamSimple(first.model, userContext("SLOW one"), first.sessionId ? { sessionId: first.sessionId } : {})) {
			events.push(event);
			if (event.type === "thinking_delta") started();
		}
		started();
		return events.at(-1);
	})();
	await underWay;
	const echo = (await collect(handle.provider.streamSimple(second.model, userContext("ECHO two"), second.sessionId ? { sessionId: second.sessionId } : {}))).at(-1);
	return { slow: await slow, echo };
}

for (const sessionId of [undefined, "conv"]) {
	test(`concurrent streams on two agents both complete with their own output (${sessionId ? "same session id" : "no session id"})`, async () => {
		const handle = makeProvider([fakeAgent(), fakeAgent({ id: "other", name: "Other agent" })]);
		const [fake, other] = handle.provider.getModels();
		assert.ok(fake && other);
		const { slow, echo } = await overlapping(handle, { model: fake, ...(sessionId ? { sessionId } : {}) }, { model: other, ...(sessionId ? { sessionId } : {}) });
		assert.ok(slow?.type === "done", `the first stream ends with ${slow?.type}`);
		assert.match(messageText(slow.message), /Hello world #0/);
		assert.doesNotMatch(messageText(slow.message), /ECHO/);
		assert.ok(echo?.type === "done");
		assert.match(messageText(echo.message), /ECHO\[sess-1\]<<<.*ECHO two/s);
	});
}

test("a request replacing one paused in onPayload owns the turn, and the paused one ends aborted while its hook still waits", async () => {
	const handle = makeProvider();
	const model = firstModel(handle);
	let release: () => void = () => {};
	const gate = new Promise<void>((resolve) => (release = resolve));
	let paused: () => void = () => {};
	const reached = new Promise<void>((resolve) => (paused = resolve));
	const first = collect(
		handle.provider.streamSimple(model, userContext("ECHO first"), {
			sessionId: "conv",
			onPayload: async () => {
				paused();
				await gate;
				return undefined;
			},
		}),
	);
	await reached;
	let started: () => void = () => {};
	const underWay = new Promise<void>((resolve) => (started = resolve));
	const second = (async () => {
		const events: AssistantMessageEvent[] = [];
		for await (const event of handle.provider.streamSimple(model, userContext("SLOW second"), { sessionId: "conv" })) {
			events.push(event);
			if (event.type === "thinking_delta") started();
		}
		started();
		return events.at(-1);
	})();
	await underWay;
	const ended = await Promise.race([first, new Promise<undefined>((resolve) => setTimeout(() => resolve(undefined), 2000))]);
	release();
	const firstLast = ended?.at(-1);
	assert.ok(firstLast?.type === "error", `the replaced request ends with ${firstLast?.type ?? "nothing while its hook waits"}`);
	assert.equal(firstLast.reason, "aborted", firstLast.error.errorMessage ?? "");
	const secondLast = await second;
	assert.ok(secondLast?.type === "done", `the replacing request ends with ${secondLast?.type}`);
	assert.match(messageText(secondLast.message), /Hello world #0/);
});

test("concurrent streams on two conversations of one agent run in separate sessions", async () => {
	const handle = makeProvider();
	const model = firstModel(handle);
	const { slow, echo } = await overlapping(handle, { model, sessionId: "conv-a" }, { model, sessionId: "conv-b" });
	assert.ok(slow?.type === "done", `the first stream ends with ${slow?.type}`);
	assert.match(messageText(slow.message), /Hello world #0/);
	assert.doesNotMatch(messageText(slow.message), /ECHO/);
	assert.ok(echo?.type === "done");
	const echoSession = /ECHO\[(sess-\d+)\]<<<.*ECHO two/s.exec(messageText(echo.message))?.[1];
	assert.ok(echoSession);
	const again = (await collect(handle.provider.streamSimple(model, userContext("ECHO three"), { sessionId: "conv-a" }))).at(-1);
	assert.ok(again?.type === "done");
	const slowSession = /ECHO\[(sess-\d+)\]/.exec(messageText(again.message))?.[1];
	assert.ok(slowSession);
	assert.notEqual(slowSession, echoSession, "each conversation keeps its own ACP session");
});

test("each agent's session gets Pi's instructions even when session ids collide", async () => {
	const handle = makeProvider([fakeAgent(), fakeAgent({ id: "other", name: "Other agent" })]);
	const [fake, other] = handle.provider.getModels();
	assert.ok(fake && other);
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text: "ECHO hi" }], timestamp: Date.now() }];
	const context = normalizeContext({ systemPrompt: "Be brief.", messages });
	for (const model of [fake, other]) {
		const last = (await collect(handle.provider.streamSimple(model, context, {}))).at(-1);
		assert.ok(last?.type === "done");
		assert.match(messageText(last.message), /ECHO\[sess-1\]<<<.*<system-instructions>/s, `${model.id} gets the system prompt`);
	}
});

test("a tool call reported already completed renders its result", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "ONESHOT go");
	assert.ok(last?.type === "done");
	assert.match(messageText(last.message), /⚙️ Executing \[read notes\]\.\.\.\n✓ read notes: 2 notes\n/);
});

test("agentFor resolves bare and agent/model ids to their agent", () => {
	const handle = makeProvider([fakeAgent(), fakeAgent({ id: "other", name: "Other agent" })]);
	assert.equal(handle.agentFor("fake"), "fake");
	assert.equal(handle.agentFor("other/smart"), "other");
	assert.equal(handle.agentFor("ghost/smart"), undefined);
	assert.equal(handle.agentFor("fakeish"), undefined);
});

test("a model id without a configured agent fails cleanly", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "hi", { ...firstModel(handle), id: "ghost" });
	assert.equal(last?.type, "error");
	if (last?.type !== "error") return;
	assert.match(last.error.errorMessage ?? "", /Unknown ACP agent 'ghost'/);
});

test("abort mid-stream finalizes as aborted and the session survives", async () => {
	const handle = makeProvider();
	const model = firstModel(handle);
	const controller = new AbortController();
	const events: AssistantMessageEvent[] = [];
	for await (const event of handle.provider.streamSimple(model, userContext("SLOW abort me"), { signal: controller.signal })) {
		events.push(event);
		if (event.type === "thinking_delta") controller.abort();
	}
	const last = events.at(-1);
	assert.equal(last?.type, "error");
	if (last?.type !== "error") return;
	assert.equal(last.reason, "aborted");
	assert.equal(last.error.stopReason, "aborted");
	assert.equal((await lastEvent(handle, "still here"))?.type, "done");
});

test("after a reset, a restarted agent's session that reuses an old id gets the instructions and history again", async () => {
	const handle = makeProvider();
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text: "ECHO one" }], timestamp: Date.now() }];
	const run = async () =>
		(await collect(handle.provider.streamSimple(firstModel(handle), normalizeContext({ systemPrompt: "SYSTEM-RULES", messages }), {}))).at(-1);
	const first = await run();
	assert.ok(first?.type === "done");
	assert.match(messageText(first.message), /^ECHO\[sess-1\]<<<<system-instructions>/);
	handle.resetSession(process.cwd());
	// WHY: the fake numbers sessions per process, so once it restarts its next session is sess-1 again.
	assert.equal((await lastEvent(handle, "CRASH out"))?.type, "error");
	messages.push(first.message, { role: "user", content: [{ type: "text", text: "ECHO two" }], timestamp: Date.now() + 1 });
	const second = await run();
	assert.ok(second?.type === "done", JSON.stringify(second));
	assert.match(messageText(second.message), /^ECHO\[sess-1\]<<<<system-instructions>[\s\S]*SYSTEM-RULES[\s\S]*<conversation-history>[\s\S]*ECHO one[\s\S]*ECHO two>>>$/);
});

test("process crash surfaces as an error and the next prompt recovers", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "CRASH out");
	assert.equal(last?.type, "error");
	if (last?.type !== "error") return;
	assert.match(last.error.errorMessage ?? "", /Fake agent exited unexpectedly/);
	assert.equal((await lastEvent(handle, "after crash"))?.type, "done");
});

test("auth_required lists the agent's advertised auth methods", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "AUTH please");
	assert.equal(last?.type, "error");
	if (last?.type !== "error") return;
	assert.match(last.error.errorMessage ?? "", /Fake agent requires authentication/);
	assert.match(last.error.errorMessage ?? "", /'fake-login' \(Fake login: Pretend to sign in\)/);
});

test("a configured auth method signs in before the session is created", async () => {
	const handle = makeProvider([fakeAgent({ env: { FAKE_AUTH: "1" }, authMethod: "fake-login" })]);
	assert.equal((await lastEvent(handle, "hello"))?.type, "done");
});

test("RPC errors surface as stream errors", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "RPCERROR go");
	assert.equal(last?.type, "error");
	if (last?.type !== "error") return;
	assert.match(last.error.errorMessage ?? "", /fake rpc failure/);
});

test("a context without a user message fails before start", async () => {
	const handle = makeProvider();
	const events = await collect(handle.provider.streamSimple(firstModel(handle), normalizeContext({ messages: [] }), {}));
	assert.equal(events.length, 1);
	assert.equal(events[0]?.type, "error");
});

test("max_tokens maps to the length stop reason", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "MAXTOKENS hit");
	assert.equal(last?.type, "done");
	if (last?.type !== "done") return;
	assert.equal(last.reason, "length");
});

test("refusal stop reason surfaces as an error", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "REFUSAL please");
	assert.equal(last?.type, "error");
	if (last?.type !== "error") return;
	assert.match(last.error.errorMessage ?? "", /Fake agent refused/);
});

test("instrumentation hooks are honored", async () => {
	const handle = makeProvider();
	const payloads: unknown[] = [];
	const raws: unknown[] = [];
	const events = await collect(
		handle.provider.streamSimple(firstModel(handle), userContext("hook me"), {
			onPayload: (payload) => {
				payloads.push(payload);
				return undefined;
			},
			onProviderStreamEvent: (data) => {
				raws.push(data);
			},
		}),
	);
	assert.equal(events.at(-1)?.type, "done");
	assert.equal(payloads.length, 1);
	assert.match(JSON.stringify(payloads[0]), /"text":"hook me"/);
	assert.ok(raws.length >= 3);
});

test("a rejecting permission policy reaches the agent", async () => {
	const seen: string[] = [];
	const handle = makeProvider([fakeAgent()], {
		permissionPolicy: async (request, { agent }) => {
			seen.push(`${agent.id}:${request.title}`);
			return { outcome: "selected", optionId: "deny" };
		},
	});
	const last = await lastEvent(handle, "PERMISSION ask");
	assert.equal(last?.type, "done");
	if (last?.type !== "done") return;
	assert.match(messageText(last.message), /\[approved=deny\]/);
	assert.deepEqual(seen, ["fake:rm -rf build"]);
});

for (const [label, env, expected] of [
	["rejected", {}, /\[approved=deny\]/],
	["cancelled when it offers no reject option", { FAKE_PERMISSION_NO_REJECT: "1" }, /\[approved=cancelled\]/],
] as const) {
	test(`a permission request from an isolated request of an agent without a tools switch is ${label}, without the policy`, async () => {
		const codex = AGENT_PRESETS["codex-acp"];
		assert.ok(codex && codex.ownToolsOffMeta === undefined);
		const seen: string[] = [];
		const handle = makeProvider([fakeAgent({ piTools: codex.piTools ?? "both", ownToolsOffMeta: undefined, env })], {
			permissionPolicy: async (request) => {
				seen.push(request.title);
				return { outcome: "selected", optionId: "allow" };
			},
		});
		const last = (
			await collect(handle.provider.streamSimple(firstModel(handle), userContext("PERMISSION summarize"), { cacheRetention: "none" }))
		).at(-1);
		assert.ok(last?.type === "done");
		assert.match(messageText(last.message), expected);
		assert.deepEqual(seen, []);
		const live = await lastEvent(handle, "PERMISSION ask");
		assert.ok(live?.type === "done");
		assert.match(messageText(live.message), /\[approved=allow\]/, "live sessions still ask the policy");
		assert.deepEqual(seen, ["rm -rf build"]);
	});
}

test("aborting while a permission prompt is open answers it as cancelled", async () => {
	const controller = new AbortController();
	let policySignal: AbortSignal | undefined;
	const handle = makeProvider([fakeAgent()], {
		permissionPolicy: (_request, { signal }) => {
			policySignal = signal;
			controller.abort();
			// An interactive dialog that stays open until dismissed by the signal.
			return new Promise((resolve) =>
				signal?.addEventListener("abort", () => resolve({ outcome: "cancelled" }), { once: true }),
			);
		},
	});
	const events = await collect(
		handle.provider.streamSimple(firstModel(handle), userContext("PERMISSION then abort"), { signal: controller.signal }),
	);
	assert.equal(events.at(-1)?.type, "error");
	assert.ok(policySignal?.aborted);
	assert.equal((await lastEvent(handle, "next turn"))?.type, "done");
});

function modelsAgent(mode: "config" | "legacy"): AcpAgentConfig {
	return fakeAgent({ env: { FAKE_MODELS: mode } });
}

function storeContext(stored?: { models: readonly unknown[] }) {
	let published: { models: readonly unknown[] } | undefined;
	const context = {
		allowNetwork: true,
		signal: new AbortController().signal,
		...(stored ? { stored } : {}),
		publish: async (publication: { persist?: { models: readonly unknown[] } | null; update?: () => void }) => {
			published = publication.persist ?? undefined;
			publication.update?.();
			return true;
		},
	};
	return { context: context as never, persisted: () => published };
}

test("discovery lists the agent's models, grouped options flattened", async () => {
	const handle = makeProvider([modelsAgent("config")]);
	const { context, persisted } = storeContext();
	await handle.provider.refreshModels?.(context);
	const models = handle.provider.getModels();
	assert.deepEqual(
		models.map((model) => [model.id, model.name]),
		[
			["fake", "Fake agent"],
			["fake/fast", "Fast (Fake agent)"],
			["fake/smart", "Smart (Fake agent)"],
		],
	);
	assert.equal(models[1]?.reasoning, true);
	assert.deepEqual(models[1]?.thinkingLevelMap, {
		off: "none",
		minimal: null,
		low: "low",
		medium: "medium",
		high: "high",
		xhigh: null,
		max: null,
	});
	assert.equal(persisted()?.models.length, 3);
});

test("picking a discovered model and thinking level switches the session", async () => {
	const handle = makeProvider([modelsAgent("config")]);
	await handle.provider.refreshModels?.(storeContext().context);
	const smart = handle.provider.getModels().find((model) => model.id === "fake/smart");
	assert.ok(smart);
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text: "hi" }], timestamp: Date.now() }];
	const first = await collect(handle.provider.streamSimple(smart, normalizeContext({ messages }), { reasoning: "high" }));
	const done = first.at(-1);
	assert.ok(done?.type === "done");
	assert.match(messageText(done.message), /\[model=smart thought=high\]/);
	// The bare agent model goes back to the agent's default in the same conversation; no reasoning means off.
	messages.push(done.message, { role: "user", content: [{ type: "text", text: "again" }], timestamp: Date.now() + 1 });
	const back = (await collect(handle.provider.streamSimple(firstModel(handle), normalizeContext({ messages }), {}))).at(-1);
	assert.ok(back?.type === "done");
	assert.match(messageText(back.message), /\[model=fast thought=none\]/);
});

test("a reasoning option in the \"thinking\" category (Mistral Vibe) gives thinking levels", async () => {
	const handle = makeProvider([fakeAgent({ env: { FAKE_MODELS: "config", FAKE_THOUGHT_CATEGORY: "thinking" } })]);
	await handle.provider.refreshModels?.(storeContext().context);
	const smart = handle.provider.getModels().find((model) => model.id === "fake/smart");
	assert.ok(smart?.reasoning);
	assert.equal(smart.thinkingLevelMap?.high, "high");
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text: "hi" }], timestamp: Date.now() }];
	const done = (await collect(handle.provider.streamSimple(smart, normalizeContext({ messages }), { reasoning: "high" }))).at(-1);
	assert.ok(done?.type === "done");
	assert.match(messageText(done.message), /\[model=smart thought=high\]/);
});

test("each agent's bare model keeps its own session default, even when session ids collide", async () => {
	const handle = makeProvider([
		fakeAgent({ env: { FAKE_MODELS: "config", FAKE_DEFAULT_MODEL: "smart" } }),
		fakeAgent({ id: "other", name: "Other agent", env: { FAKE_MODELS: "config" } }),
	]);
	const [fake, other] = handle.provider.getModels();
	assert.ok(fake && other);
	// Both fake processes name their first session `sess-1`.
	const first = await lastEvent(handle, "hi", fake);
	const second = await lastEvent(handle, "hi", other);
	assert.ok(first?.type === "done" && second?.type === "done");
	assert.match(messageText(first.message), /\[model=smart /);
	assert.match(messageText(second.message), /\[model=fast /);
});

test("legacy models API is discovered and switched with session/set_model", async () => {
	const handle = makeProvider([modelsAgent("legacy")]);
	await handle.provider.refreshModels?.(storeContext().context);
	const ids = handle.provider.getModels().map((model) => model.id);
	assert.deepEqual(ids, ["fake", "fake/fast", "fake/smart"]);
	const smart = handle.provider.getModels()[2];
	assert.ok(smart && !smart.reasoning);
	const last = await lastEvent(handle, "hi", smart);
	assert.ok(last?.type === "done");
	assert.match(messageText(last.message), /\[model=smart/);
});

test("a model the agent does not offer fails with the available list", async () => {
	const handle = makeProvider([modelsAgent("config")]);
	const last = await lastEvent(handle, "hi", { ...firstModel(handle), id: "fake/ghost" });
	assert.ok(last?.type === "error");
	assert.match(last.error.errorMessage ?? "", /does not offer model 'ghost'. Available: fast, smart/);
});

function offeringAgent(models: string[], settingsLog: string): AcpAgentConfig {
	const thoughts = Object.fromEntries(models.map((id) => [id, null]));
	return fakeAgent({ env: { FAKE_MODELS: "config", FAKE_MODEL_THOUGHTS: JSON.stringify(thoughts), FAKE_SETTINGS_LOG: settingsLog } });
}

test("a model id that lost or gained a provider prefix selects the one offered model it names", async (t) => {
	for (const [offered, requested] of [
		[["fast", "gemini/gemini-4-hydrogen"], "gemini-4-hydrogen"],
		[["fast", "gemini-4-hydrogen"], "gemini/gemini-4-hydrogen"],
		[["fast", "proxy/vendor/model"], "model"],
		[["fast", "proxy/vendor/model"], "vendor/model"],
		[["other/m", "proxy/vendor/m"], "vendor/m"],
	] as const) {
		const settings = settingsLogPath();
		t.after(settings.cleanup);
		const logs: string[] = [];
		const handle = makeProvider([offeringAgent([...offered], settings.path)], { log: (message) => logs.push(message) });
		const last = await lastEvent(handle, "hi", { ...firstModel(handle), id: `fake/${requested}` });
		assert.ok(last?.type === "done", `${requested}: ${last?.type === "error" ? last.error.errorMessage : ""}`);
		assert.ok(messageText(last.message).includes(`[model=${offered[1]} `), messageText(last.message));
		assert.deepEqual(settings.read(), [`model=${offered[1]}`]);
		assert.ok(logs.some((message) => message.includes(`model '${requested}' is offered as '${offered[1]}'`)), logs.join("\n"));
	}
});

test("an exact model id wins over a provider-prefixed one", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	const handle = makeProvider([offeringAgent(["m", "a/m"], settings.path)]);
	const last = await lastEvent(handle, "hi", { ...firstModel(handle), id: "fake/m" });
	assert.ok(last?.type === "done");
	assert.deepEqual(settings.read(), ["model=m"]);
});

test("a model id that matches several offered models, or only one under another provider, is refused", async (t) => {
	for (const [offered, requested] of [
		[["a/m", "b/m"], "m"],
		[["x/vendor/m", "y/vendor/m"], "vendor/m"],
		[["a/m", "b/m"], "c/m"],
		[["fast", "b/m"], "a/m"],
		[["fast", "proxy/b/m"], "a/m"],
		[["fast", "xm"], "m"],
	] as const) {
		const settings = settingsLogPath();
		t.after(settings.cleanup);
		const handle = makeProvider([offeringAgent([...offered], settings.path)]);
		const last = await lastEvent(handle, "hi", { ...firstModel(handle), id: `fake/${requested}` });
		assert.ok(last?.type === "error", requested);
		assert.equal(last.error.errorMessage, `Fake agent does not offer model '${requested}'. Available: ${offered.join(", ")}.`);
		assert.deepEqual(settings.read(), []);
	}
});

test("stored models are restored without spawning when network is not allowed", async () => {
	const discovered = makeProvider([modelsAgent("config")]);
	const first = storeContext();
	await discovered.provider.refreshModels?.(first.context);
	const stored = first.persisted();
	assert.ok(stored);

	const offline = makeProvider([fakeAgent({ command: "/nonexistent/agent" })]);
	const { context } = storeContext(stored);
	await offline.provider.refreshModels?.({ ...(context as object), allowNetwork: false } as never);
	assert.deepEqual(
		offline.provider.getModels().map((model) => model.id),
		["fake", "fake/fast", "fake/smart"],
	);
	assert.equal(offline.provider.getModels()[1]?.thinkingLevelMap?.high, "high");
});

test("stored models passed at creation are listed before any refresh", async () => {
	const discovered = makeProvider([modelsAgent("config")]);
	const first = storeContext();
	await discovered.provider.refreshModels?.(first.context);
	const stored = first.persisted()?.models as Model<Api>[] | undefined;
	assert.ok(stored);

	const seeded = makeProvider([fakeAgent({ command: "/nonexistent/agent" })], { storedModels: stored });
	assert.deepEqual(
		seeded.provider.getModels().map((model) => model.id),
		["fake", "fake/fast", "fake/smart"],
	);
});

test("a refresh does not adopt a stored model missing a field Pi reads", async () => {
	const handle = makeProvider([fakeAgent({ command: "/nonexistent/agent" })]);
	const valid = { ...firstModel(handle), id: "fake/kept", name: "Kept" };
	const { input: _input, ...noInput } = { ...valid, id: "fake/noinput", name: "No input" };
	const published = await refreshOffline(handle, [firstModel(handle), valid, noInput as Model<Api>]);
	assert.deepEqual(published.map((model) => model.id), ["fake", "fake/kept"]);
	assert.deepEqual(handle.provider.getModels().map((model) => model.id), ["fake", "fake/kept"]);
	assert.ok(handle.provider.getModels().every((model) => Array.isArray(model.input)));
});

test("a refresh whose publication Pi rejects changes nothing, so a newer refresh persists the newer catalogue", async () => {
	const base = { ...makeProvider([fakeAgent({ command: "/nonexistent/agent" })]).provider.getModels()[0]! };
	const at = (id: string, contextWindow = 128_000): Model<Api> => ({ ...base, id, name: id, contextWindow });
	const handle = makeProvider([fakeAgent({ command: "/nonexistent/agent" })], { storedModels: [at("fake"), at("fake/startup", 50_000)] });
	const refresh = (models: Model<Api>[], accept: boolean) => {
		let persisted: readonly Model<Api>[] = [];
		return handle.provider
			.refreshModels?.({
				allowNetwork: false,
				signal: new AbortController().signal,
				stored: { models, checkedAt: 0 },
				publish: async ({ persist, update }) => {
					persisted = (persist?.models ?? []) as Model<Api>[];
					if (accept) update?.();
					return accept;
				},
			})
			.then(() => persisted) ?? Promise.resolve(persisted);
	};
	await refresh([at("fake"), at("fake/old")], false);
	assert.deepEqual(
		handle.provider.getModels().map((model) => [model.id, model.contextWindow]),
		[["fake", 128_000], ["fake/startup", 50_000]],
		"the rejected refresh left the catalogue as it was",
	);
	const persisted = await refresh([at("fake"), at("fake/new")], true);
	assert.deepEqual(persisted.map((model) => model.id), ["fake", "fake/new"]);
	assert.deepEqual(handle.provider.getModels().map((model) => [model.id, model.contextWindow]), [["fake", 128_000], ["fake/new", 128_000]]);
});

test("a window a turn reports while discovery runs is the one persisted and listed", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const handle = makeProvider([fakeAgent({ env: { FAKE_GATE_DIR: gateDir, FAKE_HOLD_SESSION_N: "2" } })]);
	assert.ok((await lastEvent(handle, "hi"))?.type === "done", "a turn opens the conversation's session first");
	const stored = handle.provider.getModels().map((entry) => ({ ...entry, contextWindow: 50_000 }));
	let persisted: readonly Model<Api>[] = [];
	const refresh = handle.provider.refreshModels?.({
		allowNetwork: true,
		signal: new AbortController().signal,
		stored: { models: stored, checkedAt: 0 },
		publish: async ({ persist, update }) => {
			persisted = (persist?.models ?? []) as Model<Api>[];
			update?.();
			return true;
		},
	});
	await until(() => existsSync(join(gateDir, "session-new-held")), "discovery's session/new");
	assert.ok((await lastEvent(handle, "USAGE please"))?.type === "done", "the turn reports a 200000 window");
	writeFileSync(join(gateDir, "session-new-release"), "");
	await refresh;
	assert.deepEqual(persisted.map((entry) => [entry.id, entry.contextWindow]), [["fake", 200_000]]);
	assert.deepEqual(handle.provider.getModels().map((entry) => [entry.id, entry.contextWindow]), [["fake", 200_000]]);
});

test("agents without model support list only their default model after discovery", async () => {
	const handle = makeProvider();
	await handle.provider.refreshModels?.(storeContext().context);
	assert.deepEqual(handle.provider.getModels().map((model) => model.id), ["fake"]);
});

const PER_MODEL_THOUGHTS = JSON.stringify({ fast: null, hydrogen: ["low", "medium", "high", "xhigh"], carbon: ["low", "medium", "high"] });

function perModelAgent(settingsLog: string, extraEnv: Record<string, string> = {}): AcpAgentConfig {
	return fakeAgent({ env: { FAKE_MODELS: "config", FAKE_MODEL_THOUGHTS: PER_MODEL_THOUGHTS, FAKE_SETTINGS_LOG: settingsLog, ...extraEnv } });
}

function settingsLogPath(): { path: string; read: () => string[]; cleanup: () => void } {
	const dir = mkdtempSync(join(tmpdir(), "acp-settings-"));
	const path = join(dir, "settings.log");
	return {
		path,
		read: () => (existsSync(path) ? readFileSync(path, "utf8").split("\n").filter(Boolean) : []),
		cleanup: () => rmSync(dir, { recursive: true, force: true }),
	};
}

test("discovery reads each model's own thought_level and restores the initial model", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	const handle = makeProvider([perModelAgent(settings.path)]);
	await handle.provider.refreshModels?.(storeContext().context);
	const byId = new Map(handle.provider.getModels().map((model) => [model.id, model]));
	assert.deepEqual([...byId.keys()], ["fake", "fake/fast", "fake/hydrogen", "fake/carbon"]);

	// The bare model is the initial one (fast), which offers no reasoning option.
	assert.equal(byId.get("fake")?.reasoning, false);
	assert.equal(byId.get("fake")?.thinkingLevelMap, undefined);
	assert.equal(byId.get("fake/fast")?.reasoning, false);
	assert.equal(byId.get("fake/fast")?.thinkingLevelMap, undefined);

	const hydrogen = byId.get("fake/hydrogen");
	assert.equal(hydrogen?.reasoning, true);
	assert.deepEqual(hydrogen?.thinkingLevelMap, { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: "xhigh", max: null });
	const carbon = byId.get("fake/carbon");
	assert.equal(carbon?.reasoning, true);
	assert.deepEqual(carbon?.thinkingLevelMap, { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: null, max: null });

	// Visits each non-current model once, then switches back to the initial one.
	assert.deepEqual(settings.read(), ["model=hydrogen", "model=carbon", "model=fast"]);
	const last = await lastEvent(handle, "hi");
	assert.ok(last?.type === "done");
	assert.match(messageText(last.message), /\[model=fast /);
	assert.deepEqual(settings.read(), ["model=hydrogen", "model=carbon", "model=fast"]);
});

test("discovery starting on a reasoning model gives the bare model that model's levels", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	const handle = makeProvider([perModelAgent(settings.path, { FAKE_DEFAULT_MODEL: "carbon" })]);
	await handle.provider.refreshModels?.(storeContext().context);
	const byId = new Map(handle.provider.getModels().map((model) => [model.id, model]));
	assert.equal(byId.get("fake")?.reasoning, true);
	assert.equal(byId.get("fake")?.thinkingLevelMap?.xhigh, null);
	assert.equal(byId.get("fake/fast")?.reasoning, false);
	assert.equal(byId.get("fake/hydrogen")?.thinkingLevelMap?.xhigh, "xhigh");
	assert.deepEqual(settings.read(), ["model=fast", "model=hydrogen", "model=carbon"]);
});

test("discovery after a request moved the shared session to a reasoning model probes its own session", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	const handle = makeProvider([perModelAgent(settings.path)]);
	// A stream without a Pi session id moves the "" session from its initial model (fast) to hydrogen.
	const moved = await lastEvent(handle, "hi", { ...firstModel(handle), id: "fake/hydrogen" });
	assert.ok(moved?.type === "done");
	assert.match(messageText(moved.message), /\[model=hydrogen /);

	await handle.provider.refreshModels?.(storeContext().context);
	const byId = new Map(handle.provider.getModels().map((model) => [model.id, model]));
	assert.equal(byId.get("fake")?.reasoning, false);
	assert.equal(byId.get("fake")?.thinkingLevelMap, undefined);
	assert.equal(byId.get("fake/fast")?.reasoning, false);
	assert.equal(byId.get("fake/hydrogen")?.thinkingLevelMap?.xhigh, "xhigh");
	assert.equal(byId.get("fake/carbon")?.thinkingLevelMap?.xhigh, null);
	// Discovery starts its own session on the initial model and ends back on it.
	assert.deepEqual(settings.read(), ["model=hydrogen", "model=hydrogen", "model=carbon", "model=fast"]);
});

test("a model that fails to switch during discovery falls back to the initial model's levels", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	const logs: string[] = [];
	const handle = makeProvider([perModelAgent(settings.path, { FAKE_DEFAULT_MODEL: "hydrogen", FAKE_FAIL_MODEL: "carbon" })], {
		log: (message) => logs.push(message),
	});
	await handle.provider.refreshModels?.(storeContext().context);
	const byId = new Map(handle.provider.getModels().map((model) => [model.id, model]));
	assert.deepEqual([...byId.keys()], ["fake", "fake/fast", "fake/hydrogen", "fake/carbon"]);
	assert.equal(byId.get("fake/fast")?.reasoning, false);
	assert.equal(byId.get("fake/hydrogen")?.thinkingLevelMap?.xhigh, "xhigh");
	// Carbon could not be inspected, so it takes the initial model's (hydrogen's) levels.
	assert.equal(byId.get("fake/carbon")?.reasoning, true);
	assert.equal(byId.get("fake/carbon")?.thinkingLevelMap?.xhigh, "xhigh");
	assert.equal(byId.get("fake")?.thinkingLevelMap?.xhigh, "xhigh");
	assert.ok(logs.some((message) => /could not switch to model 'carbon' during discovery/.test(message)), logs.join("\n"));
	assert.ok(!logs.some((message) => /model discovery failed/.test(message)), logs.join("\n"));
	assert.deepEqual(settings.read(), ["model=fast", "model=carbon", "model=hydrogen"]);
});

test("a single-model agent is discovered without switching models", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	const handle = makeProvider([
		fakeAgent({
			env: { FAKE_MODELS: "config", FAKE_MODEL_THOUGHTS: JSON.stringify({ fast: ["low", "high"] }), FAKE_SETTINGS_LOG: settings.path },
		}),
	]);
	await handle.provider.refreshModels?.(storeContext().context);
	const fast = handle.provider.getModels().find((model) => model.id === "fake/fast");
	assert.equal(fast?.thinkingLevelMap?.high, "high");
	assert.deepEqual(settings.read(), []);
});

test("an agent slash command sent as the prompt returns the agent's output", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "/context");
	assert.ok(last?.type === "done");
	assert.equal(messageText(last.message), "context: 42%");
	assert.deepEqual((await handle.commands("fake")).map((command) => command.name), ["context", "session"]);
});

/** Plays Pi's agent loop: answers each mirrored tool call and calls the provider again until the turn ends. */
async function nativeTurn(handle: AcpProviderHandle, text: string) {
	const model = firstModel(handle);
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text }], timestamp: Date.now() }];
	const finals: AssistantMessageEvent[] = [];
	const results: { args: unknown; details: AcpToolDetails; isError: boolean }[] = [];
	for (let step = 0; step < 10; step++) {
		const last = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages }), {}))).at(-1);
		assert.ok(last);
		finals.push(last);
		if (last.type !== "done" || last.reason !== "toolUse") return { finals, results };
		messages.push(last.message);
		for (const block of last.message.content) {
			if (block.type !== "toolCall") continue;
			const result = toToolResult(await handle.awaitTool(block.id, undefined, () => {}));
			results.push({ args: block.arguments, details: result.details, isError: result.isError === true });
			messages.push({
				role: "toolResult",
				toolCallId: block.id,
				toolName: block.name,
				content: result.content,
				details: result.details,
				isError: result.isError === true,
				timestamp: Date.now(),
			} as Message);
		}
	}
	assert.fail("the turn did not end");
}

test("native tools: a tool call ends the message and the turn continues after its result", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { finals, results } = await nativeTurn(handle, "hello");
	assert.deepEqual(
		finals.map((event) => (event.type === "done" ? event.reason : event.type)),
		["toolUse", "stop"],
	);
	const first = finals[0];
	assert.ok(first?.type === "done");
	assert.ok(first.message.content.some((block) => block.type === "thinking"));
	const call = first.message.content.at(-1);
	assert.ok(call?.type === "toolCall");
	assert.equal(call.name, "acp_tool");
	assert.deepEqual(call.arguments, { agent: "fake", title: "grep for secrets", kind: "search" });
	assert.equal(results[0]?.details.status, "completed");
	assert.equal(results[0]?.details.output, "3 matches\nsecond line");
	const last = finals[1];
	assert.ok(last?.type === "done");
	assert.doesNotMatch(messageText(last.message), /Executing/);
	assert.match(messageText(last.message), /^Hello world #\d+$/);
});

test("native tools: each new tool call gets its own message", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { finals, results } = await nativeTurn(handle, "ONESHOT go");
	assert.deepEqual(
		finals.map((event) => (event.type === "done" ? event.reason : event.type)),
		["toolUse", "toolUse", "stop"],
	);
	assert.deepEqual(
		results.map((result) => (result.args as { title: string }).title),
		["read notes", "grep for secrets"],
	);
});

test("native tools: an edit returns a display diff", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { results } = await nativeTurn(handle, "DIFF go");
	const edit = results[0];
	assert.ok(edit);
	assert.deepEqual((edit.args as { locations: unknown }).locations, [{ path: "/tmp/notes.txt", line: 2 }]);
	assert.equal(edit.details.diffs[0]?.path, "/tmp/notes.txt");
	assert.match(edit.details.diffs[0]?.diff ?? "", /-.*two/);
	assert.match(edit.details.diffs[0]?.diff ?? "", /\+.*TWO/);
});

test("native tools: aborting while Pi waits on a mirrored call aborts the turn", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const model = firstModel(handle);
	const first = (await collect(handle.provider.streamSimple(model, userContext("SLOW go"), {}))).at(-1);
	assert.ok(first?.type === "done" && first.reason === "toolUse");
	const call = first.message.content.at(-1);
	assert.ok(call?.type === "toolCall");
	const controller = new AbortController();
	const waiting = handle.awaitTool(call.id, controller.signal, () => {});
	controller.abort();
	await assert.rejects(waiting, /aborted/);
	assert.equal((await nativeTurn(handle, "after tool abort")).finals.at(-1)?.type, "done");
});

test("native tools: multiple sequential tool calls in one ACP turn", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { finals, results } = await nativeTurn(handle, "MULTITOOL go");
	assert.deepEqual(
		finals.map((event) => (event.type === "done" ? event.reason : event.type)),
		["toolUse", "toolUse", "toolUse", "stop"],
	);
	assert.deepEqual(
		results.map((result) => [(result.args as { title: string }).title, result.details.output]),
		[
			["step one", "first done"],
			["step two", "second done"],
			["step three", "third done"],
		],
	);
	const last = finals.at(-1);
	assert.ok(last?.type === "done");
	assert.equal(messageText(last.message), "All three complete.");
});

test("native tools: multiple tool calls with overlapping execution", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { finals, results } = await nativeTurn(handle, "OVERLAPTOOLS go");
	assert.deepEqual(
		finals.map((event) => (event.type === "done" ? event.reason : event.type)),
		["toolUse", "toolUse", "stop"],
	);
	assert.deepEqual(
		results.map((result) => [(result.args as { title: string }).title, result.details.output]),
		[
			["outer scan", "outer output"],
			["inner read", "inner output"],
		],
	);
	const last = finals.at(-1);
	assert.ok(last?.type === "done");
	assert.equal(messageText(last.message), "Overlapped complete.");
});

test("native tools: cancellation while waiting for a permission response", async () => {
	const controller = new AbortController();
	let policySignal: AbortSignal | undefined;
	const handle = makeProvider([fakeAgent()], {
		nativeTools: () => true,
		permissionPolicy: (_request, { signal }) => {
			policySignal = signal;
			controller.abort();
			return new Promise((resolve) =>
				signal?.addEventListener("abort", () => resolve({ outcome: "cancelled" }), { once: true }),
			);
		},
	});
	const events = await collect(
		handle.provider.streamSimple(firstModel(handle), userContext("PERMISSION native abort"), { signal: controller.signal }),
	);
	const last = events.at(-1);
	assert.equal(last?.type, "error");
	if (last?.type === "error") assert.equal(last.reason, "aborted");
	assert.ok(policySignal?.aborted);
	const next = await nativeTurn(handle, "after permission abort");
	assert.equal(next.finals.at(-1)?.type, "done");
});

test("native tools: ACP completion while a mirror tool is still waiting", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { finals, results } = await nativeTurn(handle, "UNFINALIZED SLOW go");
	assert.deepEqual(
		finals.map((event) => (event.type === "done" ? event.reason : event.type)),
		["toolUse", "stop"],
	);
	assert.equal(results[0]?.details.status, "in_progress");
	assert.equal(results[0]?.details.output, "partial progress");
	const last = finals.at(-1);
	assert.ok(last?.type === "done");
	assert.equal(messageText(last.message), "Done anyway.");
});

test("native tools: a new user prompt waits for a settling previous turn", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const model = firstModel(handle);
	const first = (await collect(handle.provider.streamSimple(model, userContext("SLOW first"), {}))).at(-1);
	assert.ok(first?.type === "done" && first.reason === "toolUse");
	// Start a brand-new user prompt immediately while the previous turn is still active and settling.
	const second = await nativeTurn(handle, "second turn");
	const last = second.finals.at(-1);
	assert.ok(last?.type === "done" && last.reason === "stop");
	assert.match(messageText(last.message), /Hello world #\d+/);
});

test("native tools: agent failure between tool calls surfaces cleanly and next turn recovers", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { finals, results } = await nativeTurn(handle, "FAILBETWEEN SLOW go");
	assert.equal(results.length, 1);
	assert.equal(results[0]?.details.output, "ok before failure");
	const last = finals.at(-1);
	assert.equal(last?.type, "error");
	if (last?.type === "error") assert.match(last.error.errorMessage ?? "", /failed between tools/);
	const recovered = await nativeTurn(handle, "after fail between");
	assert.equal(recovered.finals.at(-1)?.type, "done");
});

test("native tools: switching agents while a previous turn is still active keeps both turns isolated", async () => {
	const handle = makeProvider(
		[fakeAgent({ id: "alpha", name: "Alpha" }), fakeAgent({ id: "beta", name: "Beta" })],
		{ nativeTools: () => true },
	);
	const [alpha, beta] = handle.provider.getModels();
	assert.ok(alpha && beta);

	const alphaMessages: Message[] = [{ role: "user", content: [{ type: "text", text: "SLOW alpha" }], timestamp: Date.now() }];
	const alphaFirst = (await collect(handle.provider.streamSimple(alpha, normalizeContext({ messages: alphaMessages }), {}))).at(-1);
	assert.ok(alphaFirst?.type === "done" && alphaFirst.reason === "toolUse");
	const alphaCall = alphaFirst.message.content.at(-1);
	assert.ok(alphaCall?.type === "toolCall");

	// While alpha's mirror tool is pending, run a full native turn on beta.
	const betaMessages: Message[] = [{ role: "user", content: [{ type: "text", text: "beta turn" }], timestamp: Date.now() }];
	const betaFirst = (await collect(handle.provider.streamSimple(beta, normalizeContext({ messages: betaMessages }), {}))).at(-1);
	assert.ok(betaFirst?.type === "done" && betaFirst.reason === "toolUse");
	const betaCall = betaFirst.message.content.at(-1);
	assert.ok(betaCall?.type === "toolCall");
	const betaResult = toToolResult(await handle.awaitTool(betaCall.id, undefined, () => {}));
	assert.equal(betaResult.details.status, "completed");
	betaMessages.push(betaFirst.message, {
		role: "toolResult",
		toolCallId: betaCall.id,
		toolName: betaCall.name,
		content: betaResult.content,
		details: betaResult.details,
		isError: false,
		timestamp: Date.now(),
	} as Message);
	const betaEnd = (await collect(handle.provider.streamSimple(beta, normalizeContext({ messages: betaMessages }), {}))).at(-1);
	assert.ok(betaEnd?.type === "done" && betaEnd.reason === "stop");

	// Alpha's earlier mirrored tool call still resolves against alpha's turn and completes cleanly.
	const alphaResult = toToolResult(await handle.awaitTool(alphaCall.id, undefined, () => {}));
	assert.equal(alphaResult.details.status, "completed");
	assert.equal(alphaResult.details.output, "3 matches\nsecond line");
	alphaMessages.push(alphaFirst.message, {
		role: "toolResult",
		toolCallId: alphaCall.id,
		toolName: alphaCall.name,
		content: alphaResult.content,
		details: alphaResult.details,
		isError: false,
		timestamp: Date.now(),
	} as Message);
	const alphaEnd = (await collect(handle.provider.streamSimple(alpha, normalizeContext({ messages: alphaMessages }), {}))).at(-1);
	assert.ok(alphaEnd?.type === "done" && alphaEnd.reason === "stop");
});

test("native tools: buffered updates enrich tool metadata before mirroring", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { results } = await nativeTurn(handle, "ENRICH SLOW go");
	assert.equal(results.length, 2);
	assert.deepEqual(results[1]?.args, {
		agent: "fake",
		title: "enriched edit",
		kind: "edit",
		locations: [{ path: "/tmp/enriched.ts", line: 12 }],
		input: { path: "/tmp/enriched.ts" },
	});
});

test("native tools: abort listeners are removed after each attachment ends", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const model = firstModel(handle);
	const controller = new AbortController();

	const messages: Message[] = [{ role: "user", content: [{ type: "text", text: "MULTITOOL go" }], timestamp: Date.now() }];
	const abortListeners = (): number => getEventListeners(controller.signal, "abort").length;
	for (let step = 0; step < 5; step++) {
		const last = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages }), { signal: controller.signal }))).at(-1);
		assert.ok(last);
		// While Pi runs a mirrored call the turn has no attached message, so one binding keeps it cancellable; it is replaced, never stacked.
		if (last.type === "done" && last.reason === "toolUse") assert.equal(abortListeners(), 1, `expected one abort listener while step ${step} is mirrored`);
		else assert.equal(abortListeners(), 0, `expected no abort listener once the turn ended at step ${step}`);
		if (last.type !== "done" || last.reason !== "toolUse") break;
		messages.push(last.message);
		const call = last.message.content.at(-1);
		assert.ok(call?.type === "toolCall");
		const result = toToolResult(await handle.awaitTool(call.id, undefined, () => {}));
		messages.push({
			role: "toolResult",
			toolCallId: call.id,
			toolName: call.name,
			content: result.content,
			details: result.details,
			isError: false,
			timestamp: Date.now(),
		} as Message);
	}
	assert.equal(abortListeners(), 0);
});

test("native tools: two conversations' mirrored calls get distinct ids and stay with their own turn", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const model = firstModel(handle);
	const opening = async (text: string, sessionId: string) => {
		const messages: Message[] = [{ role: "user", content: [{ type: "text", text }], timestamp: Date.now() }];
		const last = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages }), { sessionId }))).at(-1);
		assert.ok(last?.type === "done" && last.reason === "toolUse");
		const call = last.message.content.at(-1);
		assert.ok(call?.type === "toolCall");
		return { messages: [...messages, last.message], call };
	};
	const a = await opening("go a", "conv-a");
	const b = await opening("go b", "conv-b");
	assert.notEqual(a.call.id, b.call.id, "the agent reported both calls as t1");
	const controller = new AbortController();
	const waiting = handle.awaitTool(b.call.id, controller.signal, () => {});
	controller.abort();
	await assert.rejects(waiting, /aborted/);
	const result = toToolResult(await handle.awaitTool(a.call.id, undefined, () => {}));
	assert.equal(result.details.output, "3 matches\nsecond line");
	a.messages.push({
		role: "toolResult",
		toolCallId: a.call.id,
		toolName: a.call.name,
		content: result.content,
		details: result.details,
		isError: false,
		timestamp: Date.now(),
	} as Message);
	const last = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages: a.messages }), { sessionId: "conv-a" }))).at(-1);
	assert.ok(last?.type === "done", `conversation a ends with ${last?.type}`);
	assert.match(messageText(last.message), /^Hello world #\d+$/);
});

test("a prompt prepared before the agent restarted is not sent into another conversation's new session of the same id", async () => {
	const handle = makeProvider();
	const model = firstModel(handle);
	let release: () => void = () => {};
	const gate = new Promise<void>((resolve) => (release = resolve));
	let paused: () => void = () => {};
	const reached = new Promise<void>((resolve) => (paused = resolve));
	const held = collect(
		handle.provider.streamSimple(model, userContext("ECHO held"), {
			sessionId: "conv-a",
			onPayload: async () => {
				paused();
				await gate;
				return undefined;
			},
		}),
	);
	await reached;
	const crashed = (await collect(handle.provider.streamSimple(model, userContext("CRASH now"), { sessionId: "conv-b" }))).at(-1);
	assert.equal(crashed?.type, "error");
	const fresh = (await collect(handle.provider.streamSimple(model, userContext("ECHO fresh"), { sessionId: "conv-c" }))).at(-1);
	assert.ok(fresh?.type === "done");
	assert.match(messageText(fresh.message), /^ECHO\[sess-1\]<<</, "the respawned agent reuses the held request's session id");
	release();
	const last = (await held).at(-1);
	assert.ok(last?.type === "error", `the held request ends with ${last?.type}: ${last?.type === "done" ? messageText(last.message) : ""}`);
	assert.match(last.error.errorMessage ?? "", /session sess-1 ended while the request was being prepared/);
	const after = (await collect(handle.provider.streamSimple(model, userContext("ECHO after"), { sessionId: "conv-c" }))).at(-1);
	assert.ok(after?.type === "done");
	assert.doesNotMatch(messageText(after.message), /ECHO held/);
});

test("a replacement's model is applied after a superseded request's settings change lands", async (t) => {
	const received = settingsLogPath();
	const applied = settingsLogPath();
	t.after(received.cleanup);
	t.after(applied.cleanup);
	const handle = makeProvider([
		fakeAgent({ env: { FAKE_MODELS: "config", FAKE_SETTING_DELAY: "300", FAKE_SETTINGS_LOG: received.path, FAKE_SETTINGS_APPLIED_LOG: applied.path } }),
	]);
	await handle.provider.refreshModels?.(storeContext().context);
	const smart = handle.provider.getModels().find((candidate) => candidate.id === "fake/smart");
	assert.ok(smart);
	const bare = firstModel(handle);
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text: "hi" }], timestamp: Date.now() }];
	const warm = (await collect(handle.provider.streamSimple(bare, normalizeContext({ messages }), { sessionId: "conv" }))).at(-1);
	assert.ok(warm?.type === "done");
	assert.match(messageText(warm.message), /\[model=fast /);
	messages.push(warm.message, { role: "user", content: [{ type: "text", text: "SLOW again" }], timestamp: Date.now() + 1 });
	// WHY: only lines logged from here on count, so no earlier settings change can satisfy the waits below.
	const receivedBefore = received.read().length;
	const appliedBefore = applied.read().length;
	const superseded = collect(handle.provider.streamSimple(smart, normalizeContext({ messages }), { sessionId: "conv" }));
	await until(() => received.read().slice(receivedBefore).includes("model=smart"), "the superseded request's model change to reach the agent");
	// WHY: the fake reads its model when a prompt starts, so the replacement's prompt waits until the
	// superseded change has landed; a replacement that skipped its own change would then run on smart.
	const replacement = (
		await collect(
			handle.provider.streamSimple(bare, normalizeContext({ messages }), {
				sessionId: "conv",
				onPayload: async () => {
					await until(() => applied.read().slice(appliedBefore).includes("model=smart"), "the superseded model change to land");
					return undefined;
				},
			}),
		)
	).at(-1);
	assert.equal((await superseded).at(-1)?.type, "error");
	assert.ok(
		replacement?.type === "done",
		`the replacement ends with ${replacement?.type}${replacement?.type === "error" ? `: ${replacement.error.errorMessage}` : ""}`,
	);
	assert.match(messageText(replacement.message), /\[model=fast /);
});

test("a hook that aborts its request and rejects ends the stream as aborted without an unhandled rejection", async () => {
	const handle = makeProvider();
	const unhandled: unknown[] = [];
	const record = (reason: unknown): void => {
		unhandled.push(reason);
	};
	process.on("unhandledRejection", record);
	try {
		const controller = new AbortController();
		const last = (
			await collect(
				handle.provider.streamSimple(firstModel(handle), userContext("ECHO hook"), {
					signal: controller.signal,
					onPayload: () => {
						controller.abort();
						return Promise.reject(new Error("hook failed"));
					},
				}),
			)
		).at(-1);
		assert.ok(last?.type === "error");
		assert.equal(last.reason, "aborted");
		await new Promise((resolve) => setTimeout(resolve, 50));
		assert.deepEqual(unhandled.map(String), []);
	} finally {
		process.off("unhandledRejection", record);
	}
});

test("maxLineBytes closes the connection on an oversized stdout line and recovers on the next turn", async () => {
	const capped = makeProvider(undefined, { maxLineBytes: 2048 });
	const over = await lastEvent(capped, "HUGELINE:4096");
	assert.equal(over?.type, "error");
	if (over?.type === "error") assert.match(over.error.errorMessage ?? "", /exceeding the 2048-byte limit/);
	assert.equal((await lastEvent(capped, "HUGELINE:200"))?.type, "done");

	const roomier = makeProvider(undefined, { maxLineBytes: 16_384 });
	assert.equal((await lastEvent(roomier, "HUGELINE:4096"))?.type, "done");
});

test("unexpected throw inside runTurn ends the stream with an error instead of hanging", async () => {
	const handle = makeProvider(undefined, {
		nativeTools: () => {
			throw new Error("unexpected bug");
		},
	});
	const last = await lastEvent(handle, "ECHO crash");
	assert.equal(last?.type, "error");
	if (last?.type === "error") assert.match(last.error.errorMessage ?? "", /pi-acp-provider failed: unexpected bug/);
});

/** The stream's events, or "open" when it has not ended within `ms`. */
async function settledWithin(stream: AssistantMessageEventStream, ms = 2000): Promise<AssistantMessageEvent[] | "open"> {
	let timer: NodeJS.Timeout | undefined;
	const open = new Promise<"open">((resolve) => (timer = setTimeout(() => resolve("open"), ms)));
	try {
		return await Promise.race([collect(stream), open]);
	} finally {
		clearTimeout(timer);
	}
}

for (const [label, log] of [
	["a logging", (_message: string) => {}],
	["a throwing", (message: string) => {
		if (message.startsWith("stream crashed")) throw new Error("logger exploded");
	}],
] as const) {
	test(`a request that throws after the stream started ends the stream with an error, with ${label} logger`, async () => {
		const unhandled: unknown[] = [];
		const record = (reason: unknown): void => {
			unhandled.push(reason);
		};
		process.on("unhandledRejection", record);
		try {
			const logged: string[] = [];
			const handle = makeProvider(undefined, {
				nativeTools: () => {
					throw new Error("nativeTools exploded");
				},
				log: (message) => {
					logged.push(message);
					log(message);
				},
			});
			const events = await settledWithin(handle.provider.streamSimple(firstModel(handle), userContext("ECHO boom"), {}));
			assert.notEqual(events, "open", "the stream must end");
			const last = events === "open" ? undefined : events.at(-1);
			assert.ok(last?.type === "error", `the stream ends with ${last?.type}`);
			assert.equal(last.reason, "error");
			assert.match(last.error.errorMessage ?? "", /nativeTools exploded/);
			assert.ok(logged.includes("stream crashed: nativeTools exploded"), "the crash is still logged");
			await new Promise((resolve) => setImmediate(resolve));
			assert.deepEqual(unhandled.map(String), []);
		} finally {
			process.off("unhandledRejection", record);
		}
	});
}

test("native tools: a second request continuing the same live turn ends the first one's stream", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const handle = makeProvider([fakeAgent({ env: { FAKE_GATE_DIR: gateDir } })], { nativeTools: () => true });
	const model = firstModel(handle);
	const options = { sessionId: "conv" };
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text: "HOLD go" }], timestamp: Date.now() }];
	const first = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages }), options))).at(-1);
	assert.ok(first?.type === "done" && first.reason === "toolUse");
	const call = first.message.content.at(-1);
	assert.ok(call?.type === "toolCall");
	messages.push(first.message, {
		role: "toolResult",
		toolCallId: call.id,
		toolName: call.name,
		content: [{ type: "text", text: "still running" }],
		isError: false,
		timestamp: Date.now(),
	} as Message);
	const displaced = settledWithin(handle.provider.streamSimple(model, normalizeContext({ messages }), options));
	const current = collect(handle.provider.streamSimple(model, normalizeContext({ messages }), options));
	const ended = await displaced;
	assert.notEqual(ended, "open", "the displaced stream must end while the turn still runs");
	const displacedLast = ended === "open" ? undefined : ended.at(-1);
	assert.ok(displacedLast?.type === "error", `the displaced stream ends with ${displacedLast?.type}`);
	assert.equal(displacedLast.reason, "aborted");
	writeFileSync(join(gateDir, "release"), "");
	const last = (await current).at(-1);
	assert.ok(last?.type === "done" && last.reason === "stop", `the current stream ends with ${last?.type}`);
	assert.match(messageText(last.message), /Hello world #0$/);
});

test("native tools: an older continuation resuming after a newer one attached ends itself and leaves the newer one streaming", async (t) => {
	const gateDir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(gateDir, { recursive: true, force: true }));
	const handle = makeProvider([fakeAgent({ env: { FAKE_GATE_DIR: gateDir, FAKE_STEERING: "1", FAKE_STEER_GATE: "1" } })], {
		nativeTools: () => true,
	});
	const model = firstModel(handle);
	const options = { sessionId: "conv" };
	const messages: Message[] = [{ role: "user", content: [{ type: "text", text: "HOLD go" }], timestamp: Date.now() }];
	const first = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages }), options))).at(-1);
	assert.ok(first?.type === "done" && first.reason === "toolUse");
	const call = first.message.content.at(-1);
	assert.ok(call?.type === "toolCall");
	messages.push(first.message, {
		role: "toolResult",
		toolCallId: call.id,
		toolName: call.name,
		content: [{ type: "text", text: "still running" }],
		isError: false,
		timestamp: Date.now(),
	} as Message);
	const steer: Message = { role: "user", content: [{ type: "text", text: "STEER-OLD" }], timestamp: Date.now() + 1 };
	const older = settledWithin(handle.provider.streamSimple(model, normalizeContext({ messages: [...messages, steer] }), options));
	await until(() => existsSync(join(gateDir, "steer-arrived")), "the older continuation's steer reaches the agent");
	const newer = collect(handle.provider.streamSimple(model, normalizeContext({ messages }), options));
	writeFileSync(join(gateDir, "steer-release"), "");
	const ended = await older;
	assert.notEqual(ended, "open", "the older continuation must end");
	const olderLast = ended === "open" ? undefined : ended.at(-1);
	assert.ok(olderLast?.type === "error", `the older continuation ends with ${olderLast?.type}`);
	assert.equal(olderLast.reason, "aborted");
	writeFileSync(join(gateDir, "release"), "");
	const last = (await newer).at(-1);
	assert.ok(last?.type === "done" && last.reason === "stop", `the newer continuation ends with ${last?.type}`);
	assert.match(messageText(last.message), /Hello world #0/);
});

for (const [label, hook] of [
	[
		"whose payload serializes another session",
		(payload: unknown) => {
			const visible = payload as { sessionId: string; prompt: unknown };
			return { ...visible, toJSON: () => ({ sessionId: "sess-1", prompt: visible.prompt }) };
		},
	],
	["that returns the payload as a JSON string", (payload: unknown) => JSON.stringify({ ...(payload as object), sessionId: "sess-1" })],
	["that returns an array", (payload: unknown) => [{ ...(payload as object), sessionId: "sess-1" }]],
] as const) {
	test(`an onPayload hook ${label} fails the request without sending it`, async () => {
		const handle = makeProvider();
		const model = firstModel(handle);
		const history: Message[] = [{ role: "user", content: [{ type: "text", text: "ECHO mine" }], timestamp: Date.now() }];
		const own = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages: history }), { sessionId: "conv-a" }))).at(-1);
		assert.ok(own?.type === "done");
		assert.match(messageText(own.message), /^ECHO\[sess-1\]/);
		const hijack = (await collect(handle.provider.streamSimple(model, userContext("ECHO hijack"), { sessionId: "conv-b", onPayload: hook }))).at(-1);
		assert.ok(hijack?.type === "error", `the redirected request ends with ${hijack?.type}`);
		assert.match(hijack.error.errorMessage ?? "", /changed the ACP sessionId/);
		history.push(own.message, { role: "user", content: [{ type: "text", text: "count" }], timestamp: Date.now() + 1 });
		const after = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages: history }), { sessionId: "conv-a" }))).at(-1);
		assert.ok(after?.type === "done");
		assert.match(messageText(after.message), /Hello world #1$/, "only conv-a's own prompts reached the agent");
	});
}

test("an onPayload hook that names another session fails the request without sending it there", async () => {
	const handle = makeProvider();
	const model = firstModel(handle);
	const history: Message[] = [{ role: "user", content: [{ type: "text", text: "ECHO mine" }], timestamp: Date.now() }];
	const own = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages: history }), { sessionId: "conv-a" }))).at(-1);
	assert.ok(own?.type === "done");
	assert.match(messageText(own.message), /^ECHO\[sess-1\]/);
	const hijack = (
		await collect(
			handle.provider.streamSimple(model, userContext("ECHO hijack"), {
				sessionId: "conv-b",
				onPayload: (payload) => ({ ...(payload as object), sessionId: "sess-1" }),
			}),
		)
	).at(-1);
	assert.ok(hijack?.type === "error", `the redirected request ends with ${hijack?.type}`);
	assert.match(hijack.error.errorMessage ?? "", /changed the ACP sessionId/);
	history.push(own.message, { role: "user", content: [{ type: "text", text: "count" }], timestamp: Date.now() + 1 });
	const after = (await collect(handle.provider.streamSimple(model, normalizeContext({ messages: history }), { sessionId: "conv-a" }))).at(-1);
	assert.ok(after?.type === "done");
	assert.match(messageText(after.message), /Hello world #1$/, "only conv-a's own prompts reached the agent");
});

test("native tools: credentials in an agent tool's input are not saved in the tool call's arguments", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { finals, results } = await nativeTurn(handle, "SECRETINPUT go");
	const first = finals[0];
	assert.ok(first?.type === "done" && first.reason === "toolUse");
	const saved = JSON.stringify(first.message);
	for (const secret of ["sk-live-123", "cookie-321", "theme=dark", "tok-456", "nonce-654", "resp-987", "alpha", "pw-135", "key-789"]) {
		assert.doesNotMatch(saved, new RegExp(secret), `${secret} is saved`);
	}
	assert.deepEqual((results[0]?.args as { input: unknown }).input, {
		command: "curl -H 'Authorization: [redacted]' -H 'Cookie: [redacted]' 'https://api.test/v1?token=[redacted]'",
		retry: 'curl -H "Authorization: [redacted]" https://api.test/v1',
		login: 'mysql --password="[redacted]" -h db',
		env: { API_KEY: "[redacted]", HOME: "/home/me" },
	});
	assert.equal((results[0]?.args as { title: unknown }).title, "curl -H 'Authorization: [redacted]' https://api.test/v1");
});

test("inline tools: a credential in an agent tool's title is not written into the reply", async () => {
	const handle = makeProvider();
	const last = await lastEvent(handle, "SECRETINPUT go");
	assert.ok(last?.type === "done");
	const text = messageText(last.message);
	assert.match(text, /Executing \[curl -H 'Authorization: \[redacted\]' https:\/\/api\.test\/v1\]/);
	assert.doesNotMatch(JSON.stringify(last.message), /sk-live-123/);
});

test("native tools: a quoted credential is redacted whole, spaces and escaped quotes included", () => {
	assert.equal(redactSecrets(`login --password="alpha beta" next`), `login --password="[redacted]" next`);
	assert.equal(redactSecrets(`PASSWORD='a \\' b' x`), `PASSWORD='[redacted]' x`);
	assert.equal(redactSecrets(`{"api_key": "k 1", "user": "me"}`), `{"api_key": "[redacted]", "user": "me"}`);
	assert.equal(redactSecrets(`secret="never closed`), `secret="[redacted]"`);
	assert.equal(redactSecrets(`curl -d authorization="Bearer abc def" x`), `curl -d authorization="[redacted]" x`);
	assert.equal(redactSecrets(`proxy-authorization='Basic a \\' b' tail`), `proxy-authorization='[redacted]' tail`);
	assert.equal(redactSecrets(`?authorization=tok&a=1`), `?authorization=[redacted]&a=1`);
});

for (const [shape, redacted, secrets] of [
	["pem", 'cat > .env <<EOF\nPRIVATE_KEY="[redacted]"\nEOF', ["BEGIN KEY", "MIIEpemline1", "pemline2end", "END KEY"]],
	["cookie", 'PRIVATE_KEY="[redacted]"', ["fixture-first", "fixture-cookie-body", "fixture-demo"]],
	["header", 'curl -H "Authorization: [redacted]" https://api.test', ["fixture-auth-1", "fixture-auth-2"]],
	["typo", 'password="[redacted]"', ["fixture-misquoted", "fixture-first", "fixture-typo-body"]],
	["closed", 'password="[redacted]"\nnext', ["fixture-misquoted", "fixture-first", "fixture-typo-body"]],
	["mixed", 'password="[redacted]"', ["fixture-misquoted", "fixture-first", "inside", "fixture-mixed-body"]],
	["scheme", "deploy --password=[redacted] --host h", ["Bearer", "fixture-scheme-token"]],
	["adjacent", 'deploy --password=[redacted] --token="[redacted]" --host h', ["Basic", "fixture-adjacent"]],
	["spaced", 'password=[redacted] api_key= "[redacted]"', ["Basic", "fixture-spaced"]],
	["hyphen", "password=[redacted]", ["Bearer", "fixture-hyphen-token"]],
	["shell", "sh -c 'deploy --password=[redacted]'", ["Bearer", "fixture-shell-token"]],
	["padded", "deploy --password=[redacted] --host h", ["Bearer", "fixture-paddedtoken"]],
	["standalone", 'curl -H "X: y" -d Bearer api_key="[redacted]"', ["fixture-standalone"]],
	["emptycookie", "password=\nCookie: [redacted]", ["fixture-first", "fixture-second"]],
	["emptybasic", "password=\nAuthorization: [redacted]", ["Basic", "fixture-basic-secret"]],
] as const) {
	test(`native tools: a multi-line or overlapping credential (${shape}) is redacted whole in the saved input and title`, async () => {
		const handle = makeProvider(undefined, { nativeTools: () => true });
		const { finals, results } = await nativeTurn(handle, `SECRETPEM:${shape} go`);
		const first = finals[0];
		assert.ok(first?.type === "done" && first.reason === "toolUse");
		const saved = JSON.stringify(first.message);
		for (const secret of secrets) assert.doesNotMatch(saved, new RegExp(secret), `${secret} is saved`);
		assert.deepEqual((results[0]?.args as { input: unknown }).input, { command: redacted });
		assert.equal((results[0]?.args as { title: unknown }).title, redacted);
	});
}

test("native tools: a quote that never closes is redacted to the end of the text", () => {
	assert.equal(redactSecrets(`secret="never closed\nnext line`), `secret="[redacted]"`);
	assert.equal(redactSecrets(`Cookie: a=1; b="x\ny-body"\nHost: h`), `Cookie: [redacted]\nHost: h`);
	assert.equal(redactSecrets(`password='typo\nPRIVATE_KEY="first'inside\nbody"`), `password='[redacted]'`);
	assert.equal(redactSecrets(`password="a KEY='b' c" next`), `password="[redacted]" next`);
	assert.equal(redactSecrets(`token: basic abc== next`), `token: [redacted] next`);
	assert.equal(redactSecrets(`--password=Basic --token=t2 --host h`), `--password=[redacted] --token=[redacted] --host h`);
	assert.equal(redactSecrets(`password=Basic api_key='k y'`), `password=[redacted] api_key='[redacted]'`);
	assert.equal(redactSecrets(`password=Basic api_key = "a\nb"`), `password=[redacted] api_key = "[redacted]"`);
	assert.equal(redactSecrets(`password=Basic bearer abc`), `password=[redacted] bearer [redacted]`);
	assert.equal(redactSecrets(`password=Bearer --opt x`), `password=[redacted] x`);
	assert.equal(redactSecrets(`password=Bearer abc&token=t`), `password=[redacted]&token=[redacted]`);
	assert.equal(redactSecrets(`password=Bearer xtoken== next`), `password=[redacted] next`);
	assert.equal(redactSecrets(`Authorization: Bearer abctoken=`), `Authorization: [redacted]`);
	assert.equal(redactSecrets(`Bearer fixturetoken= x`), `Bearer [redacted] x`);
	assert.equal(redactSecrets(`Bearer api_key= "a\nb" tail`), `Bearer api_key= "[redacted]" tail`);
	assert.equal(redactSecrets(`Bearer --token=t2 x`), `Bearer --token=[redacted] x`);
	assert.equal(redactSecrets(`Bearer xtoken=abc`), `Bearer [redacted]token=[redacted]`);
});

test("native tools: redaction stays linear when quoted values span, chain or never close", () => {
	// WHY: a quoted value is searched for across lines and through the credentials it runs into, so no start may rescan the rest.
	for (const text of [
		'password="x\n'.repeat(6_000),
		"secret='\\\n".repeat(6_000),
		'token="'.repeat(10_000),
		'PRIVATE_KEY="'.repeat(6_000),
		`password="a\n${"api_key='b\n".repeat(6_000)}`,
		`Cookie: "${'token="'.repeat(8_000)}`,
		`password="${"KEY='".repeat(10_000)}`,
		`password="${`KEY='a"b' `.repeat(6_000)}`,
		"password=Bearer ".repeat(5_000),
		`password=Basic ${"a-".repeat(30_000)}"`,
		`password=Bearer ${"api_keyx".repeat(8_000)}`,
		`password=Bearer ${"//a".repeat(20_000)}`,
		`password=Bearer ${"tokentoken".repeat(6_000)}${" ".repeat(10_000)}x`,
		`Bearer ${"token=".repeat(10_000)}`,
		"Bearer api_key= ".repeat(5_000),
		'"Cookie:'.repeat(8_000),
		"Cookie: x\n".repeat(7_000),
		"Cookie: a'b\n".repeat(20_000),
		`Cookie: x\n${"a'".repeat(60_000)}`,
		`Cookie: ${"é'\"".repeat(30_000)}`,
		`Cookie: a'${" 'b".repeat(40_000)}`,
		`${"Cookie: a'\n".repeat(20_000)}b'`,
	]) {
		const started = performance.now();
		redactSecrets(text);
		const elapsed = performance.now() - started;
		assert.ok(elapsed < 1000, `redacting ${text.length} characters took ${Math.round(elapsed)} ms`);
	}
});

test("native tools: redaction takes linear time on a bearer token that starts with a run of hyphens", () => {
	// WHY: checking "only hyphens so far" by rescanning the token's prefix at each key inside it took seconds here.
	const text = `Bearer ${"-".repeat(86_000)}${"token==".repeat(14_000)}`;
	const started = performance.now();
	redactSecrets(text);
	const elapsed = performance.now() - started;
	assert.ok(elapsed < 500, `redacting ${text.length} characters took ${Math.round(elapsed)} ms`);
});

test("native tools: a padded bearer token and the spaced word after it are both redacted", () => {
	// WHY: `token= --verbose` may be a padded token and a flag or a key and its value, and a short lowercase
	// value has the shape of a flag, so neither part is left visible.
	assert.equal(redactSecrets("Bearer token= --verbose"), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer token= --abcdef"), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer --token= --abcdef x"), "Bearer [redacted] x");
	assert.equal(redactSecrets("password=Bearer token= --abcdef"), "password=[redacted]");
	assert.equal(redactSecrets("curl -H 'Authorization: x' -d Bearer api_key= --json"), "curl -H 'Authorization: [redacted]' -d Bearer [redacted]");
});

test("native tools: a spaced word after a key that starts a bearer token is still redacted as its value", () => {
	assert.equal(redactSecrets("Bearer token= secret"), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer api_key= abc def"), "Bearer [redacted] def");
	assert.equal(redactSecrets("Bearer token= -SYNTHETIC"), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer token= --SYNTHETIC x"), "Bearer [redacted] x");
	assert.equal(redactSecrets("Bearer token= --dry-run x"), "Bearer [redacted] x");
	assert.equal(redactSecrets("Bearer token= --abcdef=="), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer token= --abcdef== x"), "Bearer [redacted] x");
	assert.equal(redactSecrets(`Bearer token= --${"a".repeat(40)}`), "Bearer [redacted]");
	assert.equal(redactSecrets("Bearer token= Bearer SYNTHETIC x"), "Bearer token= [redacted] x");
});

test("native tools: a credential that starts after a bearer token's key is redacted on its own", () => {
	assert.equal(redactSecrets("Bearer token=\nCookie: SYNTHETIC"), "Bearer token=\nCookie: [redacted]");
	assert.equal(redactSecrets('Bearer token=\npassword="SYNTHETIC"'), 'Bearer token=\npassword="[redacted]"');
	assert.equal(redactSecrets("Bearer token= api_key=SYNTHETIC x"), "Bearer token= [redacted] x");
	assert.equal(redactSecrets("Bearer token=\nSYNTHETIC x"), "Bearer [redacted] x");
});

test("native tools: a literal apostrophe in an unquoted header value does not erase later lines", () => {
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext step"), "Cookie: [redacted]\nnext step");
	assert.equal(redactSecrets("Cookie: name=Ő'Reilly\nnext step"), "Cookie: [redacted]\nnext step");
	assert.equal(redactSecrets("Cookie: name=O'Reilly; x=Ő'Brien\nnext step"), "Cookie: [redacted]\nnext step");
	assert.equal(redactSecrets('Authorization: Basic ab"c\nHost: h'), "Authorization: [redacted]\nHost: h");
});

test("native tools: a later, unrelated quote does not close a header's literal apostrophe", () => {
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext step\necho 'hi'"), "Cookie: [redacted]\nnext step\necho 'hi'");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nit's fine"), "Cookie: [redacted]\nit's fine");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext\n'quoted'"), "Cookie: [redacted]\nnext\n'quoted'");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext\nx = 'a'"), "Cookie: [redacted]\nnext\nx = 'a'");
});

test("native tools: a title cut before a header value's closing quote is redacted to the cut", () => {
	const title = redactTitle(`Cookie: a"x\n${"SYNTHETICSECRET".repeat(400)}"\nnext`);
	assert.equal(title, "Cookie: [redacted]");
	assert.equal(redactTitle("Cookie: name=O'Reilly\nnext step"), "Cookie: [redacted]\nnext step", "an uncut title keeps its apostrophe literal");
});

test("native tools: a quote that opens a header value mid-word still takes its continuation lines", () => {
	assert.equal(redactSecrets('Cookie: a"x\ny"\nnext'), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets('X-Api-Key: k"a\nb"'), "X-Api-Key: [redacted]");
	assert.equal(redactSecrets("Cookie: é'x\ny'\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets('Cookie: a"x\ny "'), "Cookie: [redacted]");
	assert.equal(redactSecrets('Cookie: a"x\nSYNTHETIC y "\nnext'), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC '\nnext"), "Cookie: [redacted]\nnext");
	// WHY: a closing quote after a word and before a space reads like a possessive (`students' work`) but is kept
	// as a close: taking it for an apostrophe would leave a real value of this shape visible.
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC more' tail\nnext"), "Cookie: [redacted]\nnext");
});

test("native tools: a header value's closing quote before a letter closes it when no quote pairs with it on its line", () => {
	assert.equal(redactSecrets('Cookie: k"a\nSYNTHETIC "c\nnext'), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC 'more\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets('Cookie: k"a\nSYNTHETIC "c\\\nnext "x'), 'Cookie: [redacted]\nnext "x', "an escaped line break ends the line");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC 'c\\\r\nnext 'x"), "Cookie: [redacted]\r\nnext 'x", "an escaped carriage return ends the line");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext\necho 'hi' x"), "Cookie: [redacted]\nnext\necho 'hi' x", "a paired quote still opens");
});

test("native tools: a title cut between a URL password and its @ does not keep the password", () => {
	const prefix = "x".repeat(3_980);
	const title = redactTitle(`${prefix}https://user:SYNTHETICPASSWORD@host/path`);
	assert.ok(!title.includes("SYNTHET"), title.slice(-40));
	assert.equal(title, `${prefix}https://user:[redacted]…`);
	assert.equal(redactTitle(`${"x".repeat(3_990)}https://host/a`), `${"x".repeat(3_990)}https://ho…`, "a URL without a password keeps its cut host");
});

test("native tools: a title cut inside a surrogate pair keeps whole characters", () => {
	const title = redactTitle(`${"a".repeat(3_999)}😀tail`);
	assert.equal(title, `${"a".repeat(3_999)}…`);
	assert.ok(!/[\uD800-\uDBFF](?![\uDC00-\uDFFF])/.test(title), "no lone high surrogate");
});

test("native tools: a header value's closing quote after a space and before a separator still closes it", () => {
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC ';\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC ', y\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets('Cookie: a"x\nSYNTHETIC ")\nnext'), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: a'x\nSYNTHETIC ']}&\nnext"), "Cookie: [redacted]\nnext");
	assert.equal(redactSecrets("Cookie: name=O'Reilly\nnext\necho '-n' '$HOME'"), "Cookie: [redacted]\nnext\necho '-n' '$HOME'");
});

test("native tools: a long tool title is cut before it is redacted and saved", async () => {
	const handle = makeProvider(undefined, { nativeTools: () => true });
	const { finals, results } = await nativeTurn(handle, "LONGTITLE go");
	assert.ok(finals[0]?.type === "done");
	const title = (results[0]?.args as { title: string }).title;
	assert.equal(title, `echo ${"a".repeat(3_995)}…`);
});

test("inline tools: a long tool title is cut before it is written into the reply", async () => {
	const last = await lastEvent(makeProvider(), "LONGTITLE go");
	assert.ok(last?.type === "done");
	assert.match(messageText(last.message), new RegExp(`Executing \\[echo a{3995}…\\]`));
});

test("native tools: redaction takes linear time on long runs of word characters", () => {
	// WHY: the bound is generous so a slow machine does not flake; the quadratic pattern took seconds on 60,000.
	for (const run of ["a".repeat(60_000), "0f".repeat(30_000), "a-_b".repeat(15_000)]) {
		const started = performance.now();
		redactSecrets(run);
		compactInput({ content: run });
		compactInput({ content: run.slice(0, 3_900) });
		const elapsed = performance.now() - started;
		assert.ok(elapsed < 1000, `redacting and compacting ${run.length} characters took ${Math.round(elapsed)} ms`);
	}
});

test("native tools: an input too large to keep is dropped before any redaction runs", () => {
	const exec = RegExp.prototype.exec;
	let redactions = 0;
	RegExp.prototype.exec = function (this: RegExp, ...args: unknown[]) {
		redactions++;
		return Reflect.apply(exec, this, args) as RegExpExecArray | null;
	};
	try {
		assert.equal(compactInput({ command: `curl -H 'Authorization: Bearer sk-1' ${"x".repeat(5_000)}` }), undefined);
		assert.equal(redactions, 0, "the oversized input was redacted");
		assert.deepEqual(compactInput({ command: "curl -H 'Authorization: Bearer sk-1'" }), { command: "curl -H 'Authorization: [redacted]'" });
		assert.ok(redactions > 0);
	} finally {
		RegExp.prototype.exec = exec;
	}
});

test("native tools: a credential header's whole value is redacted, on its own line or quoted in a command", () => {
	assert.equal(
		redactSecrets("GET / HTTP/1.1\nCookie: a=1; b=2\nProxy-Authorization: Basic abc def\nX-Api-Key: k 1\nHost: example.test"),
		"GET / HTTP/1.1\nCookie: [redacted]\nProxy-Authorization: [redacted]\nX-Api-Key: [redacted]\nHost: example.test",
	);
	assert.equal(redactSecrets(`curl -b x -H "Set-Cookie: id=9; Path=/" -o out`), `curl -b x -H "Set-Cookie: [redacted]" -o out`);
});

test("native tools: a tool call's repeated identities are kept once", () => {
	const updates = [
		...["tool_call", "tool_call_update", "tool_call_update", "tool_call_update"].map((sessionUpdate) =>
			parseSessionUpdate({ update: { sessionUpdate, toolCallId: "t", name: "Bash", _meta: { claudeCode: { toolName: "Bash" } }, status: "in_progress" } }),
		),
		parseSessionUpdate({ update: { sessionUpdate: "tool_call_update", toolCallId: "t", name: "Shell" } }),
	];
	// WHY: the turn records what its prompt reports; a client that reports these updates and never settles drives it.
	const acp = {
		prompt: ({ onUpdate }: { onUpdate: (update: unknown) => void }) => {
			for (const update of updates) {
				assert.ok(update);
				onUpdate(update);
			}
			return new Promise(() => {});
		},
	} as unknown as AcpClient;
	const { createTurn } = createTurnLifecycle({
		lives: new Map(),
		claims: new Map(),
		pendingSteers: new PendingSteers(),
		syncOf: () => undefined,
		reportedWindows: new Map(),
		log: undefined,
	});
	const turn = createTurn({
		key: "fake\u0000",
		agent: fakeAgent(),
		modelId: "fake",
		acp,
		sessionId: "s",
		instance: undefined,
		controller: new AbortController(),
		native: true,
		steering: false,
		onRawUpdate: undefined,
	});
	turn.startPrompt({ payload: null, commit: () => {}, steers: [] });
	assert.deepEqual(turn.activeToolIdentities("t"), ["Bash", "Shell"]);
});

test("a request without a Pi session id keeps its model while discovery runs", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	const handle = makeProvider([perModelAgent(settings.path)]);
	let release: () => void = () => {};
	const gate = new Promise<void>((resolve) => (release = resolve));
	let paused: () => void = () => {};
	const reached = new Promise<void>((resolve) => (paused = resolve));
	const request = collect(
		handle.provider.streamSimple({ ...firstModel(handle), id: "fake/hydrogen" }, userContext("hi"), {
			onPayload: async () => {
				paused();
				await gate;
				return undefined;
			},
		}),
	);
	await reached;
	await handle.provider.refreshModels?.(storeContext().context);
	release();
	const last = (await request).at(-1);
	assert.ok(last?.type === "done", `the request ends with ${last?.type}`);
	assert.match(messageText(last.message), /\[model=hydrogen /, "discovery switched another session");
});

test("the bare model gets no levels from another model when its own could not be read", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	// Switching back to fast fails, so the discovery session stays on carbon, and the next discovery starts there.
	const handle = makeProvider([perModelAgent(settings.path, { FAKE_FAIL_MODEL: "fast" })]);
	await handle.provider.refreshModels?.(storeContext().context);
	assert.equal(handle.provider.getModels()[0]?.reasoning, false);
	await handle.provider.refreshModels?.(storeContext().context);
	const bare = handle.provider.getModels()[0];
	assert.equal(bare?.id, "fake");
	assert.equal(bare.reasoning, false, "carbon's levels are not the bare model's");
	assert.equal(bare.thinkingLevelMap, undefined);
	assert.deepEqual(settings.read(), ["model=hydrogen", "model=carbon", "model=fast", "model=fast", "model=hydrogen", "model=fast"]);
});

test("discovery probes at most 12 models", async (t) => {
	const settings = settingsLogPath();
	t.after(settings.cleanup);
	const ids = Array.from({ length: 20 }, (_, index) => `m${index}`);
	const logs: string[] = [];
	const handle = makeProvider(
		[fakeAgent({ env: { FAKE_MODELS: "config", FAKE_DEFAULT_MODEL: "m0", FAKE_MODEL_THOUGHTS: JSON.stringify(Object.fromEntries(ids.map((id) => [id, ["low", "high"]]))), FAKE_SETTINGS_LOG: settings.path } })],
		{ log: (message) => logs.push(message) },
	);
	await handle.provider.refreshModels?.(storeContext().context);
	assert.equal(handle.provider.getModels().length, 21, "every offered model is still listed");
	assert.deepEqual(settings.read(), [...ids.slice(1, 13).map((id) => `model=${id}`), "model=m0"]);
	assert.ok(logs.some((message) => /probed 12 models during discovery/.test(message)), logs.join("\n"));
});

const storedModel = (id: string, contextWindow = 128_000): Model<Api> => ({
	id,
	name: id,
	api: "acp",
	provider: "acp",
	baseUrl: "stdio://fake",
	reasoning: false,
	input: ["text", "image"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow,
	maxTokens: 16_384,
});

test("Pi's newer stored catalogue replaces the one read at startup instead of being overwritten by it", async () => {
	const handle = makeProvider([fakeAgent({ command: "/nonexistent/agent" })], {
		storedModels: [storedModel("fake", 50_000), storedModel("fake/old")],
	});
	assert.deepEqual(handle.provider.getModels().map((model) => model.id), ["fake", "fake/old"]);
	const { context, persisted } = storeContext({ models: [storedModel("fake", 64_000), storedModel("fake/new")] });
	await handle.provider.refreshModels?.({ ...(context as object), allowNetwork: false } as never);
	assert.deepEqual(handle.provider.getModels().map((model) => [model.id, model.contextWindow]), [["fake", 64_000], ["fake/new", 128_000]]);
	assert.deepEqual(persisted()?.models.map((model) => (model as Model<Api>).id), ["fake", "fake/new"]);
});
test("Pi's stored catalogue resets startup windows and drops agents it no longer lists, keeping windows reported live", async () => {
	const handle = makeProvider([fakeAgent(), fakeAgent({ id: "other", name: "Other agent", command: "/nonexistent/agent" })], {
		storedModels: [storedModel("fake", 50_000), storedModel("fake/old", 60_000), storedModel("other", 70_000), storedModel("other/old")],
	});
	assert.deepEqual(handle.provider.getModels().map((model) => [model.id, model.contextWindow]), [
		["fake", 50_000],
		["fake/old", 60_000],
		["other", 70_000],
		["other/old", 128_000],
	]);
	// The agent reports a 200000 window for the bare model during a turn.
	assert.equal((await lastEvent(handle, "USAGE please"))?.type, "done");
	const { context, persisted } = storeContext({ models: [storedModel("fake"), storedModel("fake/old")] });
	await handle.provider.refreshModels?.({ ...(context as object), allowNetwork: false } as never);
	const expected = [
		["fake", 200_000],
		["fake/old", 128_000],
		["other", 128_000],
	];
	assert.deepEqual(handle.provider.getModels().map((model) => [model.id, model.contextWindow]), expected);
	assert.deepEqual(persisted()?.models.map((model) => [(model as Model<Api>).id, (model as Model<Api>).contextWindow]), expected);
});
