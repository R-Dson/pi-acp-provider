import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { normalizeContext } from "@earendil-works/pi-ai/utils/transcript";
import type { AssistantMessageEvent, Message, Provider, StreamOptions } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import acpExtension from "../src/index.ts";
import { collect, cwdSection, fakePath, messageText, newGateDir, piSystemMessage, reportedCwd, storedModel, until } from "./helpers.ts";

type EventHandler = (event: unknown, ctx: unknown) => void;
interface FakeCommand {
	description: string;
	getArgumentCompletions: (prefix: string) => Promise<Array<{ value: string; description: string }> | null>;
	handler: (args: string, ctx: unknown) => Promise<void>;
}

/** Minimal structural double of the ExtensionAPI surface the extension uses; `activeTools` stands in for `getActiveTools`. */
function makeFakePi(activeTools?: () => Array<string>) {
	const providers: Array<unknown> = [];
	const handlers = new Map<string, EventHandler>();
	const commands = new Map<string, FakeCommand>();
	const sent: Array<string> = [];
	const models: Array<unknown> = [];
	const tools: Array<{ name: string; prepareLoadout?: (loadout: unknown) => { hiddenDeclarations?: ReadonlyArray<string> } | undefined }> = [];
	const pi = {
		registerTool: (tool: (typeof tools)[number]) => tools.push(tool),
		getActiveTools: activeTools ?? (() => tools.map((tool) => tool.name)),
		registerProvider: (provider: unknown) => providers.push(provider),
		registerCommand: (name: string, options: FakeCommand) => commands.set(name, options),
		sendUserMessage: (text: string) => sent.push(text),
		setModel: async (model: unknown) => models.push(model) > 0,
		on: (event: string, handler: EventHandler) => {
			handlers.set(event, handler);
			return () => {};
		},
	};
	return { pi: pi as unknown as ExtensionAPI, providers, handlers, commands, sent, models, tools };
}

/** Runs `fn` with Pi's agent dir pointing at a temp dir holding the given settings.json. */
function withSettings(settings: unknown, fn: () => void | Promise<void>) {
	const agentDir = mkdtempSync(join(tmpdir(), "pi-acp-"));
	writeFileSync(join(agentDir, "settings.json"), JSON.stringify(settings));
	const previous = process.env.PI_CODING_AGENT_DIR;
	process.env.PI_CODING_AGENT_DIR = agentDir;
	return Promise.resolve(fn()).finally(() => {
		if (previous === undefined) {
			delete process.env.PI_CODING_AGENT_DIR;
		} else {
			process.env.PI_CODING_AGENT_DIR = previous;
		}
	});
}

/** The models the registered provider lists right after registration, before any refresh. */
function registeredModelIds(storeText: string | undefined): Array<string> {
	if (storeText !== undefined) {
		writeFileSync(join(process.env.PI_CODING_AGENT_DIR ?? "", "models-store.json"), storeText);
	}
	const { pi, providers } = makeFakePi();
	acpExtension(pi);
	return (providers[0] as { getModels: () => Array<{ id: string }> }).getModels().map((model) => model.id);
}

void test("the persisted acp catalogue is listed from registration", () =>
	withSettings({ acp: { agents: { fake: { command: "fake" } } } }, () => {
		const store = { acp: { checkedAt: 0, models: [storedModel("fake"), storedModel("fake/fast"), storedModel("other/x"), { ...storedModel(""), id: undefined }] } };
		assert.deepEqual(registeredModelIds(JSON.stringify(store)), ["fake", "fake/fast"]);
	}));

void test("a stored model missing a field Pi reads is not registered", () =>
	withSettings({ acp: { agents: { fake: { command: "fake" } } } }, () => {
		const { input: _input, ...noInput } = storedModel("fake/fast");
		const models = [storedModel("fake"), noInput, storedModel("fake/smart", { cost: null }), storedModel("fake/other", { provider: "openai" }), { id: "fake/bare" }, storedModel("fake/kept")];
		assert.deepEqual(registeredModelIds(JSON.stringify({ acp: { checkedAt: 0, models } })), ["fake", "fake/kept"]);
	}));

void test("a missing or malformed models store leaves only the default models", () =>
	withSettings({ acp: { agents: { fake: { command: "fake" } } } }, () => {
		assert.deepEqual(registeredModelIds(undefined), ["fake"]);
		assert.deepEqual(registeredModelIds("{not json"), ["fake"]);
		assert.deepEqual(registeredModelIds(JSON.stringify({ acp: { models: "x" } })), ["fake"]);
	}));

void test("agents from settings.json become acp models", () =>
	withSettings(
		{ acp: { agents: { copilot: { command: "copilot", args: ["--acp"] }, gemini: { name: "Gemini", command: "gemini" } } } },
		async () => {
			const { pi, providers, handlers } = makeFakePi();
			acpExtension(pi);
			assert.equal(providers.length, 1);
			const provider = providers[0] as {
				id: string;
				getModels: () => Array<{ id: string; name: string }>;
				auth: { apiKey?: { resolve: (input: unknown) => Promise<unknown> } };
			};
			assert.equal(provider.id, "acp");
			assert.deepEqual(
				provider.getModels().map((model) => [model.id, model.name]),
				[
					["copilot", "copilot"],
					["gemini", "Gemini"],
				],
			);
			assert.ok(await provider.auth.apiKey?.resolve({}), "ambient auth must report the provider as configured");

			handlers.get("session_start")?.({ type: "session_start", reason: "startup" }, { cwd: "/tmp", hasUI: false });
			handlers.get("session_shutdown")?.({ type: "session_shutdown", reason: "quit" }, undefined);
		},
	));

void test("no configured agents warns once at startup", () =>
	withSettings({}, () => {
		const { pi, providers, handlers } = makeFakePi();
		acpExtension(pi);
		assert.deepEqual((providers[0] as { getModels: () => Array<unknown> }).getModels(), []);
		const notices: Array<string> = [];
		const ctx = { cwd: "/tmp", hasUI: true, ui: { notify: (message: string) => notices.push(message) } };
		handlers.get("session_start")?.({ type: "session_start", reason: "startup" }, ctx);
		handlers.get("session_start")?.({ type: "session_start", reason: "new" }, ctx);
		assert.equal(notices.length, 1);
		assert.match(notices[0] ?? "", /no agents configured/);
		handlers.get("session_shutdown")?.({ type: "session_shutdown", reason: "quit" }, undefined);
	}));

void test("each agent gets a command that completes and runs its advertised slash commands", () =>
	withSettings(
		{ acp: { agents: { fake: { command: process.execPath, args: [fakePath] } } } },
		async () => {
			const { pi, providers, handlers, commands, sent, models } = makeFakePi();
			acpExtension(pi);
			const command = commands.get("fake");
			assert.ok(command);
			assert.equal(await command.getArgumentCompletions(""), null, "nothing before the agent has started");

			const provider = providers[0] as { refreshModels: (context: unknown) => Promise<void> };
			await provider.refreshModels({
				allowNetwork: true,
				signal: new AbortController().signal,
				publish: async ({ update }: { update?: () => void }) => (update?.(), true),
			});
			// Commands arrive in a notification right after session/new.
			await until(async () => (await command.getArgumentCompletions("")) !== null, "the agent's commands to arrive", 500);
			assert.deepEqual(await command.getArgumentCompletions("se"), [
				{ value: "session", label: "session", description: "Session tools (info | rename)" },
			]);

			const notes: Array<string> = [];
			const ctx = { model: undefined, ui: { notify: (text: string) => notes.push(text) } };
			await command.handler("", ctx);
			assert.match(notes[0] ?? "", /\/fake context {2}Show context usage/);
			await command.handler("session info", ctx);
			assert.deepEqual(sent, ["/session info"]);
			assert.equal((models[0] as { id: string }).id, "fake", "switches to the agent first");
			handlers.get("session_shutdown")?.({}, {});
		},
	));

void test("the mirror tool is registered and hides its own declaration", () =>
	withSettings({ acp: { agents: { fake: { command: "fake" } } } }, () => {
		const { pi, tools } = makeFakePi();
		acpExtension(pi);
		assert.deepEqual(
			tools.map((tool) => tool.name),
			["acp_tool"],
		);
		assert.deepEqual(tools[0]?.prepareLoadout?.({})?.hiddenDeclarations, ["acp_tool"]);
	}));

void test("nativeTools: false keeps inline tool notices and registers no tool", () =>
	withSettings({ acp: { nativeTools: false, agents: { fake: { command: "fake" } } } }, () => {
		const { pi, tools } = makeFakePi();
		acpExtension(pi);
		assert.equal(tools.length, 0);
	}));

/** How one prompt reaches the fake agent through the extension's provider. */
interface PromptSetup {
	/** Stands in for Pi's `getActiveTools`; the registered tools when omitted. */
	activeTools?: () => Array<string>;
	/** The cwd `session_start` reports; without it, no session ever starts. */
	workspace?: string;
	streamOptions?: StreamOptions;
	env?: Record<string, string>;
	/** The working directory Pi's system prompt names; without it the request carries no system prompt. */
	promptCwd?: string;
	/** The text of the user message, "hello" when omitted. */
	text?: string;
}

/** The last event of one prompt to the fake agent through the extension's provider. */
async function promptWith({ activeTools, workspace, streamOptions = {}, env = {}, promptCwd, text = "hello" }: PromptSetup = {}): Promise<AssistantMessageEvent | undefined> {
	let last: AssistantMessageEvent | undefined;
	await withSettings({ acp: { agents: { fake: { command: process.execPath, args: [fakePath], env } } } }, async () => {
		const { pi, providers, handlers } = makeFakePi(activeTools);
		acpExtension(pi);
		if (workspace !== undefined) {
			handlers.get("session_start")?.({ type: "session_start", reason: "startup" }, { cwd: workspace, hasUI: false });
		}
		const provider = providers[0] as Provider;
		const model = provider.getModels()[0];
		assert.ok(model);
		const messages: Array<Message> = [];
		if (promptCwd !== undefined) {
			messages.push(piSystemMessage({ cwd: cwdSection(promptCwd) }));
		}
		messages.push({ role: "user", content: [{ type: "text", text }], timestamp: Date.now() });
		const context = normalizeContext({ messages });
		try {
			last = (await collect(provider.streamSimple(model, context, streamOptions))).at(-1);
		} finally {
			handlers.get("session_shutdown")?.({}, {});
		}
	});
	return last;
}

const unboundRuntime = () => {
	// The message Pi's extension runtime throws from action methods before a session binds it.
	throw new Error("Extension runtime not initialized. Action methods cannot be called during extension loading.");
};

void test("with a bound runtime and the mirror tool active, agent tool calls become native tool calls", async () => {
	const last = await promptWith({ workspace: tmpdir() });
	assert.ok(last?.type === "done");
	assert.equal(last.reason, "toolUse");
});

void test("without a session runtime, agent tool calls stay inline instead of failing the prompt", async () => {
	const last = await promptWith({ activeTools: unboundRuntime, workspace: tmpdir() });
	assert.ok(last?.type === "done");
	assert.equal(last.reason, "stop");
	assert.ok(!last.message.content.some((block) => block.type === "toolCall"));
	const text = messageText(last.message);
	assert.match(text, /⚙️ Executing \[grep for secrets\]/);
	assert.match(text, /✓ grep for secrets: 3 matches\n/);
});

void test("any other error from getActiveTools still fails the prompt", async () => {
	const last = await promptWith({
		activeTools: () => {
			throw new Error("This extension ctx is stale after session replacement or reload.");
		},
		workspace: tmpdir(),
	});
	assert.ok(last?.type === "error");
	assert.match(last.error.errorMessage ?? "", /ctx is stale/);
});

for (const [label, options] of [
	["a prompt", {}],
	["an isolated request", { cacheRetention: "none" }],
] as const) {
	void test(`before a session names the workspace, ${label} fails without opening an ACP session`, async (t) => {
		const gates = newGateDir(t);
		// Any session/new would create the gate file and wait; the timeout ends the request should one be held.
		const last = await promptWith({
			activeTools: unboundRuntime,
			streamOptions: { signal: AbortSignal.timeout(5000), ...options },
			env: { FAKE_HOLD_SESSION_N: "1", FAKE_GATE_DIR: gates },
		});
		assert.ok(last?.type === "error");
		const errorMessage = last.error.errorMessage ?? "";
		assert.match(errorMessage, /^fake was not started: Pi has not told the ACP provider which workspace/);
		// WHY: Pi retries a failed summary whose error reads as transient, and a directory name can read so.
		assert.ok(!errorMessage.includes(process.cwd()), "the refusal names no directory");
		assert.ok(!existsSync(join(gates, "session-new-held")), "no session/new may reach the agent");
	});
}

void test("once a session names the workspace, an isolated request runs", async () => {
	const last = await promptWith({ activeTools: unboundRuntime, workspace: tmpdir(), streamOptions: { cacheRetention: "none" } });
	assert.ok(last?.type === "done");
	assert.match(messageText(last.message), /^Hello world #\d+$/);
});

void test("without a session start, a prompt runs in the workspace its system prompt names", async () => {
	const last = await promptWith({ activeTools: unboundRuntime, promptCwd: tmpdir(), text: "SESSIONINFO" });
	assert.ok(last?.type === "done");
	assert.equal(reportedCwd(messageText(last.message)), tmpdir());
});
