import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import acpExtension from "../src/index.ts";
import { fakePath } from "./helpers.ts";

type EventHandler = (event: unknown, ctx: unknown) => void;
interface FakeCommand {
	description: string;
	getArgumentCompletions: (prefix: string) => Promise<Array<{ value: string; description: string }> | null>;
	handler: (args: string, ctx: unknown) => Promise<void>;
}

/** Minimal structural double of the ExtensionAPI surface the extension uses. */
function makeFakePi() {
	const providers: Array<unknown> = [];
	const handlers = new Map<string, EventHandler>();
	const commands = new Map<string, FakeCommand>();
	const sent: Array<string> = [];
	const models: Array<unknown> = [];
	const tools: Array<{ name: string; prepareLoadout?: (loadout: unknown) => { hiddenDeclarations?: ReadonlyArray<string> } | undefined }> = [];
	const pi = {
		registerTool: (tool: (typeof tools)[number]) => tools.push(tool),
		getActiveTools: () => tools.map((tool) => tool.name),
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

/** A stored model as this provider persists it. */
const stored = (id: string, extra: Record<string, unknown> = {}) => ({
	id,
	name: id,
	api: "acp",
	provider: "acp",
	baseUrl: "stdio://fake",
	reasoning: false,
	input: ["text", "image"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 128_000,
	maxTokens: 16_384,
	...extra,
});

void test("the persisted acp catalogue is listed from registration", () =>
	withSettings({ acp: { agents: { fake: { command: "fake" } } } }, () => {
		const store = { acp: { checkedAt: 0, models: [stored("fake"), stored("fake/fast"), stored("other/x"), { ...stored(""), id: undefined }] } };
		assert.deepEqual(registeredModelIds(JSON.stringify(store)), ["fake", "fake/fast"]);
	}));

void test("a stored model missing a field Pi reads is not registered", () =>
	withSettings({ acp: { agents: { fake: { command: "fake" } } } }, () => {
		const { input: _input, ...noInput } = stored("fake/fast");
		const models = [stored("fake"), noInput, stored("fake/smart", { cost: null }), stored("fake/other", { provider: "openai" }), { id: "fake/bare" }, stored("fake/kept")];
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
			for (let tries = 0; tries < 50 && !(await command.getArgumentCompletions("")); tries++) {
				await new Promise((resolve) => setTimeout(resolve, 10));
			}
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
