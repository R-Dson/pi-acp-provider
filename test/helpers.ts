import test from "node:test";
import type { TestContext } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Api, AssistantMessage, AssistantMessageEvent, AssistantMessageEventStream, Message, Model } from "@earendil-works/pi-ai";
import { createAcpProvider } from "../src/provider.ts";
import type { AcpProviderHandle, AcpProviderOptions } from "../src/provider.ts";
import type { AcpAgentConfig } from "../src/config.ts";

export const fakePath = fileURLToPath(new URL("./fake-agent.mjs", import.meta.url));

export const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/** A fresh directory for the fake agent's gate files, removed when `t` ends. */
export function newGateDir(t: TestContext): string {
	const dir = mkdtempSync(join(tmpdir(), "pi-acp-gate-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	return dir;
}

/** A fresh directory to use as a workspace, removed when `t` ends. */
export function workspaceDir(t: TestContext): string {
	const dir = mkdtempSync(join(tmpdir(), "pi-acp-workspace-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	return dir;
}

export function fakeAgent(overrides: Partial<AcpAgentConfig> = {}): AcpAgentConfig {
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

export function createProviderFactory(defaultNativeTools: boolean) {
	const handles: Array<AcpProviderHandle> = [];
	test.afterEach(() => {
		for (const handle of handles.splice(0)) {
			handle.dispose();
		}
	});
	return (agents: Array<AcpAgentConfig> = [fakeAgent()], extra: Omit<AcpProviderOptions, "config"> = {}): AcpProviderHandle => {
		const handle = createAcpProvider({
			config: { agents, autoApproveTools: true, handshakeTimeoutMs: 8000, debug: false, nativeTools: defaultNativeTools },
			...extra,
		});
		handles.push(handle);
		return handle;
	};
}

export function firstModel(handle: AcpProviderHandle): Model<Api> {
	const model = handle.provider.getModels()[0];
	assert.ok(model);
	return model;
}

/** A record of the persisted `acp` catalogue as this provider writes it; `extra` overrides any field. */
export function storedModel(id: string, extra: Record<string, unknown> = {}): Model<Api> {
	return {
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
	};
}

export async function collect(stream: AssistantMessageEventStream): Promise<Array<AssistantMessageEvent>> {
	const events: Array<AssistantMessageEvent> = [];
	for await (const event of stream) {
		events.push(event);
	}
	return events;
}

export function messageText(message: AssistantMessage): string {
	return message.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("");
}

/** Pi's `cwd` system prompt section, in the shape Pi renders it. */
export function cwdSection(path: string): string {
	return `<cwd>\n${path}\n</cwd>`;
}

/** A system message in the shape of Pi's structured prompt: sections by name and no `content`. */
export function piSystemMessage(sections: Record<string, string | null>, timestamp = 0): Message {
	return { role: "system", content: "", sections: { preamble: "You are pi.", ...sections }, timestamp };
}

/** A forced system prompt, as an extension or a system prompt option sets it: text only, with no sections. */
export const forcedSystemMessage: Message = { role: "system", content: "You are a coding assistant.", timestamp: 0 };

/** The directory the fake agent opened a session in, read from its reply to a `SESSIONINFO` prompt. */
export function reportedCwd(reply: string): string | undefined {
	return (JSON.parse(reply) as { cwd?: string }).cwd;
}

/** Resolves once `condition` holds, checking every 10 ms; fails once `ms` of wall-clock time have passed. */
export async function until(condition: () => boolean | Promise<boolean>, what: string, ms = 5000): Promise<void> {
	const deadline = Date.now() + ms;
	while (!(await condition())) {
		if (Date.now() >= deadline) {
			assert.fail(`timed out after ${ms}ms waiting for ${what}`);
		}
		await new Promise((resolve) => setTimeout(resolve, 10));
	}
}

/** Resolves with `promise`'s value; fails once `ms` of wall-clock time have passed without it. */
export async function within<T>(promise: Promise<T>, what: string, ms = 5000): Promise<T> {
	let timer: NodeJS.Timeout | undefined;
	const deadline = new Promise<never>((_, reject) => {
		timer = setTimeout(() => reject(new assert.AssertionError({ message: `timed out after ${ms}ms waiting for ${what}` })), ms);
	});
	try {
		return await Promise.race([promise, deadline]);
	} finally {
		clearTimeout(timer);
	}
}
