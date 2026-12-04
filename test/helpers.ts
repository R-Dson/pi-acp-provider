import test from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import type { Api, AssistantMessage, AssistantMessageEvent, AssistantMessageEventStream, Model } from "@earendil-works/pi-ai";
import { createAcpProvider } from "../src/provider.ts";
import type { AcpProviderHandle, AcpProviderOptions } from "../src/provider.ts";
import type { AcpAgentConfig } from "../src/config.ts";

export const fakePath = fileURLToPath(new URL("./fake-agent.mjs", import.meta.url));

export const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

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

/** Resolves once `condition` holds, checking every 10 ms; fails once `ms` of wall-clock time have passed. */
export async function until(condition: () => boolean, what: string, ms = 5000): Promise<void> {
	const deadline = Date.now() + ms;
	while (!condition()) {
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
