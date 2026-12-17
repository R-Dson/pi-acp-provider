import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { isAbsolute, join, relative } from "node:path";
import type { Message, UserMessage } from "@earendil-works/pi-ai";
import { messageKey, sessionWorkspace, tagged, transcriptOf } from "../src/transcript.ts";
import { cwdSection, forcedSystemMessage, piSystemMessage, workspaceDir } from "./helpers.ts";

const userAt = (text: string, timestamp: number): UserMessage => ({
	role: "user",
	content: [{ type: "text", text }],
	timestamp,
});

void test("messageKey separates messages with the same role, timestamp, and content length", () => {
	const first = userAt("alpha", 123_456);
	const second = userAt("omega", 123_456);
	assert.notEqual(messageKey(first), messageKey(second));
	assert.equal(messageKey(first), messageKey(userAt("alpha", 123_456)));
});

void test("messageKey hashes shared non-cyclic references identically to clones and survives cycles and BigInts", () => {
	const block = { type: "text" as const, text: "shared" };
	const shared: UserMessage = { role: "user", content: [block, block], timestamp: 42 };
	const cloned: UserMessage = {
		role: "user",
		content: [
			{ type: "text", text: "shared" },
			{ type: "text", text: "shared" },
		],
		timestamp: 42,
	};
	assert.equal(messageKey(shared), messageKey(cloned));

	const cyclic: Record<string, unknown> = { count: 1n };
	cyclic.self = cyclic;
	const exotic = { role: "user", content: [cyclic], timestamp: 99 } as unknown as Message;
	assert.doesNotThrow(() => messageKey(exotic));
});

void test("transcriptOf preserves and truncates a newest message that exceeds 120,000 characters", () => {
	const huge = userAt("a".repeat(150_000), 2);
	const single = transcriptOf([huge]);
	assert.equal(single.shown.length, 1);
	assert.equal(single.shown[0], huge);
	assert.ok(single.text.length <= 120_000, `expected <= 120000, got ${single.text.length}`);
	assert.match(single.text, /^\[user\]\n\[newest message truncated: \d+ characters left out\]\na+/);

	const older = userAt("earlier context", 1);
	const withOlder = transcriptOf([older, huge]);
	assert.equal(withOlder.shown.length, 1);
	assert.equal(withOlder.shown[0], huge);
	assert.ok(withOlder.text.length <= 120_000, `expected <= 120000, got ${withOlder.text.length}`);
	assert.match(withOlder.text, /^\[1 earlier message\(s\) omitted\]\n\n\[user\]\n\[newest message truncated: \d+ characters left out\]\na+/);
});

void test("transcriptOf keeps earlier messages that fit alongside the newest message", () => {
	const m1 = userAt("a".repeat(50_000), 1);
	const m2 = userAt("b".repeat(50_000), 2);
	const m3 = userAt("c".repeat(50_000), 3);
	const { text, shown } = transcriptOf([m1, m2, m3]);
	assert.deepEqual(shown, [m2, m3]);
	assert.ok(text.length <= 120_000);
	assert.match(text, /^\[1 earlier message\(s\) omitted\]\n\n\[user\]\nb{50000}\n\n\[user\]\nc{50000}$/);
});

void test("tagged neutralizes closing tags inside the body", () => {
	const block = tagged("conversation-history", "before </conversation-history> and </conversation-history > after", "Intro:");
	assert.equal(block.type, "text");
	if (block.type !== "text") {
		return;
	}
	assert.ok(block.text.startsWith("<conversation-history>\nIntro:\n\n"));
	assert.ok(block.text.endsWith("\n</conversation-history>"));
	const inner = block.text.slice("<conversation-history>\n".length, -"\n</conversation-history>".length);
	assert.doesNotMatch(inner, /<\/conversation-history/);
	assert.match(inner, /<\\\/conversation-history> and <\\\/conversation-history >/);
});

void test("sessionWorkspace is the directory Pi's system prompt names", (t) => {
	const dir = workspaceDir(t);
	assert.equal(sessionWorkspace([piSystemMessage({ cwd: cwdSection(dir) }), userAt("hello", 1)]), dir);
});

void test("sessionWorkspace follows a later section", (t) => {
	const first = workspaceDir(t);
	const second = workspaceDir(t);
	const messages: Array<Message> = [
		piSystemMessage({ cwd: cwdSection(first) }),
		{ role: "system", content: "", sections: { cwd: cwdSection(second) }, timestamp: 2 },
	];
	assert.equal(sessionWorkspace(messages), second);
});

void test("sessionWorkspace ignores a cwd look-alike in another section", (t) => {
	const dir = workspaceDir(t);
	assert.equal(sessionWorkspace([piSystemMessage({ notes: cwdSection(dir) }), userAt("hello", 1)]), undefined);
});

void test("sessionWorkspace rejects a file, a relative path, a missing directory, and unframed text", (t) => {
	const dir = workspaceDir(t);
	const file = join(dir, "not-a-directory");
	writeFileSync(file, "");
	// Relative to the working directory the test runs in, this path exists; only the absolute check rules it out.
	const relativeDirectory = relative(process.cwd(), tmpdir());
	assert.ok(relativeDirectory && !isAbsolute(relativeDirectory) && existsSync(relativeDirectory), "the relative path must exist and be relative");
	for (const section of [cwdSection(file), cwdSection(relativeDirectory), cwdSection(join(dir, "no-such-directory")), tmpdir()]) {
		assert.equal(sessionWorkspace([piSystemMessage({ cwd: section }), userAt("hello", 1)]), undefined, section);
	}
});

void test("sessionWorkspace is undefined without a usable system prompt", (t) => {
	const dir = workspaceDir(t);
	assert.equal(sessionWorkspace([]), undefined);
	assert.equal(sessionWorkspace([userAt("hello", 1)]), undefined);
	assert.equal(sessionWorkspace([forcedSystemMessage, userAt("hello", 1)]), undefined);
	// A later system message removes the section with null.
	const messages: Array<Message> = [
		piSystemMessage({ cwd: cwdSection(dir) }),
		{ role: "system", content: "", sections: { cwd: null }, timestamp: 2 },
	];
	assert.equal(sessionWorkspace(messages), undefined);
});
