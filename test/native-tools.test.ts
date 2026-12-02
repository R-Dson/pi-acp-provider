import test from "node:test";
import assert from "node:assert/strict";
import { parseSessionUpdate } from "../src/acp.ts";
import { createAcpToolDefinition, toToolResult } from "../src/native-tools.ts";

const emptyContent = () => ({ text: [], diffs: [], terminals: [] });

test("parseLocations rejects empty paths and non-positive or non-integer lines", () => {
	const parsed = parseSessionUpdate({
		sessionId: "s1",
		update: {
			sessionUpdate: "tool_call",
			toolCallId: "t1",
			title: "Read files",
			locations: [
				{ path: "/valid.ts", line: 15 },
				{ path: "/zero.ts", line: 0 },
				{ path: "/negative.ts", line: -4 },
				{ path: "/float.ts", line: 2.5 },
				{ path: "/nan.ts", line: Number.NaN },
				{ path: "/inf.ts", line: Number.POSITIVE_INFINITY },
				{ path: "", line: 3 },
				{ line: 5 },
			],
		},
	});
	assert.ok(parsed && parsed.type === "tool_call");
	assert.deepEqual(parsed.locations, [
		{ path: "/valid.ts", line: 15 },
		{ path: "/zero.ts", line: undefined },
		{ path: "/negative.ts", line: undefined },
		{ path: "/float.ts", line: undefined },
		{ path: "/nan.ts", line: undefined },
		{ path: "/inf.ts", line: undefined },
	]);
});

test("rawOutputText handles strings, primitives, structured objects, and content arrays", () => {
	const outputFor = (rawOutput: unknown): string =>
		toToolResult({ status: "completed", content: emptyContent(), rawOutput }).details.output;

	assert.equal(outputFor("plain text"), "plain text");
	assert.equal(outputFor(42), "42");
	assert.equal(outputFor(false), "false");
	assert.equal(outputFor({ output: "from output" }), "from output");
	assert.equal(outputFor({ text: "from text" }), "from text");
	assert.equal(outputFor({ stdout: "out", stderr: "err" }), "out\nerr");
	assert.equal(outputFor({ stdout: "", stderr: "only err" }), "only err");
	assert.equal(outputFor({ content: "direct content" }), "direct content");
	assert.equal(
		outputFor({ content: [{ type: "text", text: "line 1" }, { type: "content", content: { type: "text", text: "line 2" } }] }),
		"line 1\nline 2",
	);
	assert.equal(outputFor([{ type: "text", text: "block a" }, { type: "text", text: "block b" }]), "block a\nblock b");
	assert.equal(outputFor({ exitCode: 0, files: ["a.ts"] }), JSON.stringify({ exitCode: 0, files: ["a.ts"] }, null, 2));
	assert.equal(outputFor({}), "");
	assert.equal(outputFor([]), "");
});

test("renderCall guards against non-JSON-serializable arguments", () => {
	const definition = createAcpToolDefinition(async () => ({
		status: "completed",
		content: emptyContent(),
		rawOutput: undefined,
	}));
	const theme = {
		fg: (_color: string, text: string) => text,
		bold: (text: string) => text,
	} as never;
	const cyclic: Record<string, unknown> = { key: "value" };
	cyclic.self = cyclic;

	assert.doesNotThrow(() => {
		definition.renderCall?.({ agent: "fake", title: "cyclic", input: cyclic }, theme, { expanded: true } as never);
	});
	assert.doesNotThrow(() => {
		definition.renderCall?.({ agent: "fake", title: "bigint", input: { count: 1n } }, theme, { expanded: true } as never);
	});
});
