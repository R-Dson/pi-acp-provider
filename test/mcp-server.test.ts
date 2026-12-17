import test from "node:test";
import assert from "node:assert/strict";
import { once } from "node:events";
import { request as httpRequest } from "node:http";
import type { IncomingMessage } from "node:http";
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { connect } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import type { JsonObject } from "../src/acp.ts";
import { PiMcpServer, flattenRootCombinators, toMcpTool } from "../src/mcp-server.ts";
import type { McpCall, PiMcpServerOptions } from "../src/mcp-server.ts";

const servers: Array<PiMcpServer> = [];
test.afterEach(() => {
	for (const server of servers.splice(0)) {
		server.dispose();
	}
});

async function startServer(calls: Array<McpCall> = [], options: Partial<PiMcpServerOptions> = {}): Promise<PiMcpServer> {
	const server = new PiMcpServer({
		tools: () => [{ name: "echo", description: "Echoes", inputSchema: { type: "object" } }],
		call: async (call) => {
			calls.push(call);
			return { content: [{ type: "text", text: "ok" }] };
		},
		...options,
	});
	servers.push(server);
	await server.start();
	return server;
}

const listTools = { jsonrpc: "2.0", id: 1, method: "tools/list", params: {} };

async function post(url: string, token: string): Promise<number> {
	const response = await fetch(url, {
		method: "POST",
		headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
		body: JSON.stringify(listTools),
	});
	await response.arrayBuffer();
	return response.status;
}

void test("http MCP answers only a minted, unrevoked nonce of the agent in the path, with that session's token", async () => {
	const server = await startServer();
	const nonce = server.mint("a");
	const entry = server.serverFor("a", "http", nonce);
	assert.ok("url" in entry);
	const token = entry.headers[0]!.value.replace("Bearer ", "");
	const otherNonce = server.mint("a");
	const otherAgent = server.serverFor("b", "http", server.mint("b"));
	assert.ok("url" in otherAgent);
	assert.equal(await post(entry.url, token), 200);
	assert.equal(await post(entry.url, "0".repeat(token.length)), 401, "a wrong token");
	assert.equal(await post(entry.url, token.slice(0, -1)), 401, "a truncated token");
	assert.equal(await post(entry.url.replace(nonce, otherNonce), token), 401, "the token of another nonce of the same agent");
	assert.equal(await post(entry.url.replace("/mcp/a/", "/mcp/b/"), token), 401, "the token on another agent's path");
	assert.equal(await post(otherAgent.url, token), 401, "the token on another agent's session");
	assert.equal(await post(entry.url.replace(nonce, "0".repeat(32)), token), 401, "an unknown nonce");
	assert.equal(await post(entry.url.replace(`/${nonce}`, ""), token), 404, "no nonce");
	server.revoke(nonce);
	assert.equal(await post(entry.url, token), 403, "a revoked nonce");
});

/** Sends headers declaring `declared` bytes (or chunked when undefined), then `sent` bytes, without ending the request; waits for the server to close unless `waitClose` is false. */
async function oversized(url: string, headers: Record<string, string>, sent: number, declared?: number, waitClose = true) {
	const request = httpRequest(url, { method: "POST", headers: declared === undefined ? headers : { ...headers, "content-length": String(declared) } });
	request.on("error", () => {});
	const responded = once(request, "response") as Promise<[IncomingMessage]>;
	const closed = once(request, "close");
	if (sent > 0) {
		request.write("x".repeat(sent));
	} else {
		request.flushHeaders();
	}
	const timeout = setTimeout(() => request.destroy(new Error("no answer")), 2000);
	const [response] = await responded;
	response.resume();
	if (waitClose) {
		await closed;
	} else {
		request.destroy();
	}
	clearTimeout(timeout);
	return { status: response.statusCode, finished: request.writableFinished };
}

void test("http MCP answers 413 to a declared oversized body without reading it, and closes the connection", async () => {
	const server = await startServer([], { maxRequestBytes: 1024 });
	const endpoint = httpEndpoint(server);
	const reply = await oversized(endpoint.url, endpoint.headers, 0, 100 * 1024 * 1024);
	assert.equal(reply.status, 413);
	assert.equal(reply.finished, false, "answered before the client sent the body");
	assert.equal((await endpoint.send(listTools)).status, 200);
});

void test("http MCP answers 413 once a chunked body passes the cap, and closes the connection", async () => {
	const server = await startServer([], { maxRequestBytes: 1024 });
	const endpoint = httpEndpoint(server);
	const reply = await oversized(endpoint.url, endpoint.headers, 2048);
	assert.equal(reply.status, 413);
	assert.equal(reply.finished, false, "answered before the client ended the body");
});

void test("http MCP refuses an oversized body only after authentication", async () => {
	const server = await startServer([], { maxRequestBytes: 1024 });
	const endpoint = httpEndpoint(server);
	const reply = await oversized(endpoint.url, { ...endpoint.headers, authorization: "Bearer wrong" }, 0, 100 * 1024 * 1024, false);
	assert.equal(reply.status, 401);
});

/** The relay handshake of `agentId`'s session `nonce`, as the relay would send it. */
function helloFor(server: PiMcpServer, agentId: string, nonce: string) {
	const entry = server.serverFor(agentId, "stdio", nonce);
	assert.ok("env" in entry);
	const env = Object.fromEntries(entry.env.map((variable) => [variable.name, variable.value]));
	return { token: env.PI_MCP_TOKEN, agent: env.PI_MCP_AGENT, session: env.PI_MCP_SESSION };
}

/** Writes each of `writes` to the relay socket, 20 ms apart; reports whether the server closed the connection within 300 ms, and its replies. */
async function rawRelay(server: PiMcpServer, writes: Array<string>) {
	const entry = server.serverFor("a", "stdio", "unused");
	assert.ok("args" in entry);
	const socket = connect(entry.args[1]!);
	await once(socket, "connect");
	socket.on("error", () => {});
	const replies: Array<Record<string, any>> = [];
	createInterface({ input: socket }).on("line", (reply) => replies.push(JSON.parse(reply))).on("error", () => {});
	// WHY: not `once(socket, "close")`, which rejects on `error`; a write the server refused by closing (EPIPE on macOS) still closes the socket.
	const closed = new Promise<boolean>((resolve) => socket.once("close", () => resolve(true)));
	for (const data of writes) {
		socket.write(data);
		await new Promise((resolve) => setTimeout(resolve, 20));
	}
	const wasClosed = await Promise.race([closed, new Promise<boolean>((resolve) => setTimeout(() => resolve(false), 300))]);
	socket.destroy();
	return { closed: wasClosed, replies };
}

const line = (message: unknown) => `${JSON.stringify(message)}\n`;
const paddedList = (bytes: number) => ({ ...listTools, params: { pad: "x".repeat(bytes) } });

void test("stdio MCP refuses another agent's token and closes an oversized handshake line", async () => {
	const server = await startServer([], { maxRequestBytes: 1024 });
	const nonce = server.mint("a");
	const otherHello = helloFor(server, "b", server.mint("b"));
	const handshake = (data: string) => rawRelay(server, [data]);
	const withCall = (hello: object) => line(hello) + line(listTools);
	const foreign = await handshake(withCall({ token: otherHello.token, agent: "a", session: nonce }));
	assert.equal(foreign.closed, true, "another agent's token");
	assert.deepEqual(foreign.replies, []);
	const huge = await handshake(`{"token":"${"x".repeat(8192)}`);
	assert.equal(huge.closed, true, "an unterminated handshake line over the cap");
	const good = await handshake(withCall(helloFor(server, "a", nonce)));
	assert.equal(good.replies.length, 1, "the session's own token");
	assert.equal(good.closed, false);
});

void test("stdio MCP applies the request limit, not the handshake limit, to a request coalesced with the handshake", async () => {
	const server = await startServer([], { maxRequestBytes: 16 * 1024 });
	const hello = helloFor(server, "a", server.mint("a"));
	const request = JSON.stringify(paddedList(8 * 1024));
	const reply = await rawRelay(server, [line(hello) + request.slice(0, -10), `${request.slice(-10)}\n`]);
	assert.equal(reply.closed, false);
	assert.equal(reply.replies.length, 1);
	assert.ok(reply.replies[0]?.result, "the request over the handshake limit is answered");
});

void test("stdio MCP closes the connection on a completed line over the cap without answering it", async () => {
	const server = await startServer([], { maxRequestBytes: 1024 });
	const hello = helloFor(server, "a", server.mint("a"));
	const inOneChunk = await rawRelay(server, [line(hello) + line(paddedList(4096))]);
	assert.equal(inOneChunk.closed, true, "a line that ends in the chunk it started in");
	assert.deepEqual(inOneChunk.replies, []);
	const big = line(paddedList(4096));
	const acrossChunks = await rawRelay(server, [line(hello), big.slice(0, 900), big.slice(900)]);
	assert.equal(acrossChunks.closed, true, "a line whose newline arrives in a later chunk");
	assert.deepEqual(acrossChunks.replies, []);
});

void test("http MCP refuses a request whose nonce was revoked while its body uploaded", async () => {
	const server = await startServer();
	const nonce = server.mint("a");
	const entry = server.serverFor("a", "http", nonce);
	assert.ok("url" in entry);
	const body = JSON.stringify(listTools);
	const request = httpRequest(entry.url, {
		method: "POST",
		headers: { ...Object.fromEntries(entry.headers.map((header) => [header.name, header.value])), "content-type": "application/json" },
	});
	const responded = once(request, "response") as Promise<[IncomingMessage]>;
	request.write(body.slice(0, 5));
	await new Promise((resolve) => setTimeout(resolve, 50));
	server.revoke(nonce);
	request.end(body.slice(5));
	const [response] = await responded;
	response.resume();
	assert.equal(response.statusCode, 403);
});

/** An HTTP endpoint for a freshly minted nonce of agent "a", with helpers that never hang a failing test. */
function httpEndpoint(server: PiMcpServer) {
	const nonce = server.mint("a");
	const entry = server.serverFor("a", "http", nonce);
	assert.ok("url" in entry);
	const headers: Record<string, string> = {
		...Object.fromEntries(entry.headers.map((header) => [header.name, header.value])),
		"content-type": "application/json",
	};
	const send = async (body: unknown, session?: string, method = "POST", url = entry.url) => {
		const response = await fetch(url, {
			method,
			headers: session ? { ...headers, "mcp-session-id": session } : headers,
			...(method === "POST" && { body: JSON.stringify(body) }),
			signal: AbortSignal.timeout(2000),
		});
		const text = await response.text();
		return { status: response.status, session: response.headers.get("mcp-session-id"), json: text ? (JSON.parse(text) as Record<string, any>) : null };
	};
	return { nonce, url: entry.url, headers, send };
}

const initialize = { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18" } };
const callEcho = (id: number) => ({ jsonrpc: "2.0", id, method: "tools/call", params: { name: "echo", arguments: {} } });

/** Records unhandled rejections while `body` runs, so a crash of Pi's process shows up as a test failure. */
async function withoutUnhandledRejections(body: () => Promise<void>): Promise<void> {
	const rejections: Array<unknown> = [];
	const listener = (reason: unknown) => rejections.push(reason);
	process.on("unhandledRejection", listener);
	try {
		await body();
		await new Promise((resolve) => setTimeout(resolve, 50));
	} finally {
		process.off("unhandledRejection", listener);
	}
	assert.deepEqual(rejections, []);
}

/** A call handler that stays pending until its signal aborts; `aborted` resolves with the aborted call. */
function pendingCalls() {
	let started!: (call: McpCall) => void;
	const running = new Promise<McpCall>((resolve) => (started = resolve));
	const call = (mcpCall: McpCall) =>
		new Promise<never>((_resolve, reject) => {
			started(mcpCall);
			mcpCall.signal.addEventListener("abort", () => reject(new Error("cancelled")), { once: true });
		});
	return { call, running };
}

/** Calls with `{ quick: true }` succeed at once; others stay pending until aborted. `started` lists every call that began. */
function controlledCalls() {
	const started: Array<McpCall> = [];
	const waiters: Array<() => void> = [];
	const call = (mcpCall: McpCall) => {
		started.push(mcpCall);
		for (const waiter of waiters.splice(0)) {
			waiter();
		}
		if (mcpCall.arguments.quick === true) {
			return Promise.resolve({ content: [{ type: "text" as const, text: "quick" }] });
		}
		return new Promise<never>((_resolve, reject) => {
			mcpCall.signal.addEventListener("abort", () => reject(new Error("cancelled")), { once: true });
		});
	};
	const startedCount = async (count: number) => {
		while (started.length < count) {
			await new Promise<void>((resolve) => waiters.push(resolve));
		}
	};
	return { call, started, startedCount };
}

/** Starts a raw POST of `body`; `disconnect` drops it as a client that went away would. */
function rawPost(url: string, headers: Record<string, string>, body: unknown) {
	const request = httpRequest(url, { method: "POST", headers });
	request.on("error", () => {});
	const responded = once(request, "response").then(async (args) => {
		const response = args[0] as IncomingMessage;
		let text = "";
		for await (const chunk of response) {
			text += chunk;
		}
		return { status: response.statusCode, json: JSON.parse(text) as Record<string, any> };
	});
	responded.catch(() => {});
	request.end(JSON.stringify(body));
	return { responded, disconnect: () => request.destroy() };
}

const callWith = (id: number, args: Record<string, unknown>) => ({ jsonrpc: "2.0", id, method: "tools/call", params: { name: "echo", arguments: args } });

void test("http MCP answers 400 with a JSON-RPC parse error to malformed JSON and keeps serving", async () => {
	const server = await startServer();
	const endpoint = httpEndpoint(server);
	await withoutUnhandledRejections(async () => {
		const response = await fetch(endpoint.url, { method: "POST", headers: endpoint.headers, body: "{\"jsonrpc\": \"2.0\", ", signal: AbortSignal.timeout(2000) });
		assert.equal(response.status, 400);
		assert.equal(((await response.json()) as Record<string, any>).error?.code, -32_700);
	});
	assert.equal((await endpoint.send(listTools)).status, 200);
});

void test("http MCP refuses a tools/call whose id is already running in the MCP session", { timeout: 5000 }, async () => {
	const calls = controlledCalls();
	const server = await startServer([], { call: calls.call });
	const endpoint = httpEndpoint(server);
	const init = await endpoint.send(initialize);
	const first = endpoint.send(callWith(7, {}), init.session!);
	await calls.startedCount(1);
	const duplicate = await endpoint.send(callWith(7, {}), init.session!);
	assert.equal(duplicate.json?.error?.code, -32_600);
	assert.equal(calls.started.length, 1, "the duplicate never reaches Pi");
	assert.equal((await endpoint.send({ jsonrpc: "2.0", method: "notifications/cancelled", params: { requestId: 7 } }, init.session!)).status, 202);
	assert.ok(calls.started[0]!.signal.aborted, "the first call is still the one cancelled by its id");
	assert.equal((await first).json?.result?.isError, true);
});

void test("http MCP aborts only the calls of the POST whose client went away", { timeout: 5000 }, async () => {
	const calls = controlledCalls();
	const server = await startServer([], { call: calls.call });
	const endpoint = httpEndpoint(server);
	const init = await endpoint.send(initialize);
	const headers = { ...endpoint.headers, "mcp-session-id": init.session! };
	const batch = rawPost(endpoint.url, headers, [callWith(7, { quick: true }), callWith(8, {})]);
	await calls.startedCount(2);
	await new Promise((resolve) => setImmediate(resolve));
	const other = rawPost(endpoint.url, headers, callWith(7, {}));
	await calls.startedCount(3);
	batch.disconnect();
	await abortOf(calls.started[1]!.signal, "the gone POST's pending call");
	// WHY: a response's close aborts all of its calls in one go, so another POST's call would be aborted by now.
	assert.equal(calls.started[2]!.signal.aborted, false, "another POST's call that reuses a finished id");
	other.disconnect();
	await abortOf(calls.started[2]!.signal, "the other POST's call once its client went away");
});

/** Resolves when `signal` aborts; fails after `ms`. */
function abortOf(signal: AbortSignal, what: string, ms = 2000): Promise<void> {
	if (signal.aborted) {
		return Promise.resolve();
	}
	return new Promise((resolve, reject) => {
		const timer = setTimeout(() => reject(new Error(`${what} was not aborted within ${ms}ms`)), ms);
		signal.addEventListener("abort", () => (clearTimeout(timer), resolve()), { once: true });
	});
}

void test("http MCP answers 400 to a malformed agent path and keeps serving", async () => {
	const server = await startServer();
	const endpoint = httpEndpoint(server);
	await withoutUnhandledRejections(async () => {
		const malformed = await endpoint.send(listTools, undefined, "POST", endpoint.url.replace("/mcp/a/", "/mcp/%E0/"));
		assert.equal(malformed.status, 400);
	});
	assert.equal((await endpoint.send(listTools)).status, 200);
});

void test("http MCP survives a client that aborts mid-upload", async () => {
	const server = await startServer();
	const endpoint = httpEndpoint(server);
	await withoutUnhandledRejections(async () => {
		const request = httpRequest(endpoint.url, { method: "POST", headers: { ...endpoint.headers, "content-length": "1000" } });
		request.on("error", () => {});
		request.write("{\"jsonrpc\":");
		await new Promise((resolve) => setTimeout(resolve, 50));
		request.destroy();
	});
	assert.equal((await endpoint.send(listTools)).status, 200);
});

void test("http and stdio MCP answer a throwing handler with a JSON-RPC error", async () => {
	const server = await startServer([], {
		tools: () => {
			throw new Error("boom");
		},
	});
	const endpoint = httpEndpoint(server);
	await withoutUnhandledRejections(async () => {
		const reply = await endpoint.send(listTools);
		assert.equal(reply.status, 200);
		assert.equal(reply.json?.error?.code, -32_603);
		const stdio = await relay(server, "a", endpoint.nonce, endpoint.nonce);
		assert.equal((stdio.replies[0] as Record<string, any> | undefined)?.error?.code, -32_603);
		stdio.socket.destroy();
	});
});

void test("http MCP cancels a call from a separate POST of the same MCP session", async () => {
	const pending = pendingCalls();
	const server = await startServer([], { call: pending.call });
	const endpoint = httpEndpoint(server);
	const init = await endpoint.send(initialize);
	assert.ok(init.session, "initialize issues an Mcp-Session-Id");
	const reply = endpoint.send(callEcho(7), init.session);
	const call = await pending.running;
	assert.equal((await endpoint.send({ jsonrpc: "2.0", method: "notifications/cancelled", params: { requestId: 7 } }, init.session)).status, 202);
	assert.ok(call.signal.aborted);
	assert.equal((await reply).json?.result?.isError, true);
});

void test("http MCP aborts a call in flight when its nonce is revoked", async () => {
	const pending = pendingCalls();
	const server = await startServer([], { call: pending.call });
	const endpoint = httpEndpoint(server);
	const init = await endpoint.send(initialize);
	const reply = endpoint.send(callEcho(7), init.session!);
	const call = await pending.running;
	server.revoke(endpoint.nonce);
	assert.ok(call.signal.aborted);
	assert.equal((await reply).json?.result?.isError, true);
	assert.equal((await endpoint.send(listTools, init.session!)).status, 403);
});

void test("http MCP DELETE aborts the MCP session's calls and ends the session", async () => {
	const pending = pendingCalls();
	const server = await startServer([], { call: pending.call });
	const endpoint = httpEndpoint(server);
	const init = await endpoint.send(initialize);
	const reply = endpoint.send(callEcho(7), init.session!);
	const call = await pending.running;
	assert.equal((await endpoint.send(null, init.session!, "DELETE")).status, 200);
	assert.ok(call.signal.aborted);
	assert.equal((await reply).json?.result?.isError, true);
	assert.equal((await endpoint.send(listTools, init.session!)).status, 404, "an ended MCP session");
	assert.equal((await endpoint.send(listTools)).status, 200, "a request without a session");
});

void test("http MCP answers 404 to a request whose MCP session was deleted while its body uploaded", async () => {
	const server = await startServer();
	const endpoint = httpEndpoint(server);
	const init = await endpoint.send(initialize);
	const body = JSON.stringify(listTools);
	const request = httpRequest(endpoint.url, { method: "POST", headers: { ...endpoint.headers, "mcp-session-id": init.session! } });
	const responded = once(request, "response") as Promise<[IncomingMessage]>;
	request.write(body.slice(0, 5));
	await new Promise((resolve) => setTimeout(resolve, 50));
	assert.equal((await endpoint.send(null, init.session!, "DELETE")).status, 200);
	request.end(body.slice(5));
	const [response] = await responded;
	response.resume();
	assert.equal(response.statusCode, 404);
});

/** Opens a raw stdio-relay connection and sends its handshake; resolves once the server answered or closed. */
async function relay(server: PiMcpServer, agentId: string, nonce: string, session: string) {
	const entry = server.serverFor(agentId, "stdio", nonce);
	assert.ok("args" in entry);
	const env = Object.fromEntries(entry.env.map((variable) => [variable.name, variable.value]));
	assert.equal(env.PI_MCP_SESSION, nonce);
	const socket = connect(entry.args[1]!);
	await once(socket, "connect");
	const closed = once(socket, "close");
	const lines = createInterface({ input: socket });
	lines.on("error", () => {});
	const replies: Array<unknown> = [];
	lines.on("line", (line) => replies.push(JSON.parse(line)));
	socket.write(`${JSON.stringify({ token: env.PI_MCP_TOKEN, agent: env.PI_MCP_AGENT, session })}\n`);
	socket.write(`${JSON.stringify(listTools)}\n`);
	const answered = new Promise<void>((resolve) => lines.once("line", () => resolve()));
	await Promise.race([answered, closed]);
	return { socket, closed, replies };
}

void test("stdio MCP refuses a wrong nonce and closes a connection once its nonce is revoked", async () => {
	const server = await startServer();
	const nonce = server.mint("a");
	const wrong = await relay(server, "a", nonce, "f".repeat(32));
	await wrong.closed;
	assert.deepEqual(wrong.replies, []);

	const good = await relay(server, "a", nonce, nonce);
	assert.equal(good.replies.length, 1);
	server.revoke(nonce);
	await good.closed;
	assert.ok(good.socket.destroyed);
});

const serverHandles = () => process.getActiveResourcesInfo().filter((name) => name === "TCPServerWrap" || name === "PipeServerWrap").length;

void test("disposing a pending start rejects it and leaves no listener or socket directory", { skip: process.platform === "win32" }, async () => {
	const dir = mkdtempSync(join(tmpdir(), "pi-acp-dispose-"));
	const saved = process.env.TMPDIR;
	process.env.TMPDIR = dir;
	try {
		// WHY: an earlier test's disposed servers may still be closing.
		await new Promise((resolve) => setTimeout(resolve, 50));
		const before = serverHandles();
		const server = new PiMcpServer({ tools: () => [], call: async () => ({ content: [] }) });
		const starting = server.start();
		server.dispose();
		const outcome = await Promise.race([
			starting.then(() => "started", (error: unknown) => (error instanceof Error ? error.message : String(error))),
			new Promise<string>((resolve) => setTimeout(() => resolve("still pending"), 2000)),
		]);
		assert.match(outcome, /disposed while starting/);
		await new Promise((resolve) => setTimeout(resolve, 50));
		assert.equal(serverHandles(), before, "no transport is left listening");
		assert.deepEqual(readdirSync(dir), [], "no socket directory is left behind");
	} finally {
		if (saved === undefined) {
			delete process.env.TMPDIR;
		} else {
			process.env.TMPDIR = saved;
		}
		rmSync(dir, { recursive: true, force: true });
	}
});

const hostWithServer = fileURLToPath(new URL("./host-with-mcp-server.ts", import.meta.url));

void test("a host that has started the server and nothing else to do exits without disposing it", async () => {
	// WHY: the host never disposes the server, so the socket transport's directory is left where this test removes it.
	const dir = mkdtempSync(join(tmpdir(), "pi-acp-host-"));
	const child = spawn(process.execPath, ["--experimental-strip-types", "--no-warnings", hostWithServer], {
		env: { ...process.env, TMPDIR: dir },
		stdio: ["ignore", "ignore", "pipe"],
	});
	let stderr = "";
	child.stderr.on("data", (chunk) => (stderr += chunk));
	const watchdog = setTimeout(() => child.kill(), 10_000);
	try {
		const [code, signal] = (await once(child, "exit")) as [number | null, NodeJS.Signals | null];
		assert.equal(signal, null, `the host was killed by the 10s watchdog, so a transport still kept it alive; stderr: ${stderr}`);
		assert.equal(code, 0, `the host failed to start the server, or was killed by the 10s watchdog where a kill reports a code; stderr: ${stderr}`);
		// WHY: a start that opened nothing would exit too, and prove nothing. Windows uses a named pipe, which leaves no directory.
		const started = process.platform === "win32" || readdirSync(dir).some((name) => name.startsWith("pi-acp-mcp-"));
		assert.ok(started, "the host started the socket transport");
	} finally {
		clearTimeout(watchdog);
		rmSync(dir, { recursive: true, force: true });
	}
});

void test("http MCP rejects trailing path segments with 404", async () => {
	const server = await startServer();
	const endpoint = httpEndpoint(server);
	const response = await endpoint.send(listTools, undefined, "POST", `${endpoint.url}/extra`);
	assert.equal(response.status, 404);
});

void test("stdio MCP aborts an in-flight call on disconnect and synchronously on revoke", async () => {
	const calls = controlledCalls();
	const server = await startServer([], { call: calls.call });

	// Disconnect during in-flight tool call
	const nonce1 = server.mint("a");
	const conn1 = await relay(server, "a", nonce1, nonce1);
	conn1.socket.write(`${JSON.stringify(callWith(10, {}))}\n`);
	await calls.startedCount(1);
	conn1.socket.destroy();
	const deadline = Date.now() + 1000;
	while (!calls.started[0]!.signal.aborted && Date.now() < deadline) {
		await new Promise((resolve) => setTimeout(resolve, 10));
	}
	assert.ok(calls.started[0]!.signal.aborted, "disconnecting stdio socket aborts in-flight call");

	// Revoke synchronously aborts in-flight stdio call
	const nonce2 = server.mint("a");
	const conn2 = await relay(server, "a", nonce2, nonce2);
	conn2.socket.write(`${JSON.stringify(callWith(11, {}))}\n`);
	await calls.startedCount(2);
	server.revoke(nonce2);
	assert.ok(calls.started[1]!.signal.aborted, "revoking nonce synchronously aborts in-flight stdio call");
	await conn2.closed;
});

void test("flattenRootCombinators handles nested combinators, conflicting properties, unsafe keys, and cyclic schemas", () => {
	const nested: JsonObject = {
		type: "object",
		properties: { shared: { type: "string", description: "root wins" } },
		oneOf: [
			{
				properties: {
					shared: { type: "number" },
					target: { type: "string", enum: ["a", "b"] },
					nested: { anyOf: [{ type: "string" }, { type: "number" }] },
				},
				required: ["target"],
				additionalProperties: false,
			},
			{
				properties: {
					target: { type: "number" },
					constructor: { type: "string" },
				},
				required: ["target"],
			},
		],
	};
	const { schema, note } = flattenRootCombinators(nested);
	const props = schema.properties as Record<string, unknown>;
	assert.deepEqual(props.shared, { type: "string", description: "root wins" }, "root property wins on conflict");
	assert.deepEqual(props.target, { type: "string", enum: ["a", "b"] }, "first branch wins on conflict");
	assert.deepEqual(props.nested, { anyOf: [{ type: "string" }, { type: "number" }] }, "nested combinator is preserved as-is");
	assert.equal(Object.hasOwn(props, "constructor"), false, "unsafe prototype keys are skipped");
	assert.match(note ?? "", /exactly one/);

	const cyclic: Record<string, unknown> = { type: "object" };
	cyclic.self = cyclic;
	assert.equal(toMcpTool({ name: "cyclic", description: "Cyclic", parameters: cyclic }), null);
});

void test("only stdio MCP advertises tools.listChanged, since HTTP never sends it", async () => {
	const server = await startServer();
	const endpoint = httpEndpoint(server);
	const overHttp = await endpoint.send(initialize);
	assert.deepEqual(overHttp.json?.result?.capabilities, { tools: {} });
	const nonce = server.mint("a");
	const hello = helloFor(server, "a", nonce);
	const overStdio = await rawRelay(server, [line(hello) + line(initialize)]);
	assert.deepEqual(overStdio.replies[0]?.result?.capabilities, { tools: { listChanged: true } });
});

void test("stdio MCP closes a connection whose first line is not JSON, or that sends no handshake in time", async () => {
	const server = await startServer([], { helloTimeoutMs: 50 });
	const malformed = await rawRelay(server, ["not json\n"]);
	assert.equal(malformed.closed, true, "a malformed handshake line");
	const silent = await rawRelay(server, []);
	assert.equal(silent.closed, true, "no handshake");
	const good = await rawRelay(server, [line(helloFor(server, "a", server.mint("a"))), line(listTools)]);
	assert.equal(good.closed, false, "an authenticated connection has no idle timeout");
	assert.equal(good.replies.length, 1);
});

/**
 * Runs the stdio relay of `entry` with its environment changed by `env`. Unless `hangUp` is false, the agent
 * closes its stdin once `input` is written.
 */
async function runRelay(
	entry: { command: string; args: Array<string>; env: Array<{ name: string; value: string }> },
	env: Record<string, string>,
	input: string,
	hangUp = true,
) {
	const child = spawn(entry.command, entry.args, {
		env: { ...process.env, ...Object.fromEntries(entry.env.map((variable) => [variable.name, variable.value])), ...env },
		stdio: ["pipe", "pipe", "pipe"],
	});
	let stdout = "";
	let stderr = "";
	child.stdout.on("data", (chunk) => (stdout += chunk));
	child.stderr.on("data", (chunk) => (stderr += chunk));
	child.stdin.on("error", () => {});
	const exited = once(child, "exit") as Promise<[number | null, NodeJS.Signals | null]>;
	const answered = new Promise<void>((resolve) => child.stdout.on("data", () => stdout.includes("\n") && resolve()));
	const timer = setTimeout(() => child.kill(), 5000);
	child.stdin.write(input);
	// WHY: wait for the reply or the exit itself; a watchdog kill ends this wait too and fails the assertion below.
	if (input) {
		await Promise.race([answered, exited]);
	}
	if (hangUp) {
		child.stdin.end();
	}
	const [code, signal] = await exited;
	clearTimeout(timer);
	assert.equal(signal, null, `the relay was killed by the 5s watchdog; stderr: ${stderr}`);
	return { code, stdout, stderr };
}

void test("the stdio relay exits non-zero with a reason when the server refuses its handshake, and 0 after a normal session or an early hang-up", async () => {
	const server = await startServer();
	const nonce = server.mint("a");
	const entry = server.serverFor("a", "stdio", nonce);
	assert.ok("env" in entry);
	// An agent that waits for its first reply keeps its stdin open.
	const refused = await runRelay(entry, { PI_MCP_TOKEN: "0".repeat(64) }, "", false);
	assert.equal(refused.code, 1);
	assert.match(refused.stderr, /mcp-relay: .*closed the connection without answering/);
	// An agent that closes its side before any reply (no request, or only notifications) closed the connection itself.
	const hungUp = await runRelay(entry, {}, "");
	assert.equal(hungUp.code, 0, hungUp.stderr);
	assert.equal(hungUp.stderr, "", "hanging up is not reported as a refused token");
	const served = await runRelay(entry, {}, line(listTools));
	assert.equal(served.code, 0, served.stderr);
	assert.equal(JSON.parse(served.stdout.trim()).result.tools[0].name, "echo");
});

void test("stdio MCP closes an unauthenticated connection at its handshake deadline even while bytes keep arriving", async () => {
	const server = await startServer([], { helloTimeoutMs: 100 });
	const entry = server.serverFor("a", "stdio", server.mint("a"));
	assert.ok("args" in entry);
	const socket = connect(entry.args[1]!);
	socket.on("error", () => {});
	await once(socket, "connect");
	const closed = new Promise<boolean>((resolve) => socket.once("close", () => resolve(true)));
	socket.write('{"token":"');
	// A byte every 20 ms: an idle timeout of 100 ms would never fire.
	const trickle = setInterval(() => socket.writable && socket.write("x"), 20);
	try {
		const wasClosed = await Promise.race([closed, new Promise<boolean>((resolve) => setTimeout(() => resolve(false), 1000))]);
		assert.equal(wasClosed, true, "the incomplete handshake outlived its deadline");
	} finally {
		clearInterval(trickle);
		socket.destroy();
	}
});
