#!/usr/bin/env node
/**
 * stdio MCP server process for ACP agents: pipes stdin and stdout to Pi's
 * MCP socket. The agent spawns it from the `session/new` entry; the socket
 * path is argv[2], and PI_MCP_TOKEN / PI_MCP_AGENT / PI_MCP_SESSION
 * authenticate the connection and route it to one agent's ACP session. Exits when either side closes.
 */

import { connect } from "node:net";

const socketPath = process.argv[2];
const token = process.env.PI_MCP_TOKEN;
const agent = process.env.PI_MCP_AGENT;
const session = process.env.PI_MCP_SESSION;
if (!socketPath || !token || !agent || !session) {
	process.stderr.write("mcp-relay: missing socket path, PI_MCP_TOKEN, PI_MCP_AGENT or PI_MCP_SESSION\n");
	process.exit(2);
}

let answered = false;
const socket = connect(socketPath, () => {
	socket.write(`${JSON.stringify({ token, agent, session })}\n`);
	process.stdin.pipe(socket);
	socket.pipe(process.stdout);
});
socket.once("data", () => (answered = true));
socket.on("error", (error) => {
	process.stderr.write(`mcp-relay: ${error.message}\n`);
	process.exit(1);
});
socket.on("close", () => {
	// WHY: the server closes a connection whose handshake it refused without a word; an agent that sees a
	// clean exit would report nothing.
	if (!answered) {
		process.stderr.write("mcp-relay: Pi's MCP server closed the connection without answering; the session's token was refused or the session ended\n");
		process.exitCode = 1;
	}
	// WHY: not process.exit, so stdout can still drain the last reply.
	process.stdin.unpipe(socket);
	process.stdin.destroy();
});
process.stdin.on("end", () => socket.end());
process.stdin.on("error", () => socket.end());
process.stdout.on("error", () => socket.destroy());
