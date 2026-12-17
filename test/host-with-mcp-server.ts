/**
 * A host process that has started Pi's MCP server and has nothing else to do, as Pi Web's daemon has
 * once its shutdown ran. It must exit by itself, without disposing the server. The test that runs it is
 * in `mcp-server.test.ts`.
 */
import { PiMcpServer } from "../src/mcp-server.ts";

const server = new PiMcpServer({ tools: () => [], call: async () => ({ content: [] }) });
await server.start();
