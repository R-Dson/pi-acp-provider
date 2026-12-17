# Development

This page covers what you need to build and test pi-acp-provider, and where
each part of the code lives. It shows how to run the checks that CI runs, and
how to find the file that implements a behavior from
[How it works](how-it-works.md).

## Prerequisites

You need Node.js 22.19 or newer. Pi requires the same version, and the
`engines` field in `package.json` declares it.

```bash
npm ci
```

There is no build step. Pi loads the TypeScript sources in `src/` directly.

## Checks

Run all three checks before you open a pull request. CI runs them on Node 22,
24, and 26.

```bash
npm run typecheck   # TypeScript in strict mode, no output
npm run lint        # oxlint with the @cloudflare/oxlint-config preset
npm test            # node:test suite
```

## Tests

The tests in `test/` need no real agent and no network. They run the provider
against a scripted fake agent, `test/fake-agent.mjs`, which speaks the ACP v1
wire format. Words in the prompt and `FAKE_*` environment variables tell the
fake agent what to do, for example stream slowly, crash, ask for permission,
demand sign-in, or offer a list of models. The comment at the top of the file
lists every marker.

## Code layout

Each file in `src/` owns one concern:

| File | Responsibility |
|---|---|
| `index.ts` | Extension entry point. Registers the provider, the mirror tool, and the agent slash commands, and wires the session lifecycle. |
| `config.ts` | Settings, environment variables, defaults, and agent presets. |
| `acp.ts` | ACP v1 and JSON-RPC wire types, and the parsers that narrow them. |
| `acp-client.ts` | The agent process: spawning, the NDJSON transport, sessions, sign-in, and cancellation. |
| `provider.ts` | The Pi provider. Opens sessions, builds prompts, and dispatches conversation turns and summaries. |
| `models.ts` | Model discovery, model ids, context windows, and model and thinking-level selection. |
| `live-turn.ts` | One ACP turn that spans several Pi messages, and the translation of its updates into Pi events. |
| `message-writer.ts` | Writes the Pi assistant message, its usage, and how the turn ends. |
| `session-sync.ts` | What each ACP session has seen, the check for diverged history, pending queued messages, and prompt building. |
| `transcript.ts` | Converts Pi messages to ACP prompt blocks and to history transcripts, and reads the session's working directory from the system prompt. |
| `mcp-server.ts` | Pi's MCP server, over HTTP and over a unix socket. |
| `mcp-relay.mjs` | The stdio process an agent starts to reach the MCP server. |
| `pi-tool-bridge.ts` | Turns the agent's MCP calls into Pi tool calls, with per-session access and permission checks. |
| `native-tools.ts` | The `acp_tool` mirror tool that shows agent tool calls as Pi tool rows. |
| `redact.ts` | Redacts credentials from tool titles and saved inputs. |

Most files open with a comment that says what the file is for. Comments in
the code mark non-obvious decisions with `WHY:` and `WARN:`.
