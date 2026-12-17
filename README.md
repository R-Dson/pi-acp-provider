# pi-acp-provider

A [Pi](https://github.com/earendil-works/pi) extension that runs any
[Agent Client Protocol](https://agentclientprotocol.com) (ACP) agent as a Pi
model, whether that is GitHub Copilot CLI, Gemini CLI, Claude Code, Codex, or
any other command that speaks ACP over stdio.

The agent does the work. It plans, edits files, runs commands, and streams its
progress back to Pi, the same way Zed uses ACP agents. Pi's own features keep
working. It offers the agent its tools over MCP and runs them itself, with its
own approvals. It sends the agent its system prompt, with its context files,
skills, and extension sections. Its message queue and session history work as
usual.

## Install

```bash
pi install npm:pi-acp-provider
```

To install from git, run `pi install git:github.com/R-Dson/pi-acp-provider`.
To try the extension for one session without installing it, run
`pi -e npm:pi-acp-provider`.

## Configure

Add your agents under `acp.agents` in `settings.json` in Pi's agent directory,
`~/.pi/agent/` by default or `$PI_CODING_AGENT_DIR/` when you set it:

```json
{
  "acp": {
    "agents": {
      "copilot": { "command": "copilot", "args": ["--acp"] },
      "gemini": { "command": "gemini", "args": ["--experimental-acp"] }
    }
  }
}
```

Start Pi, run `/model acp/copilot`, and type a prompt.

Each key under `agents` becomes a model named `acp/<key>`. Its agent runs in
the session's working directory. The flags above are only examples, so check
the documentation of your agent for the flag that starts its ACP mode. Until
you add an agent, Pi shows a warning at startup and the provider has no models.

### Agent options

| Option | Default | Description |
|---|---|---|
| `command` | required | Executable to run. |
| `args` | `[]` | Arguments to pass, such as the agent's ACP flag. |
| `name` | the key | Name shown in the model picker and in messages. |
| `env` | none | Extra environment variables for the agent process. |
| `authMethod` | none | Method id for the ACP `authenticate` call, used when the agent requires sign-in. |
| `piTools` | `both` | Which tools the agent gets. `both` gives it its own tools and Pi's tools. `off` gives it only its own tools. `pi` gives it only Pi's tools, as far as the provider can reach. See the note under this table. |
| `mcpTransport` | `stdio` | How the agent reaches Pi's tools, over `stdio` or `http`. `http` falls back to `stdio` for an agent that does not support it. |
| `systemPrompt` | `prompt` | `prompt` puts Pi's system prompt in front of the first prompt of a session. `session` sends it when the session starts, for an agent that supports that, and falls back to `prompt` otherwise. `off` sends nothing. |
| `sessionMeta` | none | Extra `_meta` to send with `session/new`, for options specific to the agent. |
| `ownToolsOffMeta` | none | The `_meta` that turns the agent's own tools off. |

With `piTools` set to `pi`, the agent's own tools are switched off with
`ownToolsOffMeta` when it has one, and the provider rejects every other
permission request. A built-in tool that the agent runs without asking is not
stopped. For those, the provider sets `PI_ACP_PI_TOOLS_ONLY=1` in the agent's
environment, and `0` in the other modes, so that a hook in the agent's own
config can deny them. [Permissions](docs/how-it-works.md#permissions) has the
details.

### Global options

| Option | Environment variable | Default | Description |
|---|---|---|---|
| `autoApproveTools` | `ACP_AUTO_APPROVE` | `true` | With `false`, Pi asks you before each agent tool call that needs permission. In print and JSON mode it cannot ask, so the call is denied. |
| `nativeTools` | `ACP_NATIVE_TOOLS` | `true` | Show the agent's tool calls as Pi tool rows. With `false`, they appear as lines in the reply. |
| `handshakeTimeoutMs` | none | `30000` | Milliseconds to wait for the agent to start, open a session, or change its model or thinking level. |
| none | `ACP_DEBUG` | off | `1` prints the protocol traffic to stderr. |

### Presets

Two agents support more than these defaults, so their commands start from a
preset. Anything you set for the agent wins. `env`, `sessionMeta`, and
`ownToolsOffMeta` are merged key by key.

| Command | Preset |
|---|---|
| `claude-agent-acp` | Claude Code works with Pi's tools only, reached over `http`, and gets the system prompt on `session`. It starts with `tools: []` and `strictMcpConfig` in `_meta.claudeCode.options`, so it has no built-in tools and ignores the MCP servers in its own config. Pi's MCP server is pre-approved there with `allowedTools: ["mcp__pi"]`. `ENABLE_CLAUDEAI_MCP_SERVERS=0` switches off claude.ai connectors. `DISABLE_AUTO_COMPACT=1` leaves compaction to Pi and also stops the adapter's idle compaction. |
| `codex-acp` | Pi's tools are reached over `http`, and the system prompt goes with `session`. Codex keeps its own tools next to Pi's. |

The provider checks what the agent advertises. When a preset uses something
the agent does not offer, the provider falls back to the defaults.

## Models and thinking levels

Each agent appears as `acp/<key>`, which runs the agent's default model. Pi
also lists the models the agent offers, as `acp/<key>/<model id>`, for example
`acp/copilot/gpt-5`. Pi reads the list when it starts and whenever you open
`/model`, and saves it for offline use.

If the agent offers a thinking-level setting, Pi's thinking level applies to
it, and levels the agent does not offer are hidden. You change the level with
`shift+tab` or `--thinking`.

[How it works](docs/how-it-works.md#models-and-thinking-levels) explains how
the list is read and where a model's context window comes from.

## Agent slash commands

Each agent also gets a Pi command named after its key. `/<key> <command>` runs
a slash command that the agent advertises over ACP, for example
`/copilot context` or `/copilot session info`. Pi completes the command names
and arguments from the agent's list, and `/<key>` on its own lists the
commands. If another model is active, Pi first switches to the agent. It then
sends `/<command>` to the agent as the prompt, which is how ACP agents expect
commands.

## Known limitations

These are the ones you are most likely to run into:

- Pi Web is limited. Pi Web never tells the provider which workspace a
  session uses, so the provider takes it from the working directory in Pi's
  system prompt. A request without it is refused: a turn under a forced
  system prompt, which names none, and every summary
  ([#8](https://github.com/R-Dson/pi-acp-provider/issues/8)). Pi Web titles
  a session with such a request, so a session there is titled with the first
  words of its first message. Tool calls show as text, and a permission
  prompt is rejected unless `autoApproveTools` is on.
- When an agent has missed part of the conversation, it receives that part as
  plain text. Thinking, images, and full tool outputs are left out or cut.
- Claude Code and Codex are not told when Pi's tools change. Run `/new` after
  you change which tools Pi has, for example by adding an extension.
- With `autoApproveTools: false`, you can be asked twice about one call to a
  Pi tool.
- With `piTools: "pi"` and no `ownToolsOffMeta`, the agent's built-in tools
  stay on. The provider rejects the ones that ask for permission. A tool that
  runs without asking is not stopped, unless a hook in the agent's own config
  reads `PI_ACP_PI_TOOLS_ONLY` and denies it.

[How it works](docs/how-it-works.md#known-limitations) has the full list with
the reasons.

## Development

You need Node.js 22.19 or newer, which Pi also requires. CI runs the checks on
Node 22, 24, and 26.

```bash
npm ci
npm run typecheck   # TypeScript in strict mode, no output
npm run lint        # oxlint
npm test            # node:test suite
```

## Documentation

Two pages cover the rest:

- [How it works](docs/how-it-works.md) follows a prompt from Pi to the agent
  and back, and covers agent processes, sessions, Pi's tools, queued messages,
  permissions, sign-in, and aborts.
- [Development](docs/development.md) covers the test setup and the code layout.
