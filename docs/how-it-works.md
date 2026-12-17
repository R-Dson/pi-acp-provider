# How it works

This page follows a prompt from Pi to the ACP agent and back. It explains how
the provider manages agent processes, models, sessions, Pi's tools, queued
messages, permissions, sign-in, and aborts, and it lists every known
limitation. Read it to learn what happens when you press Enter, and where each
message in the transcript comes from.

The settings named here are described in the [README](../README.md).

## The path of a prompt

The agent runs the loop. Pi sends each prompt to the provider, which passes it
to the agent and translates what streams back.

```text
+----------------------------------------------------------+
| Pi                                                       |
| Tools, system prompt, message queue, session history     |
+-----------------------------+----------------------------+
                              | prompt in, streamed events out
+-----------------------------v----------------------------+
| pi-acp-provider                                           |
| Agent processes, ACP sessions, models, tool rows         |
+-----------------------------+----------------------------+
                              | JSON-RPC over stdin and stdout
+-----------------------------v----------------------------+
| ACP agent                                                 |
| Plans and runs its own tools                              |
+-----------------------------+----------------------------+
                              | MCP tools/call
+-----------------------------v----------------------------+
| Pi's tools, run by Pi with its own approvals             |
+----------------------------------------------------------+
```

Each prompt goes through these steps:

1. Pi calls the provider with the conversation and the selected model,
   `acp/<agent>` or `acp/<agent>/<model id>`.
2. The provider starts the agent process if it is not running, opens an ACP
   session for this Pi session if there is none, and switches the session to
   the model and thinking level you selected.
3. It builds a prompt from what the agent has not seen yet. That is the new
   user messages, any messages queued while the agent was busy, a transcript
   of any history the session missed, and Pi's system prompt the first time.
4. The agent streams updates, and the provider turns them into Pi events.
   `agent_thought_chunk` becomes thinking blocks, `agent_message_chunk`
   becomes text, and `tool_call` and `tool_call_update` become tool rows.
5. When the agent calls a Pi tool, Pi runs it and returns the result to the
   agent. The ACP turn then continues.
6. When the agent ends the turn, the provider records the token usage on the
   last message.

The provider also reads `usage_update` for the context window,
`config_option_update` for the session's model and thinking level, and
`available_commands_update` for the agent's slash commands. It ignores plans
and mode changes. An unexpected error inside the provider ends the message
with an error instead of leaving the stream open.

## Agent processes

Pi starts an agent process the first time it needs one. That is usually model
discovery at startup. Otherwise it is the first prompt sent to the agent. One
process serves every Pi session that uses the agent, and it stays alive
between prompts.

Each ACP session works in the directory of its Pi session. A host that runs
`session_start` names it in `ctx.cwd`. Pi Web does not run `session_start`
for the provider it shares between its sessions, so there the provider reads
the directory from the `cwd` section of the system prompt Pi sends with each
request. Pi builds that section from the session's working directory, on
every request and whatever the prompt says otherwise. The provider accepts it
only in the shape Pi renders it and only as an absolute path to an existing
directory. A request with no usable section is refused, see
[Known limitations](#known-limitations).

A new Pi session, after `/new`, `/resume`, or `/fork`, gets new ACP sessions.
When the Pi session shuts down, on `/new`, `/resume`, a reload, or quit, the
provider kills the agent processes. Each process runs in its own process
group everywhere except Windows, so the tool subprocesses it started die with
it. If Pi exits or is interrupted without a shutdown, handlers the provider
installed stop the agents.

A crashed agent is restarted with a fresh session on the next prompt. A
request that was still being prepared when the agent exited fails instead,
with a request to send the message again.

The provider accepts ACP version 1 only. It closes the connection with an
error if the agent sends a line longer than 64 MiB, so a faulty agent cannot
exhaust the host's memory.

## Models and thinking levels

Each agent is listed as `acp/<agent>`, which uses the agent's default model.
The models the agent offers are listed as `acp/<agent>/<model id>`. Selecting
one makes the provider switch the ACP session to that model before it sends
the prompt.

Pi asks for the model list when it starts and whenever you open `/model`. The
provider then starts each agent, opens a session reserved for discovery, and
reads the models it offers. It supports both the ACP `configOptions` model
selector and the older `models` and `session/set_model` API. Pi saves the
list, so `pi -p` and offline startups use the last one found.

Discovery never signs in. A configured `authMethod` is first used when you
send a prompt.

Some agents offer a reasoning setting, such as `thought_level`. The provider
maps Pi's thinking levels onto the agent's values by name and hides the levels
the agent does not offer. Levels can differ per model, so discovery switches
to each model to read them. It probes at most 12 models per refresh. The
others get the default model's levels.

Agents sometimes rename a model between releases by adding or removing a
provider prefix. A saved model id still matches when the only difference is a
whole leading segment, so `m`, `vendor/m`, and `proxy/vendor/m` refer to the
same model. A different prefix, such as `a/m` where `b/m` was saved, does not
match.

Every model starts with a context window of 128K. When the agent reports its
real window, the `size` field of a `usage_update`, during a turn, the provider
publishes that value for the model that ran the turn at the next model list
refresh. Pi saves it with the list. You can also set the window yourself in
`~/.pi/agent/models.json`, which Pi applies on top of the provider's list:

```json
{
  "providers": {
    "acp": {
      "modelOverrides": {
        "claude": { "contextWindow": 1000000 }
      }
    }
  }
}
```

This entry sets the context window of `acp/claude` to one million tokens.

## Sessions and history

Each Pi session gets one ACP session per agent. The agent keeps the
conversation on its side, so each prompt carries only what that session has
not seen yet:

- the new user messages, with their images when the agent accepts images;
- messages you queued while the agent was working, see
  [Queued messages](#queued-messages);
- a transcript of the part of Pi's history that the session missed, when there
  is one.

A session misses history when you resume or fork a Pi session, switch from
another model, or move to another branch of the conversation.

The provider abandons the ACP session and opens a new one, seeded with a
transcript, in these cases:

- Pi's history no longer holds the session's latest reply, including an
  aborted one. Tree navigation and forking do this, even a fork to an earlier
  point that keeps an earlier reply.
- A message the session received is missing from a later request. The
  provider only counts such a message once a later request still holds it,
  because Pi does not say which messages it saved and which an extension
  added for one request only.
- The first message of the history changed, which compaction does.
- The session was opened without Pi's tools because Pi's tool server was not
  running, see [Pi's tools](#pis-tools).
- You aborted a prompt and the agent took more than 5 seconds to confirm it,
  see [Abort](#abort).
- The Pi session's working directory changed, when the provider reads it from
  the system prompt.

Pi sessions that stream at the same time in one Pi process, for example a side
conversation started by an extension, get separate ACP sessions on the same
agent process, each with its own access to Pi's tools. Neither cancels the
other's turn. A new prompt for the same agent in the same Pi session does
replace the running turn.

### What a transcript contains

A transcript is plain text, oldest first. It leaves out thinking, images, and
empty replies, and it cuts each tool result to 2,000 characters.

A transcript holds at most 120,000 characters. When the history is longer,
the oldest messages are left out and a note says how many. When the newest
message alone is too long, it is kept and cut instead, with a note that says
how much was left out.

The provider tells messages apart by role, timestamp, and a SHA-256 digest of
their content. Two messages with the same timestamp and length but different
content stay distinct. If an edit removes a message before a later request
repeats it, the provider does not notice.

## Pi's tools

With `piTools` set to `both` or `pi`, the provider offers the agent Pi's
current tools over MCP, as a server named `pi`. Claude Code shows them as
`mcp__pi__<tool>`. A tool without an object schema is not offered.

The agent reaches the server over stdio or HTTP, as set by `mcpTransport`.
Every ACP agent supports stdio. There the agent starts a small relay process
that connects to a socket in a private temp directory, or a named pipe on
Windows. HTTP listens on 127.0.0.1 only. Neither listener keeps Pi's process
alive, so a host that ends without a session shutdown, as Pi Web's session
daemon does, still exits.

### How a call runs

When the agent calls a Pi tool, the provider ends the current Pi message with
a real tool call. Pi runs the tool with its own approvals, hooks, and display,
and the result answers the agent's waiting MCP request. The ACP turn then
continues, so one ACP turn can span several Pi messages.

Pi only accepts a call while the agent's turn is running in that session. When
the session ends, the server revokes its access. It cancels the session's
running calls, closes its relay connections, and refuses later calls.

Over HTTP, `initialize` returns an `Mcp-Session-Id`. A cancellation that the
agent sends in a later POST of that MCP session reaches its call. A `DELETE`
cancels the session's calls and ends it.

When Pi's tools change, for example because an extension adds one, the agent
reads the new list on its next `tools/list`. stdio connections are also
notified with `notifications/tools/list_changed`. HTTP connections are not,
see [Known limitations](#known-limitations).

The provider approves the agent's permission request for a Pi tool without
asking you, because Pi applies its own approval when it runs the tool. It does
so only when the request is clearly such a call. It must come from the session
of the running turn and name a tool call the agent reported and has not
finished. Every structured tool name on the request and on the call's reports
must name the same tool that Pi serves, such as `mcp__pi__read`. The
structured names are the ACP `name` field and Claude Code's
`_meta.claudeCode.toolName`. The provider never uses titles for this decision.
Every other request goes to the normal policy, or is rejected with
`piTools: "pi"`, see [Permissions](#permissions).

### Tool schemas

Some agents reject a tool whose schema starts with `anyOf`, `oneOf`, or
`allOf`. The provider flattens such a schema into one object schema and adds a
note about the constraint to the tool's description. The flattening is lossy.
Nested combinators stay as they are, and constraints defined per branch, such
as `additionalProperties` or `enum`, can be lost. Pi still validates every
call against the original schema.

### When the tool server fails to start

An agent with `piTools: "pi"`, such as the `claude-agent-acp` preset, ends the
turn with an error that names Pi's tool server. It does not fall back to its
built-in tools. An agent with `piTools: "both"` continues without Pi's tools.
The next turn tries to start the server again. A session that was opened
without Pi's tools is then replaced by a new one that has them, which first
receives the conversation so far as a transcript.

### Access control

Each ACP session gets its own random nonce and its own token. The nonce
travels in the HTTP path, or in the `PI_MCP_SESSION` environment variable for
the stdio relay. The token is an HMAC of the agent id and the nonce, under a
key that the server holds only in memory, and tokens are compared in constant
time. A token therefore works only for the agent and session it was issued
for. Over HTTP, an unknown token gets a 401 and a revoked session gets a 403.

The server also limits what it accepts. It allows at most 256 connections. An
HTTP request body and a relay request line may be at most 8 MiB, and the
relay's handshake line at most 4 KiB. Past a limit over HTTP, the server
answers 413 and closes the connection without reading the rest. A relay
connection that exceeds its limit is closed before the line is parsed.

## How tool calls are shown

By default, with `nativeTools: true`, each tool call the agent runs itself
appears as a Pi tool row. Pi only draws rows for tool calls in an assistant
message, so the provider ends the Pi message at each call with a `toolCall`
block for a mirror tool named `acp_tool`. The row waits for the agent's final
report and shows its output or file diffs. Pi then calls the provider again,
which continues the same ACP turn. The mirror tool is hidden, so no model is
offered it.

The row shows the tool's kind, title, and locations when the agent reports
them. Its result shows file diffs in Pi's diff view, text output that updates
while the tool runs, and failures. Expanded, the row shows the redacted input,
when it was kept, and the full output up to 64,000 characters.

If the agent calls a Pi tool while Pi waits on a row, the row ends with the
output so far and says the call was still running. Pi has to return from the
row before it can run the agent's call.

When the mirror tool is not active, for example with a `--tools` allowlist, or
with `nativeTools: false`, tool calls appear as lines in the reply instead:

```text
⚙️ Executing [grep for secrets]...
✓ grep for secrets: 3 matches
```

A failed call shows `✗`. Only text and file diffs are shown. Images and other
resources render nothing.

### Redaction

The title and input of each call are saved in Pi's session file, so the
provider replaces credential-looking values with `[redacted]` before it saves
or shows them. This covers the whole value of `Authorization`, `Cookie`, and
API-key headers, bearer tokens, `token=` and `api_key=` pairs including quoted
values that span lines, URL passwords, and fields with secret-looking names
such as `GITHUB_TOKEN`. A quoted value is redacted to its closing quote, or to
the end of the text when the closing quote never comes. Inline titles are
redacted the same way.

Titles are cut to 4,000 characters before redaction. A URL password that the
cut separates from its `@` is redacted as well. Inputs over 4,000 characters
are not kept. Tool output is never redacted.

## Queued messages

A message you send while the agent is working is queued in Pi. The provider
delivers it without cancelling the running turn, by the first of these routes
that is available:

1. `_session/steering`, when the agent advertises it. Claude Code and Codex
   do.
2. The result of the Pi tool the agent is waiting for. The message is appended
   to that result, with images as MCP image items.
3. The next prompt, once the running turn ends.

A queued message counts as delivered once the agent accepts the prompt or
steering request that carries it. A message appended to a tool result counts
as delivered at once. A steering request also waits no longer than
`handshakeTimeoutMs`, 30 seconds by default.

If the turn ends early, by `max_tokens`, an abort, an error, or a replaced
session, or if the agent rejects the prompt, the message is sent with the next
prompt instead, as a user message after a one-line note that says it arrives
late. It never becomes part of a `<conversation-history>` transcript. The
provider drops a message the agent rejects twice and says so in the error. A
message that is no longer on Pi's active branch, after a fork or tree
navigation, is not sent.

The same rule covers the rest of a prompt. A prompt the agent rejected, or one
that an `onPayload` hook failed on, is sent again in full with the next
request. Pi may keep the failed reply in its history. The provider still
sends its user messages again as requests.

Content that an `onPayload` hook removed or rewrote counts as not sent, so it
goes with the next prompt too. A user message then goes as a late message,
like a queued one, and a removed `<conversation-history>` transcript goes as
a transcript again. When a hook rebuilds blocks and two of them are identical,
the provider cannot tell which one was sent, so neither counts as sent.

## The system prompt

The `systemPrompt` option decides where the agent gets Pi's system prompt.

- `prompt`, the default, puts it in front of the first prompt of each ACP
  session, inside a `<system-instructions>` tag.
- `session` sends it with `session/new` when the agent advertises support for
  that. Otherwise it falls back to `prompt`.
- `off` sends nothing, so the agent uses only its own instructions.

When Pi's system prompt changes, the provider sends the new version with the
next prompt and tells the agent that it replaces the earlier one.

## Permissions

When the agent wants to run one of its own tools that needs permission, it
sends a `session/request_permission` request to Pi.

By default the provider answers `allow_once`, or `allow_always` when the
request offers no `allow_once`. Nothing asks you.

With `autoApproveTools: false`, Pi opens a select dialog that names the agent
and the tool call. In print and JSON mode, where Pi cannot open a dialog, the
request is denied. A request for a Pi tool skips the dialog, because Pi asks
you itself when it runs the tool, see [Pi's tools](#pis-tools).

With `piTools: "pi"`, the provider rejects every permission request that is
not a verified call of a Pi tool, whatever `autoApproveTools` says. It answers
`reject_once`, or `reject_always` when the request offers no `reject_once`.
That covers an agent without `ownToolsOffMeta`, whose own tools are still
switched on, and any built-in tool that still asks. A request for a Pi tool
that the provider cannot verify is rejected as well, so an agent that asks
before it reports the tool call cannot use a Pi tool that prompts.

The rejection only reaches a tool that asks. A built-in tool the agent runs
without asking, such as a read-only file tool, is not stopped. For those, the
provider sets `PI_ACP_PI_TOOLS_ONLY=1` in the agent's environment, and `0` in
the other modes. A setting under the agent's `env` overrides the value. A hook
in the agent's own config can read it and deny its built-in tools when it is
`1`, so the same hook leaves the agent's standalone sessions alone.

An aborted turn answers every open permission request with `cancelled`.
Summary requests never get a permission, see [Summaries](#summaries).

## Sign-in

Each agent manages its own credentials, so the provider registers no API key
and `/model` never asks for one.

When an agent answers `session/new` with the ACP error `auth_required` (code
-32000), the provider calls `authenticate` with the agent's configured
`authMethod` and retries once. The `authenticate` call has no timeout, because
a method may wait for you to sign in with a browser.

Without an `authMethod`, the turn fails with an error that lists the methods
the agent advertised in `initialize`. Sign in with the agent's own CLI, or set
`authMethod` to one of them.

A command that cannot be found fails with an error that names the agent and
the setting to fix.

## Abort

When you press Ctrl+C, the provider sends `session/cancel` and ends the
message as aborted at once. It answers any open permission request with
`cancelled`.

The next prompt waits up to 5 seconds for the agent to confirm the
cancellation. Until then it drops the cancelled prompt's updates and answers
its permission requests with `cancelled`, so nothing from it can leak into the
next prompt.

If the agent does not confirm in time, the provider abandons the session. It
ends the session, revokes its access to Pi's tools, and sends the next prompt
on a new session. The new session first receives the conversation so far as a
transcript. If this happens twice in a row, or the new session fails to open,
the provider restarts the agent process instead.

## Summaries

Pi compacts a long conversation and writes summaries for branches. It marks
both requests with `cacheRetention: "none"`. The provider runs each of them in
a separate, throwaway agent process, so the live session is not touched.

A summary request carries a system prompt of its own, with no working
directory, and Pi does not pass the session's id with it. So a summary runs
in the workspace of its Pi session only on a host that runs `session_start`.
Elsewhere every summary is refused. Pi reports the failure and, for an
automatic compaction, sends the turn without a summary.

A summary request gets no Pi tools. When the agent has an `ownToolsOffMeta`
setting, the provider sends it too, merged over `sessionMeta`, whatever
`piTools` says, so the summary cannot run the agent's own tools either. An
agent without that setting gets no `_meta` at all on the summary session.
Every permission request from a summary is answered with `reject_once`, or
with `reject_always` when it offers no `reject_once`, without asking you. When
it offers neither, the answer is `cancelled`.

Pi also sends requests that only warm its prompt cache. The provider answers
them without contacting the agent, because ACP agents keep a cache of their
own.

## Token usage

ACP's `usage` field in the `session/prompt` result is unstable, and not every
agent reports it. When the agent does, the provider sums its input, output,
cached-read, and cached-write tokens over the whole ACP turn. It records them
on the turn's last Pi message. A turn that ends in a refusal, a cancel, an
abort, or an error records zeros. Cost is always zero.

If the agent also reports context usage in a `usage_update`, Pi's context
figure comes from that instead. The prompt result sums every model call in the
turn, and each call reads the whole context again, so that sum overstates the
context many times over.

## Stream hooks

Of Pi's stream hooks, the provider honors two. `onPayload` can rewrite the
`session/prompt` payload. `onProviderStreamEvent` receives every raw
`session/update`. `onResponse` only applies to HTTP providers and is never
called.

A hook must not change the payload's `sessionId`. If it does, the request
fails without being sent.

## Known limitations

Where a section has more detail, the item links to it.

- **Pi Web.** Pi Web loads the extension once for all its sessions and never
  runs `session_start` for that provider. The `pi` CLI runs it in
  interactive, print, and RPC mode. Pi Web also cannot tell the provider
  which workspace a request comes from
  ([#8](https://github.com/R-Dson/pi-acp-provider/issues/8)), so the provider
  takes each session's workspace from Pi's system prompt, see
  [Agent processes](#agent-processes). Four things stay limited there, and no
  setting turns the refusal off. With a forced system prompt, the workspace
  is unknown and the turn is refused. Pi Web titles a session with such a
  request, so a session there is titled with the first words of its first
  message. Every summary is refused too, see
  [Summaries](#summaries). The provider has no way to ask you anything, so a
  permission prompt is rejected unless `autoApproveTools` is on, see
  [Permissions](#permissions). Agent tool calls show as text rather than as
  tool rows, see [How tool calls are shown](#how-tool-calls-are-shown).
  Agent processes are never stopped there either, because no session
  shutdown reaches the provider, so each one keeps an ACP session for every
  Pi session it has served.
- **Missed history is plain text.** When an agent has missed part of the
  conversation, that part goes in as a transcript, not as native records, so
  thinking, images, and full tool outputs are left out or cut, see
  [What a transcript contains](#what-a-transcript-contains).
- **Tool changes over HTTP.** The `claude-agent-acp` and `codex-acp` presets
  connect to Pi's tool server over HTTP. The server cannot send the agent a
  notification over that transport, so only stdio connections get
  `notifications/tools/list_changed`. An HTTP agent sees a new or removed tool
  only when it lists the tools again, which it may do once per session. Start
  a new session with `/new` after you change the tools. A call to a tool that
  is no longer served fails with "Pi has no tool named ...".
- **Codex keeps its tools in summaries.** `codex-acp` has no documented ACP
  setting that turns off its built-in tools. Its permission requests are
  rejected during a summary, but a tool it runs without asking is not stopped,
  see [Summaries](#summaries).
- **Two prompts for one Pi tool.** With `autoApproveTools: false`, an agent
  that asks permission for a Pi tool without a structured tool name, or before
  it reports the tool call, gets a second prompt on top of Pi's own approval.
  With `piTools: "pi"`, that request is rejected instead, see
  [Permissions](#permissions).
- **Pi-only mode does not stop a tool that does not ask.** With
  `piTools: "pi"` and no `ownToolsOffMeta`, the provider rejects every
  permission request that is not a verified call of a Pi tool, but a built-in
  tool the agent runs without asking still runs. A hook in the agent's own
  config can read `PI_ACP_PI_TOOLS_ONLY` and deny those, see
  [Permissions](#permissions).
- **Unknown names for Pi's tools.** To decide how to show a call, the provider
  recognizes a call to Pi's tools by its tool name or its title, matched by
  pattern. Claude Code, Codex, Antigravity, and Mistral Vibe were checked. An
  unrecognized call is shown as an extra `acp_tool` row next to Pi's own row
  for the same call. Titles are never used for the permission decision.
- **Context window delay.** A context window the agent reports does not change
  the running Pi session. It applies after the next model list refresh, when
  you open `/model` or start Pi again, and only once the model is selected
  again, see [Models and thinking levels](#models-and-thinking-levels).
- **MCP call timeouts.** An agent may time out a long call to a Pi tool on its
  side, for example while the tool waits for you. Claude Code's limit is
  effectively unbounded. Other agents were not measured.
- **No client file and terminal tools.** The provider does not offer the ACP
  client capabilities `fs` and `terminal`. Agents use their own file and
  terminal tools, or Pi's tools over MCP. Any other request from the agent to
  the client gets method-not-found.
