/**
 * Pi extension entry point: registers the `acp` provider.
 *
 * Every agent configured under `acp.agents` in Pi's `settings.json` becomes a
 * model, selected with `/model acp/<agent id>`. Each agent process is
 * spawned lazily on its first prompt, kept alive across prompts, and killed on
 * session shutdown so no orphans remain.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Api, Model } from "@earendil-works/pi-ai";
import { getAgentDir, type ExtensionAPI, type ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { autoReject, isRecord } from "./acp.ts";
import { loadSettings, resolveConfig } from "./config.ts";
import { ACP_TOOL_NAME, createAcpToolDefinition } from "./native-tools.ts";
import { ACP_PROVIDER_ID, createAcpProvider, type PermissionPolicy } from "./provider.ts";

type PermissionUi = Pick<ExtensionUIContext, "select">;

/** Asks the user via a select dialog; denies when no dialog-capable UI exists. */
function interactivePolicy(getUi: () => PermissionUi | undefined): PermissionPolicy {
	return async (request, { agent, signal }) => {
		const ui = getUi();
		if (!ui) return autoReject(request);
		const chosen = await ui.select(
			`${agent.name} permission: ${request.title}`,
			request.options.map((option) => option.name),
			signal ? { signal } : undefined,
		);
		const option = request.options.find((candidate) => candidate.name === chosen);
		return option ? { outcome: "selected", optionId: option.optionId } : { outcome: "cancelled" };
	};
}

/**
 * The `acp` catalogue Pi persisted in `models-store.json`; none when the file is missing or malformed.
 * WHY: Pi hands this catalogue over only through a model refresh, and at startup an unawaited
 * registration refresh can supersede the awaited one, so print mode, `--list-models` and routers
 * resolving models would otherwise see just the default `acp/<agent id>` models.
 */
export function loadStoredModels(path: string): Model<Api>[] | undefined {
	let json: unknown;
	try {
		json = JSON.parse(readFileSync(path, "utf8"));
	} catch {
		return undefined;
	}
	const entry = isRecord(json) ? json[ACP_PROVIDER_ID] : undefined;
	if (!isRecord(entry) || !Array.isArray(entry.models)) return undefined;
	return entry.models.filter(isStoredModel);
}

/** WHY: Pi reads these fields of a registered model before any refresh can fix the list, so an entry missing one is skipped. */
function isStoredModel(model: unknown): model is Model<Api> {
	if (!isRecord(model)) return false;
	const strings = ["id", "name", "api", "baseUrl"].every((key) => typeof model[key] === "string");
	const numbers = ["contextWindow", "maxTokens"].every((key) => typeof model[key] === "number" && Number.isFinite(model[key]));
	const cost = model.cost;
	const costs = isRecord(cost) && ["input", "output", "cacheRead", "cacheWrite"].every((key) => typeof cost[key] === "number");
	const input = Array.isArray(model.input) && model.input.every((kind) => kind === "text" || kind === "image");
	const levels = model.thinkingLevelMap === undefined || isRecord(model.thinkingLevelMap);
	return strings && numbers && costs && input && levels && model.provider === ACP_PROVIDER_ID && typeof model.reasoning === "boolean";
}

export default function acpExtension(pi: ExtensionAPI): void {
	const settingsPath = join(getAgentDir(), "settings.json");
	const config = resolveConfig({ settings: loadSettings(settingsPath), env: process.env });
	const log = config.debug ? (message: string) => process.stderr.write(`[acp] ${message}\n`) : undefined;

	let ui: PermissionUi | undefined;
	const handle = createAcpProvider({
		config,
		log,
		storedModels: loadStoredModels(join(getAgentDir(), "models-store.json")),
		...(config.autoApproveTools ? {} : { permissionPolicy: interactivePolicy(() => ui) }),
		// Without the active mirror tool, Pi would answer the tool calls with "not found".
		nativeTools: () => config.nativeTools && pi.getActiveTools().includes(ACP_TOOL_NAME),
	});
	pi.registerProvider(handle.provider);
	if (config.nativeTools) pi.registerTool(createAcpToolDefinition(handle.awaitTool));

	// `/<agent id> <command>` runs a slash command the agent advertised
	// (e.g. Copilot's `/context`) by sending it to the agent as the prompt.
	for (const agent of config.agents) {
		pi.registerCommand(agent.id, {
			description: `Run a ${agent.name} slash command`,
			getArgumentCompletions: async (prefix) => {
				const items = (await handle.commands(agent.id))
					.filter((command) => command.name.startsWith(prefix.trim()))
					.map((command) => ({
						value: command.name,
						label: command.name,
						description: [command.description, command.hint && `(${command.hint})`].filter(Boolean).join(" "),
					}));
				return items.length > 0 ? items : null;
			},
			handler: async (args, ctx) => {
				if (!args.trim()) {
					const commands = await handle.commands(agent.id);
					const list = commands.map((command) => `/${agent.id} ${command.name}  ${command.description}`).join("\n");
					ctx.ui.notify(list || `${agent.name} has not advertised any commands yet.`, "info");
					return;
				}
				// Commands go to the agent, so make sure one of its models is active.
				const current = ctx.model;
				const onAgent = current?.provider === ACP_PROVIDER_ID && handle.agentFor(current.id) === agent.id;
				if (!onAgent) {
					const model = handle.provider.getModels().find((candidate) => candidate.id === agent.id);
					if (!model || !(await pi.setModel(model))) {
						ctx.ui.notify(`Could not switch to ${agent.name}.`, "error");
						return;
					}
				}
				pi.sendUserMessage(`/${args.trim()}`);
			},
		});
	}

	pi.on("session_start", (event, ctx) => {
		// A new Pi session (`/new`, `/resume`, `/fork`) gets new ACP sessions.
		handle.resetSession(ctx.cwd);
		ui = ctx.hasUI ? ctx.ui : undefined;
		if (event.reason === "startup" && config.agents.length === 0 && ctx.hasUI) {
			ctx.ui.notify(`ACP provider: no agents configured. Add "acp.agents" to ${settingsPath}.`, "warning");
		}
	});
	pi.on("session_shutdown", () => {
		ui = undefined;
		handle.dispose();
	});
}
