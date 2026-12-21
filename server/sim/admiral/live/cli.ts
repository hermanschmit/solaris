#!/usr/bin/env node
// CLI entry point for the Live Human-in-the-Loop Diplomatic Admiral daemon.
//
// Example (Docker read-only advisor):
//   SOLARIS_API=http://localhost:3000 SOLARIS_EMAIL=alpha@test.local SOLARIS_PASSWORD=secret \
//     npx tsx sim/admiral/live/cli.ts --game <gameId> --mode advisor --state data/live_alpha.db
//
// Example (Autonomous with checkpoint & 150cr cash reserve):
//   SOLARIS_API=http://localhost:3000 SOLARIS_EMAIL=alpha@test.local SOLARIS_PASSWORD=secret \
//     npx tsx sim/admiral/live/cli.ts --game <gameId> --mode autonomous \
//       --checkpoint data/admiral3/ema_490.pt --cash-reserve 150 --rps 2 --state data/live_alpha.db

import path from "path";
import readline from "readline";
import { formatLiveAction } from "./commandRecorder";
import { LiveAdmiralDaemon, parseExecutorConfigJson } from "./daemon";
import { parseStringList } from "./notesParser";
import {
    LiveAction,
    LiveDaemonConfig,
    NeutralBorderPosture,
    OperatingMode,
} from "./types";

function parseArgs(argv: string[]) {
    const out: Record<string, string | boolean> = {};
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (!arg.startsWith("--")) continue;
        const key = arg.slice(2);
        const next = argv[i + 1];
        if (!next || next.startsWith("--")) {
            out[key] = true;
        } else {
            out[key] = next;
            i++;
        }
    }
    return out;
}

async function promptApproval(
    actions: LiveAction[],
    tick: number,
): Promise<boolean> {
    console.log(`\n[Tick ${tick}] Proposed ${actions.length} LiveAction(s):`);
    actions.forEach((a, idx) => {
        console.log(`  ${idx + 1}. ${formatLiveAction(a, tick)}`);
    });
    const rl = readline.createInterface({
        input: process.stdin,
        output: process.stdout,
    });
    return new Promise((resolve) => {
        rl.question("Approve and dispatch batch? [y/N]: ", (ans) => {
            rl.close();
            resolve(ans.trim().toLowerCase() === "y");
        });
    });
}

async function main() {
    const args = parseArgs(process.argv.slice(2));
    if (args.help || !args.game) {
        console.log(
            [
                "Usage: npx tsx sim/admiral/live/cli.ts --game <gameId> [options]",
                "",
                "Options:",
                "  --game <id>                 Solaris game ID (required)",
                "  --api <url>                 API base URL (default: $SOLARIS_API or https://api.solaris.games)",
                "  --mode <mode>               paused | advisor | approval | autonomous | override (default: advisor)",
                "  --auto-ready                Auto-ready turns in turn-based games (autonomous/override only)",
                "  --checkpoint <path>         Model A AdmiralNet checkpoint (.pt); uses iter-0 priors if omitted",
                "  --checkpoint-b <path>       Optional Model B AdmiralNet checkpoint (.pt) for head mixing",
                "  --head-mix <spec>           5-gene head-mix spec S-B-K-M-F (e.g. 'A-B-B-B-AB', default: A-A-A-A-AB)",
                "  --executor-config <path|json> TacticalExecutorConfig JSON file (hot-reloaded per tick) or inline JSON",
                "  --debug-trace <path>        Append per-cycle JSONL belief + offense debug trace (for renderBeliefMap.ts)",
                "  --state <path>              SQLite (.db) or JSON (.json) persistence file",
                "  --cash-reserve <n>          Cycle-anchored credit reserve for manual GUI trades (refilled on Tick 1; default: 100)",
                "  --cash-floor <n>            Optional hard credit floor kept even across Tick 19 Economy (default: 0)",
                "  --specialist-reserve <n>    Protected specialist tokens for human/battle-swing use (default: 0)",
                "  --neutral-border <m>        defend | open (default: defend)",
                "  --attack <list>             Comma-separated covert targets (e.g. 'Alias' or '(Alias, 120)')",
                "  --expect-tech <list>        Comma-separated incoming promised techs to skip researching",
                "  --rps <n>                   Max requests/second (default: 3; use 2 for Two-Hybrid Docker)",
                "  --grace-ticks <n>           Idle grace ticks for human-created carriers (default: 2)",
                "  --search                    Enable 1-cycle fog-legal lookahead at cycle start",
                "  --search-plans <n>          Number of candidate plans for --search (default: 8)",
                "  --search-worlds <n>         Number of sampled belief worlds for --search (default: 3)",
                "  --search-temperature <t>    Sampling temperature for --search plans (default: 0.85)",
                "  --no-seed-notes             Do not auto-populate empty In-Game Notes with CLI defaults & grammar",
                "  --once                      Run a single synchronization/planning pass and exit",
            ].join("\n"),
        );
        process.exit(args.help ? 0 : 1);
    }

    const gameId = String(args.game);
    const mode = String(args.mode ?? "advisor") as OperatingMode;
    const statePath = String(
        args.state ??
            path.join(process.cwd(), "data", "live", `admiral_${gameId}.db`),
    );

    const rawExecCfg =
        args["executor-config"] && typeof args["executor-config"] === "string"
            ? String(args["executor-config"]).trim()
            : "";
    let inlineExecutorConfig: LiveDaemonConfig["executorConfig"];
    let executorConfigPath: string | undefined;
    if (rawExecCfg) {
        if (rawExecCfg.startsWith("{")) {
            inlineExecutorConfig = parseExecutorConfigJson(rawExecCfg).config;
        } else {
            executorConfigPath = path.resolve(rawExecCfg);
        }
    }

    const cfg: LiveDaemonConfig = {
        apiUrl: String(
            args.api ?? process.env.SOLARIS_API ?? "https://api.solaris.games",
        ),
        gameId,
        email: process.env.SOLARIS_EMAIL,
        password: process.env.SOLARIS_PASSWORD,
        cookie: process.env.SOLARIS_COOKIE,
        mode,
        autoReady: Boolean(args["auto-ready"]),
        cashReserveCredits: Number(args["cash-reserve"] ?? 100),
        cashFloorCredits: Number(args["cash-floor"] ?? 0),
        specialistReserveTokens: Number(args["specialist-reserve"] ?? 0),
        allowEmergencySpecialistDip:
            args["no-emergency-specialist-dip"] !== true,
        neutralBorderPosture: String(
            args["neutral-border"] ?? "defend",
        ) as NeutralBorderPosture,
        attackOverrides: args.attack
            ? (parseStringList(String(args.attack)) ??
              String(args.attack)
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean))
            : [],
        expectTech: args["expect-tech"]
            ? String(args["expect-tech"])
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean)
            : [],
        maxRequestsPerSecond: Number(args.rps ?? 3),
        carrierGraceTicks: Number(args["grace-ticks"] ?? 2),
        allowEmergencyDefenseReserveDip: args["no-emergency-dip"] !== true,
        tickOffsetMs: Number(args["tick-offset-ms"] ?? 3000),
        pollIntervalMs: Number(args["poll-ms"] ?? 3000),
        lobbyPollIntervalMs: Number(args["lobby-poll-ms"] ?? 30_000),
        waitForGameStart: !args.once || Boolean(args["wait-for-start"]),
        deadlineSafetyMs: Number(args["deadline-safety-ms"] ?? 5000),
        statePath,
        checkpointPath: args.checkpoint ? String(args.checkpoint) : undefined,
        checkpointPathB: args["checkpoint-b"]
            ? String(args["checkpoint-b"])
            : undefined,
        headMix: args["head-mix"] ? String(args["head-mix"]) : undefined,
        executorConfig: inlineExecutorConfig,
        executorConfigPath,
        debugTracePath:
            args["debug-trace"] && typeof args["debug-trace"] === "string"
                ? path.resolve(String(args["debug-trace"]))
                : undefined,
        useSearchPlanner: Boolean(args.search),
        searchPlans:
            args["search-plans"] !== undefined
                ? Math.max(2, Number(args["search-plans"]))
                : undefined,
        searchWorlds:
            args["search-worlds"] !== undefined
                ? Math.max(1, Number(args["search-worlds"]))
                : undefined,
        searchTemperature:
            args["search-temperature"] !== undefined
                ? Number(args["search-temperature"])
                : undefined,
        backfillMaxTicks: Number(args["backfill-ticks"] ?? 24),
        enableSockets: !args.once,
        seedEmptyNotes: args["no-seed-notes"] !== true,
        approvalHandler: mode === "approval" ? promptApproval : undefined,
        onAlert: (alert) => {
            console.log(
                `[${alert.severity.toUpperCase()}][t${alert.tick}][${alert.code}] ${alert.message}`,
            );
        },
        onCycleReport: args.once
            ? undefined
            : (summary) => {
                  const readyTag = summary.autoReadied ? " [READY]" : "";
                  const hdr = `[Tick ${summary.tick}][${summary.mode}] Planned=${summary.plannedActions.length} Dispatched=${summary.dispatchedCount}${readyTag}`;
                  console.log(hdr);
                  if (
                      summary.mode === "advisor" ||
                      summary.plannedActions.length > 0
                  ) {
                      for (const a of summary.plannedActions) {
                          console.log(
                              `  - ${formatLiveAction(a, summary.tick)}`,
                          );
                      }
                  }
              },
    };

    const daemon = new LiveAdmiralDaemon(cfg);
    const shutdown = () => {
        console.log("Stopping LiveAdmiralDaemon...");
        daemon.stop();
        process.exit(0);
    };
    process.on("SIGINT", shutdown);
    process.on("SIGTERM", shutdown);

    const info = await daemon.initialize();
    const gameLabel = info.gameName ? `'${info.gameName}'` : `game ${gameId}`;
    const startMs = info.startDate ? new Date(info.startDate).getTime() : NaN;
    const startNote =
        Number.isFinite(startMs) && startMs > Date.now()
            ? ` (starts in ${Math.ceil((startMs - Date.now()) / 60_000)}m at ${info.startDate})`
            : "";
    const mixNote = cfg.checkpointPathB
        ? `, headMix=${cfg.headMix ?? "A-A-A-A-AB"}`
        : "";
    const execCfgNote = cfg.executorConfigPath
        ? `, execCfg=${path.basename(cfg.executorConfigPath)}`
        : cfg.executorConfig
          ? `, execCfg=inline(${Object.keys(cfg.executorConfig).length})`
          : "";
    console.log(
        `Initialized LiveAdmiralDaemon as '${info.alias}' on ${gameLabel} at tick ${info.tick}${startNote} [mode=${mode}, rps=${cfg.maxRequestsPerSecond}, reserve=${cfg.cashReserveCredits}cr, specReserve=${cfg.specialistReserveTokens}${mixNote}${execCfgNote}].`,
    );

    if (args.once) {
        const report = await daemon.runOnce("cli_once");
        const readyTag = report.autoReadied ? " [READY]" : "";
        console.log(
            `[Tick ${report.tick}][${report.mode}] Planned=${report.plannedActions.length} Dispatched=${report.dispatchedCount}${readyTag}`,
        );
        for (const a of report.plannedActions) {
            console.log(`  - ${formatLiveAction(a, report.tick)}`);
        }
        daemon.stop();
        return;
    }

    await daemon.start();
}

main().catch((err) => {
    console.error("LiveAdmiralDaemon fatal error:", err);
    process.exit(1);
});
