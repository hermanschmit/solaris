// Paired seat-swapped mirror screener for TacticalExecutorConfig strategy switches.
//
// Runs 3 candidate Admiral seats vs 3 baseline (all-switches-off) Admiral seats +
// 4 built-in AI seats on Standard 10p FFA (fog on), swapping seat assignments on
// every seed (Common Random Numbers + clustered SE across seed pairs).
//
// Usage (from repo root or server/):
//   LOGGING_LEVEL=fatal npx tsx server/sim/admiral/screenTacticalStrategies.ts --pairs=8 --workers=2
//   LOGGING_LEVEL=fatal npx tsx server/sim/admiral/screenTacticalStrategies.ts --pairs=12 --workers=2 --only=ALL_ON,offenseReinforcementAware

import "../env";
import os from "os";
import { fork } from "child_process";
import { performance } from "perf_hooks";
import { AdmiralEnv } from "./admiralEnv";
import {
    DEFAULT_TACTICAL_EXECUTOR_CONFIG,
    LEGACY_TACTICAL_SCENARIOS_OFF,
    TacticalExecutorConfig,
} from "./tacticalExecutor";

export interface StrategyCase {
    name: string;
    override: Partial<TacticalExecutorConfig>;
}

const DEF = DEFAULT_TACTICAL_EXECUTOR_CONFIG;

export const STRATEGY_CASES: StrategyCase[] = [
    {
        name: "S1_defensiveSpecialistTriage",
        override: {
            defensiveSpecialistTriage: true,
            defensiveSpecMinEmpireShare: DEF.defensiveSpecMinEmpireShare,
        },
    },
    {
        name: "S2_explorerDefensiveRush",
        override: {
            explorerDefensiveRush: true,
            explorerRushMinEmpireShare: DEF.explorerRushMinEmpireShare,
        },
    },
    {
        name: "S3_evacuateDebuffCarriers",
        override: {
            evacuateDebuffCarriers: true,
            scuttleDebuffMinEmpireShare: DEF.scuttleDebuffMinEmpireShare,
        },
    },
    {
        name: "S4_evacuateAvoidC2c",
        override: { evacuateAvoidC2c: true },
    },
    {
        name: "S5_multiWaveDefense",
        override: { multiWaveDefense: true },
    },
    {
        name: "S6_emergencyWarpGateDefense",
        override: {
            emergencyWarpGateDefense: true,
            emergencyWarpGateMaxCostRatio: DEF.emergencyWarpGateMaxCostRatio,
        },
    },
    {
        name: "S7_scorchedEarthDoomedStar",
        override: {
            scorchedEarthDoomedStar: true,
            demolitionControllerMinEmpireShare:
                DEF.demolitionControllerMinEmpireShare,
        },
    },
    {
        name: "S8_offenseReinforcementAware",
        override: {
            offenseReinforcementAware: true,
            offenseEnemyReserveWeight: DEF.offenseEnemyReserveWeight,
        },
    },
    {
        name: "S9_exactCombatAndFogSizing",
        override: {
            exactCombatAndFogSizing: true,
            hiddenGarrisonEnemyMeanMult: DEF.hiddenGarrisonEnemyMeanMult,
        },
    },
    {
        name: "S10a_invasionKeepGarrisonFrac_1.0",
        override: { invasionKeepGarrisonFrac: DEF.invasionKeepGarrisonFrac },
    },
    {
        name: "S10b_holdExposureCutoff_0.5",
        override: { holdExposureCutoff: DEF.holdExposureCutoff },
    },
    {
        name: "S10c_contestedClaimHedge",
        override: {
            contestedClaimHedge: true,
            contestedClaimHedgeMult: DEF.contestedClaimHedgeMult,
        },
    },
    {
        name: "S11_warMachineLifecycle",
        override: {
            warMachineLifecycle: true,
            warMachineFreezeCycles: DEF.warMachineFreezeCycles,
        },
    },
    {
        name: "S12_deadStarShipRetrieval",
        override: {
            deadStarShipRetrieval: true,
            deadStarBuyCarrierMinShare: DEF.deadStarBuyCarrierMinShare,
        },
    },
    {
        name: "ALL_ON",
        override: {
            defensiveSpecialistTriage: true,
            defensiveSpecMinEmpireShare: DEF.defensiveSpecMinEmpireShare,
            explorerDefensiveRush: true,
            explorerRushMinEmpireShare: DEF.explorerRushMinEmpireShare,
            evacuateDebuffCarriers: true,
            scuttleDebuffMinEmpireShare: DEF.scuttleDebuffMinEmpireShare,
            evacuateAvoidC2c: true,
            multiWaveDefense: true,
            emergencyWarpGateDefense: true,
            emergencyWarpGateMaxCostRatio: DEF.emergencyWarpGateMaxCostRatio,
            scorchedEarthDoomedStar: true,
            demolitionControllerMinEmpireShare:
                DEF.demolitionControllerMinEmpireShare,
            offenseReinforcementAware: true,
            offenseEnemyReserveWeight: DEF.offenseEnemyReserveWeight,
            exactCombatAndFogSizing: true,
            hiddenGarrisonEnemyMeanMult: DEF.hiddenGarrisonEnemyMeanMult,
            invasionKeepGarrisonFrac: DEF.invasionKeepGarrisonFrac,
            holdExposureCutoff: DEF.holdExposureCutoff,
            contestedClaimHedge: true,
            contestedClaimHedgeMult: DEF.contestedClaimHedgeMult,
            warMachineLifecycle: true,
            warMachineFreezeCycles: DEF.warMachineFreezeCycles,
            deadStarShipRetrieval: true,
            deadStarBuyCarrierMinShare: DEF.deadStarBuyCarrierMinShare,
        },
    },
];

interface PairResult {
    seed: number;
    candMeanPlace: number;
    oppMeanPlace: number;
    plAdv: number;
    candWins: number; // out of 2 games in the swapped pair
    identical: boolean;
    elapsedSec: number;
}

async function runSingleGame(
    seed: number,
    candSeats: number[],
    oppSeats: number[],
    candCfg: Partial<TacticalExecutorConfig>,
    oppCfg: Partial<TacticalExecutorConfig>,
    maxTicks: number,
): Promise<{
    candPlaces: number[];
    oppPlaces: number[];
    candTeamWin: boolean;
    ticks: number;
}> {
    const env = new AdmiralEnv();
    const admiralSeats = [...candSeats, ...oppSeats].sort((a, b) => a - b);
    const executorConfigs: Record<number, Partial<TacticalExecutorConfig>> = {};
    for (const s of candSeats) executorConfigs[s] = candCfg;
    for (const s of oppSeats) executorConfigs[s] = oppCfg;

    const resetRes = await env.reset({
        admiralSeats,
        executorConfigs,
        settings: "standard",
        seed,
        fog: true,
        cycleOnly: true,
        maxTicks,
    });

    let done = resetRes.done;
    while (!done) {
        const stepRes = await env.step();
        done = stepRes.done;
    }

    const lb = env.engine.container.leaderboardService.getGameLeaderboard(
        env.game,
    ).leaderboard;
    const placeBySeat = new Map<number, number>();
    for (let i = 0; i < lb.length; i++) {
        const pid = lb[i].player._id.toString();
        const seatIdx = env.game.galaxy.players.findIndex(
            (p) => p._id.toString() === pid,
        );
        if (seatIdx >= 0) placeBySeat.set(seatIdx, i + 1);
    }

    const candPlaces = candSeats.map((s) => placeBySeat.get(s) ?? 10);
    const oppPlaces = oppSeats.map((s) => placeBySeat.get(s) ?? 10);
    const bestCand = Math.min(...candPlaces);
    const bestOpp = Math.min(...oppPlaces);
    return {
        candPlaces,
        oppPlaces,
        candTeamWin: bestCand < bestOpp,
        ticks: env.game.state.tick,
    };
}

async function runSeedPair(
    seed: number,
    candOverride: Partial<TacticalExecutorConfig>,
    maxTicks: number,
): Promise<PairResult> {
    const t0 = performance.now();
    const baseCfg = { ...LEGACY_TACTICAL_SCENARIOS_OFF };
    const candCfg = { ...LEGACY_TACTICAL_SCENARIOS_OFF, ...candOverride };

    // Deterministic balanced seat groups for the 10-player circular map.
    const groupA = [0, 3, 7];
    const groupB = [2, 5, 8];

    const g1 = await runSingleGame(
        seed,
        groupA,
        groupB,
        candCfg,
        baseCfg,
        maxTicks,
    );
    const g2 = await runSingleGame(
        seed,
        groupB,
        groupA,
        candCfg,
        baseCfg,
        maxTicks,
    );

    const allCand = [...g1.candPlaces, ...g2.candPlaces];
    const allOpp = [...g1.oppPlaces, ...g2.oppPlaces];
    const candMeanPlace = allCand.reduce((a, b) => a + b, 0) / allCand.length;
    const oppMeanPlace = allOpp.reduce((a, b) => a + b, 0) / allOpp.length;
    const identical =
        g1.candPlaces.every((p, i) => p === g2.oppPlaces[i]) &&
        g1.oppPlaces.every((p, i) => p === g2.candPlaces[i]);

    return {
        seed,
        candMeanPlace,
        oppMeanPlace,
        plAdv: oppMeanPlace - candMeanPlace,
        candWins: (g1.candTeamWin ? 1 : 0) + (g2.candTeamWin ? 1 : 0),
        identical,
        elapsedSec: (performance.now() - t0) / 1000,
    };
}

// Worker subprocess entrypoint
if (process.env.SCREEN_WORKER === "1") {
    process.on(
        "message",
        async (msg: {
            id: number;
            seed: number;
            override: Partial<TacticalExecutorConfig>;
            maxTicks: number;
        }) => {
            try {
                const res = await runSeedPair(
                    msg.seed,
                    msg.override,
                    msg.maxTicks,
                );
                process.send?.({ id: msg.id, ok: true, res });
            } catch (err: any) {
                process.send?.({
                    id: msg.id,
                    ok: false,
                    error: err?.stack ?? String(err),
                });
            }
        },
    );
} else if (require.main === module) {
    (async () => {
        const args = process.argv.slice(2);
        const getArg = (name: string): string | undefined => {
            const eq = args.find((a) => a.startsWith(`--${name}=`));
            if (eq) return eq.slice(name.length + 3);
            const idx = args.indexOf(`--${name}`);
            return idx >= 0 ? args[idx + 1] : undefined;
        };

        const pairs = Number(getArg("pairs") ?? 8);
        const firstSeed = Number(getArg("first-seed") ?? 940000);
        const maxTicks = Number(getArg("max-ticks") ?? 600);
        const workers = Math.max(
            1,
            Number(getArg("workers") ?? Math.min(2, os.cpus().length)),
        );
        const onlyArg = getArg("only");
        const onlySet = onlyArg
            ? new Set(onlyArg.split(",").map((s) => s.trim()))
            : null;
        const cases = onlySet
            ? STRATEGY_CASES.filter(
                  (c) =>
                      onlySet.has(c.name) ||
                      Array.from(onlySet).some((f) => c.name.includes(f)),
              )
            : STRATEGY_CASES;

        const seeds = Array.from({ length: pairs }, (_, i) => firstSeed + i);

        // Spawn persistent worker processes.
        const workerProcs = Array.from({ length: workers }, () =>
            fork(__filename, [], {
                env: { ...process.env, SCREEN_WORKER: "1" },
                execArgv: process.execArgv,
            }),
        );

        let nextReqId = 1;
        const runBatch = async (
            override: Partial<TacticalExecutorConfig>,
        ): Promise<PairResult[]> => {
            const results: PairResult[] = new Array(seeds.length);
            let nextIdx = 0;

            await Promise.all(
                workerProcs.map(
                    (wp) =>
                        new Promise<void>((resolve, reject) => {
                            const dispatch = () => {
                                if (nextIdx >= seeds.length) {
                                    wp.removeAllListeners("message");
                                    resolve();
                                    return;
                                }
                                const idx = nextIdx++;
                                const id = nextReqId++;
                                wp.once("message", (msg: any) => {
                                    if (!msg.ok) {
                                        reject(new Error(msg.error));
                                        return;
                                    }
                                    results[idx] = msg.res;
                                    dispatch();
                                });
                                wp.send({
                                    id,
                                    seed: seeds[idx],
                                    override,
                                    maxTicks,
                                });
                            };
                            dispatch();
                        }),
                ),
            );
            return results;
        };

        console.log(
            `\n=== TacticalExecutor Strategy Mirror Screen (${pairs} swapped pairs = ${pairs * 2}g each, seeds ${firstSeed}..${firstSeed + pairs - 1}, maxTicks=${maxTicks}, workers=${workers}) ===\n`,
        );
        console.log(
            `${"Strategy".padEnd(36)} | ${"CandPl".padStart(6)} | ${"OppPl".padStart(6)} | ${"PlAdv ± SE".padStart(15)} | ${"z".padStart(6)} | ${"Win%".padStart(6)} | ${"Diff".padStart(5)} | ${"Time".padStart(5)}`,
        );
        console.log("-".repeat(102));

        const summaryRows: any[] = [];
        for (const sc of cases) {
            const t0 = performance.now();
            const res = await runBatch(sc.override);
            const dt = (performance.now() - t0) / 1000;

            const n = res.length;
            const candPl =
                res.reduce((a, r) => a + r.candMeanPlace, 0) / Math.max(1, n);
            const oppPl =
                res.reduce((a, r) => a + r.oppMeanPlace, 0) / Math.max(1, n);
            const advs = res.map((r) => r.plAdv);
            const meanAdv = advs.reduce((a, b) => a + b, 0) / Math.max(1, n);
            const varAdv =
                n > 1
                    ? advs.reduce((a, v) => a + (v - meanAdv) ** 2, 0) /
                      (n - 1)
                    : 0;
            const se = Math.sqrt(varAdv / Math.max(1, n));
            const z = se > 1e-9 ? meanAdv / se : 0;
            const wins = res.reduce((a, r) => a + r.candWins, 0);
            const winPct = (100 * wins) / (n * 2);
            const diffPairs = res.filter((r) => !r.identical).length;

            const sign = meanAdv >= 0 ? "+" : "";
            const zSign = z >= 0 ? "+" : "";
            console.log(
                `${sc.name.padEnd(36)} | ${candPl.toFixed(3).padStart(6)} | ${oppPl.toFixed(3).padStart(6)} | ${(sign + meanAdv.toFixed(3) + " ± " + se.toFixed(3)).padStart(15)} | ${(zSign + z.toFixed(2) + "σ").padStart(6)} | ${(winPct.toFixed(1) + "%").padStart(6)} | ${`${diffPairs}/${n}`.padStart(5)} | ${(dt.toFixed(1) + "s").padStart(5)}`,
            );
            summaryRows.push({
                name: sc.name,
                candPl,
                oppPl,
                meanAdv,
                se,
                z,
                winPct,
                diffPairs,
                pairs: n,
            });
        }

        for (const wp of workerProcs) wp.kill();
        console.log("");
    })().catch((err) => {
        console.error(err);
        process.exit(1);
    });
}
