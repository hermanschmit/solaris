#!/usr/bin/env node
// Exports one or more finished Solaris games (via Time Machine
// `GET /api/game/:gameId/galaxy?tick=T`) into standard `.sbd` (SBD1) files
// readable by `belief_data.py` and `admiral_pretrain.py`.
//
// Once a Solaris game is finished (`state.endDate != null`) and before it is
// cleaned (`!state.cleaned`), Solaris lifts fog of war on Time Machine
// snapshots (`ViewpointKind.Finished`), exposing true star ownership, ships,
// infrastructure, warp gates, specialists, and carriers on every tick.
//
// Usage:
//   SOLARIS_EMAIL=... SOLARIS_PASSWORD=... \
//     npx tsx sim/exportFinishedGameSbd.ts --game <gameId> --out-dir data/human_sbd
//
//   SOLARIS_COOKIE='connect.sid=...' \
//     npx tsx sim/exportFinishedGameSbd.ts --game <id1> --game <id2> --out-dir data/human_sbd --rps 2

import "./env";
import fs from "fs";
import path from "path";
import { SimEngine } from "./engine";
import { BeliefRecorder } from "./beliefData";
import { Game } from "../services/types/Game";
import { SolarisLiveClient } from "./admiral/live/solarisClient";

const strId = (v: any): string | null => (v == null ? null : v.toString());

/**
 * Normalizes a raw finished-game JSON payload from `GET /api/game/:gameId/galaxy`
 * into a `SimEngine` `Game` suitable for `BeliefRecorder.capture()`.
 */
export function hydrateFinishedSnapshot(
    engine: SimEngine,
    rawSnapshot: any,
): Game {
    const json = JSON.parse(JSON.stringify(rawSnapshot));
    const galaxy = json.galaxy;

    for (const star of galaxy.stars ?? []) {
        star.naturalResources ??= { economy: 0, industry: 0, science: 0 };
        star.infrastructure ??= { economy: 0, industry: 0, science: 0 };
        star.infrastructure.economy ??= 0;
        star.infrastructure.industry ??= 0;
        star.infrastructure.science ??= 0;
        star.shipsActual ??= star.ships ?? 0;
        star.ships ??= Math.floor(star.shipsActual);
        star.homeStar ??= (galaxy.players ?? []).some(
            (p: any) => strId(p.homeStarId) === strId(star._id),
        );
        star.specialistId ??= null;
        star.specialistExpireTick ??= null;
        star.warpGate = Boolean(star.warpGate);
    }

    for (const carrier of galaxy.carriers ?? []) {
        carrier.ships ??= 0;
        carrier.waypoints ??= [];
        carrier.specialistId ??= null;
        carrier.specialistExpireTick ??= null;
    }

    const startLevels =
        json.settings?.technology?.startingTechnologyLevel ?? {};
    const techNames = Object.keys(startLevels).filter((k) => /^[^_$]/.test(k));

    for (const player of galaxy.players ?? []) {
        player.research ??= {};
        for (const tech of techNames) {
            player.research[tech] ??= {
                level: Number(startLevels[tech] ?? 1),
                progress: 0,
            };
            player.research[tech].level ??= Number(startLevels[tech] ?? 1);
            player.research[tech].progress ??= 0;
        }
        player.researchingNow ??= "";
        player.researchQueue ??= [];
        player.credits ??= 0;
        player.creditsSpecialists ??= 0;
        player.renownToGive ??= 0;
        player.defeated = Boolean(player.defeated);
    }

    return engine.fromJSON(json);
}

export interface ExportSbdSummary {
    outPath: string;
    ticksRecorded: number;
    firstTick: number;
    lastTick: number;
    players: number;
    stars: number;
    winner: number | null;
}

/**
 * Converts an ordered list of unmasked per-tick galaxy JSON snapshots into a
 * gzipped `.sbd` (`SBD1`) file by recomputing exact per-player fog-of-war
 * visibility masks via `BeliefRecorder` + `scanningService`.
 */
export function exportSnapshotsToSbd(
    engine: SimEngine,
    snapshots: any[],
    outPath: string,
    info: Record<string, any> = {},
): ExportSbdSummary {
    if (!snapshots.length) {
        throw new Error("Cannot export .sbd: no snapshots provided.");
    }

    const sorted = [...snapshots].sort(
        (a, b) => Number(a?.state?.tick ?? 0) - Number(b?.state?.tick ?? 0),
    );
    const firstGame = hydrateFinishedSnapshot(engine, sorted[0]);
    const finalRaw = sorted[sorted.length - 1];

    const recorder = new BeliefRecorder(engine, firstGame, {
        source: "live_finished_game",
        gameId: strId(finalRaw._id),
        gameName: finalRaw?.settings?.general?.name ?? null,
        gameType: finalRaw?.settings?.general?.type ?? null,
        gameMode: finalRaw?.settings?.general?.mode ?? null,
        galaxyType: finalRaw?.settings?.galaxy?.galaxyType ?? null,
        isAIControlled: (finalRaw?.galaxy?.players ?? []).map((p: any) =>
            Boolean(p.isAIControlled),
        ),
        hasPrivatePlayerData: (finalRaw?.galaxy?.players ?? []).map(
            (p: any) => p.credits !== undefined,
        ),
        ...info,
    });

    for (let i = 0; i < sorted.length; i++) {
        const g =
            i === 0 ? firstGame : hydrateFinishedSnapshot(engine, sorted[i]);
        recorder.capture(g);
    }

    fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
    const tmpPath = `${outPath}.tmp`;
    recorder.save(tmpPath);
    fs.renameSync(tmpPath, outPath);

    return {
        outPath,
        ticksRecorded: sorted.length,
        firstTick: Number(sorted[0]?.state?.tick ?? 0),
        lastTick: Number(finalRaw?.state?.tick ?? 0),
        players: firstGame.galaxy.players.length,
        stars: firstGame.galaxy.stars.length,
        winner: recorder.header.winner ?? null,
    };
}

export const DEFAULT_OFFICIAL_STANDARD_TYPES = [
    "standard_rt",
    "standard_tb",
] as const;

export interface DiscoveredGameCandidate {
    gameId: string;
    name: string;
    type: string;
    tick: number;
    endDate: string;
    discoveredVia: string;
}

/**
 * Validates that a Solaris game info/galaxy document is strictly an Official
 * Standard 10-player Free-For-All (`conquest`) game with 20 stars/player,
 * standard start fog (excluding `dark` / `ultraDark` and team variants),
 * Time Machine enabled, finished, and not yet cleaned.
 */
export function isOfficialStandard10pFfa(
    gameDoc: any,
    allowedTypes: ReadonlySet<string> = new Set(
        DEFAULT_OFFICIAL_STANDARD_TYPES,
    ),
): { ok: boolean; reason?: string } {
    const gen = gameDoc?.settings?.general;
    const gal = gameDoc?.settings?.galaxy;
    const spec = gameDoc?.settings?.specialGalaxy;
    const st = gameDoc?.state;

    if (!gen || !st) {
        return { ok: false, reason: "missing settings/state" };
    }
    if (!st.endDate) {
        return { ok: false, reason: "not finished" };
    }
    if (st.cleaned) {
        return { ok: false, reason: "already cleaned" };
    }
    if (!allowedTypes.has(String(gen.type ?? ""))) {
        return { ok: false, reason: `type=${gen.type}` };
    }
    if (gen.mode !== "conquest") {
        return { ok: false, reason: `mode=${gen.mode}` };
    }
    if (
        Array.isArray(gameDoc?.galaxy?.teams) &&
        gameDoc.galaxy.teams.length > 0
    ) {
        return { ok: false, reason: "team game" };
    }
    if (Number(gen.playerLimit) !== 10) {
        return { ok: false, reason: `playerLimit=${gen.playerLimit}` };
    }
    if (gal?.starsPerPlayer != null && Number(gal.starsPerPlayer) !== 20) {
        return { ok: false, reason: `starsPerPlayer=${gal.starsPerPlayer}` };
    }
    if (spec?.darkGalaxy === "extra" || spec?.darkGalaxy === "enabled") {
        return { ok: false, reason: `darkGalaxy=${spec.darkGalaxy}` };
    }
    if (gen.timeMachine !== "enabled") {
        return { ok: false, reason: `timeMachine=${gen.timeMachine}` };
    }
    return { ok: true };
}

interface WatchlistFile {
    updatedAt: string;
    inProgressIds: string[];
    pendingFinishedIds?: string[];
}

const WATCHLIST_FILENAME = "standard_10p_watchlist.json";

/**
 * Removes a completed game ID from `pendingFinishedIds` inside
 * `standard_10p_watchlist.json` after its `.sbd` has been successfully written.
 */
export function removeFromWatchlistPending(
    outDir: string,
    gameId: string,
): void {
    const watchlistPath = path.join(outDir, WATCHLIST_FILENAME);
    if (!fs.existsSync(watchlistPath)) return;
    try {
        const parsed = JSON.parse(
            fs.readFileSync(watchlistPath, "utf8"),
        ) as WatchlistFile;
        const prevPending = Array.isArray(parsed?.pendingFinishedIds)
            ? parsed.pendingFinishedIds.map(String)
            : [];
        if (!prevPending.includes(gameId)) return;
        const updated: WatchlistFile = {
            updatedAt: new Date().toISOString(),
            inProgressIds: Array.isArray(parsed?.inProgressIds)
                ? parsed.inProgressIds.map(String)
                : [],
            pendingFinishedIds: prevPending
                .filter((id) => id !== gameId)
                .sort(),
        };
        fs.writeFileSync(watchlistPath, JSON.stringify(updated, null, 2));
    } catch {
        // Non-fatal: watchlist will reconcile on next --discover run
    }
}

/**
 * Discovers finished, uncleaned Official Standard 10p FFA games across 4
 * read-only Solaris API channels so discovery is not limited to the GUI's
 * single 20-game `/api/game/list/completed` page:
 *   1. Global recently completed (`/api/game/list/completed`, server cap = 20)
 *   2. Authenticated user's completed history (`/api/game/list/completed/user`, uncapped)
 *   3. Persistent watchlist of active 10p Standard games (`/api/game/list/inprogress`, uncapped)
 *   4. Recent `awardedInGame` badge trail across top leaderboard players (`/api/user/leaderboard` + `/api/user/achievements/:id`)
 */
export async function discoverFinishedStandardGames(params: {
    client: SolarisLiveClient;
    outDir: string;
    allowedTypes: ReadonlySet<string>;
    badgeUsersLimit: number;
    maxAgeDays: number;
    skipExisting: boolean;
    dryRun?: boolean;
}): Promise<{
    discovered: DiscoveredGameCandidate[];
    skippedExisting: number;
    activeWatchedCount: number;
}> {
    const {
        client,
        outDir,
        allowedTypes,
        badgeUsersLimit,
        maxAgeDays,
        skipExisting,
        dryRun = false,
    } = params;

    const candidateSource = new Map<string, string>();
    const rejectedSummaryIds = new Set<string>();
    const addCandidate = (rawId: any, via: string) => {
        const id = strId(rawId);
        if (!id || rejectedSummaryIds.has(id)) return;
        if (!candidateSource.has(id)) {
            candidateSource.set(id, via);
        }
    };

    const cutoffMs = Date.now() - maxAgeDays * 24 * 60 * 60 * 1000;

    // 1. Global recently completed (20 most recent across all types)
    const recentCompleted = await client.listRecentlyCompletedGames();
    for (const g of recentCompleted ?? []) {
        const id = strId(g?._id);
        if (!id) continue;
        const gType = String(g?.settings?.general?.type ?? "");
        const pLimit = Number(g?.settings?.general?.playerLimit ?? 0);
        if (
            g?.state?.cleaned ||
            !g?.state?.endDate ||
            !allowedTypes.has(gType) ||
            pLimit !== 10
        ) {
            rejectedSummaryIds.add(id);
            continue;
        }
        addCandidate(id, "recent_completed");
    }

    // 2. Authenticated user's own completed games (uncapped)
    try {
        const myCompleted = await client.listMyCompletedGames();
        for (const g of myCompleted ?? []) {
            const id = strId(g?._id);
            if (!id) continue;
            const gen = g?.settings?.general;
            if (
                g?.state?.cleaned ||
                !g?.state?.endDate ||
                !allowedTypes.has(String(gen?.type ?? "")) ||
                Number(gen?.playerLimit ?? 0) !== 10 ||
                (gen?.mode && gen.mode !== "conquest")
            ) {
                rejectedSummaryIds.add(id);
                continue;
            }
            addCandidate(id, "my_completed");
        }
    } catch {
        // Ignore if session cannot list user games
    }

    // 3. Uncapped active-games watchlist (`standard_10p_watchlist.json`)
    if (!dryRun) {
        fs.mkdirSync(path.resolve(outDir), { recursive: true });
    }
    const watchlistPath = path.join(outDir, WATCHLIST_FILENAME);
    let prevWatchIds: string[] = [];
    let prevPendingIds: string[] = [];
    if (fs.existsSync(watchlistPath)) {
        try {
            const parsed = JSON.parse(
                fs.readFileSync(watchlistPath, "utf8"),
            ) as WatchlistFile;
            prevWatchIds = Array.isArray(parsed?.inProgressIds)
                ? parsed.inProgressIds.map(String)
                : [];
            prevPendingIds = Array.isArray(parsed?.pendingFinishedIds)
                ? parsed.pendingFinishedIds.map(String)
                : [];
        } catch {
            prevWatchIds = [];
            prevPendingIds = [];
        }
    }

    let activeStandardIds = new Set<string>();
    const pendingFinishedIds = new Set<string>(prevPendingIds);
    let inProgressFetchOk = false;
    try {
        const inProgress = await client.listInProgressGames();
        inProgressFetchOk = true;
        for (const g of inProgress ?? []) {
            const id = strId(g?._id);
            const gType = String(g?.settings?.general?.type ?? "");
            const pLimit = Number(g?.settings?.general?.playerLimit ?? 0);
            if (id && allowedTypes.has(gType) && pLimit === 10) {
                activeStandardIds.add(id);
            }
        }
        for (const oldId of prevWatchIds) {
            if (!activeStandardIds.has(oldId)) {
                pendingFinishedIds.add(oldId);
            }
        }
        for (const pendId of [...pendingFinishedIds]) {
            if (activeStandardIds.has(pendId)) {
                pendingFinishedIds.delete(pendId);
            }
        }
    } catch {
        activeStandardIds = new Set(prevWatchIds);
    }

    for (const pendId of pendingFinishedIds) {
        if (!activeStandardIds.has(pendId)) {
            addCandidate(pendId, "watchlist");
        }
    }

    // 4. Recent badge trail across top active/ranked & renown leaderboard players
    if (badgeUsersLimit > 0) {
        const userIds = new Set<string>();
        const perBoard = Math.max(1, Math.ceil(badgeUsersLimit));
        for (const sorter of ["rank", "renown"]) {
            try {
                const board = await client.listLeaderboard(perBoard, sorter, 0);
                for (const u of board?.leaderboard ?? []) {
                    const uid = strId(u?._id);
                    if (uid) userIds.add(uid);
                    if (userIds.size >= badgeUsersLimit) break;
                }
            } catch {
                // Ignore leaderboard errors and proceed with already collected IDs
            }
            if (userIds.size >= badgeUsersLimit) break;
        }

        const uidList = [...userIds].slice(0, badgeUsersLimit);
        for (let i = 0; i < uidList.length; i++) {
            try {
                const profile = await client.getUserAchievements(uidList[i]);
                const badges = profile?.achievements?.badges ?? [];
                for (const b of badges) {
                    const gid = strId(b?.awardedInGame);
                    if (!gid || activeStandardIds.has(gid)) continue;
                    const tMs = b?.time ? Date.parse(String(b.time)) : NaN;
                    if (!Number.isNaN(tMs) && tMs < cutoffMs) continue;
                    addCandidate(gid, "badge_trail");
                }
            } catch {
                // Anonymous or missing user returns 404; skip cleanly
            }
        }
    }

    // Dedup against already-exported .sbd files on disk before querying /info
    let skippedExisting = 0;
    const toInspect: [string, string][] = [];
    for (const [gid, via] of candidateSource.entries()) {
        if (activeStandardIds.has(gid)) continue;
        const sbdPath = path.join(outDir, `g_${gid}.sbd`);
        if (fs.existsSync(sbdPath)) {
            pendingFinishedIds.delete(gid);
            if (skipExisting) {
                skippedExisting++;
                continue;
            }
        }
        toInspect.push([gid, via]);
    }

    // Validate full settings & uncleaned state via lightweight GET /api/game/:id/info
    const discovered: DiscoveredGameCandidate[] = [];
    for (const [gid, via] of toInspect) {
        try {
            const info = await client.getGameInfo(gid);
            const check = isOfficialStandard10pFfa(info, allowedTypes);
            if (!check.ok) {
                // Cleaned, non-standard, or still active — no longer pending export.
                pendingFinishedIds.delete(gid);
                continue;
            }

            const endStr = String(info.state.endDate);
            const endMs = Date.parse(endStr);
            if (!Number.isNaN(endMs) && endMs < cutoffMs) {
                pendingFinishedIds.delete(gid);
                continue;
            }
            discovered.push({
                gameId: gid,
                name: String(info?.settings?.general?.name ?? gid),
                type: String(info?.settings?.general?.type ?? ""),
                tick: Number(info?.state?.tick ?? 0),
                endDate: endStr,
                discoveredVia: via,
            });
        } catch (err: any) {
            // Drop permanently deleted/missing games (404), but keep transient
            // network/5xx errors in pendingFinishedIds so the next run retries.
            const status = Number(err?.status ?? err?.statusCode ?? 0);
            if (status === 404) {
                pendingFinishedIds.delete(gid);
            }
        }
    }

    // Persist watchlist only after validation and never on --dry-run.
    if (!dryRun && inProgressFetchOk) {
        const wlPayload: WatchlistFile = {
            updatedAt: new Date().toISOString(),
            inProgressIds: [...activeStandardIds].sort(),
            pendingFinishedIds: [...pendingFinishedIds].sort(),
        };
        fs.writeFileSync(watchlistPath, JSON.stringify(wlPayload, null, 2));
    }

    // Sort newest finished first
    discovered.sort(
        (a, b) => Date.parse(b.endDate || "0") - Date.parse(a.endDate || "0"),
    );

    return {
        discovered,
        skippedExisting,
        activeWatchedCount: activeStandardIds.size,
    };
}

function parseArgs(argv: string[]) {
    const games: string[] = [];
    const opts: Record<string, string | boolean> = {};
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === "--game") {
            const next = argv[++i];
            if (next) games.push(next);
            continue;
        }
        if (!arg.startsWith("--")) continue;
        const key = arg.slice(2);
        const next = argv[i + 1];
        if (!next || next.startsWith("--")) {
            opts[key] = true;
        } else {
            opts[key] = next;
            i++;
        }
    }
    return { games, opts };
}

async function fetchAndExportGame(params: {
    client: SolarisLiveClient;
    engine: SimEngine;
    gameId: string;
    outPath: string;
    step: number;
    cacheDir?: string;
    allowUnfinished?: boolean;
}): Promise<ExportSbdSummary> {
    const { client, engine, gameId, outPath, step, cacheDir } = params;
    const latest = await client.getGalaxy(gameId);
    const name = latest?.settings?.general?.name ?? gameId;
    const isFinished = Boolean(latest?.state?.endDate);
    const isCleaned = Boolean(latest?.state?.cleaned);
    const timeMachineEnabled =
        latest?.settings?.general?.timeMachine === "enabled";

    if (!isFinished && !params.allowUnfinished) {
        throw new Error(
            `Game '${name}' (${gameId}) is not finished yet (fog of war is still active). Pass --allow-unfinished only if you intentionally want a partial/fogged export.`,
        );
    }
    if (isCleaned) {
        throw new Error(
            `Game '${name}' (${gameId}) has already been cleaned (Time Machine history was purged).`,
        );
    }
    if (!timeMachineEnabled) {
        throw new Error(
            `Game '${name}' (${gameId}) has Time Machine disabled; historical ticks cannot be fetched.`,
        );
    }

    const minTick = Math.max(
        1,
        Number(latest?.state?.timeMachineMinimumTick ?? 1),
    );
    const maxTick = Number(latest?.state?.tick ?? minTick);
    const ticks: number[] = [];
    for (let t = minTick; t < maxTick; t += step) {
        ticks.push(t);
    }
    if (ticks[ticks.length - 1] !== maxTick) {
        ticks.push(maxTick);
    }

    const gameCacheDir = cacheDir ? path.join(cacheDir, gameId) : null;
    if (gameCacheDir) {
        fs.mkdirSync(gameCacheDir, { recursive: true });
    }

    console.log(
        `Exporting '${name}' (${gameId}): ticks ${minTick}..${maxTick} (${ticks.length} snapshot(s), step=${step})...`,
    );

    const snapshots: any[] = [];
    for (let idx = 0; idx < ticks.length; idx++) {
        const t = ticks[idx];
        const cacheFile = gameCacheDir
            ? path.join(gameCacheDir, `t${t}.json`)
            : null;

        let snap: any;
        if (t === maxTick) {
            snap = latest;
        } else if (cacheFile && fs.existsSync(cacheFile)) {
            snap = JSON.parse(fs.readFileSync(cacheFile, "utf8"));
        } else {
            snap = await client.getGalaxy(gameId, t);
            if (cacheFile) {
                fs.writeFileSync(cacheFile, JSON.stringify(snap));
            }
        }
        snapshots.push(snap);

        if ((idx + 1) % 25 === 0 || idx + 1 === ticks.length) {
            process.stdout.write(
                `\r  fetched ${idx + 1}/${ticks.length} ticks (t=${t})`,
            );
        }
    }
    process.stdout.write("\n");

    const summary = exportSnapshotsToSbd(engine, snapshots, outPath, {
        step,
        exportedAt: new Date().toISOString(),
    });
    console.log(
        `Saved ${summary.outPath} (${summary.ticksRecorded} ticks, ${summary.players} players, ${summary.stars} stars, winner=${summary.winner}).`,
    );
    return summary;
}

async function main() {
    const { games, opts } = parseArgs(process.argv.slice(2));
    const discover = Boolean(opts.discover);
    if (opts.help || (games.length === 0 && !discover)) {
        console.log(
            [
                "Usage:",
                "  npx tsx server/sim/exportFinishedGameSbd.ts --discover [options]",
                "  npx tsx server/sim/exportFinishedGameSbd.ts --game <gameId> [--game <gameId2> ...] [options]",
                "",
                "Auth (via env vars):",
                "  SOLARIS_EMAIL + SOLARIS_PASSWORD   Login via /api/auth/login",
                "  SOLARIS_COOKIE                     Existing session cookie (e.g. connect.sid=...)",
                "",
                "Discovery Options (Official Standard 10p FFA):",
                "  --discover              Auto-discover finished, uncleaned Official Standard 10p FFA games",
                "                          (combines global completed, your completed, active watchlist & recent badge trails)",
                "  --dry-run               List discovered Official Standard 10p FFA games without downloading ticks",
                "  --max-games <n>         Max newly discovered games to export in this run",
                "  --types <csv>           Official types to include (default: standard_rt,standard_tb; pass standard_rt for RT only)",
                "  --discover-badges <n>   Number of top leaderboard profiles to scan for recent game badges (default: 40, 0=off)",
                "  --max-age-days <n>      Badge trail lookback window in days (default: 32)",
                "  --overwrite             Re-export games even if <out-dir>/g_<gameId>.sbd already exists",
                "",
                "Export Options:",
                "  --api <url>             API base URL (default: $SOLARIS_API or https://api.solaris.games)",
                "  --game <id>             Explicit finished Solaris game ID (repeatable, can combine with --discover)",
                "  --out <file.sbd>        Output .sbd path (single --game only)",
                "  --out-dir <dir>         Output directory (default: data/human_sbd; writes g_<gameId>.sbd)",
                "  --rps <n>               Max requests/second (default: 2)",
                "  --step <n>              Tick stride (default: 1 = every tick)",
                "  --cache-dir <dir>       Optional directory to cache fetched tick JSONs for resumability",
                "  --allow-unfinished      Allow exporting an in-progress --game (not recommended for belief training)",
            ].join("\n"),
        );
        process.exit(opts.help ? 0 : 1);
    }

    if (opts.out && (games.length > 1 || discover)) {
        throw new Error(
            "Use --out-dir (instead of --out) when using --discover or multiple --game IDs.",
        );
    }

    const apiUrl = String(
        opts.api ?? process.env.SOLARIS_API ?? "https://api.solaris.games",
    );
    const outDir = String(
        opts["out-dir"] ?? path.join(process.cwd(), "data", "human_sbd"),
    );
    const rps = Math.max(0.5, Number(opts.rps ?? 2));
    const step = Math.max(1, Math.floor(Number(opts.step ?? 1)));
    const cacheDir = opts["cache-dir"] ? String(opts["cache-dir"]) : undefined;
    const allowUnfinished = Boolean(opts["allow-unfinished"]);
    const overwrite = Boolean(opts.overwrite);
    const dryRun = Boolean(opts["dry-run"]);
    const maxGames =
        opts["max-games"] !== undefined
            ? Math.max(1, Math.floor(Number(opts["max-games"])))
            : Infinity;
    const badgeUsersLimit =
        opts["discover-badges"] !== undefined
            ? Math.max(0, Math.floor(Number(opts["discover-badges"])))
            : 40;
    const maxAgeDays =
        opts["max-age-days"] !== undefined
            ? Math.max(1, Number(opts["max-age-days"]))
            : 32;
    const allowedTypes = new Set(
        String(opts.types ?? DEFAULT_OFFICIAL_STANDARD_TYPES.join(","))
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean),
    );

    const client = new SolarisLiveClient({
        apiUrl,
        email: process.env.SOLARIS_EMAIL,
        password: process.env.SOLARIS_PASSWORD,
        cookie: process.env.SOLARIS_COOKIE,
        maxRequestsPerSecond: rps,
    });
    await client.login();

    const targetIds: string[] = [...games];
    if (discover) {
        console.log(
            `Discovering finished Official Standard 10p FFA games (types=${[...allowedTypes].join(",")}, badgeProfiles=${badgeUsersLimit})...`,
        );
        const disc = await discoverFinishedStandardGames({
            client,
            outDir,
            allowedTypes,
            badgeUsersLimit,
            maxAgeDays,
            skipExisting: !overwrite,
            dryRun,
        });
        console.log(
            `Discovery complete: ${disc.discovered.length} new exportable game(s) found, ` +
                `${disc.skippedExisting} already in ${outDir}, ` +
                `${disc.activeWatchedCount} active 10p Standard game(s)${dryRun ? " (dry-run: watchlist not modified)" : " saved to watchlist"}.`,
        );
        for (const g of disc.discovered) {
            console.log(
                `  + ${g.gameId}  [${g.type}]  ticks=${String(g.tick).padStart(4)}  ended=${g.endDate.slice(0, 10)}  via=${g.discoveredVia.padEnd(16)}  "${g.name}"`,
            );
        }
        if (dryRun) {
            return;
        }
        const limited = disc.discovered.slice(0, maxGames);
        for (const g of limited) {
            if (!targetIds.includes(g.gameId)) {
                targetIds.push(g.gameId);
            }
        }
    }

    if (targetIds.length === 0) {
        console.log("Nothing new to export.");
        return;
    }

    const engine = new SimEngine();
    let failedCount = 0;

    for (const gameId of targetIds) {
        const outPath = opts.out
            ? String(opts.out)
            : path.join(outDir, `g_${gameId}.sbd`);
        if (!overwrite && !opts.out && fs.existsSync(outPath)) {
            console.log(`Skipping ${gameId} (already exists at ${outPath}).`);
            removeFromWatchlistPending(outDir, gameId);
            continue;
        }
        try {
            await fetchAndExportGame({
                client,
                engine,
                gameId,
                outPath,
                step,
                cacheDir,
                allowUnfinished,
            });
            if (!opts.out) {
                removeFromWatchlistPending(outDir, gameId);
            }
        } catch (err: any) {
            failedCount++;
            console.error(
                `Failed to export ${gameId}: ${err?.message ?? String(err)} (continuing...)`,
            );
        }
    }

    if (failedCount > 0 && games.length > 0 && !discover) {
        process.exitCode = 1;
    }
}

if (require.main === module) {
    main().catch((err) => {
        console.error("exportFinishedGameSbd error:", err);
        process.exit(1);
    });
}
