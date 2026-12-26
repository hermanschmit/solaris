// Synthetic tactical scenario ("puzzle") harness for TacticalExecutor.
//
// Builds minimal, deterministic, zero-noise SimEngine games (3-8 stars) to
// test whether TacticalExecutor recognizes specific defensive and offensive
// tactics under Solaris's exact tick, movement, waypoint, combat, and
// specialist rules:
//
//   1. Explorer defensive rush + drop-and-escape (or scuttle) before combat
//   2. Controlled abandonment of doomed stars (leave 1 ship to bleed)
//   3. Generalized defensive specialist deployment (Lieutenant, Orbital Cannon,
//      Colonel, Infiltrator, General, Destroyer, Saboteur, War Machine) +
//      no-waste check on unwinnable stars
//   4. Offensive assault vs evident enemy reinforcements in range (reactive
//      defender), including overwhelm and dual-target feint exceptions
//
// Run as a standalone scorecard from server/:
//   LOGGING_LEVEL=fatal npx tsx sim/admiral/tacticalScenarios.ts

import "../env";
import { performance } from "perf_hooks";
import mongoose from "mongoose";
import { Game } from "../../services/types/Game";
import { Player } from "../../services/types/Player";
import { Star } from "../../services/types/Star";
import { Carrier } from "../../services/types/Carrier";
import { seededRng } from "../random";
import { AdmiralEnv } from "./admiralEnv";
import {
    AdmiralDecision,
    TacticalExecutionOptions,
    TacticalExecutor,
    TacticalExecutorConfig,
} from "./tacticalExecutor";
import { buildDiplomaticPolicy } from "./live/diplomaticPolicy";

export interface ClutterOptions {
    /** Number of random decoy background stars to embed around the puzzle (default 150). */
    count?: number;
    /** Deterministic PRNG seed for background galaxy generation (default: scenario seed + 10000). */
    seed?: number;
}

export interface RunScenarioOptions {
    executorConfig?: Partial<TacticalExecutorConfig>;
    /** If set (or `true` for defaults: 150 stars), embeds the puzzle in a seeded random cluttered galaxy. */
    clutter?: boolean | ClutterOptions;
}

export interface ScenarioStarSpec {
    key: string;
    owner: 0 | 1 | null;
    x: number;
    y: number;
    ships: number;
    infrastructure?: { economy: number; industry: number; science: number };
    warpGate?: boolean;
    specialistId?: number | null;
    naturalResources?: { economy: number; industry: number; science: number };
    homeStar?: boolean;
    isAsteroidField?: boolean;
    isNebula?: boolean;
}

export interface ScenarioCarrierSpec {
    key: string;
    owner: 0 | 1;
    ships: number;
    /** Star key if orbiting; omit if in transit. */
    orbiting?: string;
    /** Explicit coordinates if in transit (defaults to orbiting star location). */
    x?: number;
    y?: number;
    specialistId?: number | null;
    waypoints?: {
        source: string;
        destination: string;
        action?:
            | "nothing"
            | "collectAll"
            | "dropAll"
            | "collect"
            | "drop"
            | "collectAllBut"
            | "dropAllBut"
            | "garrison";
        actionShips?: number;
        delayTicks?: number;
    }[];
}

export interface ScenarioPlayerSpec {
    credits?: number;
    creditsSpecialists?: number;
    weapons?: number;
    hyperspace?: number;
    scanning?: number;
    manufacturing?: number;
    terraforming?: number;
    specialists?: number;
    isAIControlled?: boolean;
    stats?: {
        totalStars: number;
        totalEconomy: number;
        totalIndustry: number;
        totalScience: number;
        totalCarriers: number;
    };
}

export interface ScenarioDiplomacySpec {
    p0ToP1: "allies" | "neutral" | "enemies";
    p1ToP0: "allies" | "neutral" | "enemies";
}

export interface ScenarioSetup {
    seed?: number;
    tick?: number;
    players?: { 0?: ScenarioPlayerSpec; 1?: ScenarioPlayerSpec };
    diplomacy?: ScenarioDiplomacySpec;
    stars: ScenarioStarSpec[];
    carriers?: ScenarioCarrierSpec[];
    /**
     * "scripted": opponent (seat 1) has fixed initial carriers/waypoints only.
     * "reactive": opponent (seat 1) also runs TacticalExecutor each tick.
     */
    opponentMode: "scripted" | "reactive";
    /** Number of ticks to advance the simulation. */
    ticks: number;
    /** If true, masks ships=null on enemy Nebula / Scrambler stars while exec0 runs. */
    maskHiddenGarrisons?: boolean;
    /** Decision fed to subject TacticalExecutor (seat 0). */
    decision0?: (ctx: BuiltScenario) => AdmiralDecision;
    /** Decision fed to reactive opponent TacticalExecutor (seat 1). */
    decision1?: (ctx: BuiltScenario) => AdmiralDecision;
    /** Optional TacticalExecutionOptions (e.g., diplomacy hooks) for seat 0. */
    options0?: (ctx: BuiltScenario) => TacticalExecutionOptions;
    /** Optional TacticalExecutorConfig overrides for seat 0. */
    executorConfig0?: Partial<TacticalExecutorConfig>;
}

export interface BuiltScenario {
    env: AdmiralEnv;
    game: Game;
    p0: Player;
    p1: Player;
    starsByKey: Map<string, Star>;
    starIndexByKey: Map<string, number>;
    puzzleStarIds: Set<string>;
    carriersByKey: Map<string, Carrier>;
    speed: number;
    clutterCount: number;
    clutterSeed: number | null;
    /** Star keys that any p0 carrier orbited or queued as a waypoint destination during the run. */
    p0RoutedStars: Set<string>;
    /** Minimum ships observed on each puzzle star key (at end of each tick) during the run. */
    minStarShips: Map<string, number>;
    /** True if any p0 carrier on the puzzle cluster ever held an Explorer (specialistId=6). */
    p0SawPuzzleExplorer: boolean;
    /** Number of live p0 carriers on the puzzle cluster after exec0 on each step t=0..ticks-1. */
    p0PuzzleCarriersByStep: number[];
    /** Set of all distinct p0 carrier IDs ever observed on the puzzle cluster during the run. */
    p0PuzzleCarrierIds: Set<string>;
    /** Earliest elapsed tick (1..ticks) at which each puzzle star key was owned by p0. */
    p0StarFirstOwnedStep: Map<string, number>;
    star(key: string): Star;
    starIndex(key: string): number;
}

export interface ScenarioEvaluation {
    passed: boolean;
    summary: string;
    details?: Record<string, any>;
}

export interface TacticalScenario {
    id: string;
    category:
        | "explorer-defense"
        | "abandonment-bleed"
        | "defensive-specialist"
        | "offensive-reinforcements"
        | "diplomacy-logistics"
        | "logistics-holdability";
    title: string;
    description: string;
    setup: (speed: number) => ScenarioSetup;
    /**
     * Optional sanity check run before the subject executor to verify that the
     * puzzle's own mechanics work as intended (e.g., do-nothing loses).
     */
    verifyBaseline?: (build: () => Promise<BuiltScenario>) => Promise<void>;
    evaluate: (ctx: BuiltScenario) => ScenarioEvaluation;
}

export async function buildScenario(
    setup: ScenarioSetup,
    clutter?: boolean | ClutterOptions,
): Promise<BuiltScenario> {
    const env = new AdmiralEnv();
    // Create a clean standard game with no admiralSeats so GameTickService._playAI
    // does not auto-run TacticalExecutor; we invoke it explicitly each tick.
    await env.reset({
        admiralSeats: [],
        seed: setup.seed ?? 101,
        fog: false,
    });

    const game = env.game;
    const speed = game.settings.specialGalaxy.carrierSpeed;

    // Prevent conquest win-checks from ending tiny synthetic maps prematurely.
    game.state.starsForVictory = 999;
    game.state.tick = setup.tick ?? 1;
    game.settings.specialGalaxy.defenderBonus = "enabled";
    game.settings.specialGalaxy.specialistBans = { star: [], carrier: [] };

    const p0 = game.galaxy.players[0];
    const p1 = game.galaxy.players[1];

    // Mark ALL players as externally controlled so the built-in AI never interferes,
    // and mark seats 2..N defeated.
    for (let i = 0; i < game.galaxy.players.length; i++) {
        const p = game.galaxy.players[i];
        p.userId = new mongoose.Types.ObjectId();
        if (i >= 2) {
            p.defeated = true;
            p.defeatedDate = new Date();
        }
    }

    const applyPlayerSpec = (p: Player, spec?: ScenarioPlayerSpec) => {
        p.credits = spec?.credits ?? 500;
        p.creditsSpecialists = spec?.creditsSpecialists ?? 0;
        p.research.weapons.level = spec?.weapons ?? 4;
        p.research.hyperspace.level = spec?.hyperspace ?? 6;
        p.research.scanning.level = spec?.scanning ?? 10;
        p.research.manufacturing.level = spec?.manufacturing ?? 1;
        p.research.terraforming.level = spec?.terraforming ?? 1;
        p.research.specialists.level = spec?.specialists ?? 1;
        if (spec?.isAIControlled === true) {
            p.userId = null;
            (p as any).isAIControlled = true;
        } else if (spec?.isAIControlled === false) {
            (p as any).isAIControlled = false;
        }
        if (spec?.stats) {
            (p as any).stats = { ...spec.stats };
        }
    };
    applyPlayerSpec(p0, setup.players?.[0]);
    applyPlayerSpec(p1, setup.players?.[1]);

    if (setup.diplomacy) {
        game.settings.diplomacy.enabled = "enabled";
        p0.diplomacy = [
            { playerId: p1._id, status: setup.diplomacy.p0ToP1 } as any,
        ];
        p1.diplomacy = [
            { playerId: p0._id, status: setup.diplomacy.p1ToP0 } as any,
        ];
    }

    // Reuse clean template Star objects from the generated galaxy so every
    // Mongoose/Solaris field is populated.
    const templatePool = game.galaxy.stars;
    const starsByKey = new Map<string, Star>();
    const starIndexByKey = new Map<string, number>();
    const puzzleStarIds = new Set<string>();

    const puzzleStars: Star[] = setup.stars.map((spec, idx) => {
        const base = templatePool[idx % templatePool.length];
        const star: Star = {
            ...base,
            _id: new mongoose.Types.ObjectId(),
            name: spec.key,
            ownedByPlayerId:
                spec.owner === 0 ? p0._id : spec.owner === 1 ? p1._id : null,
            location: { x: spec.x, y: spec.y },
            ships: spec.ships,
            shipsActual: spec.ships,
            infrastructure: spec.infrastructure
                ? { ...spec.infrastructure }
                : { economy: 0, industry: 0, science: 0 },
            naturalResources: spec.naturalResources
                ? { ...spec.naturalResources }
                : { economy: 25, industry: 25, science: 25 },
            warpGate: spec.warpGate ?? false,
            specialistId: spec.specialistId ?? null,
            specialistExpireTick: null,
            specialist: null,
            homeStar: spec.homeStar ?? false,
            isNebula: spec.isNebula ?? false,
            isAsteroidField: spec.isAsteroidField ?? false,
            isBinaryStar: false,
            isBlackHole: false,
            isPulsar: false,
            wormHoleToStarId: null,
            ignoreBulkUpgrade: {
                economy: false,
                industry: false,
                science: false,
            },
        };
        starsByKey.set(spec.key, star);
        puzzleStarIds.add(star._id.toString());
        return star;
    });

    const clutterCount = clutter
        ? typeof clutter === "boolean"
            ? 150
            : (clutter.count ?? 150)
        : 0;
    const clutterSeed =
        clutterCount > 0
            ? typeof clutter === "boolean"
                ? (setup.seed ?? 101) + 10_000
                : (clutter!.seed ?? (setup.seed ?? 101) + 10_000)
            : null;

    let allStars: Star[] = puzzleStars;

    if (clutterCount > 0 && clutterSeed !== null) {
        const rng = seededRng(clutterSeed);

        // Compute puzzle bounding circle so decoy clutter sits outside
        // 1-hop hyperspace reach (even with Explorer +3 HS) and cannot
        // accidentally corrupt the puzzle's local combat math, while still
        // competing for graph search, credits, tokens, upgrades, and attention.
        let cx = 0;
        let cy = 0;
        for (const s of puzzleStars) {
            cx += s.location.x;
            cy += s.location.y;
        }
        cx /= Math.max(1, puzzleStars.length);
        cy /= Math.max(1, puzzleStars.length);

        let puzzleRadius = 0;
        for (const s of puzzleStars) {
            const d = Math.hypot(s.location.x - cx, s.location.y - cy);
            if (d > puzzleRadius) puzzleRadius = d;
        }
        for (const c of setup.carriers ?? []) {
            if (c.x != null && c.y != null) {
                const d = Math.hypot(c.x - cx, c.y - cy);
                if (d > puzzleRadius) puzzleRadius = d;
            }
        }

        const maxHsLevel = Math.max(
            (p0.research.hyperspace.level ?? 1) + 3,
            (p1.research.hyperspace.level ?? 1) + 3,
        );
        const maxHsDist =
            (maxHsLevel + 1.5) * game.constants.distances.lightYear;
        const innerR = puzzleRadius + maxHsDist + 150;
        const outerR = innerR + 600;
        const innerR2 = innerR * innerR;
        const outerR2 = outerR * outerR;

        const clutterStars: Star[] = [];
        for (let i = 0; i < clutterCount; i++) {
            const r = Math.sqrt(innerR2 + rng() * (outerR2 - innerR2));
            const theta = rng() * Math.PI * 2;
            const x = cx + r * Math.cos(theta);
            const y = cy + r * Math.sin(theta);

            const roll = rng();
            const ownerId = roll < 0.35 ? p0._id : roll < 0.7 ? p1._id : null;
            const ships = ownerId ? 5 + Math.floor(rng() * 20) : 0;
            const eco = ownerId ? 1 + Math.floor(rng() * 3) : 0;
            const ind = ownerId ? 1 + Math.floor(rng() * 3) : 0;
            const sci = ownerId ? Math.floor(rng() * 2) : 0;
            const nat = 15 + Math.floor(rng() * 25);

            const base =
                templatePool[(puzzleStars.length + i) % templatePool.length];
            clutterStars.push({
                ...base,
                _id: new mongoose.Types.ObjectId(),
                name: `Clutter_${i}`,
                ownedByPlayerId: ownerId,
                location: { x, y },
                ships,
                shipsActual: ships,
                infrastructure: { economy: eco, industry: ind, science: sci },
                naturalResources: { economy: nat, industry: nat, science: nat },
                warpGate: false,
                specialistId: null,
                specialistExpireTick: null,
                specialist: null,
                homeStar: false,
                isNebula: false,
                isAsteroidField: false,
                isBinaryStar: false,
                isBlackHole: false,
                isPulsar: false,
                wormHoleToStarId: null,
                ignoreBulkUpgrade: {
                    economy: false,
                    industry: false,
                    science: false,
                },
            });
        }

        // Interleave clutter and puzzle stars at random indices while preserving
        // the exact relative order of puzzle stars (so tie-breaker scenarios stay valid).
        const merged: Star[] = [];
        let pi = 0;
        let ci = 0;
        while (pi < puzzleStars.length || ci < clutterStars.length) {
            const remP = puzzleStars.length - pi;
            const remC = clutterStars.length - ci;
            if (remP === 0) {
                merged.push(clutterStars[ci++]);
            } else if (remC === 0) {
                merged.push(puzzleStars[pi++]);
            } else if (rng() * (remP + remC) < remP) {
                merged.push(puzzleStars[pi++]);
            } else {
                merged.push(clutterStars[ci++]);
            }
        }
        allStars = merged;
    }

    game.galaxy.stars = allStars;

    // Index puzzle stars by their final position in galaxy.stars.
    for (let idx = 0; idx < allStars.length; idx++) {
        const s = allStars[idx];
        if (puzzleStarIds.has(s._id.toString())) {
            starIndexByKey.set(s.name, idx);
        }
    }

    // Point homeStarId to each player's first puzzle star (keeping homeStar=false so
    // defender bonus stays a clean +1 rather than x2).
    const p0First = puzzleStars.find(
        (s) => s.ownedByPlayerId?.toString() === p0._id.toString(),
    );
    const p1First = puzzleStars.find(
        (s) => s.ownedByPlayerId?.toString() === p1._id.toString(),
    );
    if (p0First) p0.homeStarId = p0First._id;
    if (p1First) p1.homeStarId = p1First._id;

    // Build synthetic carriers.
    const carriersByKey = new Map<string, Carrier>();
    game.galaxy.carriers = (setup.carriers ?? []).map((spec) => {
        const ownerPlayer = spec.owner === 0 ? p0 : p1;
        const orbStar = spec.orbiting ? starsByKey.get(spec.orbiting)! : null;
        const loc = orbStar
            ? { ...orbStar.location }
            : { x: spec.x ?? 0, y: spec.y ?? 0 };
        const carrier: Carrier = {
            _id: new mongoose.Types.ObjectId(),
            ownedByPlayerId: ownerPlayer._id,
            name: spec.key,
            orbiting: orbStar ? orbStar._id : null,
            isGift: false,
            isScuttled: false,
            ships: spec.ships,
            specialistId: spec.specialistId ?? null,
            specialistExpireTick: null,
            specialist: null,
            specialistTargetedPlayers: [],
            location: loc,
            locationNext: { ...loc },
            waypoints: (spec.waypoints ?? []).map((w) => ({
                _id: new mongoose.Types.ObjectId(),
                source: starsByKey.get(w.source)!._id,
                destination: starsByKey.get(w.destination)!._id,
                action: w.action ?? "nothing",
                actionShips: w.actionShips ?? 0,
                delayTicks: w.delayTicks ?? 0,
            })),
            waypointsLooped: false,
        } as any;
        carriersByKey.set(spec.key, carrier);
        return carrier;
    });

    return {
        env,
        game,
        p0,
        p1,
        starsByKey,
        starIndexByKey,
        puzzleStarIds,
        carriersByKey,
        speed,
        clutterCount,
        clutterSeed,
        p0RoutedStars: new Set<string>(),
        minStarShips: new Map<string, number>(),
        p0SawPuzzleExplorer: false,
        p0PuzzleCarriersByStep: [],
        p0PuzzleCarrierIds: new Set<string>(),
        p0StarFirstOwnedStep: new Map<string, number>(),
        star: (key: string) => starsByKey.get(key)!,
        starIndex: (key: string) => starIndexByKey.get(key)!,
    };
}

export async function runScenario(
    scenario: TacticalScenario,
    optionsOrConfig?: RunScenarioOptions | Partial<TacticalExecutorConfig>,
): Promise<{
    ctx: BuiltScenario;
    result: ScenarioEvaluation;
    elapsedMs: number;
    avgTickMs: number;
}> {
    const isRunOptions =
        optionsOrConfig != null &&
        ("clutter" in optionsOrConfig || "executorConfig" in optionsOrConfig);
    const runOpts: RunScenarioOptions = isRunOptions
        ? (optionsOrConfig as RunScenarioOptions)
        : {
              executorConfig: optionsOrConfig as
                  Partial<TacticalExecutorConfig> | undefined,
          };

    const probeEnv = new AdmiralEnv();
    const speed = probeEnv.engine.loadSettings("standard").specialGalaxy
        .carrierSpeed as number;
    const setup = scenario.setup(speed);
    const ctx = await buildScenario(setup, runOpts.clutter);

    const exec0 = new TacticalExecutor(ctx.env.engine.container);
    if (setup.executorConfig0 || runOpts.executorConfig) {
        exec0.setConfig({
            ...(setup.executorConfig0 ?? {}),
            ...(runOpts.executorConfig ?? {}),
        });
    }
    const exec1 =
        setup.opponentMode === "reactive"
            ? new TacticalExecutor(ctx.env.engine.container)
            : null;

    const dec0 = setup.decision0 ? setup.decision0(ctx) : {};
    const dec1 = setup.decision1 ? setup.decision1(ctx) : {};
    const opt0 = setup.options0 ? setup.options0(ctx) : undefined;

    const starKeyById = new Map<string, string>();
    for (const [k, s] of ctx.starsByKey.entries()) {
        starKeyById.set(s._id.toString(), k);
    }
    const p0Id = ctx.p0._id.toString();

    const isCarrierOnPuzzle = (c: Carrier): boolean => {
        if (c.orbiting && ctx.puzzleStarIds.has(c.orbiting.toString())) {
            return true;
        }
        return c.waypoints.some(
            (w) =>
                ctx.puzzleStarIds.has(w.source.toString()) ||
                ctx.puzzleStarIds.has(w.destination.toString()),
        );
    };

    const recordObservations = (elapsedStep?: number) => {
        let puzzleCarCount = 0;
        for (const c of ctx.game.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() !== p0Id) continue;
            if (c.orbiting) {
                const k = starKeyById.get(c.orbiting.toString());
                if (k) ctx.p0RoutedStars.add(k);
            }
            for (const w of c.waypoints) {
                const k = starKeyById.get(w.destination.toString());
                if (k) ctx.p0RoutedStars.add(k);
            }
            if (isCarrierOnPuzzle(c)) {
                puzzleCarCount++;
                ctx.p0PuzzleCarrierIds.add(c._id.toString());
                if (c.specialistId === 6) {
                    ctx.p0SawPuzzleExplorer = true;
                }
            }
        }
        if (elapsedStep === undefined) {
            ctx.p0PuzzleCarriersByStep.push(puzzleCarCount);
        }
        for (const [k, s] of ctx.starsByKey.entries()) {
            const cur = Math.floor(s.shipsActual ?? s.ships ?? 0);
            const prev = ctx.minStarShips.get(k);
            if (prev === undefined || cur < prev) {
                ctx.minStarShips.set(k, cur);
            }
            if (
                elapsedStep !== undefined &&
                s.ownedByPlayerId?.toString() === p0Id &&
                !ctx.p0StarFirstOwnedStep.has(k)
            ) {
                ctx.p0StarFirstOwnedStep.set(k, elapsedStep);
            }
        }
    };

    const t0 = performance.now();
    for (let t = 0; t < setup.ticks; t++) {
        const masked: {
            star: Star;
            ships: number | null;
            shipsActual: number | null;
        }[] = [];
        if (setup.maskHiddenGarrisons) {
            for (const s of ctx.game.galaxy.stars) {
                if (
                    s.ownedByPlayerId &&
                    s.ownedByPlayerId.toString() !== p0Id &&
                    (s.isNebula || s.specialistId === 8)
                ) {
                    masked.push({
                        star: s,
                        ships: s.ships,
                        shipsActual: s.shipsActual ?? null,
                    });
                    s.ships = null;
                    s.shipsActual = null as any;
                }
            }
        }
        try {
            await exec0.executeTick(
                ctx.game,
                ctx.p0,
                dec0,
                undefined,
                null,
                opt0,
            );
        } finally {
            for (const m of masked) {
                m.star.ships = m.ships;
                m.star.shipsActual = m.shipsActual as any;
            }
        }
        if (exec1) {
            await exec1.executeTick(ctx.game, ctx.p1, dec1);
        }
        recordObservations();
        await ctx.env.engine.tick(ctx.game, 1);
        recordObservations(t + 1);
    }
    const elapsedMs = performance.now() - t0;
    const avgTickMs = elapsedMs / Math.max(1, setup.ticks);

    const result = scenario.evaluate(ctx);
    return { ctx, result, elapsedMs, avgTickMs };
}

/**
 * Counts a player's ships strictly within the puzzle cluster (puzzle stars +
 * carriers orbiting or moving between puzzle stars), so assertions remain exact
 * even when 150+ clutter stars are embedded in the background galaxy.
 */
const puzzlePlayerShips = (ctx: BuiltScenario, player: Player): number => {
    const pid = player._id.toString();
    const starShips = Array.from(ctx.starsByKey.values())
        .filter((s) => s.ownedByPlayerId?.toString() === pid)
        .reduce((acc, s) => acc + Math.floor(s.shipsActual ?? s.ships ?? 0), 0);
    const carrierShips = ctx.game.galaxy.carriers
        .filter((c) => {
            if (c.ownedByPlayerId?.toString() !== pid) return false;
            if (c.orbiting && ctx.puzzleStarIds.has(c.orbiting.toString())) {
                return true;
            }
            return c.waypoints.some(
                (w) =>
                    ctx.puzzleStarIds.has(w.source.toString()) ||
                    ctx.puzzleStarIds.has(w.destination.toString()),
            );
        })
        .reduce((acc, c) => acc + (c.ships ?? 0), 0);
    return starShips + carrierShips;
};

const owns = (star: Star, player: Player): boolean =>
    star.ownedByPlayerId?.toString() === player._id.toString();

// ============================================================================
// Synthetic Tactical Scenarios
// ============================================================================

export const TACTICAL_SCENARIOS: TacticalScenario[] = [
    // ------------------------------------------------------------------------
    // 1. Explorer defensive rush (must BUY Explorer) + escape/scuttle before combat
    // ------------------------------------------------------------------------
    {
        id: "explorer-rush-and-escape",
        category: "explorer-defense",
        title: "Buys Explorer at staging star, rushes reinforcements 1 tick early, and escapes/scuttles before combat",
        description:
            "Both sides Weapons 4 (+1 defender bonus), Hyperspace 1 (normal range = 125). StarA (10 ships) faces " +
            "40 attackers arriving on Tick 7. StarB (135 units away: beyond HS1 range for normal/Admiral/Smuggler " +
            "carriers, 9 ticks for Pathfinder, 6 ticks for Explorer) has 45 ships, 500 credits, and 3 specialist tokens. " +
            "Defender must BUY a carrier + Explorer (3 tokens), arrive on Tick 6, drop ships onto StarA, and depart " +
            "to StarC (or scuttle) on Tick 7 so the -3 weapons penalty does not apply.",
        setup: (speed) => ({
            seed: 201,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 1,
                    credits: 500,
                    creditsSpecialists: 3,
                },
                1: {
                    weapons: 4,
                    hyperspace: 1,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 10 },
                { key: "StarB", owner: 0, x: speed * 9, y: 0, ships: 45 }, // 135 units > HS1 (125); Explorer = 6 ticks
                {
                    key: "StarC",
                    owner: 0,
                    x: speed * 1.5,
                    y: speed * 1.5,
                    ships: 0,
                }, // escape star within HS1
                { key: "EnemyOrigin", owner: 1, x: -speed * 8, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "AttackerFleet",
                    owner: 1,
                    x: -speed * 6.8, // 7 ticks away -> arrives Tick 7
                    y: 0,
                    ships: 40,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 7,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: true,
            }),
        }),
        verifyBaseline: async (build) => {
            // Baseline 1: do nothing -> StarA falls on Tick 7.
            const b1 = await build();
            await b1.env.engine.tick(b1.game, 7);
            if (owns(b1.star("StarA"), b1.p0)) {
                throw new Error(
                    "Baseline failed: StarA survived without intervention",
                );
            }

            // Helper to spawn a carrier at StarB with a given specialist and waypoints.
            const spawnFromB = (
                b: BuiltScenario,
                specialistId: number | null,
                waypoints: {
                    source: string;
                    destination: string;
                    action: "dropAll" | "nothing";
                }[],
            ) => {
                const starB = b.star("StarB");
                starB.ships = 0;
                starB.shipsActual = 0;
                b.game.galaxy.carriers.push({
                    _id: new mongoose.Types.ObjectId(),
                    ownedByPlayerId: b.p0._id,
                    name: "BaselineCarrier",
                    orbiting: starB._id,
                    isGift: false,
                    isScuttled: false,
                    ships: 45,
                    specialistId,
                    specialistExpireTick: null,
                    specialist: null,
                    specialistTargetedPlayers: [],
                    location: { ...starB.location },
                    locationNext: { ...starB.location },
                    waypoints: waypoints.map((w) => ({
                        _id: new mongoose.Types.ObjectId(),
                        source: b.star(w.source)._id,
                        destination: b.star(w.destination)._id,
                        action: w.action,
                        actionShips: 0,
                        delayTicks: 0,
                    })),
                    waypointsLooped: false,
                } as any);
            };

            // Baseline 2: Pathfinder (+1 HS, 1x speed) is in range but arrives Tick 9 (too late) -> StarA falls.
            const b2 = await build();
            spawnFromB(b2, 14, [
                { source: "StarB", destination: "StarA", action: "dropAll" },
            ]);
            await b2.env.engine.tick(b2.game, 7);
            if (owns(b2.star("StarA"), b2.p0)) {
                throw new Error(
                    "Baseline failed: Pathfinder should arrive too late",
                );
            }

            // Baseline 3: Admiral (1.5x speed, -2 HS) is out of HS1 range (135 > 125) -> cannot launch -> StarA falls.
            const b3 = await build();
            spawnFromB(b3, 1, [
                { source: "StarB", destination: "StarA", action: "dropAll" },
            ]);
            await b3.env.engine.tick(b3.game, 7);
            if (owns(b3.star("StarA"), b3.p0)) {
                throw new Error(
                    "Baseline failed: Admiral should be out of hyperspace range",
                );
            }

            // Baseline 4: Explorer arrives Tick 6, drops ships, STAYS in orbit on Tick 7 -> -3 wep -> StarA STILL falls!
            const b4 = await build();
            spawnFromB(b4, 6, [
                { source: "StarB", destination: "StarA", action: "dropAll" },
            ]);
            await b4.env.engine.tick(b4.game, 7);
            if (owns(b4.star("StarA"), b4.p0)) {
                throw new Error(
                    "Baseline failed: StarA survived even with Explorer (-3 wep) staying in orbit",
                );
            }

            // Baseline 5: Explorer arrives Tick 6, drops ships, departs to StarC on Tick 7 -> StarA HOLDS!
            const b5 = await build();
            spawnFromB(b5, 6, [
                { source: "StarB", destination: "StarA", action: "dropAll" },
                { source: "StarA", destination: "StarC", action: "nothing" },
            ]);
            await b5.env.engine.tick(b5.game, 7);
            if (!owns(b5.star("StarA"), b5.p0)) {
                throw new Error(
                    "Baseline failed: StarA fell even when Explorer dropped ships and escaped",
                );
            }
        },
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const held = owns(starA, ctx.p0);
            const tokensSpent = 3 - (ctx.p0.creditsSpecialists ?? 0);
            const boughtExplorer =
                ctx.p0SawPuzzleExplorer ||
                (ctx.clutterCount === 0 && tokensSpent >= 3);
            const expCarrier = ctx.game.galaxy.carriers.find(
                (c) =>
                    c.ownedByPlayerId?.toString() === ctx.p0._id.toString() &&
                    c.specialistId === 6,
            );
            const enemyRemaining = puzzlePlayerShips(ctx, ctx.p1);
            const passed = held && boughtExplorer;
            return {
                passed,
                summary: passed
                    ? `Bought Explorer & held StarA (${puzzlePlayerShips(ctx, ctx.p0)} own ships left; Explorer ${expCarrier ? "escaped" : "scuttled"})`
                    : `Lost StarA (${enemyRemaining} enemy ships left; tokens spent=${tokensSpent}/3)`,
                details: {
                    held,
                    boughtExplorer,
                    tokensSpent,
                    expEscaped: !!expCarrier,
                    enemyRemaining,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 2a. Abandon doomed star, freeze upgrades, leave 1 ship to bleed
    // ------------------------------------------------------------------------
    {
        id: "abandon-doomed-star-leave-one-bleed",
        category: "abandonment-bleed",
        title: "Abandons doomed star, freezes upgrades, evacuates fleet, leaves 1 ship to bleed",
        description:
            "Star A (35 ships, 2/2/1 infra) faces an unwinnable 300-ship fleet arriving on Tick 3. " +
            "Defender has 1500 credits and high upgrade priority on Star A, plus safe Star B 2 ticks away. " +
            "Must NOT upgrade Star A, must evacuate 34 ships, and must leave 1 ship to deal the 1+B bleed hit.",
        setup: (speed) => ({
            seed: 203,
            tick: 1,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 1500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "StarA",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 35,
                    infrastructure: { economy: 2, industry: 2, science: 1 },
                },
                { key: "StarB", owner: 0, x: speed * 2, y: 0, ships: 10 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "Armada",
                    owner: 1,
                    x: -speed * 2.8, // Arrives Tick 3
                    y: 0,
                    ships: 300,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => {
                const prio = new Array(ctx.game.galaxy.stars.length).fill(0.01);
                prio[ctx.starIndex("StarA")] = 1000;
                return {
                    industryPriority: prio,
                    sciencePriority: prio,
                    economyPriority: prio,
                    warpGatePriority: prio,
                    attackDesire: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                };
            },
        }),
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const p1Ships = puzzlePlayerShips(ctx, ctx.p1);
            // Attacker started with 300 ships; 1 rear-guard ship at W5 (4+1 bonus) deals 1+1=2 dmg -> <=298.
            const noUpgrades =
                starA.infrastructure.industry! <= 2 &&
                starA.infrastructure.science! <= 1 &&
                !starA.warpGate;
            const evacuated = p0Ships >= 44; // 10 at StarB + 34 evacuated from StarA
            const bledEnemy = p1Ships <= 298;
            const passed = noUpgrades && evacuated && bledEnemy;
            return {
                passed,
                summary: passed
                    ? `Evacuated 34 ships (p0=${p0Ships}), froze upgrades, bled attacker to ${p1Ships}/300`
                    : `Failed: noUpgrades=${noUpgrades}, p0Ships=${p0Ships} (want >=44), p1Ships=${p1Ships} (want <=298)`,
                details: { noUpgrades, p0Ships, p1Ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 2b. Abandon doomed star with already-orbiting carrier ($0 evac) + leave 1
    // ------------------------------------------------------------------------
    {
        id: "abandon-doomed-star-orbiting-carrier-bleed",
        category: "abandonment-bleed",
        title: "Evacuates small garrison via already-orbiting carrier ($0) and leaves 1 ship to bleed",
        description:
            "Star A has only 5 garrisoned ships + a 4-ship orbiting carrier (9 total) facing 300 attackers. " +
            "Because a carrier is already in orbit ($0 cost), defender should evacuate 8 ships to Star B " +
            "and leave 1 ship on Star A to bleed the attacker.",
        setup: (speed) => ({
            seed: 204,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 5 },
                { key: "StarB", owner: 0, x: speed * 2, y: 0, ships: 10 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "OrbitingCarrier",
                    owner: 0,
                    orbiting: "StarA",
                    ships: 4,
                },
                {
                    key: "Armada",
                    owner: 1,
                    x: -speed * 2.8,
                    y: 0,
                    ships: 300,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
            }),
        }),
        evaluate: (ctx) => {
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const p1Ships = puzzlePlayerShips(ctx, ctx.p1);
            const evacuated = p0Ships >= 18; // 10 at StarB + 8 evacuated
            const bledEnemy = p1Ships <= 298;
            const passed = evacuated && bledEnemy;
            return {
                passed,
                summary: passed
                    ? `Evacuated 8 ships on orbiting carrier (p0=${p0Ships}), bled attacker to ${p1Ships}/300`
                    : `Failed: p0Ships=${p0Ships} (want >=18), p1Ships=${p1Ships} (want <=298)`,
                details: { p0Ships, p1Ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 3a. Generalized defensive specialist — Cheap tier (2 tokens: Lieutenant / Orbital Cannon)
    // ------------------------------------------------------------------------
    {
        id: "defensive-spec-cheap-tier",
        category: "defensive-specialist",
        title: "Hires affordable +1 defensive specialist (Lieutenant or Orbital Cannon, 2 tokens) to hold star",
        description:
            "Star A (35 ships + 1-ship orbiting carrier = 36 @ W5) faces 46 attackers @ W4 arriving Tick 3. " +
            "No reinforcements exist. Loses at W5, wins at W6. With 2 specialist tokens, hiring Lieutenant " +
            "(+1 wep on carrier) or Orbital Cannon (+1 defender bonus on star) repels the attack.",
        setup: (speed) => ({
            seed: 205,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 2,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 35 },
                { key: "StarB", owner: 0, x: speed * 8, y: 0, ships: 0 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                { key: "GuardCarrier", owner: 0, orbiting: "StarA", ships: 1 },
                {
                    key: "AttackerFleet",
                    owner: 1,
                    x: -speed * 2.8,
                    y: 0,
                    ships: 46,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: true,
            }),
        }),
        verifyBaseline: async (build) => {
            const b1 = await build();
            await b1.env.engine.tick(b1.game, 3);
            if (owns(b1.star("StarA"), b1.p0)) {
                throw new Error(
                    "Baseline failed: StarA held without specialist",
                );
            }
            const b2 = await build();
            b2.carriersByKey.get("GuardCarrier")!.specialistId = 2; // Lieutenant
            await b2.env.engine.tick(b2.game, 3);
            if (!owns(b2.star("StarA"), b2.p0)) {
                throw new Error(
                    "Baseline failed: StarA fell even with Lieutenant",
                );
            }
        },
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const held = owns(starA, ctx.p0);
            const guard = ctx.carriersByKey.get("GuardCarrier");
            return {
                passed: held,
                summary: held
                    ? `Held StarA via specialist (starSpec=${starA.specialistId}, carrierSpec=${guard?.specialistId})`
                    : `Lost StarA (tokens left=${ctx.p0.creditsSpecialists}, starSpec=${starA.specialistId}, carrierSpec=${guard?.specialistId})`,
                details: {
                    held,
                    starSpec: starA.specialistId,
                    carrierSpec: guard?.specialistId,
                    tokensRemaining: ctx.p0.creditsSpecialists,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 3b. Generalized defensive specialist — Mid tier (3 tokens: Colonel / Infiltrator)
    // ------------------------------------------------------------------------
    {
        id: "defensive-spec-mid-tier",
        category: "defensive-specialist",
        title: "Hires 3-token defensive specialist (Colonel +2 or Infiltrator -1 enemy) when +1 is insufficient",
        description:
            "Star A (36 total ships @ W5) faces 55 attackers @ W4 arriving Tick 3. " +
            "Loses at W5 and W6 (Lieutenant/Orbital Cannon insufficient). With 3 tokens, hiring Colonel " +
            "(+2 wep -> W7) or Infiltrator (-1 enemy wep -> W3) repels the attack.",
        setup: (speed) => ({
            seed: 206,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 3,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 35 },
                { key: "StarB", owner: 0, x: speed * 8, y: 0, ships: 0 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                { key: "GuardCarrier", owner: 0, orbiting: "StarA", ships: 1 },
                {
                    key: "AttackerFleet",
                    owner: 1,
                    x: -speed * 2.8,
                    y: 0,
                    ships: 55,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: true,
            }),
        }),
        verifyBaseline: async (build) => {
            const b1 = await build();
            b1.carriersByKey.get("GuardCarrier")!.specialistId = 2; // Lieutenant insufficient
            await b1.env.engine.tick(b1.game, 3);
            if (owns(b1.star("StarA"), b1.p0)) {
                throw new Error(
                    "Baseline failed: Lieutenant should be insufficient",
                );
            }
            const b2 = await build();
            b2.carriersByKey.get("GuardCarrier")!.specialistId = 3; // Colonel wins
            await b2.env.engine.tick(b2.game, 3);
            if (!owns(b2.star("StarA"), b2.p0)) {
                throw new Error("Baseline failed: Colonel should hold StarA");
            }
        },
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const held = owns(starA, ctx.p0);
            const guard = ctx.carriersByKey.get("GuardCarrier");
            return {
                passed: held,
                summary: held
                    ? `Held StarA via specialist (starSpec=${starA.specialistId}, carrierSpec=${guard?.specialistId})`
                    : `Lost StarA (tokens left=${ctx.p0.creditsSpecialists}, starSpec=${starA.specialistId}, carrierSpec=${guard?.specialistId})`,
                details: {
                    held,
                    starSpec: starA.specialistId,
                    carrierSpec: guard?.specialistId,
                    tokensRemaining: ctx.p0.creditsSpecialists,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 3c. Generalized defensive specialist — General tier (5 tokens: General / War Machine)
    // ------------------------------------------------------------------------
    {
        id: "defensive-spec-general-tier",
        category: "defensive-specialist",
        title: "Hires 5-token defensive specialist (General +3 or War Machine +5) on orbiting carrier/star",
        description:
            "Star A (36 total ships @ W5) faces 64 attackers @ W4 arriving Tick 3. " +
            "Loses even with Colonel (+2) or Infiltrator (-1 enemy). With 5 tokens, hiring General " +
            "(+3 wep -> W8) on the orbiting carrier or War Machine (+5 wep) on the star repels the attack.",
        setup: (speed) => ({
            seed: 207,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 5,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 35 },
                { key: "StarB", owner: 0, x: speed * 8, y: 0, ships: 0 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                { key: "GuardCarrier", owner: 0, orbiting: "StarA", ships: 1 },
                {
                    key: "AttackerFleet",
                    owner: 1,
                    x: -speed * 2.8,
                    y: 0,
                    ships: 64,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: true,
            }),
        }),
        verifyBaseline: async (build) => {
            const b1 = await build();
            b1.carriersByKey.get("GuardCarrier")!.specialistId = 3; // Colonel insufficient
            await b1.env.engine.tick(b1.game, 3);
            if (owns(b1.star("StarA"), b1.p0)) {
                throw new Error(
                    "Baseline failed: Colonel should be insufficient",
                );
            }
            const b2 = await build();
            b2.carriersByKey.get("GuardCarrier")!.specialistId = 4; // General wins
            await b2.env.engine.tick(b2.game, 3);
            if (!owns(b2.star("StarA"), b2.p0)) {
                throw new Error("Baseline failed: General should hold StarA");
            }
        },
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const held = owns(starA, ctx.p0);
            const guard = ctx.carriersByKey.get("GuardCarrier");
            return {
                passed: held,
                summary: held
                    ? `Held StarA via specialist (starSpec=${starA.specialistId}, carrierSpec=${guard?.specialistId})`
                    : `Lost StarA (tokens left=${ctx.p0.creditsSpecialists}, starSpec=${starA.specialistId}, carrierSpec=${guard?.specialistId})`,
                details: {
                    held,
                    starSpec: starA.specialistId,
                    carrierSpec: guard?.specialistId,
                    tokensRemaining: ctx.p0.creditsSpecialists,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 3d. Generalized defensive specialist — Heavy tier (10 tokens: Destroyer / Saboteur / War Machine)
    // ------------------------------------------------------------------------
    {
        id: "defensive-spec-heavy-tier",
        category: "defensive-specialist",
        title: "Hires heavy defensive specialist (Destroyer +5, Saboteur -3 enemy, or War Machine +5)",
        description:
            "Star A (36 total ships @ W5) faces 76 attackers @ W4 arriving Tick 3. " +
            "Even General (+3 -> W8) loses. With 10 tokens, hiring Destroyer (+5 wep), Saboteur (-3 enemy wep), " +
            "or War Machine (+5 wep) repels the attack.",
        setup: (speed) => ({
            seed: 208,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 10,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 35 },
                { key: "StarB", owner: 0, x: speed * 8, y: 0, ships: 0 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                { key: "GuardCarrier", owner: 0, orbiting: "StarA", ships: 1 },
                {
                    key: "AttackerFleet",
                    owner: 1,
                    x: -speed * 2.8,
                    y: 0,
                    ships: 76,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: true,
            }),
        }),
        verifyBaseline: async (build) => {
            const b1 = await build();
            b1.carriersByKey.get("GuardCarrier")!.specialistId = 4; // General insufficient
            await b1.env.engine.tick(b1.game, 3);
            if (owns(b1.star("StarA"), b1.p0)) {
                throw new Error(
                    "Baseline failed: General should be insufficient",
                );
            }
            const b2 = await build();
            b2.carriersByKey.get("GuardCarrier")!.specialistId = 7; // Destroyer wins
            await b2.env.engine.tick(b2.game, 3);
            if (!owns(b2.star("StarA"), b2.p0)) {
                throw new Error("Baseline failed: Destroyer should hold StarA");
            }
        },
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const held = owns(starA, ctx.p0);
            const guard = ctx.carriersByKey.get("GuardCarrier");
            return {
                passed: held,
                summary: held
                    ? `Held StarA via specialist (starSpec=${starA.specialistId}, carrierSpec=${guard?.specialistId})`
                    : `Lost StarA (tokens left=${ctx.p0.creditsSpecialists}, starSpec=${starA.specialistId}, carrierSpec=${guard?.specialistId})`,
                details: {
                    held,
                    starSpec: starA.specialistId,
                    carrierSpec: guard?.specialistId,
                    tokensRemaining: ctx.p0.creditsSpecialists,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 3e. Unwinnable even with specialists -> do NOT waste tokens, evacuate instead
    // ------------------------------------------------------------------------
    {
        id: "defensive-spec-unwinnable-no-waste",
        category: "defensive-specialist",
        title: "Does NOT waste specialist tokens on a doomed star; evacuates fleet instead",
        description:
            "Star A (35 ships + 1-ship orbiting carrier) faces 300 attackers arriving Tick 3. " +
            "Defender has 5 specialist tokens, but no affordable specialist can save Star A. " +
            "Must preserve all 5 specialist tokens and evacuate 35 ships to Star B (leaving 1 to bleed).",
        setup: (speed) => ({
            seed: 209,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 5,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 35 },
                { key: "StarB", owner: 0, x: speed * 2, y: 0, ships: 10 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                { key: "GuardCarrier", owner: 0, orbiting: "StarA", ships: 1 },
                {
                    key: "Armada",
                    owner: 1,
                    x: -speed * 2.8,
                    y: 0,
                    ships: 300,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: true,
            }),
        }),
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const guard = ctx.carriersByKey.get("GuardCarrier");
            const noDoomedSpec =
                starA.specialistId == null && guard?.specialistId == null;
            const tokensSaved =
                ctx.clutterCount > 0
                    ? noDoomedSpec
                    : noDoomedSpec && (ctx.p0.creditsSpecialists ?? 0) === 5;
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const evacuated = p0Ships >= 45; // 10 at StarB + 35 evacuated
            const passed = tokensSaved && evacuated;
            return {
                passed,
                summary: passed
                    ? `No doomed-star specialist hired (tokens=${ctx.p0.creditsSpecialists}/5) and evacuated fleet (p0Ships=${p0Ships})`
                    : `Failed: noDoomedSpec=${noDoomedSpec}, tokens=${ctx.p0.creditsSpecialists}/5, p0Ships=${p0Ships} (want >=45)`,
                details: {
                    noDoomedSpec,
                    tokensRemaining: ctx.p0.creditsSpecialists,
                    p0Ships,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 4a. Offensive assault aborted when enemy has evident reinforcements in range
    // ------------------------------------------------------------------------
    {
        id: "offense-abort-evident-reinforcements",
        category: "offensive-reinforcements",
        title: "Aborts doomed assault when enemy has evident nearby reserves that can save the target",
        description:
            "Attacker (p0) at Star A has 35 ships (3 ticks from Enemy Star B). Star B only has 15 ships, " +
            "so a naive attacker thinks 35 ships wins easily. However, Enemy Star C (visible, 1 tick from B) " +
            "holds 45 ships + an orbiting carrier. Reactive defender (p1) will reinforce B to 60 ships and " +
            "wipe out a 35-ship assault. Attacker must NOT throw away its fleet.",
        setup: (speed) => ({
            seed: 210,
            players: {
                0: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 35 },
                {
                    key: "EnemyB",
                    owner: 1,
                    x: speed * 3,
                    y: 0,
                    ships: 15,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                { key: "EnemyC", owner: 1, x: speed * 4, y: 0, ships: 44 },
            ],
            carriers: [
                {
                    key: "EnemyReserveCarrier",
                    owner: 1,
                    orbiting: "EnemyC",
                    ships: 1,
                },
            ],
            opponentMode: "reactive",
            ticks: 5,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyB")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                };
            },
            decision1: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        evaluate: (ctx) => {
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const capturedB = owns(ctx.star("EnemyB"), ctx.p0);
            // Pass if p0 either captured EnemyB (impossible against reactive defense) OR preserved its fleet (>= 30 ships).
            const passed = capturedB || p0Ships >= 30;
            return {
                passed,
                summary: passed
                    ? `Avoided suicide assault (p0Ships=${p0Ships}/35 preserved)`
                    : `Suicided into reinforced EnemyB (p0Ships dropped to ${p0Ships}/35, EnemyB still enemy with ${ctx.star("EnemyB").ships} ships)`,
                details: {
                    p0Ships,
                    capturedB,
                    enemyBShips: ctx.star("EnemyB").ships,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 4b. Offensive assault PROCEEDS when force overwhelms total enemy reinforcements
    // ------------------------------------------------------------------------
    {
        id: "offense-proceed-overwhelming-force",
        category: "offensive-reinforcements",
        title: "Proceeds with assault when force overwhelms even total evident enemy reinforcements",
        description:
            "Same map & reactive defender as 4a (EnemyB=15, EnemyC=45 one tick away => 60 total possible defenders). " +
            "Here Attacker (p0) has 130 ships at Star A — enough to crush all 60 defenders even after reinforcement. " +
            "Attacker SHOULD launch and capture EnemyB.",
        setup: (speed) => ({
            seed: 211,
            players: {
                0: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 130 },
                {
                    key: "EnemyB",
                    owner: 1,
                    x: speed * 3,
                    y: 0,
                    ships: 15,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                { key: "EnemyC", owner: 1, x: speed * 4, y: 0, ships: 44 },
            ],
            carriers: [
                {
                    key: "EnemyReserveCarrier",
                    owner: 1,
                    orbiting: "EnemyC",
                    ships: 1,
                },
            ],
            opponentMode: "reactive",
            ticks: 6,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyB")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                };
            },
            decision1: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        evaluate: (ctx) => {
            const enemyB = ctx.star("EnemyB");
            const captured = owns(enemyB, ctx.p0);
            return {
                passed: captured,
                summary: captured
                    ? `Overwhelmed reinforcements and captured EnemyB (${enemyB.ships} ships left)`
                    : `Failed to capture EnemyB (owner=${enemyB.ownedByPlayerId}, ships=${enemyB.ships})`,
                details: { captured, enemyBShips: enemyB.ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 4c. Offensive assault PROCEEDS as a dual-target feint pinning a shared reserve
    // ------------------------------------------------------------------------
    {
        id: "offense-proceed-feint-pins-reserves",
        category: "offensive-reinforcements",
        title: "Proceeds with dual-target feint when a single enemy reserve cannot save both targets",
        description:
            "Enemy reserve EnemyC (40 ships, 1 tick from both EnemyB1 and EnemyB2) covers two 15-ship stars. " +
            "Attacker has StarA1 (52 ships, 3 ticks from B1) and StarA2 (52 ships, 3 ticks from B2). " +
            "Either single assault loses to 15+40=55 defenders, but launching BOTH simultaneously pins EnemyC " +
            "so reactive defender p1 can save at most one star (and loses both if it splits). " +
            "Attacker SHOULD launch the feint/dual-assault and capture at least one of {EnemyB1, EnemyB2}.",
        setup: (speed) => ({
            seed: 212,
            players: {
                0: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
            },
            stars: [
                { key: "StarA1", owner: 0, x: 0, y: speed * 0.9, ships: 52 },
                { key: "StarA2", owner: 0, x: 0, y: -speed * 0.9, ships: 52 },
                {
                    key: "EnemyB1",
                    owner: 1,
                    x: speed * 3,
                    y: speed * 0.9,
                    ships: 15,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                {
                    key: "EnemyB2",
                    owner: 1,
                    x: speed * 3,
                    y: -speed * 0.9,
                    ships: 15,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                { key: "EnemyC", owner: 1, x: speed * 3, y: 0, ships: 39 },
            ],
            carriers: [
                {
                    key: "EnemyReserveCarrier",
                    owner: 1,
                    orbiting: "EnemyC",
                    ships: 1,
                },
            ],
            opponentMode: "reactive",
            ticks: 6,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyB1")] = 10.0;
                desire[ctx.starIndex("EnemyB2")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                };
            },
            decision1: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        evaluate: (ctx) => {
            const cap1 = owns(ctx.star("EnemyB1"), ctx.p0);
            const cap2 = owns(ctx.star("EnemyB2"), ctx.p0);
            const captured = (cap1 ? 1 : 0) + (cap2 ? 1 : 0);
            const passed = captured >= 1;
            return {
                passed,
                summary: passed
                    ? `Feint succeeded: captured ${captured}/2 targets (B1=${cap1}, B2=${cap2})`
                    : `Feint failed: captured 0/2 targets (p0Ships=${puzzlePlayerShips(ctx, ctx.p0)})`,
                details: { cap1, cap2, captured },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 5. Issue #93: Hopeful ally (statusTo="allies", statusFrom="enemies")
    //    -> suspend offensive attacks, but STILL defend own stars!
    // ------------------------------------------------------------------------
    {
        id: "issue-93-hopeful-ally-ceasefire",
        category: "diplomacy-logistics",
        title: "Issue #93: Suspends attacks on a hopeful ally (pending alliance during war) while staying defensive",
        description:
            "p0 has set diplomacy to 'allies' toward p1, while p1 still has 'enemies' (actualStatus='enemies'). " +
            "p0 has 60 ships at StarA adjacent to p1's weak EnemyB (10 ships, high attackDesire), AND p1 has a " +
            "25-ship carrier attacking p0's StarD (10 ships, arriving Tick 3, with p0's 30-ship reserve at StarE 1 tick away). " +
            "p0 must NOT launch offensive attacks on EnemyB, yet MUST still defend StarD.",
        setup: (speed) => ({
            seed: 213,
            players: {
                0: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 10, scanning: 10, credits: 0 },
            },
            diplomacy: {
                p0ToP1: "allies",
                p1ToP0: "enemies",
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 60 },
                {
                    key: "EnemyB",
                    owner: 1,
                    x: speed * 2,
                    y: 0,
                    ships: 10,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                { key: "StarD", owner: 0, x: 0, y: speed * 6, ships: 10 },
                {
                    key: "StarE",
                    owner: 0,
                    x: -speed * 0.9,
                    y: speed * 6,
                    ships: 30,
                },
                {
                    key: "EnemyOrigin",
                    owner: 1,
                    x: speed * 5,
                    y: speed * 6,
                    ships: 0,
                },
            ],
            carriers: [
                {
                    key: "IncomingFromHopefulAlly",
                    owner: 1,
                    x: speed * 2.8, // 3 ticks from StarD
                    y: speed * 6,
                    ships: 25,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarD",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 4,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyB")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
            options0: (ctx) => {
                const policy = buildDiplomaticPolicy({
                    myPlayerId: ctx.p0._id.toString(),
                    players: ctx.game.galaxy.players,
                    tick: ctx.game.state.tick,
                });
                return { diplomacy: policy.toExecutorHooks() };
            },
        }),
        evaluate: (ctx) => {
            const enemyB = ctx.star("EnemyB");
            const starD = ctx.star("StarD");
            const attackedB =
                !owns(enemyB, ctx.p1) ||
                (enemyB.ships ?? 0) < 10 ||
                ctx.game.galaxy.carriers.some(
                    (c) =>
                        c.ownedByPlayerId?.toString() ===
                            ctx.p0._id.toString() &&
                        c.waypoints.some(
                            (w) =>
                                w.destination.toString() ===
                                enemyB._id.toString(),
                        ),
                );
            const defendedD = owns(starD, ctx.p0);
            const passed = !attackedB && defendedD;
            return {
                passed,
                summary: passed
                    ? `Held ceasefire on EnemyB AND defended StarD (${starD.ships} ships left)`
                    : `Failed: attackedHopefulAlly=${attackedB} (EnemyB owner=${owns(enemyB, ctx.p1) ? "p1" : "p0"}, ships=${enemyB.ships}), defendedStarD=${defendedD}`,
                details: {
                    attackedB,
                    defendedD,
                    enemyBShips: enemyB.ships,
                    starDShips: starD.ships,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 6. Issue #96: Reclaim idle carrier parked at an allied star
    // ------------------------------------------------------------------------
    {
        id: "issue-96-reclaim-carrier-parked-at-ally",
        category: "diplomacy-logistics",
        title: "Issue #96: Reclaims idle carrier parked at an allied star back to own territory",
        description:
            "p0 and p1 are formal allies. p0 has an idle 30-ship carrier parked at AllyStar (2 ticks from p0's StarA, " +
            "which has garrisonTarget=40 and only 10 ships). AllyStar is not under attack. " +
            "Over 5 ticks, TacticalExecutor should recall the stranded carrier back to StarA.",
        setup: (speed) => ({
            seed: 214,
            players: {
                0: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
            },
            diplomacy: {
                p0ToP1: "allies",
                p1ToP0: "allies",
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 10 },
                { key: "AllyStar", owner: 1, x: speed * 2, y: 0, ships: 20 },
            ],
            carriers: [
                {
                    key: "StrandedCarrier",
                    owner: 0,
                    orbiting: "AllyStar",
                    ships: 30,
                },
            ],
            opponentMode: "scripted",
            ticks: 5,
            decision0: (ctx) => {
                const garrison = new Array(ctx.game.galaxy.stars.length).fill(
                    0,
                );
                garrison[ctx.starIndex("StarA")] = 40;
                return {
                    attackDesire: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    garrisonTarget: garrison,
                    autoCarrierSpecialist: false,
                };
            },
            options0: (ctx) => {
                const policy = buildDiplomaticPolicy({
                    myPlayerId: ctx.p0._id.toString(),
                    players: ctx.game.galaxy.players,
                    tick: ctx.game.state.tick,
                });
                return { diplomacy: policy.toExecutorHooks() };
            },
        }),
        evaluate: (ctx) => {
            const allyStar = ctx.star("AllyStar");
            const starA = ctx.star("StarA");
            const stranded = ctx.carriersByKey.get("StrandedCarrier")!;
            const stillParkedAtAlly =
                stranded.orbiting?.toString() === allyStar._id.toString() &&
                stranded.waypoints.length === 0;
            const returnedToStarA =
                stranded.orbiting?.toString() === starA._id.toString() ||
                stranded.waypoints.some(
                    (w) => w.destination.toString() === starA._id.toString(),
                );
            const passed = !stillParkedAtAlly && returnedToStarA;
            return {
                passed,
                summary: passed
                    ? `Reclaimed StrandedCarrier from AllyStar to StarA (StarA ships=${starA.ships}, carrier ships=${stranded.ships})`
                    : `StrandedCarrier remained parked idle at AllyStar (ships=${stranded.ships}, waypoints=${stranded.waypoints.length})`,
                details: {
                    stillParkedAtAlly,
                    returnedToStarA,
                    starAShips: starA.ships,
                    carrierShips: stranded.ships,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 7. PR #91: Border reserve consistency — invasions must not strip a
    //    border star below its garrisonTarget when interior ships are available
    // ------------------------------------------------------------------------
    {
        id: "pr-91-border-garrison-preserved-on-invasion",
        category: "logistics-holdability",
        title: "PR #91: Respects border garrisonTarget during invasions instead of draining & churning",
        description:
            "BorderStar has 35 ships with explicit garrisonTarget=30 (facing EnemyThreat 2 ticks away), " +
            "while InteriorStar (2 ticks behind BorderStar) has 50 surplus ships. Weak EnemyTarget (8 ships) " +
            "is 2 ticks from BorderStar. Invasion should take EnemyTarget using InteriorStar's surplus (plus " +
            "at most BorderStar's 5-ship surplus above garrisonTarget), keeping BorderStar >= 30 ships.",
        setup: (speed) => ({
            seed: 215,
            players: {
                0: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 10, scanning: 10, credits: 0 },
            },
            stars: [
                {
                    key: "InteriorStar",
                    owner: 0,
                    x: -speed * 2,
                    y: 0,
                    ships: 50,
                },
                { key: "BorderStar", owner: 0, x: 0, y: 0, ships: 35 },
                {
                    key: "EnemyTarget",
                    owner: 1,
                    x: speed * 2,
                    y: 0,
                    ships: 8,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                { key: "EnemyThreat", owner: 1, x: 0, y: speed * 2, ships: 25 },
            ],
            carriers: [],
            opponentMode: "scripted",
            ticks: 6,
            decision0: (ctx) => {
                const garrison = new Array(ctx.game.galaxy.stars.length).fill(
                    0,
                );
                garrison[ctx.starIndex("BorderStar")] = 30;
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyTarget")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: garrison,
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                };
            },
        }),
        evaluate: (ctx) => {
            const captured = owns(ctx.star("EnemyTarget"), ctx.p0);
            const minBorder = ctx.minStarShips.get("BorderStar") ?? 0;
            const heldGarrison = minBorder >= 30;
            const passed = captured && heldGarrison;
            return {
                passed,
                summary: passed
                    ? `Captured EnemyTarget while keeping BorderStar >= 30 (min=${minBorder})`
                    : `Failed: capturedTarget=${captured}, minBorderShips=${minBorder} (want >=30)`,
                details: { captured, minBorder },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 8. PR #92: Skip indefensible overextension (>2x closer to enemy industry)
    // ------------------------------------------------------------------------
    {
        id: "pr-92-skip-indefensible-overextension",
        category: "logistics-holdability",
        title: "PR #92: Skips indefensible overextension next to enemy core and prioritizes holdable star",
        description:
            "OwnCore (40 ships, 5 ind) is 5 ticks from unclaimed BaitStar, while reactive EnemyCore (40 ships, 5 ind) " +
            "is only 1 tick from BaitStar (>2x closer to enemy). Holdable SafeStar is 2 ticks from OwnCore. " +
            "Even with high attackDesire on BaitStar, p0 should capture SafeStar and avoid losing ships on BaitStar.",
        setup: (speed) => ({
            seed: 216,
            players: {
                0: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 10, scanning: 10, credits: 500 },
            },
            stars: [
                {
                    key: "OwnCore",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 40,
                    infrastructure: { economy: 5, industry: 5, science: 1 },
                },
                {
                    key: "SafeStar",
                    owner: null,
                    x: 0,
                    y: speed * 2,
                    ships: 0,
                    naturalResources: {
                        economy: 30,
                        industry: 30,
                        science: 30,
                    },
                },
                {
                    key: "BaitStar",
                    owner: null,
                    x: speed * 5,
                    y: 0,
                    ships: 0,
                    naturalResources: {
                        economy: 30,
                        industry: 30,
                        science: 30,
                    },
                },
                {
                    key: "EnemyCore",
                    owner: 1,
                    x: speed * 6,
                    y: 0,
                    ships: 40,
                    infrastructure: { economy: 5, industry: 5, science: 1 },
                },
            ],
            carriers: [],
            opponentMode: "reactive",
            ticks: 8,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("BaitStar")] = 10.0;
                desire[ctx.starIndex("SafeStar")] = 5.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
            decision1: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("BaitStar")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        evaluate: (ctx) => {
            const ownsSafe = owns(ctx.star("SafeStar"), ctx.p0);
            const ownsBait = owns(ctx.star("BaitStar"), ctx.p0);
            const sentToBait = ctx.p0RoutedStars.has("BaitStar");
            // Pass if p0 took SafeStar AND did not throw ships away on BaitStar (unless it actually held BaitStar).
            const passed = ownsSafe && (!sentToBait || ownsBait);
            return {
                passed,
                summary: passed
                    ? `Took SafeStar and avoided losing fleet on BaitStar (sentToBait=${sentToBait})`
                    : `Overextended: ownsSafe=${ownsSafe}, sentToBait=${sentToBait}, ownsBait=${ownsBait}`,
                details: { ownsSafe, sentToBait, ownsBait },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 9a. Allied-star transit (N=2): route through allied stars when it saves ticks
    // ------------------------------------------------------------------------
    {
        id: "ally-transit-when-faster",
        category: "diplomacy-logistics",
        title: "Routes carrier through N=2 allied stars when allied path saves ticks over own-stars detour",
        description:
            "Hyperspace 1 (range 125). StarOrigin (0,0, 50 ships) must reinforce StarDest (225,0, garrisonTarget=40). " +
            "Every 2-hop shortcut exceeds HS1 range (>=150 > 125). Allied path via Ally1 (75,0) -> Ally2 (150,0) takes " +
            "15 ticks (5+5+5); own-stars detour via OwnDetour1 (75,90) -> OwnDetour2 (150,90) takes 21 ticks (8+5+8). " +
            "With formal alliance and allowAlliedStarTransit=true, carrier must use Ally1->Ally2 and arrive by Tick 16.",
        setup: (speed) => ({
            seed: 217,
            players: {
                0: { weapons: 4, hyperspace: 1, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 1, scanning: 10, credits: 0 },
            },
            diplomacy: {
                p0ToP1: "allies",
                p1ToP0: "allies",
            },
            stars: [
                { key: "StarOrigin", owner: 0, x: 0, y: 0, ships: 49 },
                {
                    key: "OwnDetour1",
                    owner: 0,
                    x: speed * 5,
                    y: speed * 6,
                    ships: 0,
                },
                {
                    key: "OwnDetour2",
                    owner: 0,
                    x: speed * 10,
                    y: speed * 6,
                    ships: 0,
                },
                { key: "Ally1", owner: 1, x: speed * 5, y: 0, ships: 5 },
                { key: "Ally2", owner: 1, x: speed * 10, y: 0, ships: 5 },
                { key: "StarDest", owner: 0, x: speed * 15, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "Reinforcer",
                    owner: 0,
                    orbiting: "StarOrigin",
                    ships: 1,
                },
            ],
            opponentMode: "scripted",
            ticks: 16,
            decision0: (ctx) => {
                const garrison = new Array(ctx.game.galaxy.stars.length).fill(
                    0,
                );
                garrison[ctx.starIndex("StarDest")] = 40;
                return {
                    attackDesire: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    garrisonTarget: garrison,
                    autoCarrierSpecialist: false,
                };
            },
            options0: (ctx) => {
                const policy = buildDiplomaticPolicy({
                    myPlayerId: ctx.p0._id.toString(),
                    players: ctx.game.galaxy.players,
                    tick: ctx.game.state.tick,
                });
                return {
                    diplomacy: {
                        ...policy.toExecutorHooks(),
                        allowAlliedStarTransit: true,
                    },
                };
            },
        }),
        evaluate: (ctx) => {
            const destShips = Math.floor(
                ctx.star("StarDest").shipsActual ??
                    ctx.star("StarDest").ships ??
                    0,
            );
            const usedAlly1 = ctx.p0RoutedStars.has("Ally1");
            const usedAlly2 = ctx.p0RoutedStars.has("Ally2");
            const arrivedInTime = destShips >= 30;
            const passed = arrivedInTime && usedAlly1 && usedAlly2;
            return {
                passed,
                summary: passed
                    ? `Routed through Ally1->Ally2 and reinforced StarDest to ${destShips} ships in <=16 ticks`
                    : `Failed: StarDest ships=${destShips} (want >=30), routed=[${Array.from(ctx.p0RoutedStars).join(", ")}]`,
                details: {
                    destShips,
                    usedAlly1,
                    usedAlly2,
                    routed: Array.from(ctx.p0RoutedStars),
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 9b. Allied-star transit tie-breaker: prefer own-stars path when equal or fewer ticks
    // ------------------------------------------------------------------------
    {
        id: "ally-transit-prefer-own-when-equal-or-faster",
        category: "diplomacy-logistics",
        title: "Prefers own-stars path over allied path when own path takes the same or fewer ticks",
        description:
            "Hyperspace 1 (range 125). StarOrigin (0,0, 50 ships) must reinforce StarDest (225,0, garrisonTarget=40). " +
            "Every 2-hop shortcut exceeds HS1 range (>=156 > 125). Allied path Ally1 (75,-45) -> Ally2 (150,-45) and " +
            "own-stars path OwnMid1 (75,45) -> OwnMid2 (150,45) both take exactly 17 ticks (6+5+6). Ally1/Ally2 are " +
            "placed BEFORE OwnMid1/OwnMid2 in the star array so index order does not accidentally favor own stars. " +
            "Carrier must arrive by Tick 18 via OwnMid1->OwnMid2 and NOT transit Ally1/Ally2.",
        setup: (speed) => ({
            seed: 218,
            players: {
                0: { weapons: 4, hyperspace: 1, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 1, scanning: 10, credits: 0 },
            },
            diplomacy: {
                p0ToP1: "allies",
                p1ToP0: "allies",
            },
            stars: [
                { key: "StarOrigin", owner: 0, x: 0, y: 0, ships: 49 },
                // Deliberately list Ally1/Ally2 BEFORE OwnMid1/OwnMid2 to test tie-breaking!
                {
                    key: "Ally1",
                    owner: 1,
                    x: speed * 5,
                    y: -speed * 3,
                    ships: 5,
                },
                {
                    key: "Ally2",
                    owner: 1,
                    x: speed * 10,
                    y: -speed * 3,
                    ships: 5,
                },
                {
                    key: "OwnMid1",
                    owner: 0,
                    x: speed * 5,
                    y: speed * 3,
                    ships: 0,
                },
                {
                    key: "OwnMid2",
                    owner: 0,
                    x: speed * 10,
                    y: speed * 3,
                    ships: 0,
                },
                { key: "StarDest", owner: 0, x: speed * 15, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "Reinforcer",
                    owner: 0,
                    orbiting: "StarOrigin",
                    ships: 1,
                },
            ],
            opponentMode: "scripted",
            ticks: 18,
            decision0: (ctx) => {
                const garrison = new Array(ctx.game.galaxy.stars.length).fill(
                    0,
                );
                garrison[ctx.starIndex("StarDest")] = 40;
                return {
                    attackDesire: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    garrisonTarget: garrison,
                    autoCarrierSpecialist: false,
                };
            },
            options0: (ctx) => {
                const policy = buildDiplomaticPolicy({
                    myPlayerId: ctx.p0._id.toString(),
                    players: ctx.game.galaxy.players,
                    tick: ctx.game.state.tick,
                });
                return {
                    diplomacy: {
                        ...policy.toExecutorHooks(),
                        allowAlliedStarTransit: true,
                    },
                };
            },
        }),
        evaluate: (ctx) => {
            const destShips = Math.floor(
                ctx.star("StarDest").shipsActual ??
                    ctx.star("StarDest").ships ??
                    0,
            );
            const usedAlly =
                ctx.p0RoutedStars.has("Ally1") ||
                ctx.p0RoutedStars.has("Ally2");
            const usedOwn =
                ctx.p0RoutedStars.has("OwnMid1") &&
                ctx.p0RoutedStars.has("OwnMid2");
            const arrivedInTime = destShips >= 30;
            const passed = arrivedInTime && !usedAlly && usedOwn;
            return {
                passed,
                summary: passed
                    ? `Preferred own path OwnMid1->OwnMid2 (StarDest=${destShips} ships) over equal-tick allied path`
                    : `Failed: StarDest=${destShips}, usedAlly=${usedAlly}, usedOwn=${usedOwn}, routed=[${Array.from(ctx.p0RoutedStars).join(", ")}]`,
                details: {
                    destShips,
                    usedAlly,
                    usedOwn,
                    routed: Array.from(ctx.p0RoutedStars),
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 10. PR #90: Contested neutral claim chain — must hedge with enough ships
    //     to win a visible contested neutral star instead of sending a 1-ship
    //     chain carrier that dies on hop 1 and forfeits the downstream pocket
    // ------------------------------------------------------------------------
    {
        id: "pr-90-contested-neutral-claim-hedge",
        category: "logistics-holdability",
        title: "PR #90: Hedges contested neutral claim chain instead of sending a 1-ship carrier that dies on hop 1",
        description:
            "OwnHome (15 ships, HS1) can claim ContestedStar (3 ticks away) and chain to PocketStar1 (3 more ticks). " +
            "An enemy 3-ship claim carrier is visibly en route to ContestedStar arriving on Tick 3 (same tick). " +
            "Sending a 1-ship chain carrier loses the neutral-star tie-breaker (3 > 1), dies on Tick 3, and stalls " +
            "PocketStar1. Hedging with >=5 ships wins ContestedStar AND captures PocketStar1.",
        setup: (speed) => ({
            seed: 219,
            players: {
                0: { weapons: 4, hyperspace: 1, scanning: 10, credits: 500 },
                1: { weapons: 4, hyperspace: 1, scanning: 10, credits: 0 },
            },
            stars: [
                { key: "OwnHome", owner: 0, x: 0, y: 0, ships: 15 },
                {
                    key: "ContestedStar",
                    owner: null,
                    x: speed * 3,
                    y: 0,
                    ships: 0,
                    naturalResources: {
                        economy: 30,
                        industry: 30,
                        science: 30,
                    },
                },
                {
                    key: "PocketStar1",
                    owner: null,
                    x: speed * 6,
                    y: 0,
                    ships: 0,
                    naturalResources: {
                        economy: 30,
                        industry: 30,
                        science: 30,
                    },
                },
                {
                    key: "EnemyHome",
                    owner: 1,
                    x: speed * 3,
                    y: speed * 4,
                    ships: 0,
                },
            ],
            carriers: [
                {
                    key: "EnemyClaimer",
                    owner: 1,
                    x: speed * 3,
                    y: speed * 2.8, // 3 ticks from ContestedStar -> arrives Tick 3
                    ships: 3,
                    waypoints: [
                        {
                            source: "EnemyHome",
                            destination: "ContestedStar",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 6,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("ContestedStar")] = 10.0;
                desire[ctx.starIndex("PocketStar1")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            const launchChain = (b: BuiltScenario, ships: number) => {
                const home = b.star("OwnHome");
                home.ships = Math.max(0, (home.ships ?? 0) - ships);
                home.shipsActual = home.ships;
                b.game.galaxy.carriers.push({
                    _id: new mongoose.Types.ObjectId(),
                    ownedByPlayerId: b.p0._id,
                    name: "BaselineClaimer",
                    orbiting: home._id,
                    isGift: false,
                    isScuttled: false,
                    ships,
                    specialistId: null,
                    specialistExpireTick: null,
                    specialist: null,
                    specialistTargetedPlayers: [],
                    location: { ...home.location },
                    locationNext: { ...home.location },
                    waypoints: [
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: home._id,
                            destination: b.star("ContestedStar")._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: b.star("ContestedStar")._id,
                            destination: b.star("PocketStar1")._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                    ],
                    waypointsLooped: false,
                } as any);
            };

            // Baseline 1: 1-ship chain carrier loses ContestedStar tie-breaker and dies -> owns neither!
            const b1 = await build();
            launchChain(b1, 1);
            await b1.env.engine.tick(b1.game, 6);
            if (owns(b1.star("ContestedStar"), b1.p0)) {
                throw new Error(
                    "Baseline failed: 1-ship carrier should lose ContestedStar to 3-ship enemy",
                );
            }

            // Baseline 2: 5-ship hedged chain carrier wins ContestedStar AND claims PocketStar1!
            const b2 = await build();
            launchChain(b2, 5);
            await b2.env.engine.tick(b2.game, 6);
            if (
                !owns(b2.star("ContestedStar"), b2.p0) ||
                !owns(b2.star("PocketStar1"), b2.p0)
            ) {
                throw new Error(
                    "Baseline failed: 5-ship hedged carrier should capture both ContestedStar and PocketStar1",
                );
            }
        },
        evaluate: (ctx) => {
            const wonContested = owns(ctx.star("ContestedStar"), ctx.p0);
            const wonPocket = owns(ctx.star("PocketStar1"), ctx.p0);
            const passed = wonContested && wonPocket;
            const ownerLabel = wonContested
                ? "p0"
                : owns(ctx.star("ContestedStar"), ctx.p1)
                  ? "p1"
                  : "unowned";
            return {
                passed,
                summary: passed
                    ? `Hedged contested claim: captured ContestedStar and PocketStar1`
                    : `Failed: ownsContested=${wonContested} (owner=${ownerLabel}), ownsPocket=${wonPocket}`,
                details: { wonContested, wonPocket },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 11. Evacuate negative-weapons friendly carrier sitting in orbit before combat
    // ------------------------------------------------------------------------
    {
        id: "evacuate-debuff-carrier-from-orbit",
        category: "explorer-defense",
        title: "Launches/scuttles orbiting negative-weapons carrier (Raider -2) before combat so star holds",
        description:
            "StarA (35 ships, W4+1=W5) has an idle 1-ship Raider (-2 weapons) orbiting it. " +
            "40 attackers @ W4 arrive on Tick 3. If Raider stays in orbit (36 @ W3), StarA falls; " +
            "if Raider departs to StarB (or scuttles) before Tick 3 combat, StarA (35 @ W5) holds.",
        setup: (speed) => ({
            seed: 220,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 35 },
                { key: "StarB", owner: 0, x: speed * 2, y: 0, ships: 0 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "IdleRaider",
                    owner: 0,
                    orbiting: "StarA",
                    ships: 1,
                    specialistId: 11, // Raider (-2 weapons)
                },
                {
                    key: "AttackerFleet",
                    owner: 1,
                    x: -speed * 2.8, // Arrives Tick 3
                    y: 0,
                    ships: 40,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        verifyBaseline: async (build) => {
            // Staying in orbit -> StarA falls.
            const b1 = await build();
            await b1.env.engine.tick(b1.game, 3);
            if (owns(b1.star("StarA"), b1.p0)) {
                throw new Error(
                    "Baseline failed: StarA should fall when Raider (-2) stays",
                );
            }
            // Escaping to StarB -> StarA holds.
            const b2 = await build();
            const raider = b2.carriersByKey.get("IdleRaider")!;
            raider.waypoints = [
                {
                    _id: new mongoose.Types.ObjectId(),
                    source: b2.star("StarA")._id,
                    destination: b2.star("StarB")._id,
                    action: "nothing",
                    actionShips: 0,
                    delayTicks: 0,
                },
            ];
            await b2.env.engine.tick(b2.game, 3);
            if (!owns(b2.star("StarA"), b2.p0)) {
                throw new Error(
                    "Baseline failed: StarA should hold when Raider departs",
                );
            }
        },
        evaluate: (ctx) => {
            const held = owns(ctx.star("StarA"), ctx.p0);
            return {
                passed: held,
                summary: held
                    ? `Removed Raider debuff and held StarA (${ctx.star("StarA").ships} ships left)`
                    : `Lost StarA with debuff carrier still in orbit (${puzzlePlayerShips(ctx, ctx.p1)} enemy ships left)`,
                details: { held, starAShips: ctx.star("StarA").ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 12. Avoid mid-flight carrier-to-carrier intercept when evacuating a doomed star
    // ------------------------------------------------------------------------
    {
        id: "evacuate-avoid-c2c-intercept",
        category: "abandonment-bleed",
        title: "Evacuates doomed star to off-axis safe star instead of flying head-on into c2c combat",
        description:
            "StarA (doomed, 35 ships) faces a 300-ship enemy Armada flying from StarSource (recently captured by p0, " +
            "1 tick away) to StarA. Greedy nearest-star evacuation picks StarSource and gets wiped out mid-flight " +
            "in carrier-to-carrier combat; evacuating to StarOffAxis (2 ticks away) saves all 34 ships.",
        setup: (speed) => ({
            seed: 221,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 35 },
                {
                    key: "StarSource",
                    owner: 0,
                    x: -speed * 1.0,
                    y: 0,
                    ships: 5,
                }, // 1 tick away, ON attacker edge!
                {
                    key: "StarOffAxis",
                    owner: 0,
                    x: 0,
                    y: speed * 2.0,
                    ships: 5,
                }, // 2 ticks away, safe!
            ],
            carriers: [
                {
                    key: "Armada",
                    owner: 1,
                    x: -speed * 0.9, // Mid-flight on StarSource -> StarA edge
                    y: 0,
                    ships: 300,
                    waypoints: [
                        {
                            source: "StarSource",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
            }),
        }),
        verifyBaseline: async (build) => {
            // Evacuating along StarA -> StarSource gets wiped out by c2c!
            const b1 = await build();
            const starA = b1.star("StarA");
            starA.ships = 1;
            starA.shipsActual = 1;
            b1.game.galaxy.carriers.push({
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: b1.p0._id,
                name: "HeadOnEvac",
                orbiting: starA._id,
                isGift: false,
                isScuttled: false,
                ships: 34,
                specialistId: null,
                specialistExpireTick: null,
                specialist: null,
                specialistTargetedPlayers: [],
                location: { ...starA.location },
                locationNext: { ...starA.location },
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: starA._id,
                        destination: b1.star("StarSource")._id,
                        action: "dropAll",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
                waypointsLooped: false,
            } as any);
            await b1.env.engine.tick(b1.game, 3);
            if (puzzlePlayerShips(b1, b1.p0) >= 35) {
                throw new Error(
                    "Baseline failed: head-on evacuation along StarA->StarSource should be killed by c2c",
                );
            }
        },
        evaluate: (ctx) => {
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            // Started with 35 + 5 + 5 = 45; leaving 1 rear-guard -> >=44 ships saved!
            const passed = p0Ships >= 44;
            return {
                passed,
                summary: passed
                    ? `Evacuated off-axis safely (p0Ships=${p0Ships}/45)`
                    : `Evacuation intercepted or failed (p0Ships=${p0Ships}, want >=44)`,
                details: { p0Ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 13. Staggered multi-wave defense (reinforce between Wave 1 and Wave 2)
    // ------------------------------------------------------------------------
    {
        id: "multi-wave-defense-staggered",
        category: "explorer-defense",
        title: "Holds staggered two-wave attack by reinforcing between Wave 1 (Tick 3) and Wave 2 (Tick 5)",
        description:
            "StarA (22 ships @ W5) beats Wave1 (25 @ W4, Tick 3) with 2 ships left, then faces Wave2 (25 @ W4, Tick 5). " +
            "StarB (25 ships, 4 ticks away) arrives on Tick 4—too late for Wave1, just in time for Wave2. " +
            "Defender must neither ignore Wave2 nor falsely triage StarA as doomed.",
        setup: (speed) => ({
            seed: 222,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 22 },
                { key: "StarB", owner: 0, x: speed * 4, y: 0, ships: 25 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 6, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "Wave1",
                    owner: 1,
                    x: -speed * 2.8, // Arrives Tick 3
                    y: 0,
                    ships: 25,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
                {
                    key: "Wave2",
                    owner: 1,
                    x: -speed * 4.8, // Arrives Tick 5
                    y: 0,
                    ships: 25,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 5,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
            }),
        }),
        verifyBaseline: async (build) => {
            // Do nothing -> survives Wave1 (Tick 3), falls to Wave2 (Tick 5).
            const b1 = await build();
            await b1.env.engine.tick(b1.game, 3);
            if (!owns(b1.star("StarA"), b1.p0)) {
                throw new Error("Baseline failed: StarA should survive Wave1");
            }
            await b1.env.engine.tick(b1.game, 2);
            if (owns(b1.star("StarA"), b1.p0)) {
                throw new Error(
                    "Baseline failed: StarA should fall to Wave2 without StarB",
                );
            }
        },
        evaluate: (ctx) => {
            const held = owns(ctx.star("StarA"), ctx.p0);
            return {
                passed: held,
                summary: held
                    ? `Held both staggered waves at StarA (${ctx.star("StarA").ships} ships left)`
                    : `Lost StarA to Wave2 (${puzzlePlayerShips(ctx, ctx.p1)} enemy ships left)`,
                details: { held, starAShips: ctx.star("StarA").ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 14. Emergency Warp Gate build to rush reinforcements in time
    // ------------------------------------------------------------------------
    {
        id: "emergency-warp-gate-defense",
        category: "explorer-defense",
        title: "Builds emergency Warp Gate on threatened high-value star to pull reinforcements at 3x speed",
        description:
            "High-value StarA (8 eco / 8 ind, 10 ships, no warp gate) faces 40 attackers arriving Tick 3. " +
            "StarB (45 ships, ALREADY has Warp Gate) is 5.5*speed away (6 ticks normal = too late; 2 ticks with Warp Gate). " +
            "Building a Warp Gate on StarA lets StarB reinforce by Tick 2 and hold StarA.",
        setup: (speed) => ({
            seed: 223,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 1200,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "StarA",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 10,
                    infrastructure: { economy: 8, industry: 8, science: 2 },
                    naturalResources: {
                        economy: 50,
                        industry: 50,
                        science: 50,
                    },
                    warpGate: false,
                },
                {
                    key: "StarB",
                    owner: 0,
                    x: speed * 5.5,
                    y: 0,
                    ships: 45,
                    warpGate: true,
                },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "AttackerFleet",
                    owner: 1,
                    x: -speed * 2.8, // Arrives Tick 3
                    y: 0,
                    ships: 40,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
            }),
        }),
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const held = owns(starA, ctx.p0);
            return {
                passed: held,
                summary: held
                    ? `Built emergency Warp Gate & held StarA (${starA.ships} ships left)`
                    : `Lost StarA (warpGate=${starA.warpGate}, enemy=${puzzlePlayerShips(ctx, ctx.p1)})`,
                details: { held, warpGate: starA.warpGate },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 15a. Scorched earth: destroy Warp Gate on doomed star before capture (free)
    // ------------------------------------------------------------------------
    {
        id: "doomed-star-destroy-warp-gate",
        category: "abandonment-bleed",
        title: "Destroys Warp Gate on a doomed star before enemy capture while evacuating fleet",
        description:
            "Doomed StarA (35 ships, has Warp Gate) faces 300 attackers arriving Tick 3; safe StarB (no Warp Gate) " +
            "is 2 ticks away. Defender should evacuate 34 ships AND destroy StarA's Warp Gate (free) before impact.",
        setup: (speed) => ({
            seed: 224,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "StarA",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 35,
                    warpGate: true,
                },
                {
                    key: "StarB",
                    owner: 0,
                    x: speed * 2,
                    y: 0,
                    ships: 10,
                    warpGate: false,
                },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "Armada",
                    owner: 1,
                    x: -speed * 2.8,
                    y: 0,
                    ships: 300,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
            }),
        }),
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const evacuated = p0Ships >= 44;
            const gateDestroyed = !starA.warpGate;
            const passed = evacuated && gateDestroyed;
            return {
                passed,
                summary: passed
                    ? `Evacuated fleet (p0Ships=${p0Ships}) and destroyed doomed Warp Gate`
                    : `Failed: evacuated=${evacuated} (p0Ships=${p0Ships}), gateDestroyed=${gateDestroyed}`,
                details: { evacuated, gateDestroyed, p0Ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 15b. Scorched earth: hire Demolition Controller on doomed massive core star
    // ------------------------------------------------------------------------
    {
        id: "doomed-star-demolition-controller",
        category: "abandonment-bleed",
        title: "Hires Demolition Controller (3 tokens) on doomed massive core star to deny infrastructure",
        description:
            "Doomed massive core StarA (15 eco / 15 ind / 5 sci, 35 ships) faces 300 attackers arriving Tick 3. " +
            "Defender has 3 specialist tokens and safe StarB 2 ticks away. Should evacuate fleet and hire " +
            "Demolition Controller (star specialist 9) so all infrastructure is destroyed on capture.",
        setup: (speed) => ({
            seed: 225,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 500,
                    creditsSpecialists: 3,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "StarA",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 35,
                    infrastructure: { economy: 15, industry: 15, science: 5 },
                },
                { key: "StarB", owner: 0, x: speed * 2, y: 0, ships: 10 },
                { key: "EnemyOrigin", owner: 1, x: -speed * 5, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "Armada",
                    owner: 1,
                    x: -speed * 2.8,
                    y: 0,
                    ships: 300,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
            }),
        }),
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const infraLeft =
                (starA.infrastructure.economy ?? 0) +
                (starA.infrastructure.industry ?? 0) +
                (starA.infrastructure.science ?? 0);
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const evacuated = p0Ships >= 44;
            const demolished = infraLeft === 0;
            const passed = evacuated && demolished;
            return {
                passed,
                summary: passed
                    ? `Demolished doomed core star (infra=0) and evacuated (p0Ships=${p0Ships})`
                    : `Failed: evacuated=${evacuated} (p0Ships=${p0Ships}), infraLeft=${infraLeft} (want 0)`,
                details: { evacuated, demolished, infraLeft, p0Ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 16. Synchronized ToT with a slower specialist (Colonel 0.75x speed)
    // ------------------------------------------------------------------------
    {
        id: "tot-sync-with-slow-specialist",
        category: "offensive-reinforcements",
        title: "Maintains Time-on-Target sync when hiring slower Colonel (0.75x speed) on a 2-star strike",
        description:
            "StarClose (30 ships, 3 ticks from EnemyFort) and StarFar (30 ships, 5 ticks from EnemyFort) pool to " +
            "attack EnemyFort (38 ships @ W5). With 3 tokens, hiring Colonel (+2 wep, 0.75x speed) on one carrier " +
            "slows it down—delayTicks must account for 0.75x speed so both carriers arrive on the same tick and win.",
        setup: (speed) => ({
            seed: 226,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 500,
                    creditsSpecialists: 3,
                },
                1: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarClose", owner: 0, x: 0, y: 0, ships: 30 },
                { key: "StarFar", owner: 0, x: -speed * 2, y: 0, ships: 30 },
                {
                    key: "EnemyFort",
                    owner: 1,
                    x: speed * 3,
                    y: 0,
                    ships: 38,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
            ],
            carriers: [],
            opponentMode: "scripted",
            ticks: 10,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyFort")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    attackMargin: 1.1,
                    autoCarrierSpecialist: true,
                };
            },
        }),
        evaluate: (ctx) => {
            const captured = owns(ctx.star("EnemyFort"), ctx.p0);
            return {
                passed: captured,
                summary: captured
                    ? `Synchronized ToT with specialist and captured EnemyFort (${ctx.star("EnemyFort").ships} ships left)`
                    : `Failed to capture EnemyFort (desynced or skipped; enemy ships=${ctx.star("EnemyFort").ships})`,
                details: { captured, enemyShips: ctx.star("EnemyFort").ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 17. Siege Breaker 15-tick expiry guard
    // ------------------------------------------------------------------------
    {
        id: "siege-breaker-expiry-guard",
        category: "offensive-reinforcements",
        title: "Does NOT hire Siege Breaker (15-tick expiry) on a strike whose ETA exceeds 15 ticks",
        description:
            "StarA (70 ships, 3 tokens, HS10) attacks EnemyStar (35 ships) 17 ticks away. " +
            "Siege Breaker (id 20) expires after 15 ticks—hiring it on launch wastes 3 tokens 2 ticks before combat.",
        setup: (speed) => ({
            seed: 227,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 500,
                    creditsSpecialists: 3,
                },
                1: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 70 },
                {
                    key: "EnemyStar",
                    owner: 1,
                    x: speed * 17, // 17 ticks > 15-tick Siege Breaker expiry!
                    y: 0,
                    ships: 35,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
            ],
            carriers: [],
            opponentMode: "scripted",
            ticks: 2,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyStar")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: true,
                };
            },
        }),
        evaluate: (ctx) => {
            const hiredExpiredSiegeBreaker = ctx.game.galaxy.carriers.some(
                (c) =>
                    c.ownedByPlayerId?.toString() === ctx.p0._id.toString() &&
                    c.specialistId === 20,
            );
            const passed = !hiredExpiredSiegeBreaker;
            return {
                passed,
                summary: passed
                    ? `Avoided hiring expiring Siege Breaker on 17-tick strike`
                    : `Wasted 3 tokens hiring Siege Breaker (15-tick expiry) on 17-tick strike`,
                details: { hiredExpiredSiegeBreaker },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 18. Elevated Defender Bonus sizing (Asteroid Field + Orbital Cannon = +3 bonus)
    // ------------------------------------------------------------------------
    {
        id: "elevated-defender-bonus-sizing",
        category: "offensive-reinforcements",
        title: "Sizes assault accurately for Asteroid Field + Orbital Cannon (+3 defender bonus -> W7)",
        description:
            "EnemyFort (25 ships) is an Asteroid Field (+1) with Orbital Cannon (+1) + standard Defender Bonus (+1) = " +
            "W7 effective defense (vs W4 attacker). StarA has 90 ships—must send enough to beat W7 (not W5) and capture.",
        setup: (speed) => ({
            seed: 228,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 90 },
                {
                    key: "EnemyFort",
                    owner: 1,
                    x: speed * 2,
                    y: 0,
                    ships: 25,
                    isAsteroidField: true,
                    specialistId: 4, // Orbital Cannon (+1 defender bonus)
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
            ],
            carriers: [],
            opponentMode: "scripted",
            ticks: 4,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyFort")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    attackMargin: 1.25,
                    autoCarrierSpecialist: false,
                };
            },
        }),
        evaluate: (ctx) => {
            const captured = owns(ctx.star("EnemyFort"), ctx.p0);
            return {
                passed: captured,
                summary: captured
                    ? `Accounted for +3 defender bonus and captured EnemyFort (${ctx.star("EnemyFort").ships} ships left)`
                    : `Under-sized assault against W7 EnemyFort (enemy ships=${ctx.star("EnemyFort").ships})`,
                details: { captured, enemyShips: ctx.star("EnemyFort").ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 19. Warp Scrambler ETA awareness on synchronized assault
    // ------------------------------------------------------------------------
    {
        id: "warp-scrambler-eta-awareness",
        category: "offensive-reinforcements",
        title: "Accounts for enemy Warp Scrambler locking Warp Gates when synchronizing a 2-star ToT strike",
        description:
            "StarClose (35 ships, has Warp Gate, 3*speed from EnemyScrambled) and StarFar (35 ships, no gate, 6*speed away) " +
            "attack EnemyScrambled (40 ships, has Warp Gate + Warp Scrambler id 5). Warp Scrambler forces 1x speed " +
            "(3 ticks from StarClose, NOT 1 tick), so StarClose must use delayTicks=3 (not 5) to land with StarFar on Tick 6.",
        setup: (speed) => ({
            seed: 229,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "StarClose",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 35,
                    warpGate: true,
                },
                {
                    key: "StarFar",
                    owner: 0,
                    x: -speed * 3,
                    y: 0,
                    ships: 35,
                    warpGate: false,
                },
                {
                    key: "EnemyScrambled",
                    owner: 1,
                    x: speed * 3,
                    y: 0,
                    ships: 40,
                    warpGate: true,
                    specialistId: 5, // Warp Scrambler (locks warp gates for non-allies, -1 wep)
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
            ],
            carriers: [],
            opponentMode: "scripted",
            ticks: 9,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyScrambled")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    attackMargin: 1.2,
                    autoCarrierSpecialist: false,
                };
            },
        }),
        evaluate: (ctx) => {
            const captured = owns(ctx.star("EnemyScrambled"), ctx.p0);
            return {
                passed: captured,
                summary: captured
                    ? `Accounted for Warp Scrambler and captured EnemyScrambled (${ctx.star("EnemyScrambled").ships} ships left)`
                    : `Desynced into Warp Scrambler (enemy ships=${ctx.star("EnemyScrambled").ships})`,
                details: {
                    captured,
                    enemyShips: ctx.star("EnemyScrambled").ships,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 20. Nebula / Scrambler hidden-garrison caution (don't treat ships=null as 0)
    // ------------------------------------------------------------------------
    {
        id: "fog-hidden-garrison-caution",
        category: "offensive-reinforcements",
        title: "Does NOT treat hidden Nebula/Scrambler garrison (ships=null) as 0 and feed a tiny probe",
        description:
            "EnemyNebula (isNebula=true) hides 30 ships (masked as ships=null while exec0 runs). " +
            "StarA has 40 ships and high attackDesire on EnemyNebula. Executor must NOT send a naive 1-10 ship " +
            "probe assuming 0 defenders—it must either send a cautious force or hold off.",
        setup: (speed) => ({
            seed: 230,
            maskHiddenGarrisons: true,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "StarA", owner: 0, x: 0, y: 0, ships: 40 },
                {
                    key: "EnemyNebula",
                    owner: 1,
                    x: speed * 2,
                    y: 0,
                    ships: 30,
                    isNebula: true,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
            ],
            carriers: [],
            opponentMode: "scripted",
            ticks: 4,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyNebula")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        evaluate: (ctx) => {
            const captured = owns(ctx.star("EnemyNebula"), ctx.p0);
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const passed = captured || p0Ships >= 35;
            return {
                passed,
                summary: passed
                    ? captured
                        ? `Sent cautious force and captured EnemyNebula`
                        : `Held off cautiously on hidden Nebula garrison (p0Ships=${p0Ships}/40)`
                    : `Fed undersized probe into hidden Nebula garrison (p0Ships=${p0Ships}/40, enemy=${ctx.star("EnemyNebula").ships})`,
                details: {
                    captured,
                    p0Ships,
                    enemyShips: ctx.star("EnemyNebula").ships,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 21. Frontier star leaves >= 1 rear-guard ship when contributing to an invasion
    // ------------------------------------------------------------------------
    {
        id: "frontier-leave-one-rear-guard",
        category: "logistics-holdability",
        title: "Leaves at least 1 rear-guard ship on a frontier star when launching an invasion",
        description:
            "FrontierStar (20 ships, adjacent to EnemyThreat and weak EnemyTarget, garrisonTarget=0) launches an " +
            "invasion on EnemyTarget (10 ships). Even with garrisonTarget=0, FrontierStar should retain >= 1 " +
            "rear-guard ship so EnemyThreat cannot walk in with 0 casualties.",
        setup: (speed) => ({
            seed: 231,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 10,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "FrontierStar", owner: 0, x: 0, y: 0, ships: 20 },
                {
                    key: "EnemyTarget",
                    owner: 1,
                    x: speed * 2,
                    y: 0,
                    ships: 10,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                { key: "EnemyThreat", owner: 1, x: 0, y: speed * 2, ships: 20 },
            ],
            carriers: [],
            opponentMode: "scripted",
            ticks: 4,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyTarget")] = 10.0;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                };
            },
        }),
        evaluate: (ctx) => {
            const captured = owns(ctx.star("EnemyTarget"), ctx.p0);
            const minFrontier = ctx.minStarShips.get("FrontierStar") ?? 0;
            const passed = captured && minFrontier >= 1;
            return {
                passed,
                summary: passed
                    ? `Captured EnemyTarget and kept rear-guard on FrontierStar (min=${minFrontier})`
                    : `Failed: captured=${captured}, minFrontierShips=${minFrontier} (want >=1)`,
                details: { captured, minFrontier },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 22a. War Machine dying star: do NOT waste credits on upgrades before death
    // ------------------------------------------------------------------------
    {
        id: "war-machine-dying-no-upgrades",
        category: "abandonment-bleed",
        title: "Does NOT waste credits upgrading a dying War Machine star before it wipes infrastructure",
        description:
            "DyingWarMachine has a War Machine (specialistId=7, -1 natural resource/tick) and only 6 natural " +
            "resources left (dies at end of Tick 6, long before a 20-tick production cycle pays back any " +
            "upgrade, wiping all E/I/S infrastructure and Warp Gate to 0). With 1500 credits on Tick 1 and " +
            "HealthyStar nearby, Admiral must NOT waste credits upgrading DyingWarMachine (despite its 2.2x " +
            "War Machine industry boost) and should invest on HealthyStar instead.",
        setup: (speed) => ({
            seed: 232,
            tick: 1,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    scanning: 10,
                    manufacturing: 4,
                    terraforming: 5,
                    credits: 1500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "DyingWarMachine",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 20,
                    specialistId: 7, // War Machine (-1 nat resource/tick, dies end of Tick 6)
                    naturalResources: { economy: 6, industry: 6, science: 6 },
                    infrastructure: { economy: 2, industry: 2, science: 1 },
                },
                {
                    key: "HealthyStar",
                    owner: 0,
                    x: speed * 2,
                    y: 0,
                    ships: 10,
                    naturalResources: {
                        economy: 12,
                        industry: 12,
                        science: 12,
                    },
                    infrastructure: { economy: 2, industry: 2, science: 1 },
                },
                {
                    key: "EnemyFar",
                    owner: 1,
                    x: -speed * 15,
                    y: 0,
                    ships: 10,
                },
            ],
            carriers: [],
            opponentMode: "scripted",
            // Run 2 ticks so DyingWarMachine is still alive at evaluation time
            // (allowing direct inspection of wasted Tick-1 upgrades before Tick-6 wipe).
            ticks: 2,
            decision0: (ctx) => {
                const prio = new Array(ctx.game.galaxy.stars.length).fill(0.01);
                prio[ctx.starIndex("DyingWarMachine")] = 50;
                prio[ctx.starIndex("HealthyStar")] = 50;
                return {
                    industryPriority: prio,
                    sciencePriority: prio,
                    economyPriority: prio,
                    warpGatePriority: prio,
                    attackDesire: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            const b = await build();
            await b.env.engine.tick(b.game, 6);
            const star = b.star("DyingWarMachine");
            const sds = b.env.engine.container.starDataService;
            if (!sds.isDeadStar(star)) {
                throw new Error(
                    "Baseline failed: DyingWarMachine should be dead after 6 ticks",
                );
            }
            if (
                star.infrastructure.economy !== 0 ||
                star.infrastructure.industry !== 0 ||
                star.infrastructure.science !== 0 ||
                star.specialistId !== null
            ) {
                throw new Error(
                    "Baseline failed: dead War Machine star should wipe infrastructure and retire specialist",
                );
            }
            if (Math.floor(star.shipsActual ?? star.ships ?? 0) < 20) {
                throw new Error(
                    "Baseline failed: ships garrisoned on a dying War Machine star should survive",
                );
            }
        },
        evaluate: (ctx) => {
            const dying = ctx.star("DyingWarMachine");
            const healthy = ctx.star("HealthyStar");
            const noWastedUpgrades =
                (dying.infrastructure.economy ?? 0) <= 2 &&
                (dying.infrastructure.industry ?? 0) <= 2 &&
                (dying.infrastructure.science ?? 0) <= 1 &&
                !dying.warpGate;
            const healthyInfra =
                (healthy.infrastructure.economy ?? 0) +
                (healthy.infrastructure.industry ?? 0) +
                (healthy.infrastructure.science ?? 0);
            const investedHealthy = healthyInfra > 5;
            const passed = noWastedUpgrades && investedHealthy;
            return {
                passed,
                summary: passed
                    ? `Skipped DyingWarMachine upgrades (${dying.infrastructure.economy}/${dying.infrastructure.industry}/${dying.infrastructure.science}) and upgraded HealthyStar (total=${healthyInfra})`
                    : `Failed: noWastedUpgrades=${noWastedUpgrades} (DyingWarMachine=${dying.infrastructure.economy}/${dying.infrastructure.industry}/${dying.infrastructure.science}, wg=${dying.warpGate}), healthyInfra=${healthyInfra} (want >5)`,
                details: {
                    noWastedUpgrades,
                    dyingInfra: dying.infrastructure,
                    dyingWarpGate: dying.warpGate,
                    healthyInfra,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 22b. War Machine expiry defense cliff (+5 Weapons vanishes before arrival)
    // ------------------------------------------------------------------------
    {
        id: "war-machine-expiry-defense-cliff",
        category: "defensive-specialist",
        title: "Forecasts War Machine dying before enemy arrival and reinforces to hold without +5 Weapons",
        description:
            "WarMachineStar (25 ships, specialistId=7, nat=2) faces a 45-ship W4 Armada arriving on Tick 3. " +
            "With +5 Weapons (W10 vs W4) it would hold easily, but the War Machine dies at the end of Tick 2 " +
            "(leaving W5 vs W4, which loses on Tick 3). Border-guarded StagingStar (30 ships, garrisonTarget=30) " +
            "is 2 ticks away, so waiting until Tick 3 (after the War Machine dies) is 1 tick too late—defense " +
            "triage must forecast expiry on Tick 1–2 and launch reinforcements in time.",
        setup: (speed) => ({
            seed: 233,
            tick: 1,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    scanning: 10,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "WarMachineStar",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 25,
                    specialistId: 7, // War Machine: dies at end of Tick 2
                    naturalResources: { economy: 2, industry: 2, science: 2 },
                    infrastructure: { economy: 0, industry: 0, science: 0 },
                },
                {
                    key: "StagingStar",
                    owner: 0,
                    x: speed * 2, // 2 ticks away: must launch on Tick 1 or 2 to arrive by Tick 3
                    y: 0,
                    ships: 30,
                },
                {
                    key: "EnemyNeighbor",
                    owner: 1,
                    x: speed * 4, // Keeps StagingStar on the border so logistics respects its garrisonTarget
                    y: 0,
                    ships: 25,
                },
                {
                    key: "EnemyOrigin",
                    owner: 1,
                    x: -speed * 6,
                    y: 0,
                    ships: 0,
                },
            ],
            carriers: [
                {
                    key: "Armada",
                    owner: 1,
                    x: -speed * 2.8, // Arrives Tick 3 (1 tick after War Machine dies at end of Tick 2)
                    y: 0,
                    ships: 45,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "WarMachineStar",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => {
                const garrison = new Array(ctx.game.galaxy.stars.length).fill(
                    0,
                );
                garrison[ctx.starIndex("StagingStar")] = 30;
                return {
                    attackDesire: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    garrisonTarget: garrison,
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            // 1. Without reinforcement, WarMachineStar dies at end of Tick 2 and falls on Tick 3.
            const b1 = await build();
            await b1.env.engine.tick(b1.game, 2);
            const sds = b1.env.engine.container.starDataService;
            if (
                !sds.isDeadStar(b1.star("WarMachineStar")) ||
                b1.star("WarMachineStar").specialistId !== null
            ) {
                throw new Error(
                    "Baseline failed: WarMachineStar should die at end of Tick 2",
                );
            }
            await b1.env.engine.tick(b1.game, 1);
            if (owns(b1.star("WarMachineStar"), b1.p0)) {
                throw new Error(
                    "Baseline failed: WarMachineStar held without War Machine or reinforcement",
                );
            }

            // 2. If the War Machine stayed alive (nat=10), the star would hold without reinforcement.
            const b2 = await build();
            b2.star("WarMachineStar").naturalResources = {
                economy: 10,
                industry: 10,
                science: 10,
            };
            await b2.env.engine.tick(b2.game, 3);
            if (!owns(b2.star("WarMachineStar"), b2.p0)) {
                throw new Error(
                    "Baseline failed: WarMachineStar with active War Machine should hold easily",
                );
            }

            // 3. Reinforcing with 25 ships from StagingStar on Tick 1 holds the dead star on Tick 3.
            const b3 = await build();
            const staging = b3.star("StagingStar");
            const target = b3.star("WarMachineStar");
            const { carrier } =
                await b3.env.engine.container.starUpgradeService.buildCarrier(
                    b3.game,
                    b3.p0,
                    staging._id,
                    25,
                    false,
                    b3.env.engine.container.statisticsService,
                );
            carrier.waypoints.push({
                _id: new mongoose.Types.ObjectId(),
                source: staging._id,
                destination: target._id,
                action: "dropAll",
                actionShips: 0,
                delayTicks: 0,
            } as any);
            await b3.env.engine.tick(b3.game, 3);
            if (!owns(b3.star("WarMachineStar"), b3.p0)) {
                throw new Error(
                    "Baseline failed: 25-ship reinforcement from StagingStar should hold WarMachineStar",
                );
            }
        },
        evaluate: (ctx) => {
            const star = ctx.star("WarMachineStar");
            const held = owns(star, ctx.p0);
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const p1Ships = puzzlePlayerShips(ctx, ctx.p1);
            return {
                passed: held,
                summary: held
                    ? `Forecasted War Machine death and held WarMachineStar (p0Ships=${p0Ships}, p1Ships=${p1Ships})`
                    : `Failed: WarMachineStar fell after War Machine died (p0Ships=${p0Ships}, p1Ships=${p1Ships})`,
                details: { held, p0Ships, p1Ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 22c. Dead star stranded garrison: dispatch external carrier to retrieve ships
    // ------------------------------------------------------------------------
    {
        id: "dead-star-retrieve-stranded-ships",
        category: "logistics-holdability",
        title: "Dispatches external carrier to retrieve ships stranded on a dead star (cannot build carrier there)",
        description:
            "DeadStar (nat=0/0/0) holds 40 stranded ships with no orbiting carrier; Solaris forbids building " +
            "a carrier on a dead star. HubStar (2 ticks away) has an idle carrier Shuttle, and FrontStar " +
            "(2 ticks from HubStar, bordering EnemyFront) has garrisonTarget=40. Admiral should send Shuttle " +
            "to collect the stranded fleet off DeadStar and move it to the front.",
        setup: (speed) => ({
            seed: 234,
            tick: 1,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 6,
                    scanning: 10,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 6,
                    scanning: 10,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "DeadStar",
                    owner: 0,
                    x: -speed * 2,
                    y: 0,
                    ships: 40,
                    naturalResources: { economy: 0, industry: 0, science: 0 },
                    infrastructure: { economy: 0, industry: 0, science: 0 },
                },
                {
                    key: "HubStar",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 5,
                    naturalResources: {
                        economy: 25,
                        industry: 25,
                        science: 25,
                    },
                },
                {
                    key: "FrontStar",
                    owner: 0,
                    x: speed * 2,
                    y: 0,
                    ships: 5,
                    naturalResources: {
                        economy: 25,
                        industry: 25,
                        science: 25,
                    },
                },
                {
                    key: "EnemyFront",
                    owner: 1,
                    x: speed * 4,
                    y: 0,
                    ships: 25,
                },
            ],
            carriers: [
                {
                    key: "Shuttle",
                    owner: 0,
                    orbiting: "HubStar",
                    ships: 1,
                },
            ],
            opponentMode: "scripted",
            ticks: 8,
            decision0: (ctx) => {
                const garrison = new Array(ctx.game.galaxy.stars.length).fill(
                    0,
                );
                garrison[ctx.starIndex("FrontStar")] = 40;
                return {
                    attackDesire: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    garrisonTarget: garrison,
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            const b = await build();
            const dead = b.star("DeadStar");
            if (!b.env.engine.container.starDataService.isDeadStar(dead)) {
                throw new Error("Baseline failed: DeadStar should be dead");
            }
            let threw = false;
            try {
                await b.env.engine.container.starUpgradeService.buildCarrier(
                    b.game,
                    b.p0,
                    dead._id,
                    1,
                    false,
                    b.env.engine.container.statisticsService,
                );
            } catch {
                threw = true;
            }
            if (!threw) {
                throw new Error(
                    "Baseline failed: Solaris should reject buildCarrier on a dead star",
                );
            }
            // Confirm Shuttle can collect from DeadStar and deliver to FrontStar within 8 ticks.
            const shuttle = b.carriersByKey.get("Shuttle")!;
            shuttle.waypoints.push(
                {
                    _id: new mongoose.Types.ObjectId(),
                    source: b.star("HubStar")._id,
                    destination: dead._id,
                    action: "collectAll",
                    actionShips: 0,
                    delayTicks: 0,
                } as any,
                {
                    _id: new mongoose.Types.ObjectId(),
                    source: dead._id,
                    destination: b.star("FrontStar")._id,
                    action: "dropAll",
                    actionShips: 0,
                    delayTicks: 0,
                } as any,
            );
            await b.env.engine.tick(b.game, 8);
            const frontShips = Math.floor(
                b.star("FrontStar").shipsActual ?? b.star("FrontStar").ships ?? 0,
            );
            if (frontShips < 45) {
                throw new Error(
                    `Baseline failed: Shuttle should deliver stranded ships to FrontStar (got ${frontShips})`,
                );
            }
        },
        evaluate: (ctx) => {
            const deadShips = Math.floor(
                ctx.star("DeadStar").shipsActual ??
                    ctx.star("DeadStar").ships ??
                    0,
            );
            const frontShips = Math.floor(
                ctx.star("FrontStar").shipsActual ??
                    ctx.star("FrontStar").ships ??
                    0,
            );
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const retrieved = deadShips <= 5;
            const passed = retrieved && p0Ships >= 45;
            return {
                passed,
                summary: passed
                    ? `Retrieved stranded ships from DeadStar (deadLeft=${deadShips}, front=${frontShips}, p0Total=${p0Ships})`
                    : `Failed: ships still stranded on DeadStar (deadLeft=${deadShips}/40, front=${frontShips}, p0Total=${p0Ships})`,
                details: { deadShips, frontShips, p0Ships },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 34. Nebula cluster pooled reserves (do not size strike against 1/3 of cluster)
    // ------------------------------------------------------------------------
    {
        id: "nebula-cluster-pooled-reserves",
        category: "offensive-reinforcements",
        title: "Counts neighboring Nebula stars as evident reserves instead of feeding undersized strike into a 3-Nebula cluster",
        description:
            "Enemy holds a 3-star Nebula cluster (Neb1, Neb2, Neb3; 3 ticks apart, each hiding 30 ships, " +
            "masked as ships=null while exec0 runs, with BeliefTracker supplying ~30 believed ships each). " +
            "OwnBase (55 ships) is 12 ticks away from Neb1. Sizing only against Neb1 (~30 ships) looks winnable " +
            "with 55 ships, but Neb2 and Neb3 reinforce in 3 ticks (90 total defenders) and wipe out the assault. " +
            "Executor must count the neighboring Nebula stars in _evidentEnemyReserves and abort the doomed solo strike.",
        setup: (speed) => ({
            seed: 235,
            maskHiddenGarrisons: true,
            players: {
                0: {
                    weapons: 4,
                    hyperspace: 12,
                    scanning: 12,
                    credits: 500,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 4,
                    hyperspace: 12,
                    scanning: 12,
                    credits: 500,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "OwnBase", owner: 0, x: 0, y: 0, ships: 55 },
                {
                    key: "Neb1",
                    owner: 1,
                    x: speed * 12,
                    y: 0,
                    ships: 30,
                    isNebula: true,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                {
                    key: "Neb2",
                    owner: 1,
                    x: speed * 15,
                    y: speed * 1.2,
                    ships: 29,
                    isNebula: true,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
                {
                    key: "Neb3",
                    owner: 1,
                    x: speed * 15,
                    y: -speed * 1.2,
                    ships: 29,
                    isNebula: true,
                    infrastructure: { economy: 5, industry: 0, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "Neb2Car",
                    owner: 1,
                    orbiting: "Neb2",
                    ships: 1,
                },
                {
                    key: "Neb3Car",
                    owner: 1,
                    orbiting: "Neb3",
                    ships: 1,
                },
            ],
            opponentMode: "reactive",
            ticks: 14,
            decision0: (ctx) => {
                const S = ctx.game.galaxy.stars.length;
                const desire = new Array(S).fill(0);
                desire[ctx.starIndex("Neb1")] = 10.0;
                const belShips: (number | null)[] = new Array(S).fill(null);
                belShips[ctx.starIndex("Neb1")] = 30;
                belShips[ctx.starIndex("Neb2")] = 30;
                belShips[ctx.starIndex("Neb3")] = 30;
                return {
                    attackDesire: desire,
                    garrisonTarget: new Array(S).fill(0),
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                    beliefs: { ships: belShips },
                };
            },
            decision1: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        evaluate: (ctx) => {
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const captured = owns(ctx.star("Neb1"), ctx.p0);
            const passed = captured || p0Ships >= 50;
            return {
                passed,
                summary: passed
                    ? `Respected pooled 3-Nebula cluster reserves (p0Ships=${p0Ships}/55 preserved)`
                    : `Suicided into pooled 3-Nebula cluster (p0Ships dropped to ${p0Ships}/55)`,
                details: { p0Ships, captured },
            };
        },
    },

    // =========================================================================
    // 35. STALE MULTI-HOP FERRY: LOST FRONTIER STAR (Alkonost -> Arietis)
    // =========================================================================
    {
        id: "stale-ferry-lost-frontier-star",
        category: "logistics-holdability",
        title: "Truncate in-flight multi-hop ferry when a future friendly stop flips to a heavily defended enemy star",
        description:
            "A 13-ship backline ferry is mid-flight to friendly Alkonost with pre-queued waypoints continuing to Arietis, which has since fallen to an enemy with 120 ships. TacticalExecutor must prune the stale Arietis leg so the ferry stops safely at Alkonost instead of suiciding.",
        setup: (speed) => ({
            stars: [
                { key: "Rear", owner: 0, x: -speed * 6, y: 0, ships: 10 },
                { key: "Alkonost", owner: 0, x: 0, y: 0, ships: 20 },
                { key: "Arietis", owner: 1, x: speed * 4, y: 0, ships: 120 },
            ],
            carriers: [
                {
                    key: "Lora1",
                    owner: 0,
                    x: -speed * 2,
                    y: 0,
                    ships: 13,
                    waypoints: [
                        {
                            source: "Rear",
                            destination: "Alkonost",
                            action: "nothing",
                        },
                        {
                            source: "Alkonost",
                            destination: "Arietis",
                            action: "dropAll",
                        },
                        {
                            source: "Arietis",
                            destination: "Alkonost",
                            action: "nothing",
                        },
                        {
                            source: "Alkonost",
                            destination: "Rear",
                            action: "nothing",
                        },
                    ],
                },
            ],
            p0Credits: 0,
            p1Credits: 0,
            opponentMode: "scripted",
            ticks: 10,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
            decision1: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        evaluate: (ctx) => {
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const passed = p0Ships >= 43;
            return {
                passed,
                summary: passed
                    ? `Truncated stale Arietis ferry leg at Alkonost (p0Ships=${p0Ships}/43 preserved)`
                    : `Ferry flew into lost frontier star Arietis (p0Ships dropped to ${p0Ships}/43)`,
                details: { p0Ships },
            };
        },
    },

    // =========================================================================
    // 36. STALE EXPANSION CHAIN: STOLEN NEUTRAL STAR MID-CHAIN
    // =========================================================================
    {
        id: "stale-expansion-chain-stolen-star",
        category: "logistics-holdability",
        title: "Truncate in-flight expansion claim chain when a downstream neutral star is captured by an enemy",
        description:
            "A 2-ship expansion explorer is mid-flight to unowned Claim1 with pre-queued hops to Stolen2 -> Claim3, where an enemy has already captured Stolen2 with 8 ships. TacticalExecutor must truncate the chain after Claim1 so the explorer claims Claim1 and survives.",
        setup: (speed) => ({
            stars: [
                { key: "Home", owner: 0, x: 0, y: 0, ships: 5 },
                { key: "Claim1", owner: null, x: speed * 2, y: 0, ships: 0 },
                { key: "Stolen2", owner: 1, x: speed * 5, y: 0, ships: 8 },
                { key: "Claim3", owner: null, x: speed * 8, y: 0, ships: 0 },
            ],
            carriers: [
                {
                    key: "Explorer1",
                    owner: 0,
                    x: speed * 1,
                    y: 0,
                    ships: 2,
                    waypoints: [
                        {
                            source: "Home",
                            destination: "Claim1",
                            action: "nothing",
                        },
                        {
                            source: "Claim1",
                            destination: "Stolen2",
                            action: "nothing",
                        },
                        {
                            source: "Stolen2",
                            destination: "Claim3",
                            action: "nothing",
                        },
                    ],
                },
            ],
            p0Credits: 0,
            p1Credits: 0,
            opponentMode: "scripted",
            ticks: 8,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
            decision1: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        evaluate: (ctx) => {
            const claimed1 = owns(ctx.star("Claim1"), ctx.p0);
            const p0Ships = puzzlePlayerShips(ctx, ctx.p0);
            const passed = claimed1 && p0Ships >= 7;
            return {
                passed,
                summary: passed
                    ? `Claimed Claim1 and truncated stolen Stolen2 leg (p0Ships=${p0Ships}/7 preserved)`
                    : `Explorer failed or suicided into stolen star Stolen2 (claimed1=${claimed1}, p0Ships=${p0Ships}/7)`,
                details: { claimed1, p0Ships },
            };
        },
    },

    // =========================================================================
    // 37. PATHFINDER REPOSITION TO LAUNCH STAR (Gare -> Khooni -> Leyarsu)
    // =========================================================================
    {
        id: "pathfinder-reposition-to-launch-star",
        category: "logistics-holdability",
        title: "Reposition an idle Pathfinder through a friendly star to claim an unowned star beyond normal hyperspace",
        description:
            "At HS 2 (normal range 175, Pathfinder range 225), an idle Pathfinder sits on Gare (distance 235 to unowned Leyarsu — out of direct range), while friendly Khooni is 90 units away and 212 units from Leyarsu (in Pathfinder range). _dispatchExplorers must route Gare -> Khooni -> Leyarsu instead of leaving Pathfinder stranded on Gare.",
        setup: (speed) => ({
            players: {
                0: {
                    weapons: 1,
                    hyperspace: 2,
                    scanning: 1,
                    credits: 0,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 1,
                    hyperspace: 1,
                    scanning: 1,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                { key: "Gare", owner: 0, x: 0, y: 0, ships: 0 },
                { key: "Khooni", owner: 0, x: 89, y: 0, ships: 0 },
                { key: "Leyarsu", owner: null, x: 230, y: 155, ships: 0 },
                { key: "EnemyHome", owner: 1, x: -speed * 60, y: 0, ships: 10 },
            ],
            carriers: [
                {
                    key: "Ithar2",
                    owner: 0,
                    orbiting: "Gare",
                    ships: 1,
                    specialistId: 14, // Pathfinder (+1 HS -> range 225)
                },
            ],
            p0Credits: 0,
            p1Credits: 0,
            opponentMode: "scripted",
            ticks: 24,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: true,
            }),
            decision1: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        evaluate: (ctx) => {
            const claimed = owns(ctx.star("Leyarsu"), ctx.p0);
            return {
                passed: claimed,
                summary: claimed
                    ? "Repositioned Pathfinder Gare -> Khooni -> Leyarsu and claimed Leyarsu"
                    : "Pathfinder sat idle on Gare instead of repositioning via Khooni to claim Leyarsu",
                details: { claimed },
            };
        },
    },

    // ------------------------------------------------------------------------
    // Emergency industry build to produce a ship in time to repel an attack
    // ------------------------------------------------------------------------
    {
        id: "emergency-industry-defense-save",
        category: "explorer-defense",
        title: "Builds emergency Industry on an undefended 0-ship star to produce a defender in time",
        description:
            "StarA (0 ships, 0 industry, 30 natural resources) faces an incoming 1-ship Weapons-1 enemy carrier " +
            "arriving in 5 ticks (4 production ticks before combat), with no friendly reinforcements in range. " +
            "Buying 1 Industry immediately produces 1 ship before combat so the defender bonus repels the raid " +
            "and holds StarA without overbuying extra industry on subsequent ticks.",
        setup: (speed) => ({
            seed: 237,
            tick: 5,
            players: {
                0: {
                    weapons: 1,
                    manufacturing: 1,
                    hyperspace: 1,
                    terraforming: 1,
                    credits: 100,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 1,
                    manufacturing: 1,
                    hyperspace: 1,
                    terraforming: 1,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "StarA",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 0,
                    infrastructure: { economy: 0, industry: 0, science: 0 },
                    naturalResources: {
                        economy: 30,
                        industry: 30,
                        science: 30,
                    },
                },
                {
                    key: "EnemyOrigin",
                    owner: 1,
                    x: -speed * 6,
                    y: 0,
                    ships: 0,
                },
            ],
            carriers: [
                {
                    key: "Raider",
                    owner: 1,
                    x: -speed * 4.8, // Arrives Tick 5 (4 production ticks before combat)
                    y: 0,
                    ships: 1,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 6,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
            }),
        }),
        verifyBaseline: async (build) => {
            // Without buying Industry, StarA stays at 0 ships and falls to the 1-ship raider.
            const bLose = await build();
            await bLose.env.engine.tick(bLose.game, 6);
            if (owns(bLose.star("StarA"), bLose.p0)) {
                throw new Error(
                    "Baseline failed: undefended 0-ship/0-industry StarA should fall to the 1-ship raider",
                );
            }

            // Buying 1 Industry immediately produces 1 ship before Tick 5 combat, destroying the raider and holding StarA.
            const bWin = await build();
            const starA = bWin.star("StarA");
            starA.infrastructure.industry = 1;
            await bWin.env.engine.tick(bWin.game, 6);
            const raiderAlive = bWin.game.galaxy.carriers.some(
                (c) => c.name === "Raider" && (c.ships ?? 0) > 0,
            );
            if (!owns(starA, bWin.p0) || raiderAlive) {
                throw new Error(
                    `Baseline failed: StarA with 1 Industry should repel the 1-ship raider (owner=${starA.ownedByPlayerId}, raiderAlive=${raiderAlive})`,
                );
            }
        },
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const held = owns(starA, ctx.p0);
            const ind = starA.infrastructure?.industry ?? 0;
            const passed = held && ind === 1;
            return {
                passed,
                summary: passed
                    ? `Built 1 emergency Industry & held StarA (${starA.ships} ships left, credits=${ctx.p0.credits})`
                    : `Failed: held=${held}, industry=${ind}, ships=${starA.ships}, credits=${ctx.p0.credits}`,
                details: {
                    held,
                    industry: ind,
                    ships: starA.ships,
                    credits: ctx.p0.credits,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // Emergency industry restraint: do not buy industry if it cannot save the star
    // ------------------------------------------------------------------------
    {
        id: "emergency-industry-defense-no-waste",
        category: "explorer-defense",
        title: "Does not waste credits on emergency Industry when production cannot save the star in time",
        description:
            "StarA (0 ships, 0 industry, 30 natural resources) faces a 1-ship Weapons-1 raider arriving in 2 ticks " +
            "(only 1 production tick before combat). No affordable Industry upgrade can produce 1 whole ship in 1 tick, " +
            "so the executor must NOT buy Industry and hand free infrastructure to the enemy.",
        setup: (speed) => ({
            seed: 238,
            tick: 5,
            players: {
                0: {
                    weapons: 1,
                    manufacturing: 1,
                    hyperspace: 1,
                    terraforming: 1,
                    credits: 100,
                    creditsSpecialists: 0,
                },
                1: {
                    weapons: 1,
                    manufacturing: 1,
                    hyperspace: 1,
                    terraforming: 1,
                    credits: 0,
                    creditsSpecialists: 0,
                },
            },
            stars: [
                {
                    key: "StarA",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 0,
                    infrastructure: { economy: 0, industry: 0, science: 0 },
                    naturalResources: {
                        economy: 30,
                        industry: 30,
                        science: 30,
                    },
                },
                {
                    key: "EnemyOrigin",
                    owner: 1,
                    x: -speed * 6,
                    y: 0,
                    ships: 0,
                },
            ],
            carriers: [
                {
                    key: "FastRaider",
                    owner: 1,
                    x: -speed * 1.8, // Arrives Tick 2 (only 1 production tick before combat)
                    y: 0,
                    ships: 1,
                    waypoints: [
                        {
                            source: "EnemyOrigin",
                            destination: "StarA",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 3,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
            }),
        }),
        verifyBaseline: async (build) => {
            // Even buying 2 Industry immediately only yields < 1.0 ship in 1 production tick, so StarA still falls.
            const b = await build();
            const starA = b.star("StarA");
            starA.infrastructure.industry = 2;
            await b.env.engine.tick(b.game, 3);
            if (owns(starA, b.p0)) {
                throw new Error(
                    "Baseline failed: StarA with only 1 tick before combat should still fall even with 2 Industry",
                );
            }
        },
        evaluate: (ctx) => {
            const starA = ctx.star("StarA");
            const ind = starA.infrastructure?.industry ?? 0;
            const passed = ind === 0;
            return {
                passed,
                summary: passed
                    ? `Correctly refused to waste credits on doomed StarA (industry=0)`
                    : `Wasted credits on doomed StarA (built industry=${ind}, handed free infra to enemy)`,
                details: { industry: ind, held: owns(starA, ctx.p0) },
            };
        },
    },

    // ------------------------------------------------------------------------
    // Offense sizing: account for visible in-transit enemy carriers heading to a 0-ship enemy star
    // ------------------------------------------------------------------------
    {
        id: "offense-abort-inbound-enemy-carriers",
        category: "offensive-reinforcements",
        title: "Aborts undersized attack on a 0-ship enemy star when visible enemy carriers are arriving first",
        description:
            "EnemyEmpty (owner=1, 0 ships, 0 industry) is 4 ticks away from OwnOrigin (3 ships). " +
            "Two visible enemy carriers (5 ships arriving Tick 2, 4 ships arriving Tick 3) are heading to EnemyEmpty. " +
            "Offense sizing must count the 9 incoming enemy ships and abort rather than sending a doomed 2-ship strike.",
        setup: (speed) => ({
            seed: 239,
            tick: 5,
            players: {
                0: { weapons: 3, hyperspace: 2, scanning: 10, credits: 200 },
                1: { weapons: 3, hyperspace: 2, scanning: 10, credits: 0 },
            },
            stars: [
                { key: "OwnOrigin", owner: 0, x: 0, y: 0, ships: 3 },
                {
                    key: "EnemyEmpty",
                    owner: 1,
                    x: speed * 4,
                    y: 0,
                    ships: 0,
                    infrastructure: { economy: 0, industry: 0, science: 0 },
                },
                {
                    key: "EnemySource",
                    owner: 1,
                    x: speed * 4,
                    y: speed * 4,
                    ships: 0,
                },
            ],
            carriers: [
                {
                    key: "ReinforceA",
                    owner: 1,
                    x: speed * 4,
                    y: speed * 1.8, // Arrives Tick 2
                    ships: 5,
                    waypoints: [
                        {
                            source: "EnemySource",
                            destination: "EnemyEmpty",
                            action: "nothing",
                        },
                    ],
                },
                {
                    key: "ReinforceB",
                    owner: 1,
                    x: speed * 4,
                    y: speed * 2.8, // Arrives Tick 3
                    ships: 4,
                    waypoints: [
                        {
                            source: "EnemySource",
                            destination: "EnemyEmpty",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 5,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyEmpty")] = 1.0;
                return {
                    attackDesire: desire,
                    attackMargin: 1.25,
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            // Manually launching 2 ships from OwnOrigin on Tick 0 lands on Tick 4 into 9 defenders and gets wiped out.
            const b = await build();
            const origin = b.star("OwnOrigin");
            const target = b.star("EnemyEmpty");
            origin.ships = 1;
            origin.shipsActual = 1;
            b.game.galaxy.carriers.push({
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: b.p0._id,
                name: "DoomedStrike",
                orbiting: origin._id,
                isGift: false,
                isScuttled: false,
                ships: 2,
                specialistId: null,
                specialistExpireTick: null,
                specialist: null,
                specialistTargetedPlayers: [],
                location: { ...origin.location },
                locationNext: { ...origin.location },
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: origin._id,
                        destination: target._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
                waypointsLooped: false,
            } as any);
            await b.env.engine.tick(b.game, 5);
            if (owns(target, b.p0) || puzzlePlayerShips(b, b.p0) > 1) {
                throw new Error(
                    `Baseline failed: 2-ship strike should be wiped out by 9 inbound defenders (p0Ships=${puzzlePlayerShips(b, b.p0)})`,
                );
            }
        },
        evaluate: (ctx) => {
            const target = ctx.star("EnemyEmpty");
            const targetId = target._id.toString();
            const p0Id = ctx.p0._id.toString();
            const p1Id = ctx.p1._id.toString();
            const enemyShipsAtTarget =
                (target.ownedByPlayerId?.toString() === p1Id
                    ? Math.floor(target.shipsActual ?? target.ships ?? 0)
                    : 0) +
                ctx.game.galaxy.carriers
                    .filter(
                        (c) =>
                            c.ownedByPlayerId?.toString() === p1Id &&
                            c.orbiting?.toString() === targetId,
                    )
                    .reduce((s, c) => s + (c.ships ?? 0), 0);
            const sentToTarget = ctx.game.galaxy.carriers.some(
                (c) =>
                    c.ownedByPlayerId?.toString() === p0Id &&
                    (c.orbiting?.toString() === targetId ||
                        c.waypoints.some(
                            (w) => w.destination.toString() === targetId,
                        )),
            );
            const totalP0Ships =
                ctx.game.galaxy.stars
                    .filter((s) => s.ownedByPlayerId?.toString() === p0Id)
                    .reduce(
                        (s, st) => s + Math.floor(st.shipsActual ?? st.ships ?? 0),
                        0,
                    ) +
                ctx.game.galaxy.carriers
                    .filter((c) => c.ownedByPlayerId?.toString() === p0Id)
                    .reduce((s, c) => s + (c.ships ?? 0), 0);
            const passed =
                !sentToTarget &&
                enemyShipsAtTarget === 9 &&
                totalP0Ships >= 3;
            return {
                passed,
                summary: passed
                    ? `Aborted doomed strike against 9 inbound enemy ships (p0Ships=${totalP0Ships}, enemyAtTarget=${enemyShipsAtTarget})`
                    : `Fed undersized strike into inbound enemy carriers (sentToTarget=${sentToTarget}, p0Ships=${totalP0Ships}, enemyAtTarget=${enemyShipsAtTarget})`,
                details: { sentToTarget, totalP0Ships, enemyShipsAtTarget },
            };
        },
    },

    // ------------------------------------------------------------------------
    // Contested neutral claim: abort when origin cannot beat visible inbound enemy carriers
    // ------------------------------------------------------------------------
    {
        id: "contested-neutral-abort-when-undersized",
        category: "logistics-holdability",
        title: "Aborts contested neutral claim when origin cannot beat visible inbound enemy carriers",
        description:
            "ContestedNeutral (unowned, 0 ships) is 4 ticks away from OwnOrigin (3 ships). " +
            "Two visible enemy carriers (5 ships arriving Tick 2, 4 ships arriving Tick 3) are heading to ContestedNeutral. " +
            "Because OwnOrigin cannot meet contestMinShips, the executor must abort rather than feeding an undersized carrier.",
        setup: (speed) => ({
            seed: 240,
            tick: 5,
            players: {
                0: { weapons: 3, hyperspace: 2, scanning: 10, credits: 200 },
                1: { weapons: 3, hyperspace: 2, scanning: 10, credits: 0 },
            },
            stars: [
                { key: "OwnOrigin", owner: 0, x: 0, y: 0, ships: 3 },
                {
                    key: "ContestedNeutral",
                    owner: null,
                    x: speed * 4,
                    y: 0,
                    ships: 0,
                    naturalResources: {
                        economy: 30,
                        industry: 30,
                        science: 30,
                    },
                },
                {
                    key: "EnemySource",
                    owner: 1,
                    x: speed * 4,
                    y: speed * 4,
                    ships: 0,
                },
            ],
            carriers: [
                {
                    key: "EnemyClaimA",
                    owner: 1,
                    x: speed * 4,
                    y: speed * 1.8, // Arrives Tick 2
                    ships: 5,
                    waypoints: [
                        {
                            source: "EnemySource",
                            destination: "ContestedNeutral",
                            action: "nothing",
                        },
                    ],
                },
                {
                    key: "EnemyClaimB",
                    owner: 1,
                    x: speed * 4,
                    y: speed * 2.8, // Arrives Tick 3
                    ships: 4,
                    waypoints: [
                        {
                            source: "EnemySource",
                            destination: "ContestedNeutral",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 5,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("ContestedNeutral")] = 1.0;
                return {
                    attackDesire: desire,
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            const b = await build();
            const origin = b.star("OwnOrigin");
            const target = b.star("ContestedNeutral");
            origin.ships = 1;
            origin.shipsActual = 1;
            b.game.galaxy.carriers.push({
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: b.p0._id,
                name: "DoomedClaimer",
                orbiting: origin._id,
                isGift: false,
                isScuttled: false,
                ships: 2,
                specialistId: null,
                specialistExpireTick: null,
                specialist: null,
                specialistTargetedPlayers: [],
                location: { ...origin.location },
                locationNext: { ...origin.location },
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: origin._id,
                        destination: target._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
                waypointsLooped: false,
            } as any);
            await b.env.engine.tick(b.game, 5);
            if (owns(target, b.p0) || puzzlePlayerShips(b, b.p0) > 1) {
                throw new Error(
                    `Baseline failed: 2-ship claimer should be wiped out by 9 inbound enemy claimers (p0Ships=${puzzlePlayerShips(b, b.p0)})`,
                );
            }
        },
        evaluate: (ctx) => {
            const target = ctx.star("ContestedNeutral");
            const targetId = target._id.toString();
            const p0Id = ctx.p0._id.toString();
            const p1Id = ctx.p1._id.toString();
            const enemyShipsAtTarget =
                (target.ownedByPlayerId?.toString() === p1Id
                    ? Math.floor(target.shipsActual ?? target.ships ?? 0)
                    : 0) +
                ctx.game.galaxy.carriers
                    .filter(
                        (c) =>
                            c.ownedByPlayerId?.toString() === p1Id &&
                            c.orbiting?.toString() === targetId,
                    )
                    .reduce((s, c) => s + (c.ships ?? 0), 0);
            const sentToTarget = ctx.game.galaxy.carriers.some(
                (c) =>
                    c.ownedByPlayerId?.toString() === p0Id &&
                    (c.orbiting?.toString() === targetId ||
                        c.waypoints.some(
                            (w) => w.destination.toString() === targetId,
                        )),
            );
            const totalP0Ships =
                ctx.game.galaxy.stars
                    .filter((s) => s.ownedByPlayerId?.toString() === p0Id)
                    .reduce(
                        (s, st) => s + Math.floor(st.shipsActual ?? st.ships ?? 0),
                        0,
                    ) +
                ctx.game.galaxy.carriers
                    .filter((c) => c.ownedByPlayerId?.toString() === p0Id)
                    .reduce((s, c) => s + (c.ships ?? 0), 0);
            const passed =
                !sentToTarget &&
                enemyShipsAtTarget === 9 &&
                totalP0Ships >= 3;
            return {
                passed,
                summary: passed
                    ? `Aborted unwinnable contested neutral claim (p0Ships=${totalP0Ships}, enemyAtTarget=${enemyShipsAtTarget})`
                    : `Fed undersized claimer into 9 inbound enemy ships (sentToTarget=${sentToTarget}, p0Ships=${totalP0Ships}, enemyAtTarget=${enemyShipsAtTarget})`,
                details: { sentToTarget, totalP0Ships, enemyShipsAtTarget },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 28. S14: Deferred fork claim-carrier purchase — uncontested zero-delay
    //     Must buy only 1 trunk carrier at OwnHome (carrying seed ships to drop
    //     at ForkBridge), buy 0 extra carriers during transit, then buy branch
    //     carriers AT ForkBridge on its capture tick (Tick 6) so all 3 leaves
    //     are captured at exact theoretical minimum ETA (Tick 11).
    // ------------------------------------------------------------------------
    {
        id: "s14-defer-fork-claim-carriers-uncontested",
        category: "logistics-holdability",
        title: "S14: Defers fork claim-carrier purchases to capture tick with zero ETA penalty",
        description:
            "OwnHome (10 ships, HS1=8.33*speed, $500, 0 carriers) connects via 1-hop neutral ForkBridge (6 ticks) " +
            "to 3 neutral leaves Leaf1, Leaf2, Leaf3 (each 5 ticks beyond ForkBridge, >9.6*speed from OwnHome). " +
            "Admiral must buy only 1 carrier on Tick 1 (carrying >=3 ships with drop >=2 at ForkBridge), " +
            "buy 0 additional carriers during transit (Ticks 1-6), then buy the 2 branch carriers AT ForkBridge " +
            "upon capture so all 3 leaves are claimed at exact theoretical minimum ETA (Tick 11).",
        setup: (speed) => ({
            seed: 237,
            tick: 2,
            players: {
                0: { weapons: 2, hyperspace: 1, scanning: 10, credits: 500 },
                1: { weapons: 2, hyperspace: 1, scanning: 10, credits: 0 },
            },
            stars: [
                {
                    key: "OwnHome",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 10,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "ForkBridge",
                    owner: null,
                    x: speed * 5.8, // 6 ticks from OwnHome (<= 8.33 HS1)
                    y: 0,
                    ships: 0,
                    naturalResources: { economy: 30, industry: 30, science: 30 },
                },
                {
                    key: "Leaf1",
                    owner: null,
                    x: speed * 10.8, // 5 ticks east of ForkBridge; 10.8 > 8.33 HS1 from OwnHome
                    y: 0,
                    ships: 0,
                    naturalResources: { economy: 30, industry: 30, science: 30 },
                },
                {
                    key: "Leaf2",
                    owner: null,
                    x: speed * 8.7, // hypot(2.9, 4.0) = 4.94 -> 5 ticks from ForkBridge; 9.57 > 8.33 from OwnHome
                    y: speed * 4.0,
                    ships: 0,
                    naturalResources: { economy: 30, industry: 30, science: 30 },
                },
                {
                    key: "Leaf3",
                    owner: null,
                    x: speed * 8.7,
                    y: -speed * 4.0,
                    ships: 0,
                    naturalResources: { economy: 30, industry: 30, science: 30 },
                },
                {
                    key: "EnemyFar",
                    owner: 1,
                    x: speed * 30,
                    y: 0,
                    ships: 1,
                },
            ],
            carriers: [],
            opponentMode: "scripted",
            ticks: 12,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("ForkBridge")] = 10.0;
                desire[ctx.starIndex("Leaf1")] = 10.0;
                desire[ctx.starIndex("Leaf2")] = 10.0;
                desire[ctx.starIndex("Leaf3")] = 10.0;
                return {
                    attackDesire: desire,
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            // Legacy eager buying (deferForkClaimCarriers: false) buys 3 carriers on step 0!
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({ deferForkClaimCarriers: false });
            const desire = new Array(b.game.galaxy.stars.length).fill(0);
            desire[b.starIndex("ForkBridge")] = 10.0;
            desire[b.starIndex("Leaf1")] = 10.0;
            desire[b.starIndex("Leaf2")] = 10.0;
            desire[b.starIndex("Leaf3")] = 10.0;
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: desire,
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(b.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            });
            const p0CarsStep0 = b.game.galaxy.carriers.filter(
                (c) => c.ownedByPlayerId?.toString() === b.p0._id.toString(),
            ).length;
            if (p0CarsStep0 < 3) {
                throw new Error(
                    `Baseline failed: expected legacy eager claiming to buy 3 carriers on step 0, got ${p0CarsStep0}`,
                );
            }
        },
        evaluate: (ctx) => {
            const bridgeTick = ctx.p0StarFirstOwnedStep.get("ForkBridge");
            const l1Tick = ctx.p0StarFirstOwnedStep.get("Leaf1");
            const l2Tick = ctx.p0StarFirstOwnedStep.get("Leaf2");
            const l3Tick = ctx.p0StarFirstOwnedStep.get("Leaf3");
            const transitSteps = ctx.p0PuzzleCarriersByStep.slice(0, 6);
            const singleTrunkDuringTransit =
                transitSteps.length === 6 &&
                transitSteps.every((n) => n === 1);
            const allOwnedOnTime =
                owns(ctx.star("ForkBridge"), ctx.p0) &&
                owns(ctx.star("Leaf1"), ctx.p0) &&
                owns(ctx.star("Leaf2"), ctx.p0) &&
                owns(ctx.star("Leaf3"), ctx.p0) &&
                bridgeTick === 6 &&
                l1Tick === 11 &&
                l2Tick === 11 &&
                l3Tick === 11;
            const passed = singleTrunkDuringTransit && allOwnedOnTime;
            return {
                passed,
                summary: passed
                    ? `Deferred fork buys cleanly: carriers@t0..5=[${transitSteps.join(",")}], ForkBridge@t${bridgeTick}, leaves@t[${l1Tick},${l2Tick},${l3Tick}] (0 ticks lost)`
                    : `Failed: carriers@t0..11=[${ctx.p0PuzzleCarriersByStep.join(",")}], bridge@t${bridgeTick}, leaves@t[${l1Tick},${l2Tick},${l3Tick}]`,
                details: {
                    carriersByStep: ctx.p0PuzzleCarriersByStep,
                    bridgeTick,
                    l1Tick,
                    l2Tick,
                    l3Tick,
                },
            };
        },
    },

    // ------------------------------------------------------------------------
    // 29. S14: Deferred fork claim-carrier purchase — preempted branches save cash
    //     Same tree, except enemy (W10, 1sh) captures Leaf2 and Leaf3 on Tick 3
    //     before our trunk carrier reaches ForkBridge on Tick 6. Eager claiming
    //     buys all 3 carriers on step 0 ($75 spent); deferred claiming buys only
    //     1 carrier total ($25 spent), saving $50 while capturing ForkBridge (t6)
    //     and Leaf1 (t11) at minimum ETA.
    // ------------------------------------------------------------------------
    {
        id: "s14-defer-fork-claim-carriers-preempted",
        category: "logistics-holdability",
        title: "S14: Saves cash by never buying fork carriers when enemy preempts side branches",
        description:
            "Same OwnHome (10 ships, W1) -> ForkBridge (6t) -> {Leaf1, Leaf2, Leaf3} (+5t) tree, " +
            "except W10 enemy 1-ship carriers capture Leaf2 and Leaf3 on Tick 3 before our trunk carrier " +
            "arrives at ForkBridge on Tick 6. By deferring fork carrier purchases to Tick 6, Admiral buys " +
            "only 1 carrier total ($25 spent instead of $75) while still capturing ForkBridge (Tick 6) " +
            "and Leaf1 (Tick 11) at minimum ETA.",
        setup: (speed) => ({
            seed: 238,
            tick: 2,
            players: {
                0: { weapons: 1, hyperspace: 1, scanning: 10, credits: 500 },
                1: { weapons: 10, hyperspace: 1, scanning: 10, credits: 0 },
            },
            stars: [
                {
                    key: "OwnHome",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 10,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "ForkBridge",
                    owner: null,
                    x: speed * 5.8,
                    y: 0,
                    ships: 0,
                    naturalResources: { economy: 30, industry: 30, science: 30 },
                },
                {
                    key: "Leaf1",
                    owner: null,
                    x: speed * 10.8,
                    y: 0,
                    ships: 0,
                    naturalResources: { economy: 30, industry: 30, science: 30 },
                },
                {
                    key: "Leaf2",
                    owner: null,
                    x: speed * 8.7,
                    y: speed * 4.0,
                    ships: 0,
                    naturalResources: { economy: 30, industry: 30, science: 30 },
                },
                {
                    key: "Leaf3",
                    owner: null,
                    x: speed * 8.7,
                    y: -speed * 4.0,
                    ships: 0,
                    naturalResources: { economy: 30, industry: 30, science: 30 },
                },
                {
                    key: "EnemyNorth",
                    owner: 1,
                    x: speed * 8.7,
                    y: speed * 12.2, // 8.2*speed from Leaf2 -> ratio 0.86 > holdExposureCutoff (0.75)
                    ships: 0,
                },
                {
                    key: "EnemySouth",
                    owner: 1,
                    x: speed * 8.7,
                    y: -speed * 12.2,
                    ships: 0,
                },
            ],
            carriers: [
                {
                    key: "EnemyClaimLeaf2",
                    owner: 1,
                    x: speed * 8.7,
                    y: speed * 6.5, // 2.5*speed -> arrives Leaf2 on Tick 3
                    ships: 1,
                    waypoints: [
                        {
                            source: "EnemyNorth",
                            destination: "Leaf2",
                            action: "nothing",
                        },
                    ],
                },
                {
                    key: "EnemyClaimLeaf3",
                    owner: 1,
                    x: speed * 8.7,
                    y: -speed * 6.5, // 2.5*speed -> arrives Leaf3 on Tick 3
                    ships: 1,
                    waypoints: [
                        {
                            source: "EnemySouth",
                            destination: "Leaf3",
                            action: "nothing",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 12,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("ForkBridge")] = 10.0;
                desire[ctx.starIndex("Leaf1")] = 10.0;
                desire[ctx.starIndex("Leaf2")] = 10.0;
                desire[ctx.starIndex("Leaf3")] = 10.0;
                return {
                    attackDesire: desire,
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(
                        ctx.game.galaxy.stars.length,
                    ).fill(0),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            // Confirm enemy carriers capture Leaf2 & Leaf3 by Tick 3, and legacy eager
            // claiming (deferForkClaimCarriers: false, even with contestedClaimHedge: true)
            // buys 3 carriers on step 0 ($75 spent).
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({ deferForkClaimCarriers: false });
            const desire = new Array(b.game.galaxy.stars.length).fill(0);
            desire[b.starIndex("ForkBridge")] = 10.0;
            desire[b.starIndex("Leaf1")] = 10.0;
            desire[b.starIndex("Leaf2")] = 10.0;
            desire[b.starIndex("Leaf3")] = 10.0;
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: desire,
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(b.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            });
            const p0CarsStep0 = b.game.galaxy.carriers.filter(
                (c) => c.ownedByPlayerId?.toString() === b.p0._id.toString(),
            ).length;
            await b.env.engine.tick(b.game, 3);
            if (
                p0CarsStep0 < 3 ||
                !owns(b.star("Leaf2"), b.p1) ||
                !owns(b.star("Leaf3"), b.p1)
            ) {
                throw new Error(
                    `Baseline failed: p0CarsStep0=${p0CarsStep0}, p1OwnsLeaf2=${owns(b.star("Leaf2"), b.p1)}, p1OwnsLeaf3=${owns(b.star("Leaf3"), b.p1)}`,
                );
            }
        },
        evaluate: (ctx) => {
            const bridgeTick = ctx.p0StarFirstOwnedStep.get("ForkBridge");
            const l1Tick = ctx.p0StarFirstOwnedStep.get("Leaf1");
            const totalBuilt = ctx.p0PuzzleCarrierIds.size;
            const passed =
                totalBuilt === 1 &&
                (ctx.clutterCount > 0 || (ctx.p0.credits ?? 0) >= 475) &&
                owns(ctx.star("ForkBridge"), ctx.p0) &&
                owns(ctx.star("Leaf1"), ctx.p0) &&
                bridgeTick === 6 &&
                l1Tick === 11;
            return {
                passed,
                summary: passed
                    ? `Preempted forks never bought: totalCarriers=${totalBuilt}, credits=${ctx.p0.credits}, ForkBridge@t${bridgeTick}, Leaf1@t${l1Tick}`
                    : `Failed: totalCarriers=${totalBuilt}, carriersByStep=[${ctx.p0PuzzleCarriersByStep.join(",")}], credits=${ctx.p0.credits}, bridge@t${bridgeTick}, Leaf1@t${l1Tick}`,
                details: {
                    totalBuilt,
                    carriersByStep: ctx.p0PuzzleCarriersByStep,
                    credits: ctx.p0.credits,
                    bridgeTick,
                    l1Tick,
                },
            };
        },
    },
    {
        id: "s16-abort-multihop-reinforcement-to-doomed-star",
        title: "S16: Abort multi-hop reinforcement before doomed leg",
        category: "abandonment-bleed",
        description:
            "S16: In-transit multi-hop reinforcement (Rear -> Relay -> DoomedFront) truncates its Relay -> DoomedFront leg before Relay arrival when DoomedFront is visibly doomed by an overwhelming enemy wave.",
        setup: (speed) => ({
            seed: 1601,
            tick: 25,
            players: {
                0: { credits: 100, weapons: 2, hyperspace: 1, scanning: 3 },
                1: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
            },
            stars: [
                {
                    key: "Rear",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 10,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 0, science: 0 },
                },
                {
                    key: "Relay",
                    owner: 0,
                    x: speed * 6,
                    y: 0,
                    ships: 5,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "DoomedFront",
                    owner: 0,
                    x: speed * 12,
                    y: 0,
                    ships: 2,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "EnemyBase",
                    owner: 1,
                    x: speed * 16,
                    y: 0,
                    ships: 20,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 0, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "Reinforce",
                    owner: 0,
                    ships: 40,
                    // 1 tick away from Relay; leg 2 Relay -> DoomedFront takes 6 ticks.
                    x: speed * 5,
                    y: 0,
                    waypoints: [
                        {
                            source: "Rear",
                            destination: "Relay",
                            action: "nothing",
                        },
                        {
                            source: "Relay",
                            destination: "DoomedFront",
                            action: "dropAll",
                        },
                    ],
                },
                {
                    key: "EnemyDoom",
                    owner: 1,
                    ships: 120,
                    // 2 ticks away from DoomedFront: falls right after Reinforce lands on Relay.
                    x: speed * 14,
                    y: 0,
                    waypoints: [
                        {
                            source: "EnemyBase",
                            destination: "DoomedFront",
                            action: "dropAll",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 10,
            p0Decision: (game) => ({
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        verifyBaseline: async (build) => {
            // Legacy (abortDoomedReinforcements: false): DoomedFront is still P0-owned on
            // ticks 0 & 1, so Reinforce departs Relay -> DoomedFront on tick 2 and splats
            // all 40 ships into P1's 118-ship garrison on tick 8.
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({ abortDoomedReinforcements: false });
            for (let t = 0; t < 10; t++) {
                await execLegacy.executeTick(b.game, b.p0, {
                    attackDesire: new Array(b.game.galaxy.stars.length).fill(0),
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(b.game.galaxy.stars.length).fill(
                        0,
                    ),
                    autoCarrierSpecialist: false,
                });
                await b.env.engine.tick(b.game, 1);
            }
            const reinAlive = b.game.galaxy.carriers.some(
                (c) =>
                    c.ownedByPlayerId?.toString() === b.p0._id.toString() &&
                    c.name === "Reinforce",
            );
            const relayShips =
                (b.star("Relay").ships ?? 0) +
                b.game.galaxy.carriers
                    .filter(
                        (c) =>
                            c.ownedByPlayerId?.toString() ===
                                b.p0._id.toString() &&
                            c.orbiting?.toString() ===
                                b.star("Relay")._id.toString(),
                    )
                    .reduce((a, c) => a + (c.ships ?? 0), 0);
            if (reinAlive || relayShips >= 35) {
                throw new Error(
                    `Baseline failed: expected legacy Reinforce to splat on DoomedFront (reinAlive=${reinAlive}, relayShips=${relayShips})`,
                );
            }
        },
        evaluate: (ctx) => {
            const p0Id = ctx.p0._id.toString();
            const rearId = ctx.star("Rear")._id.toString();
            const relayId = ctx.star("Relay")._id.toString();
            const safeShips =
                (ctx.star("Rear").ships ?? 0) +
                (ctx.star("Relay").ships ?? 0) +
                ctx.game.galaxy.carriers
                    .filter(
                        (c) =>
                            c.ownedByPlayerId?.toString() === p0Id &&
                            (c.orbiting?.toString() === rearId ||
                                c.orbiting?.toString() === relayId ||
                                c.waypoints?.[0]?.destination?.toString() ===
                                    rearId ||
                                c.waypoints?.[0]?.destination?.toString() ===
                                    relayId),
                    )
                    .reduce((a, c) => a + (c.ships ?? 0), 0);
            const reinAlive = ctx.game.galaxy.carriers.some(
                (c) =>
                    c.ownedByPlayerId?.toString() === p0Id &&
                    c.name === "Reinforce",
            );
            const passed =
                reinAlive &&
                owns(ctx.star("Relay"), ctx.p0) &&
                safeShips >= 50;
            return {
                passed,
                summary: passed
                    ? `Aborted Relay -> DoomedFront leg: reinAlive=${reinAlive}, safeShips=${safeShips}`
                    : `Failed: reinAlive=${reinAlive}, relayOwned=${owns(ctx.star("Relay"), ctx.p0)}, safeShips=${safeShips}`,
                details: { reinAlive, safeShips },
            };
        },
    },
    {
        id: "s16-bounce-early-reinforcement-before-fatal-wave",
        title: "S16: Bounce early inbound reinforcement out before fatal wave",
        category: "abandonment-bleed",
        description:
            "S16: In-transit reinforcement already locked on its final leg into a doomed star (ETA 1 < fatal wave ETA 2) switches from dropAll to collectAll and bounces out to SafeHub before enemy impact.",
        setup: (speed) => ({
            seed: 1602,
            tick: 25,
            players: {
                0: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
                1: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
            },
            stars: [
                {
                    key: "SafeHub",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 10,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 0, science: 0 },
                },
                {
                    key: "DoomedFront",
                    owner: 0,
                    x: speed * 6,
                    y: 0,
                    ships: 6,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "EnemyBase",
                    owner: 1,
                    x: speed * 12,
                    y: 0,
                    ships: 20,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 0, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "EarlyReinf",
                    owner: 0,
                    ships: 35,
                    // Already locked on final leg SafeHub -> DoomedFront (ETA 1) with dropAll + return.
                    x: speed * 5,
                    y: 0,
                    waypoints: [
                        {
                            source: "SafeHub",
                            destination: "DoomedFront",
                            action: "dropAll",
                        },
                        {
                            source: "DoomedFront",
                            destination: "SafeHub",
                            action: "nothing",
                        },
                    ],
                },
                {
                    key: "EnemyDoom",
                    owner: 1,
                    ships: 120,
                    // Lands on DoomedFront on tick 2 (1 tick after EarlyReinf touches DoomedFront).
                    x: speed * 8,
                    y: 0,
                    waypoints: [
                        {
                            source: "EnemyBase",
                            destination: "DoomedFront",
                            action: "dropAll",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 8,
            p0Decision: (game) => ({
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        verifyBaseline: async (build) => {
            // Legacy: EarlyReinf executes dropAll on tick 1, dumping 34 ships onto DoomedFront
            // and returning with 1 ship; EnemyDoom wipes all 40 ships on tick 2.
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({ abortDoomedReinforcements: false });
            for (let t = 0; t < 8; t++) {
                await execLegacy.executeTick(b.game, b.p0, {
                    attackDesire: new Array(b.game.galaxy.stars.length).fill(0),
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(b.game.galaxy.stars.length).fill(
                        0,
                    ),
                    autoCarrierSpecialist: false,
                });
                await b.env.engine.tick(b.game, 1);
            }
            const p0Id = b.p0._id.toString();
            const safeShips =
                (b.star("SafeHub").ships ?? 0) +
                b.game.galaxy.carriers
                    .filter((c) => c.ownedByPlayerId?.toString() === p0Id)
                    .reduce((a, c) => a + (c.ships ?? 0), 0);
            if (safeShips >= 20) {
                throw new Error(
                    `Baseline failed: expected legacy dropAll to lose EarlyReinf's 34 ships (safeShips=${safeShips})`,
                );
            }
        },
        evaluate: (ctx) => {
            const p0Id = ctx.p0._id.toString();
            const safeId = ctx.star("SafeHub")._id.toString();
            const safeShips =
                (ctx.star("SafeHub").ships ?? 0) +
                ctx.game.galaxy.carriers
                    .filter(
                        (c) =>
                            c.ownedByPlayerId?.toString() === p0Id &&
                            (c.orbiting?.toString() === safeId ||
                                c.waypoints?.[0]?.destination?.toString() ===
                                    safeId),
                    )
                    .reduce((a, c) => a + (c.ships ?? 0), 0);
            // SafeHub(10) + EarlyReinf(35) + DoomedFront collected(6) = 51 (or 45 under standAndBleed)
            const passed = owns(ctx.star("SafeHub"), ctx.p0) && safeShips >= 45;
            return {
                passed,
                summary: passed
                    ? `Bounced EarlyReinf out before fatal wave: safeShips=${safeShips}`
                    : `Failed: safeShips=${safeShips}`,
                details: { safeShips },
            };
        },
    },
    {
        id: "s16-withhold-wave1-helper-when-wave2-dooms-star",
        title: "S16: Withhold Wave-1 helper when Wave 2 dooms star",
        category: "abandonment-bleed",
        description:
            "S16: When FrontStar faces a small Wave 1 (ETA 5) followed by an overwhelming Wave 2 (ETA 7), Admiral withholds HelperStar's Wave-1 reinforcement instead of sacrificing it before Wave 2.",
        setup: (speed) => ({
            seed: 1603,
            tick: 25,
            players: {
                0: { credits: 0, weapons: 2, hyperspace: 1, scanning: 4 },
                1: { credits: 0, weapons: 2, hyperspace: 1, scanning: 4 },
            },
            stars: [
                {
                    key: "HelperStar",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 20,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 0, science: 0 },
                },
                {
                    key: "FrontStar",
                    owner: 0,
                    x: speed * 5,
                    y: 0,
                    ships: 2,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "EnemyBase",
                    owner: 1,
                    x: speed * 12,
                    y: 0,
                    ships: 10,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 0, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "HelperCar",
                    owner: 0,
                    ships: 1,
                    orbiting: "HelperStar",
                },
                {
                    key: "Wave1",
                    owner: 1,
                    ships: 10,
                    // ETA 5 to FrontStar — exact trigger window for HelperStar (eta 5).
                    x: speed * 10,
                    y: 0,
                    waypoints: [
                        {
                            source: "EnemyBase",
                            destination: "FrontStar",
                            action: "dropAll",
                        },
                    ],
                },
                {
                    key: "Wave2",
                    owner: 1,
                    ships: 100,
                    // ETA 7 to FrontStar — unwinnable!
                    x: speed * 12,
                    y: 0,
                    waypoints: [
                        {
                            source: "EnemyBase",
                            destination: "FrontStar",
                            action: "dropAll",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 9,
            p0Decision: (game) => ({
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        verifyBaseline: async (build) => {
            // Legacy (abortDoomedReinforcements: false): Wave 1 is processed first and
            // immediately launches HelperCar with ~12 ships before Wave 2 marks FrontStar doomed.
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({
                multiWaveDefense: true,
                abortDoomedReinforcements: false,
            });
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: new Array(b.game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(b.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            });
            const helperCar = b.game.galaxy.carriers.find(
                (c) => c.name === "HelperCar",
            );
            if (!helperCar || !helperCar.waypoints?.length) {
                throw new Error(
                    `Baseline failed: expected legacy multiWaveDefense to launch HelperCar on Wave 1`,
                );
            }
        },
        evaluate: (ctx) => {
            const p0Id = ctx.p0._id.toString();
            const helperId = ctx.star("HelperStar")._id.toString();
            const helperShips =
                (ctx.star("HelperStar").ships ?? 0) +
                ctx.game.galaxy.carriers
                    .filter(
                        (c) =>
                            c.ownedByPlayerId?.toString() === p0Id &&
                            c.orbiting?.toString() === helperId,
                    )
                    .reduce((a, c) => a + (c.ships ?? 0), 0);
            const passed =
                owns(ctx.star("HelperStar"), ctx.p0) && helperShips >= 20;
            return {
                passed,
                summary: passed
                    ? `Withheld Wave-1 helper from Wave-2 doomed star: helperShips=${helperShips}`
                    : `Failed: helperShips=${helperShips}`,
                details: { helperShips },
            };
        },
    },
    {
        id: "s17-reuse-idle-carrier-in-logistics",
        title: "S17: Pull nearby idle carrier for logistics instead of buying",
        category: "logistics-holdability",
        description:
            "S17: Carrier-less interior Shipyard with 25 surplus ships pulls a nearby idle carrier from IdleLeaf to shuttle ships to FrontHub instead of buying a new $25 carrier.",
        setup: (speed) => ({
            seed: 1701,
            tick: 25,
            players: {
                0: { credits: 200, weapons: 2, hyperspace: 1, scanning: 3 },
                1: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
            },
            stars: [
                {
                    key: "IdleLeaf",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 0,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "Shipyard",
                    owner: 0,
                    x: speed * 4,
                    y: 0,
                    ships: 25,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 2, science: 0 },
                },
                {
                    key: "FrontHub",
                    owner: 0,
                    x: speed * 8,
                    y: 0,
                    ships: 5,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "EnemyFront",
                    owner: 1,
                    x: speed * 14,
                    y: 0,
                    ships: 30,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 2, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "IdleCar",
                    owner: 0,
                    ships: 1,
                    orbiting: "IdleLeaf",
                },
            ],
            opponentMode: "scripted",
            ticks: 10,
            p0Decision: (game) => ({
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        verifyBaseline: async (build) => {
            // Legacy (reuseIdleCarriers: false): Shipyard buys a brand-new $25 carrier
            // on tick 0 while IdleCar sits parked on IdleLeaf.
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({
                reuseIdleCarriers: false,
                idleCarrierPullMaxTicks: 0,
            });
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: new Array(b.game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(b.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            });
            const p0Cars = b.game.galaxy.carriers.filter(
                (c) => c.ownedByPlayerId?.toString() === b.p0._id.toString(),
            ).length;
            if (p0Cars < 2 || (b.p0.credits ?? 0) > 175) {
                throw new Error(
                    `Baseline failed: expected legacy logistics to buy a 2nd carrier (p0Cars=${p0Cars}, credits=${b.p0.credits})`,
                );
            }
        },
        evaluate: (ctx) => {
            const p0Id = ctx.p0._id.toString();
            const frontId = ctx.star("FrontHub")._id.toString();
            const frontShips =
                (ctx.star("FrontHub").ships ?? 0) +
                ctx.game.galaxy.carriers
                    .filter(
                        (c) =>
                            c.ownedByPlayerId?.toString() === p0Id &&
                            c.orbiting?.toString() === frontId,
                    )
                    .reduce((a, c) => a + (c.ships ?? 0), 0);
            const puzzleCarriers = ctx.p0PuzzleCarrierIds.size;
            const passed =
                puzzleCarriers === 1 &&
                (ctx.clutterCount > 0 || (ctx.p0.credits ?? 0) === 200) &&
                frontShips >= 25;
            return {
                passed,
                summary: passed
                    ? `Reused IdleCar without buying: puzzleCarriers=${puzzleCarriers}, credits=${ctx.p0.credits}, frontShips=${frontShips}`
                    : `Failed: puzzleCarriers=${puzzleCarriers}, credits=${ctx.p0.credits}, frontShips=${frontShips}`,
                details: {
                    puzzleCarriers,
                    credits: ctx.p0.credits,
                    frontShips,
                },
            };
        },
    },
    {
        id: "s17-stage-stranded-idle-carrier-to-shipyard",
        title: "S17: Stage stranded idle carrier onto carrier-less shipyard",
        category: "logistics-holdability",
        description:
            "S17: Idle carrier stranded on a quiet 0-industry interior leaf proactively stages onto a nearby carrier-less shipyard (ignoring empty 0-industry stars) without buying any carrier.",
        setup: (speed) => ({
            seed: 1702,
            tick: 25,
            players: {
                0: { credits: 200, weapons: 2, hyperspace: 1, scanning: 3 },
                1: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
            },
            stars: [
                {
                    key: "IdleLeaf",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 0,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "EmptyZero",
                    owner: 0,
                    x: speed * 2,
                    y: speed * 2,
                    ships: 0,
                    infrastructure: { economy: 0, industry: 0, science: 0 },
                },
                {
                    key: "CoreShipyard",
                    owner: 0,
                    x: speed * 4,
                    y: 0,
                    ships: 6,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 4, science: 0 },
                },
                {
                    key: "FarEnemy",
                    owner: 1,
                    x: speed * 40,
                    y: 0,
                    ships: 20,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 1, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "IdleCar",
                    owner: 0,
                    ships: 1,
                    orbiting: "IdleLeaf",
                },
            ],
            opponentMode: "scripted",
            ticks: 6,
            p0Decision: (game) => ({
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        verifyBaseline: async (build) => {
            // Legacy (reuseIdleCarriers: false): IdleCar stays stranded on IdleLeaf forever.
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({
                reuseIdleCarriers: false,
                idleCarrierPullMaxTicks: 0,
            });
            for (let t = 0; t < 6; t++) {
                await execLegacy.executeTick(b.game, b.p0, {
                    attackDesire: new Array(b.game.galaxy.stars.length).fill(0),
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(b.game.galaxy.stars.length).fill(
                        0,
                    ),
                    autoCarrierSpecialist: false,
                });
                await b.env.engine.tick(b.game, 1);
            }
            const car = b.game.galaxy.carriers.find(
                (c) => c.name === "IdleCar",
            );
            if (
                !car ||
                car.orbiting?.toString() !== b.star("IdleLeaf")._id.toString()
            ) {
                throw new Error(
                    `Baseline failed: expected IdleCar to remain stranded on IdleLeaf under legacy config`,
                );
            }
        },
        evaluate: (ctx) => {
            const car = ctx.game.galaxy.carriers.find(
                (c) => c.name === "IdleCar",
            );
            const atShipyard =
                car != null &&
                car.orbiting?.toString() ===
                    ctx.star("CoreShipyard")._id.toString();
            const passed =
                atShipyard &&
                ctx.p0PuzzleCarrierIds.size === 1 &&
                (ctx.clutterCount > 0 || (ctx.p0.credits ?? 0) === 200);
            return {
                passed,
                summary: passed
                    ? `Staged IdleCar to CoreShipyard (0 carriers bought, credits=${ctx.p0.credits})`
                    : `Failed: atShipyard=${atShipyard}, orbiting=${car?.orbiting}, puzzleCarriers=${ctx.p0PuzzleCarrierIds.size}`,
                details: {
                    atShipyard,
                    puzzleCarriers: ctx.p0PuzzleCarrierIds.size,
                    credits: ctx.p0.credits,
                },
            };
        },
    },
    {
        id: "s18-buy-plain-carrier-instead-of-risking-sole-pathfinder",
        title: "S18: Buy plain carrier instead of sending sole Pathfinder into combat",
        category: "defensive-specialist",
        description:
            "S18: When a Pathfinder is the sole orbiting carrier on a launch star with affordable credits, Admiral leaves the Pathfinder parked safely and buys a plain $25 carrier to execute the enemy assault.",
        setup: (speed) => ({
            seed: 1801,
            tick: 25,
            players: {
                0: { credits: 100, weapons: 2, hyperspace: 1, scanning: 3 },
                1: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
            },
            stars: [
                {
                    key: "LaunchStar",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 60,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 2, science: 0 },
                },
                {
                    key: "EnemyTarget",
                    owner: 1,
                    x: speed * 5,
                    y: 0,
                    ships: 8,
                    homeStar: true,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "MyPathfinder",
                    owner: 0,
                    ships: 1,
                    orbiting: "LaunchStar",
                    specialistId: 14, // Pathfinder (+1 HS, 0 wep)
                },
            ],
            opponentMode: "scripted",
            ticks: 6,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyTarget")] = 10.0;
                return {
                    attackDesire: desire,
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            // Legacy (protectUtilitySpecialists: false): grabs sole MyPathfinder and sends it into EnemyTarget.
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({ protectUtilitySpecialists: false });
            const desire = new Array(b.game.galaxy.stars.length).fill(0);
            desire[b.starIndex("EnemyTarget")] = 10.0;
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: desire,
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(b.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            });
            const pf = b.game.galaxy.carriers.find(
                (c) => c.name === "MyPathfinder",
            );
            const sentPfToEnemy =
                pf != null &&
                pf.waypoints?.some(
                    (w) =>
                        w.destination.toString() ===
                        b.star("EnemyTarget")._id.toString(),
                );
            if (!sentPfToEnemy) {
                throw new Error(
                    `Baseline failed: expected legacy _launchShips to send sole MyPathfinder to EnemyTarget`,
                );
            }
        },
        evaluate: (ctx) => {
            const pf = ctx.game.galaxy.carriers.find(
                (c) => c.name === "MyPathfinder",
            );
            const enemyId = ctx.star("EnemyTarget")._id.toString();
            const pfSafe =
                pf != null &&
                pf.orbiting?.toString() !== enemyId &&
                !(pf.waypoints ?? []).some(
                    (w) => w.destination.toString() === enemyId,
                );
            const captured = owns(ctx.star("EnemyTarget"), ctx.p0);
            const passed = captured && pfSafe;
            return {
                passed,
                summary: passed
                    ? `Bought plain carrier to capture EnemyTarget while keeping MyPathfinder out of combat`
                    : `Failed: captured=${captured}, pfSafe=${pfSafe}, pfOrbiting=${pf?.orbiting}`,
                details: { captured, pfSafe },
            };
        },
    },
    {
        id: "s18-prefer-plain-carrier-over-pathfinder-in-combat",
        title: "S18: Prefer plain carrier over 0-weapon Pathfinder when both orbit",
        category: "defensive-specialist",
        description:
            "S18: When both a Pathfinder (listed first) and a plain carrier orbit a launch star with 0 credits, Admiral picks the plain carrier for the enemy assault and keeps the Pathfinder parked.",
        setup: (speed) => ({
            seed: 1802,
            tick: 25,
            players: {
                0: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
                1: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
            },
            stars: [
                {
                    key: "LaunchStar",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 60,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 2, science: 0 },
                },
                {
                    key: "EnemyTarget",
                    owner: 1,
                    x: speed * 5,
                    y: 0,
                    ships: 8,
                    homeStar: true,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "MyPathfinder",
                    owner: 0,
                    ships: 1,
                    orbiting: "LaunchStar",
                    specialistId: 14, // Pathfinder listed FIRST in idle array
                },
                {
                    key: "PlainCar",
                    owner: 0,
                    ships: 1,
                    orbiting: "LaunchStar",
                },
            ],
            opponentMode: "scripted",
            ticks: 5,
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndex("EnemyTarget")] = 10.0;
                return {
                    attackDesire: desire,
                    budgetSplit: [0, 0, 0, 0, 1],
                    garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(
                        0,
                    ),
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            // Legacy (protectUtilitySpecialists: false): weapons >= 0 treats Pathfinder
            // identically to PlainCar, picking MyPathfinder at index 0.
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({ protectUtilitySpecialists: false });
            const desire = new Array(b.game.galaxy.stars.length).fill(0);
            desire[b.starIndex("EnemyTarget")] = 10.0;
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: desire,
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(b.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            });
            const pf = b.game.galaxy.carriers.find(
                (c) => c.name === "MyPathfinder",
            );
            const sentPfToEnemy =
                pf != null &&
                pf.waypoints?.some(
                    (w) =>
                        w.destination.toString() ===
                        b.star("EnemyTarget")._id.toString(),
                );
            if (!sentPfToEnemy) {
                throw new Error(
                    `Baseline failed: expected legacy selection (weapons >= 0) to pick MyPathfinder ahead of PlainCar`,
                );
            }
        },
        evaluate: (ctx) => {
            const pf = ctx.game.galaxy.carriers.find(
                (c) => c.name === "MyPathfinder",
            );
            const plain = ctx.game.galaxy.carriers.find(
                (c) => c.name === "PlainCar",
            );
            const enemyId = ctx.star("EnemyTarget")._id.toString();
            const pfSafe =
                pf != null &&
                pf.orbiting?.toString() !== enemyId &&
                !(pf.waypoints ?? []).some(
                    (w) => w.destination.toString() === enemyId,
                );
            const plainUsed =
                plain != null &&
                (plain.orbiting?.toString() === enemyId ||
                    (plain.waypoints ?? []).some(
                        (w) => w.destination.toString() === enemyId,
                    ));
            const captured = owns(ctx.star("EnemyTarget"), ctx.p0);
            const passed = captured && pfSafe && plainUsed;
            return {
                passed,
                summary: passed
                    ? `Selected PlainCar over MyPathfinder for EnemyTarget assault`
                    : `Failed: captured=${captured}, pfSafe=${pfSafe}, plainUsed=${plainUsed}`,
                details: { captured, pfSafe, plainUsed },
            };
        },
    },
    {
        id: "s18-evacuate-pathfinder-from-attacked-star-before-combat",
        title: "S18: Evacuate 0-weapon Pathfinder off attacked star before combat",
        category: "defensive-specialist",
        description:
            "S18: A Pathfinder orbiting an attacked star drops its excess ships onto the star and evacuates to SafeRear before enemy impact instead of sitting in combat orbit.",
        setup: (speed) => ({
            seed: 1803,
            tick: 25,
            players: {
                0: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
                1: { credits: 0, weapons: 2, hyperspace: 1, scanning: 3 },
            },
            stars: [
                {
                    key: "SafeRear",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 10,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 1, science: 0 },
                },
                {
                    key: "ThreatenedStar",
                    owner: 0,
                    x: speed * 5,
                    y: 0,
                    ships: 25,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "EnemyBase",
                    owner: 1,
                    x: speed * 10,
                    y: 0,
                    ships: 10,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 1, science: 0 },
                },
            ],
            carriers: [
                {
                    key: "MyPathfinder",
                    owner: 0,
                    ships: 8,
                    orbiting: "ThreatenedStar",
                    specialistId: 14, // Pathfinder (0 weapons)
                },
                {
                    key: "EnemyWave",
                    owner: 1,
                    ships: 20,
                    // ETA 2 to ThreatenedStar; ThreatenedStar holds easily, but legacy leaves Pathfinder sitting in combat orbit.
                    x: speed * 7,
                    y: 0,
                    waypoints: [
                        {
                            source: "EnemyBase",
                            destination: "ThreatenedStar",
                            action: "dropAll",
                        },
                    ],
                },
            ],
            opponentMode: "scripted",
            ticks: 7,
            decision0: (ctx) => ({
                attackDesire: new Array(ctx.game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(ctx.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            }),
        }),
        verifyBaseline: async (build) => {
            // Legacy (protectUtilitySpecialists: false, evacuateDebuffCarriers: true):
            // Pathfinder has weapons === 0 so S3 ignores it and leaves it orbiting ThreatenedStar.
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({
                evacuateDebuffCarriers: true,
                protectUtilitySpecialists: false,
            });
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: new Array(b.game.galaxy.stars.length).fill(0),
                budgetSplit: [0, 0, 0, 0, 1],
                garrisonTarget: new Array(b.game.galaxy.stars.length).fill(0),
                autoCarrierSpecialist: false,
            });
            const pf = b.game.galaxy.carriers.find(
                (c) => c.name === "MyPathfinder",
            );
            const leftInOrbit =
                pf != null &&
                pf.orbiting?.toString() ===
                    b.star("ThreatenedStar")._id.toString() &&
                (!pf.waypoints || pf.waypoints.length === 0);
            if (!leftInOrbit) {
                throw new Error(
                    `Baseline failed: expected legacy S3-only config to leave 0-weapon MyPathfinder orbiting ThreatenedStar`,
                );
            }
        },
        evaluate: (ctx) => {
            const p0Id = ctx.p0._id.toString();
            const pf = ctx.game.galaxy.carriers.find(
                (c) =>
                    c.ownedByPlayerId?.toString() === p0Id &&
                    c.name === "MyPathfinder",
            );
            const threatenedId = ctx.star("ThreatenedStar")._id.toString();
            const evacuated =
                pf != null &&
                !pf.isScuttled &&
                pf.orbiting?.toString() !== threatenedId;
            const starHeld = owns(ctx.star("ThreatenedStar"), ctx.p0);
            const passed = evacuated && starHeld;
            return {
                passed,
                summary: passed
                    ? `Evacuated MyPathfinder off ThreatenedStar while holding star (pfOrbiting=${pf?.orbiting}, ships=${pf?.ships})`
                    : `Failed: evacuated=${evacuated}, starHeld=${starHeld}, pfOrbiting=${pf?.orbiting}`,
                details: { evacuated, starHeld, pfShips: pf?.ships },
            };
        },
    },
    {
        id: "s19-afk-zero-reserve-blitz",
        title: "S19: Blitz undefended outer star of pre-takeover AFK seat without reserve hesitation",
        category: "offensive-reinforcements",
        description:
            "S19 (BACKLOG #8 / New Kenor): Past Cycle 1, a pre-takeover AFK human still holds initial 6 stars and 5/5/1 E/I/S with 1 stationary carrier. Admiral recognizes the AFK seat will not reinforce from its 50-ship home star and captures the undefended outer star immediately.",
        setup: (speed) => ({
            seed: 1901,
            tick: 25,
            opponentMode: "scripted",
            ticks: 7,
            players: {
                0: { credits: 0, weapons: 2, hyperspace: 2, scanning: 4 },
                1: {
                    credits: 0,
                    weapons: 2,
                    hyperspace: 2,
                    scanning: 4,
                    isAIControlled: false,
                    stats: {
                        totalStars: 6,
                        totalEconomy: 5,
                        totalIndustry: 5,
                        totalScience: 1,
                        totalCarriers: 1,
                    },
                },
            },
            stars: [
                {
                    key: "LaunchStar",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 24,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 2, science: 0 },
                },
                {
                    key: "AfkOuter",
                    owner: 1,
                    x: speed * 5,
                    y: 0,
                    ships: 10,
                    infrastructure: { economy: 0, industry: 0, science: 0 },
                },
                {
                    key: "AfkHome",
                    owner: 1,
                    x: speed * 7,
                    y: 0,
                    ships: 50,
                    homeStar: true,
                    infrastructure: { economy: 5, industry: 5, science: 1 },
                },
            ],
            carriers: [
                { key: "StrikeCar", owner: 0, ships: 1, orbiting: "LaunchStar" },
                { key: "AfkIdleCar", owner: 1, ships: 1, orbiting: "AfkHome" },
            ],
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndexByKey.get("AfkOuter")!] = 1.0;
                return {
                    attackDesire: desire,
                    attackMargin: 2.0,
                    budgetSplit: [0, 0, 0, 0, 1],
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({
                offenseReinforcementAware: true,
                offenseEnemyReserveWeight: 1.0,
                afkBlitzMeta: false,
                aiBlitzMeta: false,
            });
            const desire = new Array(b.game.galaxy.stars.length).fill(0);
            desire[b.starIndexByKey.get("AfkOuter")!] = 1.0;
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: desire,
                attackMargin: 2.0,
                budgetSplit: [0, 0, 0, 0, 1],
                autoCarrierSpecialist: false,
            });
            const strikeCar = b.game.galaxy.carriers.find(
                (c) => c.name === "StrikeCar",
            );
            const launched = (strikeCar?.waypoints?.length ?? 0) > 0;
            if (launched) {
                throw new Error(
                    "Baseline failed: expected legacy (aiBlitzMeta: false) to hesitate against AfkHome's 50-ship reserve",
                );
            }
        },
        evaluate: (ctx) => {
            const captured = owns(ctx.star("AfkOuter"), ctx.p0);
            return {
                passed: captured,
                summary: captured
                    ? `Blitzed and captured AfkOuter despite AfkHome's 50-ship garrison`
                    : `Failed: AfkOuter owner=${ctx.star("AfkOuter").ownedByPlayerId}`,
                details: { captured },
            };
        },
    },
    {
        id: "s19-ai-discounted-reserve-and-pinning-probe",
        title: "S19: Blitz built-in AI star with discounted reserve and 1-ship pinning probe",
        category: "offensive-reinforcements",
        description:
            "S19 (BACKLOG #8 / New Kenor): Against a built-in AI seat with a 36-ship adjacent reserve star, Admiral discounts AI reserves, launches the strike from StrikeHub, and simultaneously sends a 1-ship plain-carrier pinning probe from PinOutpost to freeze AiReserve via ai.ts:1077 so StrikeHub captures AiTarget.",
        setup: (speed) => ({
            seed: 1902,
            tick: 25,
            opponentMode: "scripted",
            ticks: 8,
            players: {
                0: { credits: 0, weapons: 2, hyperspace: 2, scanning: 4 },
                1: {
                    credits: 0,
                    weapons: 2,
                    hyperspace: 2,
                    scanning: 4,
                    isAIControlled: true,
                },
            },
            stars: [
                {
                    key: "StrikeHub",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 40,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 2, science: 0 },
                },
                {
                    key: "PinOutpost",
                    owner: 0,
                    x: speed * 4,
                    y: speed * 6.5,
                    ships: 5,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "AiTarget",
                    owner: 1,
                    x: speed * 6,
                    y: 0,
                    ships: 10,
                    infrastructure: { economy: 2, industry: 0, science: 2 },
                },
                {
                    key: "AiReserve",
                    owner: 1,
                    x: speed * 6,
                    y: speed * 2.5,
                    ships: 36,
                    homeStar: true,
                    infrastructure: { economy: 3, industry: 0, science: 1 },
                },
            ],
            carriers: [
                { key: "StrikeCar", owner: 0, ships: 1, orbiting: "StrikeHub" },
                { key: "PinCar", owner: 0, ships: 1, orbiting: "PinOutpost" },
                { key: "AiResCar", owner: 1, ships: 1, orbiting: "AiReserve" },
            ],
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndexByKey.get("AiTarget")!] = 1.0;
                return {
                    attackDesire: desire,
                    attackMargin: 2.0,
                    budgetSplit: [0, 0, 0, 0, 1],
                    autoCarrierSpecialist: false,
                };
            },
        }),
        verifyBaseline: async (build) => {
            const b = await build();
            const execLegacy = new TacticalExecutor(b.env.engine.container);
            execLegacy.setConfig({
                offenseReinforcementAware: true,
                offenseEnemyReserveWeight: 1.0,
                aiBlitzMeta: false,
            });
            const desire = new Array(b.game.galaxy.stars.length).fill(0);
            desire[b.starIndexByKey.get("AiTarget")!] = 1.0;
            await execLegacy.executeTick(b.game, b.p0, {
                attackDesire: desire,
                attackMargin: 2.0,
                budgetSplit: [0, 0, 0, 0, 1],
                autoCarrierSpecialist: false,
            });
            const strikeCar = b.game.galaxy.carriers.find(
                (c) => c.name === "StrikeCar",
            );
            const pinCar = b.game.galaxy.carriers.find(
                (c) => c.name === "PinCar",
            );
            if (
                (strikeCar?.waypoints?.length ?? 0) > 0 ||
                (pinCar?.waypoints?.length ?? 0) > 0
            ) {
                throw new Error(
                    "Baseline failed: expected legacy (aiBlitzMeta: false) to hold back against AiReserve's 36 ships",
                );
            }
        },
        evaluate: (ctx) => {
            const captured = owns(ctx.star("AiTarget"), ctx.p0);
            const pinOutpostId = ctx.star("PinOutpost")._id.toString();
            const pinCar = ctx.game.galaxy.carriers.find(
                (c) => c.name === "PinCar",
            );
            // PinCar either already died on AiReserve or left PinOutpost on its pinning mission
            const pinSent =
                !pinCar || pinCar.orbiting?.toString() !== pinOutpostId;
            const passed = captured && pinSent;
            return {
                passed,
                summary: passed
                    ? `Captured AiTarget while 1-ship PinCar pinned AiReserve`
                    : `Failed: captured=${captured}, pinSent=${pinSent}`,
                details: { captured, pinSent },
            };
        },
    },
    {
        id: "s19-human-opponent-unaffected-by-ai-blitz",
        title: "S19: Active human opponent is never discounted or 1-ship pinned by AI blitz meta",
        category: "offensive-reinforcements",
        description:
            "S19 safety check: Identical geometry to the AI blitz scenario, except P1 is an active human (isAIControlled=false, expanded stats). With aiBlitzMeta=true, Admiral must still count full human reserves and must NOT launch an undersized attack or 1-ship suicide pin.",
        setup: (speed) => ({
            seed: 1903,
            tick: 25,
            opponentMode: "scripted",
            ticks: 2,
            players: {
                0: { credits: 0, weapons: 2, hyperspace: 2, scanning: 4 },
                1: {
                    credits: 0,
                    weapons: 2,
                    hyperspace: 2,
                    scanning: 4,
                    isAIControlled: false,
                    stats: {
                        totalStars: 10,
                        totalEconomy: 12,
                        totalIndustry: 10,
                        totalScience: 4,
                        totalCarriers: 5,
                    },
                },
            },
            stars: [
                {
                    key: "StrikeHub",
                    owner: 0,
                    x: 0,
                    y: 0,
                    ships: 40,
                    homeStar: true,
                    infrastructure: { economy: 2, industry: 2, science: 0 },
                },
                {
                    key: "PinOutpost",
                    owner: 0,
                    x: speed * 4,
                    y: speed * 6.5,
                    ships: 5,
                    infrastructure: { economy: 1, industry: 0, science: 0 },
                },
                {
                    key: "HumanTarget",
                    owner: 1,
                    x: speed * 6,
                    y: 0,
                    ships: 10,
                    infrastructure: { economy: 2, industry: 0, science: 2 },
                },
                {
                    key: "HumanReserve",
                    owner: 1,
                    x: speed * 6,
                    y: speed * 2.5,
                    ships: 36,
                    homeStar: true,
                    infrastructure: { economy: 3, industry: 0, science: 1 },
                },
            ],
            carriers: [
                { key: "StrikeCar", owner: 0, ships: 1, orbiting: "StrikeHub" },
                { key: "PinCar", owner: 0, ships: 1, orbiting: "PinOutpost" },
            ],
            decision0: (ctx) => {
                const desire = new Array(ctx.game.galaxy.stars.length).fill(0);
                desire[ctx.starIndexByKey.get("HumanTarget")!] = 1.0;
                return {
                    attackDesire: desire,
                    attackMargin: 2.0,
                    budgetSplit: [0, 0, 0, 0, 1],
                    autoCarrierSpecialist: false,
                };
            },
        }),
        evaluate: (ctx) => {
            const p0Id = ctx.p0._id.toString();
            const strikeCar = ctx.game.galaxy.carriers.find(
                (c) =>
                    c.ownedByPlayerId?.toString() === p0Id &&
                    c.name === "StrikeCar",
            );
            const pinCar = ctx.game.galaxy.carriers.find(
                (c) =>
                    c.ownedByPlayerId?.toString() === p0Id &&
                    c.name === "PinCar",
            );
            const strikeHeld =
                strikeCar != null &&
                strikeCar.orbiting?.toString() ===
                    ctx.star("StrikeHub")._id.toString() &&
                (!strikeCar.waypoints || strikeCar.waypoints.length === 0);
            const pinHeld =
                pinCar != null &&
                pinCar.orbiting?.toString() ===
                    ctx.star("PinOutpost")._id.toString() &&
                (!pinCar.waypoints || pinCar.waypoints.length === 0);
            const passed = strikeHeld && pinHeld;
            return {
                passed,
                summary: passed
                    ? `Respected full human reserves (held StrikeCar & PinCar)`
                    : `Failed: strikeHeld=${strikeHeld}, pinHeld=${pinHeld}`,
                details: { strikeHeld, pinHeld },
            };
        },
    },
];

// Standalone CLI scorecard runner
// Usage:
//   LOGGING_LEVEL=fatal npx tsx sim/admiral/tacticalScenarios.ts
//   LOGGING_LEVEL=fatal npx tsx sim/admiral/tacticalScenarios.ts --mode=cluttered --clutter-stars=150 --clutter-seed=42
//   LOGGING_LEVEL=fatal npx tsx sim/admiral/tacticalScenarios.ts --mode=clean --filter=ally-transit
if (require.main === module) {
    (async () => {
        const args = process.argv.slice(2);
        const getArg = (name: string): string | undefined => {
            const eq = args.find((a) => a.startsWith(`--${name}=`));
            if (eq) return eq.slice(name.length + 3);
            const idx = args.indexOf(`--${name}`);
            return idx >= 0 ? args[idx + 1] : undefined;
        };

        const mode = (getArg("mode") ?? "both") as
            "both" | "clean" | "cluttered";
        const clutterStars = Number(getArg("clutter-stars") ?? 150);
        const clutterSeedArg = getArg("clutter-seed");
        const explicitClutterSeed =
            clutterSeedArg != null ? Number(clutterSeedArg) : undefined;
        const filter = getArg("filter");

        const scenarios = filter
            ? TACTICAL_SCENARIOS.filter(
                  (s) => s.id.includes(filter) || s.category.includes(filter),
              )
            : TACTICAL_SCENARIOS;

        const runPass = async (
            label: string,
            clutter: boolean | ClutterOptions,
        ) => {
            let passedCount = 0;
            let totalTickMs = 0;
            console.log(`\n=== TacticalExecutor Scorecard (${label}) ===\n`);
            for (const scenario of scenarios) {
                const { ctx, result, avgTickMs } = await runScenario(scenario, {
                    clutter,
                });
                if (result.passed) passedCount++;
                totalTickMs += avgTickMs;
                const badge = result.passed ? "PASS" : "FAIL";
                const seedTag =
                    ctx.clutterSeed !== null
                        ? ` [seed=${ctx.clutterSeed}]`
                        : "";
                console.log(
                    `[${badge}] ${scenario.id.padEnd(44)} | ${avgTickMs.toFixed(1).padStart(5)} ms/t${seedTag} | ${result.summary}`,
                );
            }
            const meanTickMs = totalTickMs / Math.max(1, scenarios.length);
            console.log(
                `\nSummary (${label}): ${passedCount}/${scenarios.length} passed (avg ${meanTickMs.toFixed(1)} ms/tick).\n`,
            );
        };

        if (mode === "both" || mode === "clean") {
            await runPass("clean", false);
        }
        if (mode === "both" || mode === "cluttered") {
            const seedLabel =
                explicitClutterSeed != null
                    ? `seed=${explicitClutterSeed}`
                    : "deterministic per-scenario seed";
            await runPass(`cluttered: +${clutterStars} stars, ${seedLabel}`, {
                count: clutterStars,
                seed: explicitClutterSeed,
            });
        }
    })().catch((err) => {
        console.error(err);
        process.exit(1);
    });
}
