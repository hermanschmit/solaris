// Purpose-built tactical executor for Admiral seats.
//
// Replaces AIService's single-star greedy heuristic with an executor designed
// around continuous spatial intent from a neural policy + exact algorithmic
// micro:
//   1. Triage & evacuation: evaluates incoming enemy fleets; reinforces stars
//      that can be held and evacuates garrisons from doomed stars before impact
//      (never buying upgrades on doomed stars).
//   2. Targeted pointer upgrades + Warp Gates: spends cycle budgets by
//      (priority / marginal_cost) across stars for Science, Industry, Economy
//      and arterial Warp Gates.
//   3. Multi-hop & Explorer claims: expands to unclaimed stars across the
//      hyperspace graph and hires Explorer specialists for out-of-range pockets.
//   4. Synchronized Time-on-Target (ToT) multi-star invasions: pools surplus
//      ships from multiple nearby stars and sets `delayTicks` on closer
//      carriers so all attacking fleets arrive on the exact same tick.
//   5. Proactive border garrisoning & Warp-Gate logistics: routes interior
//      ships above `garrisonTarget` along shortest tick-cost paths toward
//      under-garrisoned chokepoints and staging stars.
//
// Runs strictly inside `applyFog` when fog of war is active, so it never reads
// hidden enemy carriers, hidden infrastructure or true hidden garrisons.

import mongoose from "mongoose";
import { CarrierWaypointBase, ValidationError } from "@solaris/common";
import { VISIBLE } from "../beliefData";
import { Game } from "../../services/types/Game";
import { Player } from "../../services/types/Player";
import { Star, InfrastructureType } from "../../services/types/Star";
import { Carrier } from "../../services/types/Carrier";
import { DBObjectId } from "../../services/types/DBObjectId";
import { DependencyContainer } from "../../services/types/DependencyContainer";

const SPEC_LIEUTENANT = 2; // +1 weapons, -1 hyperspace (cost 2)
const SPEC_COLONEL = 3; // +2 weapons, -1 hyperspace, x0.75 speed (cost 3)
const SPEC_SMUGGLER = 5; // x2 speed, -1 weapons, -1 hyperspace (cost 5)
const SPEC_EXPLORER = 6; // +3 hyperspace, x1.5 speed, -3 weapons (cost 3)
const SPEC_INFILTRATOR = 9; // -1 enemy weapons, no range/speed penalty (cost 3)
const SPEC_PATHFINDER = 14; // +1 hyperspace, 0 weapons penalty (cost 1)
const SPEC_SIEGE_BREAKER = 20; // +4 attacker weapons vs star, 15 ticks, no range/speed penalty (cost 3)
const SPEC_STAR_MINERAL_EXTRACTOR = 14; // +2 terraforming on star (cost 1)

export interface AdmiralDecision {
    // Per-star spatial intent (length S):
    // Desired minimum ship garrison on own stars (proactive border deterrence).
    garrisonTarget?: number[];
    // Multiplier / score on non-own stars for claiming & invading (>0).
    attackDesire?: number[];
    // Pointer weights (>0) over own stars for infrastructure & warp gates.
    industryPriority?: number[];
    sciencePriority?: number[];
    economyPriority?: number[];
    warpGatePriority?: number[];

    // Macro cycle budget shares: [science, industry, economy, warpGate, carrierReserve]
    budgetSplit?: number[];
    // Safety multiplier on calculated ships needed for invasions (default 1.35).
    attackMargin?: number;
    // Maximum synchronized arrival horizon in ticks for invasions/claims (default 40).
    maxAttackTicks?: number;
    // Fraction of required defense below which an attacked star is triaged as doomed
    // and evacuated rather than fed piecemeal reinforcements (default 0.85).
    triageThreshold?: number;

    // Discrete cycle choices:
    research?: string;
    researchNext?: string;
    hire?: { star: number; specialist: number }[];
    autoCarrierSpecialist?: boolean;
    court?: boolean;
    betray?: boolean;

    // Under fog: conservation-constrained believed ships & industry per star.
    beliefs?: {
        ships?: (number | null)[];
        industry?: (number | null)[];
    };
}

interface IncomingWave {
    starIndex: number;
    star: Star;
    ticksUntil: number;
    carriers: Carrier[];
}

export interface TacticalAlertEvent {
    kind:
        | "surprise_attack"
        | "emergency_reserve_dip"
        | "emergency_specialist_dip";
    starIndex: number;
    starId: string;
    starName: string;
    attackerPlayerId?: string;
    attackerAlias?: string;
    specialistId?: number;
    specialistName?: string;
    ships: number;
    ticksUntil?: number;
    carrierIds?: string[];
    message: string;
}

export interface TacticalDiplomacyHooks {
    isHostile: (playerId: string) => boolean;
    isAllied: (playerId: string) => boolean;
    isProtected: (playerId: string) => boolean;
    getAttackStartTick?: (playerId: string) => number | null;
    neutralBorderPosture?: "defend" | "open";
    alliedBorderPosture?: "open" | "watch";
    allowAlliedStarTransit?: boolean;
    allowContestedNeutralClaims?: boolean;
}

export interface TacticalExecutorConfig {
    // Specialist economy thresholds
    mineralExtractorMinSavings: number;
    mineralExtractorEcoMinSavings: number;
    mineralExtractorMinBudget: number;
    mineralExtractorWgMinCost: number;
    siegeBreakerReqMin: number;
    siegeBreakerProactiveMinShips: number;
    colonelMinShips: number;
    infiltratorMinShips: number;
    lieutenantMinShips: number;

    // Expansion, frontier & subtree sizing
    frontierNearMult: number;
    frontierMidMult: number;
    backlinePenalty: number;
    binaryStarClaimMult: number;
    highNatResClaimMult: number;
    maxSubtreeSeedShips: number;
    pathfinderMinSubtree: number;
    explorerMinSubtree: number;
    maxClaimReserveCarriers: number;
    // Longest chain (in extra hops) a claim carrier is extended along after its
    // first target, toward the farthest star it can still reach at that star's
    // earliest possible tick (0 disables chain extension).
    claimChainMaxHops: number;

    // Combat & border deterrence
    borderGuardCap: number;
    borderGuardFrac: number;

    // Axis 1 additive upgrades (exact no-op defaults: false / 0)
    stripNegativeWeaponCarriers: boolean;
    smugglerFerryMinShips: number;
    smugglerFerryMinEta: number;
    rivalKnockoutBonus: number;
    frontierFurthestFirstBonus: number;
    voronoiBorderGuardScale: number;
    specialistsTechMinScience: number;
    specialistsTechTargetLevel: number;
}

export const DEFAULT_TACTICAL_EXECUTOR_CONFIG: TacticalExecutorConfig = {
    mineralExtractorMinSavings: 150,
    mineralExtractorEcoMinSavings: 180,
    mineralExtractorMinBudget: 250,
    mineralExtractorWgMinCost: 300,
    siegeBreakerReqMin: 40,
    siegeBreakerProactiveMinShips: 70,
    colonelMinShips: 75,
    infiltratorMinShips: 75,
    lieutenantMinShips: 90,

    frontierNearMult: 2.4,
    frontierMidMult: 1.75,
    backlinePenalty: 0.72,
    binaryStarClaimMult: 1.45,
    highNatResClaimMult: 1.3,
    maxSubtreeSeedShips: 5,
    pathfinderMinSubtree: 2,
    explorerMinSubtree: 3,
    maxClaimReserveCarriers: 6,
    claimChainMaxHops: 12,

    borderGuardCap: 22,
    borderGuardFrac: 0.15,

    // Axis 1 additive upgrades (promoted from 72h campaign winning axis1_combo.json)
    stripNegativeWeaponCarriers: true,
    smugglerFerryMinShips: 80,
    smugglerFerryMinEta: 14,
    rivalKnockoutBonus: 0.5,
    frontierFurthestFirstBonus: 0.45,
    voronoiBorderGuardScale: 0.35,
    specialistsTechMinScience: 0,
    specialistsTechTargetLevel: 0,
};

export interface TacticalExecutionOptions {
    diplomacy?: TacticalDiplomacyHooks;
    pinnedCarrierIds?: ReadonlySet<string>;
    respectIgnoreBulkUpgrade?: boolean;
    cashReserveCredits?: number;
    scheduledActionCredits?: number;
    allowEmergencyDefenseReserveDip?: boolean;
    specialistReserveTokens?: number;
    allowEmergencySpecialistDip?: boolean;
    executorConfig?: Partial<TacticalExecutorConfig>;
    onAlert?: (alert: TacticalAlertEvent) => void;
}

export class TacticalExecutor {
    container: DependencyContainer;

    // Cached static pairwise Euclidean distances per game (non-orbital).
    private distCache = new WeakMap<Game, Float64Array>();
    // Policy-controlled credits held across the cycle for `isLastTick` Economy
    // compounding (replacing AIService's rigid `totalEconomy * 5` rule).
    private cycleEcoHold = new WeakMap<Player, number>();
    private activeOptions?: TacticalExecutionOptions;
    private cfg: TacticalExecutorConfig = DEFAULT_TACTICAL_EXECUTOR_CONFIG;
    private activeBlockedEdges?: Set<string>;
    private activeContestedStars?: Set<number>;

    constructor(container: DependencyContainer) {
        this.container = container;
    }

    private _pairDistances(game: Game): Float64Array {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const orbital = this.container.gameTypeService.isOrbitalMode(game);
        if (!orbital) {
            const cached = this.distCache.get(game);
            if (cached && cached.length === S * S) return cached;
        }
        const dist = new Float64Array(S * S);
        const ds = this.container.distanceService;
        const sds = this.container.starDataService;
        for (let i = 0; i < S; i++) {
            for (let j = i + 1; j < S; j++) {
                const d = sds.isStarPairWormHole(stars[i], stars[j])
                    ? 0
                    : ds.getDistanceBetweenLocations(
                          stars[i].location,
                          stars[j].location,
                      );
                dist[i * S + j] = d;
                dist[j * S + i] = d;
            }
        }
        if (!orbital) this.distCache.set(game, dist);
        return dist;
    }

    private _isEnemy(
        game: Game,
        player: Player,
        otherId: DBObjectId | null | undefined,
    ): boolean {
        if (!otherId) return false;
        const otherStr = otherId.toString();
        if (otherStr === player._id.toString()) return false;
        if (this.activeOptions?.diplomacy) {
            return this.activeOptions.diplomacy.isHostile(otherStr);
        }
        if (this.container.diplomacyService.isFormalAlliancesEnabled(game)) {
            return (
                this.container.diplomacyService.getDiplomaticStatusToPlayer(
                    game,
                    player._id,
                    otherId,
                ).actualStatus !== "allies"
            );
        }
        return true;
    }

    private _isAllied(
        game: Game,
        player: Player,
        otherId: DBObjectId | null | undefined,
    ): boolean {
        if (!otherId) return false;
        const otherStr = otherId.toString();
        if (otherStr === player._id.toString()) return true;
        if (this.activeOptions?.diplomacy) {
            return this.activeOptions.diplomacy.isAllied(otherStr);
        }
        if (this.container.diplomacyService.isFormalAlliancesEnabled(game)) {
            return (
                this.container.diplomacyService.getDiplomaticStatusToPlayer(
                    game,
                    player._id,
                    otherId,
                ).actualStatus === "allies"
            );
        }
        return false;
    }

    private _isCarrierPinned(carrier: Carrier): boolean {
        if (!this.activeOptions) return false;
        return Boolean(
            carrier.isGift ||
            carrier.waypointsLooped ||
            this.activeOptions.pinnedCarrierIds?.has(carrier._id.toString()),
        );
    }

    private _canWarpBetween(
        game: Game,
        player: Player,
        a: Star,
        b: Star,
    ): boolean {
        if (!a.warpGate || !b.warpGate) return false;
        if (!a.ownedByPlayerId || !b.ownedByPlayerId) return false;
        if (this.activeOptions?.diplomacy) {
            return (
                this._isAllied(game, player, a.ownedByPlayerId) &&
                this._isAllied(game, player, b.ownedByPlayerId)
            );
        }
        const pid = player._id.toString();
        const aOk =
            a.ownedByPlayerId.toString() === pid ||
            !this._isEnemy(game, player, a.ownedByPlayerId);
        const bOk =
            b.ownedByPlayerId.toString() === pid ||
            !this._isEnemy(game, player, b.ownedByPlayerId);
        return aOk && bOk;
    }

    private _hopTicks(
        game: Game,
        player: Player,
        distMatrix: Float64Array,
        S: number,
        i: number,
        j: number,
    ): number {
        const stars = game.galaxy.stars;
        if (
            this.container.starDataService.isStarPairWormHole(
                stars[i],
                stars[j],
            )
        ) {
            return 1; // Wormholes arrive on the next movement tick
        }
        const d = distMatrix[i * S + j];
        const baseSpeed = game.settings.specialGalaxy.carrierSpeed;
        const warp = this._canWarpBetween(game, player, stars[i], stars[j]);
        const speed = warp
            ? baseSpeed * (game.constants.distances.warpSpeedMultiplier || 3)
            : baseSpeed;
        return Math.max(1, Math.ceil(d / speed));
    }

    // Shortest path in travel ticks from every star to every star along
    // traversable stars (own + optionally unclaimed), respecting hyperspace
    // range, wormholes, and warp gates.
    private _shortestPathsFromOwn(
        game: Game,
        player: Player,
        distMatrix: Float64Array,
        hyperspaceDist: number,
        allowUnownedIntermediate: boolean,
    ): { ticks: Float32Array; nextHop: Int16Array; prev: Int16Array } {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const pid = player._id.toString();
        const allowAllyTransit = Boolean(
            !allowUnownedIntermediate &&
            this.activeOptions?.diplomacy?.allowAlliedStarTransit,
        );
        const canTraverse = new Uint8Array(S);
        for (let i = 0; i < S; i++) {
            const owner = stars[i].ownedByPlayerId?.toString();
            if (
                owner === pid ||
                (allowUnownedIntermediate &&
                    !owner &&
                    !this.activeContestedStars?.has(i)) ||
                (allowAllyTransit &&
                    owner != null &&
                    this.activeOptions!.diplomacy!.isAllied(owner))
            ) {
                canTraverse[i] = 1;
            }
        }

        // All-pairs over S=200 sparse hyperspace graph using per-source Dijkstra.
        const ticks = new Float32Array(S * S).fill(Infinity);
        const nextHop = new Int16Array(S * S).fill(-1);
        const prev = new Int16Array(S * S).fill(-1);
        const adj: number[][] = Array.from({ length: S }, () => []);
        const edgeCost: number[][] = Array.from({ length: S }, () => []);

        for (let i = 0; i < S; i++) {
            for (let j = 0; j < S; j++) {
                if (i === j) continue;
                if (this.activeBlockedEdges?.has(`${i}->${j}`)) continue;
                if (distMatrix[i * S + j] <= hyperspaceDist) {
                    adj[i].push(j);
                    edgeCost[i].push(
                        this._hopTicks(game, player, distMatrix, S, i, j),
                    );
                }
            }
        }

        const isAlliedIntermediate = new Uint8Array(S);
        if (allowAllyTransit) {
            for (let i = 0; i < S; i++) {
                const owner = stars[i].ownedByPlayerId?.toString();
                if (
                    owner != null &&
                    owner !== pid &&
                    this.activeOptions!.diplomacy!.isAllied(owner)
                ) {
                    isAlliedIntermediate[i] = 1;
                }
            }
        }

        const visited = new Uint8Array(S);
        const allyHops = new Uint16Array(S);
        for (let src = 0; src < S; src++) {
            if (stars[src].ownedByPlayerId?.toString() !== pid) continue;
            visited.fill(0);
            allyHops.fill(0xffff);
            const base = src * S;
            ticks[base + src] = 0;
            allyHops[src] = 0;

            for (let step = 0; step < S; step++) {
                let u = -1;
                let best = Infinity;
                let bestAlly = 0xffff;
                for (let v = 0; v < S; v++) {
                    if (visited[v]) continue;
                    const tv = ticks[base + v];
                    if (tv < best || (tv === best && allyHops[v] < bestAlly)) {
                        best = tv;
                        bestAlly = allyHops[v];
                        u = v;
                    }
                }
                if (u < 0 || !Number.isFinite(best)) break;
                visited[u] = 1;
                if (u !== src && !canTraverse[u]) continue;

                const neighbors = adj[u];
                const costs = edgeCost[u];
                for (let k = 0; k < neighbors.length; k++) {
                    const v = neighbors[k];
                    const nd = best + costs[k];
                    const nAlly = allyHops[u] + isAlliedIntermediate[v];
                    if (
                        nd < ticks[base + v] ||
                        (nd === ticks[base + v] && nAlly < allyHops[v])
                    ) {
                        ticks[base + v] = nd;
                        allyHops[v] = nAlly;
                        nextHop[base + v] = u === src ? v : nextHop[base + u];
                        prev[base + v] = u;
                    }
                }
            }
        }

        return { ticks, nextHop, prev };
    }

    private _carrierCost(game: Game): number {
        const mult =
            game.constants.star.infrastructureExpenseMultipliers[
                game.settings.specialGalaxy.carrierCost
            ];
        return this.container.infrastructureCostService.calculateCarrierCost(
            game,
            mult,
        );
    }

    private _canBuildCarrier(
        game: Game,
        player: Player,
        star: Star,
        ownCarrierCount: number,
        reserveCredits: number,
    ): boolean {
        if (this.container.starDataService.isDeadStar(star)) return false;
        if (Math.floor(star.shipsActual ?? star.ships ?? 0) < 1) return false;
        const limit = this.container.carrierService.getCarrierLimit(
            game,
            player,
        );
        if (ownCarrierCount + 1 > limit) return false;
        const cost = this._carrierCost(game);
        return (player.credits ?? 0) - reserveCredits >= cost;
    }

    async executeTick(
        game: Game,
        player: Player,
        decision: AdmiralDecision,
        believedIndustry?: (starIndex: number) => number | undefined,
        starVisibility?: Uint8Array | null,
        options?: TacticalExecutionOptions,
    ) {
        if (player.defeated) return;
        const prevOptions = this.activeOptions;
        const prevCfg = this.cfg;
        const prevBlocked = this.activeBlockedEdges;
        const prevContested = this.activeContestedStars;
        this.activeOptions = options;
        this.cfg = options?.executorConfig
            ? {
                  ...DEFAULT_TACTICAL_EXECUTOR_CONFIG,
                  ...options.executorConfig,
              }
            : DEFAULT_TACTICAL_EXECUTOR_CONFIG;

        try {
            const pid = player._id.toString();
            const stars = game.galaxy.stars;
            const S = stars.length;
            const starIndexById = new Map<string, number>();
            const ownStarIndices: number[] = [];

            for (let i = 0; i < S; i++) {
                starIndexById.set(stars[i]._id.toString(), i);
                if (stars[i].ownedByPlayerId?.toString() === pid) {
                    ownStarIndices.push(i);
                }
            }
            if (!ownStarIndices.length) return;

            if (options?.diplomacy) {
                const dip = options.diplomacy;
                const blocked = new Set<string>();
                const contested = new Set<number>();
                const c2cEnabled =
                    game.settings.specialGalaxy.carrierToCarrierCombat ===
                    "enabled";

                for (const c of game.galaxy.carriers) {
                    if (
                        c.orbiting != null ||
                        !c.waypoints?.length ||
                        !c.ownedByPlayerId
                    ) {
                        continue;
                    }
                    const ownerStr = c.ownedByPlayerId.toString();
                    if (ownerStr === pid) continue;
                    const wp0 = c.waypoints[0];
                    const srcIdx = starIndexById.get(wp0.source.toString());
                    const dstIdx = starIndexById.get(
                        wp0.destination.toString(),
                    );

                    if (
                        c2cEnabled &&
                        dip.isProtected(ownerStr) &&
                        srcIdx !== undefined &&
                        dstIdx !== undefined
                    ) {
                        blocked.add(`${dstIdx}->${srcIdx}`);
                    }
                    if (
                        !dip.allowContestedNeutralClaims &&
                        dstIdx !== undefined &&
                        !stars[dstIdx].ownedByPlayerId &&
                        (dip.isAllied(ownerStr) || dip.isProtected(ownerStr))
                    ) {
                        contested.add(dstIdx);
                    }
                }
                this.activeBlockedEdges = blocked;
                this.activeContestedStars = contested;
            } else {
                this.activeBlockedEdges = undefined;
                this.activeContestedStars = undefined;
            }

            const prodTicks = game.settings.galaxy.productionTicks;
            const isTurnBased =
                game.settings.gameTime?.gameType === "turnBased";
            const turnJumps = isTurnBased
                ? Math.max(1, Number(game.settings.gameTime?.turnJumps ?? 1))
                : 1;
            const cycleRem = game.state.tick % prodTicks;
            const ticksToPayout =
                cycleRem === 0 ? prodTicks : prodTicks - cycleRem;
            const isFirstTick =
                turnJumps > 1 ? cycleRem < turnJumps : cycleRem === 1;
            const isLastTick =
                turnJumps > 1
                    ? ticksToPayout <= turnJumps
                    : cycleRem === prodTicks - 1;

            // Optional contextual late-game Specialists tech policy (BACKLOG #3, exact no-op when 0).
            if (
                isFirstTick &&
                this.cfg.specialistsTechMinScience > 0 &&
                this.cfg.specialistsTechTargetLevel > 0 &&
                (player.research.specialists?.level ?? 1) <
                    this.cfg.specialistsTechTargetLevel &&
                Math.min(
                    player.research.weapons?.level ?? 1,
                    player.research.manufacturing?.level ?? 1,
                ) >= 6 &&
                this.container.technologyService.isTechnologyResearchable(
                    game,
                    "specialists" as any,
                )
            ) {
                let totalSci = 0;
                for (const s of stars) {
                    if (s.ownedByPlayerId?.toString() === pid) {
                        totalSci += s.infrastructure?.science ?? 0;
                    }
                }
                let maxEnemyWep = 0;
                for (const op of game.galaxy.players) {
                    if (op._id.toString() === pid || op.defeated) continue;
                    const w = op.research?.weapons?.level ?? 1;
                    if (w > maxEnemyWep) maxEnemyWep = w;
                }
                if (
                    totalSci >= this.cfg.specialistsTechMinScience &&
                    (player.research.weapons?.level ?? 1) >= maxEnemyWep
                ) {
                    player.researchingNow = "specialists" as any;
                }
            }

            // 1. Pool ships on idle orbiting own carriers back onto their stars so
            //    garrison/attack/defense allocation sees one unified ship pool.
            //    Also track active outbound AND returning logistics ferries so
            //    interior stars wait for their returning ferry instead of spamming
            //    new $25 carriers every cycle.
            const idleCarriersAt = new Map<number, Carrier[]>();
            let ownCarrierCount = 0;
            const committedTargets = new Map<number, number>(); // starIdx -> own ships en route
            const activeLogisticsRoutes = new Set<string>();
            const busyLogisticsStars = new Set<number>();

            for (const c of game.galaxy.carriers) {
                if (c.ownedByPlayerId?.toString() !== pid) continue;
                ownCarrierCount++;
                const pinned = this._isCarrierPinned(c);

                if (c.orbiting && (!c.waypoints || c.waypoints.length === 0)) {
                    if (pinned) continue;
                    const idx = starIndexById.get(c.orbiting.toString());
                    if (
                        idx !== undefined &&
                        stars[idx].ownedByPlayerId?.toString() === pid
                    ) {
                        if ((c.ships ?? 0) > 1) {
                            const add = c.ships! - 1;
                            c.ships = 1;
                            stars[idx].shipsActual =
                                (stars[idx].shipsActual ??
                                    stars[idx].ships ??
                                    0) + add;
                            stars[idx].ships = Math.floor(
                                stars[idx].shipsActual!,
                            );
                        }
                        let list = idleCarriersAt.get(idx);
                        if (!list) {
                            list = [];
                            idleCarriersAt.set(idx, list);
                        }
                        list.push(c);
                    }
                } else if (c.waypoints && c.waypoints.length > 0) {
                    if (c.isGift) continue;
                    const w0 = c.waypoints[0];
                    const wLast = c.waypoints[c.waypoints.length - 1];
                    const srcIdx = starIndexById.get(w0.source.toString());
                    const destIdx = starIndexById.get(
                        w0.destination.toString(),
                    );
                    const lastDestIdx = starIndexById.get(
                        wLast.destination.toString(),
                    );
                    const cShips = c.ships ?? 0;

                    if (destIdx !== undefined) {
                        committedTargets.set(
                            destIdx,
                            (committedTargets.get(destIdx) ?? 0) + cShips,
                        );
                    }
                    if (
                        !pinned &&
                        srcIdx !== undefined &&
                        destIdx !== undefined
                    ) {
                        activeLogisticsRoutes.add(`${srcIdx}->${destIdx}`);
                        activeLogisticsRoutes.add(`${destIdx}->${srcIdx}`);
                    }
                    if (
                        !pinned &&
                        lastDestIdx !== undefined &&
                        stars[lastDestIdx].ownedByPlayerId?.toString() === pid
                    ) {
                        busyLogisticsStars.add(lastDestIdx);
                    }

                    // Track multi-hop claim chains, dropAll sinks, collectAll sweeps,
                    // and multi-hop enemy invasion endpoints.
                    for (let wi = 0; wi < c.waypoints.length; wi++) {
                        const wp = c.waypoints[wi];
                        const dIdx = starIndexById.get(
                            wp.destination.toString(),
                        );
                        if (dIdx === undefined) continue;
                        if (!pinned && wp.action === "collectAll") {
                            busyLogisticsStars.add(dIdx);
                        }
                        if (dIdx !== destIdx) {
                            if (
                                !stars[dIdx].ownedByPlayerId ||
                                wp.action === "dropAll" ||
                                (wi === c.waypoints.length - 1 &&
                                    this._isEnemy(
                                        game,
                                        player,
                                        stars[dIdx].ownedByPlayerId,
                                    ))
                            ) {
                                committedTargets.set(
                                    dIdx,
                                    (committedTargets.get(dIdx) ?? 0) +
                                        Math.max(1, cShips),
                                );
                            }
                        }
                    }
                }
            }

            const distMatrix = this._pairDistances(game);
            const hsDist = this.container.distanceService.getHyperspaceDistance(
                game,
                player.research.hyperspace.level,
            );
            let ownGraph = this._shortestPathsFromOwn(
                game,
                player,
                distMatrix,
                hsDist,
                false,
            );
            let claimGraph = this._shortestPathsFromOwn(
                game,
                player,
                distMatrix,
                hsDist,
                true,
            );

            // Compute per-opponent hyperspace jump reach so border threat & Economy
            // safety reflect which stars each enemy can ACTUALLY jump to (rather
            // than marking our deep interior unsafe when our own hyperspace is high).
            const enemyRangeByPid = new Map<string, number>();
            for (const p of game.galaxy.players) {
                if (!p.defeated && p._id.toString() !== pid) {
                    enemyRangeByPid.set(
                        p._id.toString(),
                        this.container.distanceService.getHyperspaceDistance(
                            game,
                            p.research.hyperspace.level,
                        ),
                    );
                }
            }
            const hostileBorder = new Uint8Array(S);
            const nearbyEnemyShipsAt = new Float32Array(S);
            const baselineGarrison = new Float32Array(S);
            const dip = options?.diplomacy;
            const deterNeutral =
                dip != null && dip.neutralBorderPosture !== "open";
            const watchAllied =
                dip != null && dip.alliedBorderPosture === "watch";

            for (const i of ownStarIndices) {
                let nearbyEnemyShips = 0;
                let nearbyDeterShips = 0;
                for (let j = 0; j < S; j++) {
                    const ownerId = stars[j].ownedByPlayerId;
                    if (!ownerId) continue;
                    const ownerStr = ownerId.toString();
                    if (ownerStr === pid) continue;
                    const eRange = enemyRangeByPid.get(ownerStr) ?? 0;
                    if (distMatrix[i * S + j] > eRange) continue;

                    if (this._isEnemy(game, player, ownerId)) {
                        hostileBorder[i] = 1;
                        nearbyEnemyShips += stars[j].ships ?? 0;
                    } else if (
                        (deterNeutral && dip!.isProtected(ownerStr)) ||
                        (watchAllied && dip!.isAllied(ownerStr))
                    ) {
                        nearbyDeterShips += stars[j].ships ?? 0;
                    }
                }
                nearbyEnemyShipsAt[i] = nearbyEnemyShips;
                if (hostileBorder[i]) {
                    baselineGarrison[i] = Math.min(
                        40,
                        Math.ceil(nearbyEnemyShips * 0.2),
                    );
                }
                if (nearbyDeterShips > 0) {
                    baselineGarrison[i] = Math.max(
                        baselineGarrison[i],
                        Math.min(20, Math.ceil(nearbyDeterShips * 0.12)),
                    );
                }
            }

            const garrisonTarget = new Float32Array(S);
            for (const i of ownStarIndices) {
                garrisonTarget[i] =
                    decision.garrisonTarget?.[i] != null
                        ? Math.max(0, decision.garrisonTarget[i])
                        : baselineGarrison[i];
            }

            // Budget & reserve setup: [science, industry, economy, warpGate, save]
            const rawSplit = decision.budgetSplit ?? [
                0.2, 0.28, 0.45, 0.04, 0.03,
            ];
            const splitSum =
                rawSplit.reduce((a, b) => a + Math.max(0, b), 0) || 1.0;
            const normSplit = rawSplit.map((x) => Math.max(0, x) / splitSum);
            while (normSplit.length < 5) normSplit.push(0);

            const maxAttackTicks = decision.maxAttackTicks ?? prodTicks * 2;
            const protectedCash = Math.max(
                0,
                Math.floor(
                    (options?.cashReserveCredits ?? 0) +
                        (options?.scheduledActionCredits ?? 0),
                ),
            );
            const scheduledOnlyCash = Math.max(
                0,
                Math.floor(options?.scheduledActionCredits ?? 0),
            );
            const allowEmergencyDip =
                options != null &&
                options.allowEmergencyDefenseReserveDip !== false;
            let emergencyDipUsed = false;

            // 2. Detect incoming enemy waves, triage doomed stars vs holdable stars,
            //    reinforce holdable stars, and evacuate doomed stars just before impact.
            const doomedStars = new Set<number>();
            const lockedShips = new Float32Array(S);

            const incomingWaves = this._findIncomingAttacks(
                game,
                player,
                starIndexById,
            );
            const triageThreshold = decision.triageThreshold ?? 0.85;

            for (const wave of incomingWaves) {
                const defIdx = wave.starIndex;
                const defStar = wave.star;
                let neededExtra = this._shipsNeededToHold(
                    game,
                    player,
                    defStar,
                    defIdx,
                    wave.ticksUntil,
                    wave.carriers,
                    committedTargets.get(defIdx) ?? 0,
                );

                if (neededExtra <= 0) {
                    lockedShips[defIdx] = Math.max(
                        lockedShips[defIdx],
                        defStar.ships ?? 0,
                    );
                    continue;
                }

                const defReserveFloor =
                    allowEmergencyDip && !emergencyDipUsed
                        ? scheduledOnlyCash
                        : protectedCash;

                const helpers: { src: number; eta: number; avail: number }[] =
                    [];
                let totalReachable = 0;
                for (const u of ownStarIndices) {
                    if (u === defIdx || doomedStars.has(u)) continue;
                    const eta = ownGraph.ticks[u * S + defIdx];
                    if (eta <= wave.ticksUntil) {
                        const free = this._availableShipsAt(
                            stars[u],
                            idleCarriersAt.get(u),
                            lockedShips[u],
                        );
                        const canCarry =
                            (idleCarriersAt.get(u)?.length ?? 0) > 0 ||
                            this._canBuildCarrier(
                                game,
                                player,
                                stars[u],
                                ownCarrierCount,
                                defReserveFloor,
                            );
                        if (free > 1 && canCarry) {
                            helpers.push({ src: u, eta, avail: free });
                            totalReachable += free;
                        }
                    }
                }

                if (
                    totalReachable < neededExtra * triageThreshold &&
                    options != null &&
                    options.allowEmergencySpecialistDip !== false
                ) {
                    const swungNeeded =
                        await this._tryDefensiveStarSpecialistSwing(
                            game,
                            player,
                            defStar,
                            defIdx,
                            wave,
                            committedTargets.get(defIdx) ?? 0,
                            totalReachable,
                        );
                    if (swungNeeded != null) {
                        neededExtra = swungNeeded;
                    }
                }

                if (totalReachable < neededExtra * triageThreshold) {
                    doomedStars.add(defIdx);
                    garrisonTarget[defIdx] = 0;
                    const standAndBleed = this._shouldStandAndBleed(
                        game,
                        player,
                        wave,
                        ownStarIndices,
                        doomedStars,
                        distMatrix,
                        hsDist,
                        idleCarriersAt,
                        lockedShips,
                    );
                    if (standAndBleed) {
                        lockedShips[defIdx] = Math.max(
                            lockedShips[defIdx],
                            defStar.ships ?? 0,
                        );
                    } else if (wave.ticksUntil <= 3) {
                        ownCarrierCount = await this._evacuateStar(
                            game,
                            player,
                            defIdx,
                            ownStarIndices,
                            doomedStars,
                            ownGraph,
                            idleCarriersAt,
                            ownCarrierCount,
                            protectedCash,
                        );
                        lockedShips[defIdx] = Math.max(lockedShips[defIdx], 1);
                    }
                    continue;
                }

                lockedShips[defIdx] = Math.max(
                    lockedShips[defIdx],
                    defStar.ships ?? 0,
                );
                helpers.sort((a, b) => a.eta - b.eta);
                let remainingNeed = neededExtra;
                for (const h of helpers) {
                    if (remainingNeed <= 0) break;
                    const send = Math.min(remainingNeed, h.avail);
                    if (send <= 0) continue;

                    if (wave.ticksUntil - h.eta > 1) {
                        lockedShips[h.src] += send;
                        remainingNeed -= send;
                    } else {
                        const waypoints = this._buildPathWaypoints(
                            game,
                            h.src,
                            defIdx,
                            ownGraph.nextHop,
                            "dropAll",
                            true,
                            0,
                            ownGraph.prev,
                        );
                        const hadIdle =
                            (idleCarriersAt.get(h.src)?.length ?? 0) > 0;
                        let launchReserve = protectedCash;
                        let dippingNow = false;
                        if (
                            !hadIdle &&
                            allowEmergencyDip &&
                            !emergencyDipUsed &&
                            !this._canBuildCarrier(
                                game,
                                player,
                                stars[h.src],
                                ownCarrierCount,
                                protectedCash,
                            ) &&
                            this._canBuildCarrier(
                                game,
                                player,
                                stars[h.src],
                                ownCarrierCount,
                                scheduledOnlyCash,
                            )
                        ) {
                            launchReserve = scheduledOnlyCash;
                            dippingNow = true;
                        }
                        const launched = await this._launchShips(
                            game,
                            player,
                            h.src,
                            send,
                            waypoints,
                            idleCarriersAt,
                            ownCarrierCount,
                            launchReserve,
                        );
                        if (launched.launched) {
                            if (dippingNow) {
                                emergencyDipUsed = true;
                                options?.onAlert?.({
                                    kind: "emergency_reserve_dip",
                                    starIndex: defIdx,
                                    starId: defStar._id.toString(),
                                    starName: defStar.name,
                                    ships: launched.shipsSent,
                                    ticksUntil: wave.ticksUntil,
                                    message: `Emergency defense carrier purchased at ${stars[h.src].name} dipping into cash reserve to defend ${defStar.name}.`,
                                });
                            }
                            ownCarrierCount = launched.ownCarrierCount;
                            remainingNeed -= launched.shipsSent;
                            committedTargets.set(
                                defIdx,
                                (committedTargets.get(defIdx) ?? 0) +
                                    launched.shipsSent,
                            );
                        }
                    }
                }
            }

            if (
                options != null &&
                options.allowEmergencySpecialistDip !== false
            ) {
                await this._tryOffensiveCarrierSpecialistSwing(
                    game,
                    player,
                    starIndexById,
                    distMatrix,
                    hsDist,
                );
            }

            // Shield `protectedCash` (`cashReserveCredits + scheduledActionCredits`)
            // across Steps 3..6 so Admiral never spends reserved credits on upgrades,
            // claims, invasions, or logistics.
            const heldCash =
                protectedCash > 0
                    ? Math.min(Math.max(0, player.credits ?? 0), protectedCash)
                    : 0;
            if (heldCash > 0) {
                player.credits = (player.credits ?? 0) - heldCash;
            }

            try {
                // 3. Targeted cycle infrastructure & Warp Gate spending FIRST (skipping
                //    doomed stars) right when cycle payouts arrive (`isFirstTick` for
                //    Science/Industry/WarpGates, `isLastTick` for Economy compounding),
                //    while reserving carrier cash for immediate reachable neutral claims.
                if (isFirstTick || isLastTick) {
                    let reachableUnclaimed = 0;
                    let totalIdleCarriers = 0;
                    for (const u of ownStarIndices) {
                        totalIdleCarriers += idleCarriersAt.get(u)?.length ?? 0;
                    }
                    if (isFirstTick) {
                        const sds = this.container.starDataService;
                        for (let t = 0; t < S; t++) {
                            if (
                                stars[t].ownedByPlayerId ||
                                sds.isDeadStar(stars[t]) ||
                                this.activeContestedStars?.has(t) ||
                                (committedTargets.get(t) ?? 0) > 0
                            ) {
                                continue;
                            }
                            for (const u of ownStarIndices) {
                                if (
                                    claimGraph.ticks[u * S + t] <=
                                    maxAttackTicks
                                ) {
                                    reachableUnclaimed++;
                                    break;
                                }
                            }
                        }
                    }
                    const claimReserve =
                        Math.min(
                            this.cfg.maxClaimReserveCarriers,
                            Math.max(0, reachableUnclaimed - totalIdleCarriers),
                        ) * this._carrierCost(game);

                    const builtWarpGates = await this._spendCycleCredits(
                        game,
                        player,
                        ownStarIndices,
                        doomedStars,
                        hostileBorder,
                        decision,
                        normSplit,
                        claimReserve,
                        isFirstTick,
                        isLastTick,
                        ownGraph,
                        distMatrix,
                        hsDist,
                        starIndexById,
                    );
                    if (builtWarpGates > 0) {
                        ownGraph = this._shortestPathsFromOwn(
                            game,
                            player,
                            distMatrix,
                            hsDist,
                            false,
                        );
                        claimGraph = this._shortestPathsFromOwn(
                            game,
                            player,
                            distMatrix,
                            hsDist,
                            true,
                        );
                        await this._rerouteCarriersAfterWarpGate(
                            game,
                            player,
                            starIndexById,
                            distMatrix,
                            ownGraph,
                        );
                    }
                }

                // Policy-driven Economy hold:
                // - On tick % prodTicks === 0 (just after payout, 1 tick before isFirstTick),
                //   hold the non-carrier-cash share `(1 - normSplit[4])` for 1 tick.
                // - During ticks 1..18, hold the exact `ecoTargetHold` recorded on
                //   `isFirstTick` from `normSplit[2]` so `normSplit[4]` (`carrierCash`)
                //   is 100% liquid for carrier surges whenever the policy wants them!
                const upgradeReserve =
                    turnJumps === 1 && game.state.tick % prodTicks === 0
                        ? Math.floor(
                              (player.credits ?? 0) *
                                  Math.min(
                                      0.95,
                                      Math.max(0, 1.0 - normSplit[4]),
                                  ),
                          )
                        : Math.min(
                              player.credits ?? 0,
                              this.cycleEcoHold.get(player) ??
                                  Math.floor(
                                      (player.credits ?? 0) * normSplit[2],
                                  ),
                          );
                const claimCarrierReserve =
                    game.state.tick <= prodTicks ? 0 : upgradeReserve;

                // 4. Claim neutral stars (Cycle 0 uses $0 reserve for fast initial
                //    land-grab; later cycles respect the policy's `cycleEcoHold`).
                ownCarrierCount = await this._executeClaims(
                    game,
                    player,
                    ownStarIndices,
                    doomedStars,
                    lockedShips,
                    garrisonTarget,
                    committedTargets,
                    claimGraph,
                    distMatrix,
                    hsDist,
                    decision,
                    idleCarriersAt,
                    ownCarrierCount,
                    claimCarrierReserve,
                    maxAttackTicks,
                );

                // 5. Hybrid Invasions: Multi-Star Synchronized Time-on-Target (ToT)
                //    strikes + Single-Armada Multi-Hop Warp-Gate strikes.
                ownCarrierCount = await this._executeCoordinatedInvasions(
                    game,
                    player,
                    ownStarIndices,
                    doomedStars,
                    lockedShips,
                    garrisonTarget,
                    committedTargets,
                    ownGraph,
                    distMatrix,
                    hsDist,
                    enemyRangeByPid,
                    decision,
                    believedIndustry,
                    starVisibility,
                    idleCarriersAt,
                    ownCarrierCount,
                    upgradeReserve,
                    maxAttackTicks,
                );

                // 5b. Reclaim idle unpinned own carriers parked on peaceful allied
                //     stars back to own territory (Issue #96) before logistics runs,
                //     so committedTargets reflects returning ships immediately.
                await this._reclaimAlliedParkedCarriers(
                    game,
                    player,
                    ownStarIndices,
                    starIndexById,
                    doomedStars,
                    garrisonTarget,
                    hostileBorder,
                    committedTargets,
                    distMatrix,
                    starVisibility,
                );

                // 6. Proactive front-line staging & Warp-Gate logistics (with Economy
                //    credit reserve, returning-ferry tracking, and collectAll sweeps).
                ownCarrierCount = await this._executeLogistics(
                    game,
                    player,
                    ownStarIndices,
                    doomedStars,
                    lockedShips,
                    garrisonTarget,
                    hostileBorder,
                    nearbyEnemyShipsAt,
                    committedTargets,
                    activeLogisticsRoutes,
                    busyLogisticsStars,
                    ownGraph,
                    distMatrix,
                    hsDist,
                    enemyRangeByPid,
                    decision,
                    idleCarriersAt,
                    ownCarrierCount,
                    upgradeReserve,
                );
            } finally {
                if (heldCash > 0) {
                    player.credits = (player.credits ?? 0) + heldCash;
                }
            }
        } finally {
            this.activeOptions = prevOptions;
            this.cfg = prevCfg;
            this.activeBlockedEdges = prevBlocked;
            this.activeContestedStars = prevContested;
        }
    }

    private _availableShipsAt(
        star: Star,
        idleCarriers: Carrier[] | undefined,
        locked: number,
    ): number {
        const garrison = Math.floor(star.shipsActual ?? star.ships ?? 0);
        const carrierShips =
            idleCarriers?.reduce((a, c) => a + (c.ships ?? 0), 0) ?? 0;
        return Math.max(0, garrison + carrierShips - Math.ceil(locked));
    }

    private _findIncomingAttacks(
        game: Game,
        player: Player,
        starIndexById: Map<string, number>,
    ): IncomingWave[] {
        const pid = player._id.toString();
        const dip = this.activeOptions?.diplomacy;
        const grouped = new Map<string, IncomingWave>();
        for (const c of game.galaxy.carriers) {
            if (c.orbiting != null || !c.waypoints?.length) continue;
            if (c.isGift) continue;

            const ownerId = c.ownedByPlayerId;
            if (!ownerId) continue;
            const ownerStr = ownerId.toString();
            if (ownerStr === pid) continue;

            const wp = c.waypoints[0];
            const destIdx = starIndexById.get(wp.destination.toString());
            if (destIdx === undefined) continue;
            const destStar = game.galaxy.stars[destIdx];
            if (destStar.ownedByPlayerId?.toString() !== pid) continue;

            const eta =
                this.container.waypointService.calculateWaypointTicksEta(
                    game,
                    c,
                    wp,
                ) || 1;

            if (dip) {
                if (dip.isAllied(ownerStr)) {
                    continue;
                }
                if (dip.isProtected(ownerStr)) {
                    const attackerAlias = game.galaxy.players.find(
                        (p) => p._id.toString() === ownerStr,
                    )?.alias;
                    const attackerLabel = attackerAlias
                        ? `'${attackerAlias}'`
                        : `player ${ownerStr}`;
                    this.activeOptions?.onAlert?.({
                        kind: "surprise_attack",
                        starIndex: destIdx,
                        starId: destStar._id.toString(),
                        starName: destStar.name,
                        attackerPlayerId: ownerStr,
                        attackerAlias,
                        ships: c.ships ?? 1,
                        ticksUntil: eta,
                        carrierIds: [c._id.toString()],
                        message: `Surprise neutral carrier (${c.ships ?? "?"} ships) from ${attackerLabel} inbound to ${destStar.name} (ETA ${eta}t)! Staging defense without counter-invading.`,
                    });
                } else if (!dip.isHostile(ownerStr)) {
                    continue;
                }
            } else if (!this._isEnemy(game, player, ownerId)) {
                continue;
            }

            const key = `${destIdx}:${eta}`;
            let wave = grouped.get(key);
            if (!wave) {
                wave = {
                    starIndex: destIdx,
                    star: destStar,
                    ticksUntil: eta,
                    carriers: [],
                };
                grouped.set(key, wave);
            }
            wave.carriers.push(c);
        }
        return [...grouped.values()].sort(
            (a, b) => a.ticksUntil - b.ticksUntil,
        );
    }

    private _shipsNeededToHold(
        game: Game,
        player: Player,
        defStar: Star,
        defIdx: number,
        ticksUntil: number,
        attackers: Carrier[],
        friendlyEnRouteShips: number,
    ): number {
        const pid = player._id.toString();
        const orbitingFriendly = game.galaxy.carriers.filter(
            (c) =>
                c.orbiting?.toString() === defStar._id.toString() &&
                c.ownedByPlayerId?.toString() === pid &&
                !(this.activeOptions && c.isGift),
        );
        const techs =
            this.container.technologyService.getStarEffectiveTechnologyLevels(
                game,
                defStar,
                true,
            );
        const produced = Math.floor(
            this.container.shipService.calculateStarShipsByTicks(
                techs.manufacturing,
                defStar.infrastructure?.industry ?? 0,
                ticksUntil,
                game.settings.galaxy.productionTicks,
            ),
        );

        // Temporarily project star ships at arrival for combatService.computeStar.
        const origShips = defStar.ships;
        const origActual = defStar.shipsActual;
        const projected =
            Math.floor(defStar.shipsActual ?? defStar.ships ?? 0) +
            produced +
            friendlyEnRouteShips;
        defStar.ships = projected;
        defStar.shipsActual = projected;

        try {
            const result = this.container.combatService.computeStar(
                game,
                defStar,
                attackers.concat(orbitingFriendly),
            );
            if (!result) return 0;
            const defGroup =
                this.container.combatService.getDefenderDetailed(result);
            if (!defGroup || defGroup.shipsAfter > 0) return 0;
            const totalNeeded = this.container.combatService.estimateNeeded(
                result,
                defGroup,
            );
            return Math.max(0, totalNeeded - defGroup.shipsBefore);
        } finally {
            defStar.ships = origShips;
            defStar.shipsActual = origActual;
        }
    }

    private _shouldStandAndBleed(
        game: Game,
        player: Player,
        wave: IncomingWave,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        distMatrix: Float64Array,
        hsDist: number,
        idleCarriersAt: Map<number, Carrier[]>,
        lockedShips: Float32Array,
    ): boolean {
        const pid = player._id.toString();
        const defIdx = wave.starIndex;
        const defStar = wave.star;
        const S = game.galaxy.stars.length;

        const orbitingFriendly = game.galaxy.carriers.filter(
            (c) =>
                c.orbiting?.toString() === defStar._id.toString() &&
                c.ownedByPlayerId?.toString() === pid &&
                !(this.activeOptions && c.isGift),
        );
        const techs =
            this.container.technologyService.getStarEffectiveTechnologyLevels(
                game,
                defStar,
                true,
            );
        const produced = Math.floor(
            this.container.shipService.calculateStarShipsByTicks(
                techs.manufacturing,
                defStar.infrastructure?.industry ?? 0,
                wave.ticksUntil,
                game.settings.galaxy.productionTicks,
            ),
        );

        const origShips = defStar.ships;
        const origActual = defStar.shipsActual;
        const projected =
            Math.floor(defStar.shipsActual ?? defStar.ships ?? 0) + produced;
        defStar.ships = projected;
        defStar.shipsActual = projected;

        let defBefore = 0;
        let attBefore = 0;
        let attAfter = 0;
        let strikeRatio = 0;
        let maxEnemyWep = 1;

        try {
            const result = this.container.combatService.computeStar(
                game,
                defStar,
                wave.carriers.concat(orbitingFriendly),
            );
            if (!result) return false;
            const groups = result.combatGroups;
            const resById = new Map(result.groups.map((rg) => [rg.id, rg]));
            const dGroupIdx = groups.findIndex((g) => g.isDefender);
            if (dGroupIdx < 0) return false;
            const dGroup = groups[dGroupIdx];
            defBefore =
                resById.get(dGroup.id)?.shipsBefore ?? dGroup.originalShips;
            if (defBefore <= 1) return false;

            let bestAStrike = 1;
            let bestDStrike = 1;
            for (let i = 0; i < groups.length; i++) {
                if (i === dGroupIdx) continue;
                const g = groups[i];
                const rg = resById.get(g.id);
                attBefore += rg ? rg.shipsBefore : g.originalShips;
                attAfter += rg ? rg.shipsAfter : 0;
                const dW = dGroup.attackAgainst.get(i)?.total ?? 1;
                const aW = g.attackAgainst.get(dGroupIdx)?.total ?? 1;
                if (aW >= bestAStrike) {
                    bestAStrike = aW;
                    bestDStrike = dW;
                }
                for (const p of g.players) {
                    if (p.research.weapons.level > maxEnemyWep) {
                        maxEnemyWep = p.research.weapons.level;
                    }
                }
            }
            strikeRatio = bestDStrike / Math.max(1, bestAStrike);
        } finally {
            defStar.ships = origShips;
            defStar.shipsActual = origActual;
        }

        const attKilled = Math.max(0, attBefore - attAfter);
        const tradeRatio = attKilled / Math.max(1, defBefore);
        if (strikeRatio < 1.25 || tradeRatio < 1.25) {
            return false;
        }

        // Only burn the garrison if a nearby non-doomed friendly star can
        // immediately counter-capture the weakened enemy spearhead!
        const defBonusAfterCapture =
            game.settings.specialGalaxy.defenderBonus === "enabled"
                ? 1 + (defStar.isAsteroidField ? 1 : 0)
                : 0;
        const ownWep = Math.max(1, player.research.weapons.level);

        for (const v of ownStarIndices) {
            if (v === defIdx || doomedStars.has(v)) continue;
            if (distMatrix[v * S + defIdx] > hsDist) continue;
            const starV = game.galaxy.stars[v];
            const availV = this._availableShipsAt(
                starV,
                idleCarriersAt.get(v),
                lockedShips[v],
            );
            if (availV <= attAfter) continue;
            const hasCarrierOrCash =
                (idleCarriersAt.get(v)?.length ?? 0) > 0 ||
                (player.credits ?? 0) >= this._carrierCost(game);
            if (!hasCarrierOrCash) continue;

            // Simulate counter-capture against `attAfter` enemy survivors
            let eRem = Math.ceil(attAfter * 1.15);
            let oRem = availV;
            const eTotal = maxEnemyWep + defBonusAfterCapture;
            while (eRem > 0 && oRem > 0) {
                const fromE =
                    eRem < eTotal ? eRem + defBonusAfterCapture : eTotal;
                const fromO = oRem < ownWep ? oRem : ownWep;
                eRem = Math.max(0, eRem - fromO);
                oRem = Math.max(0, oRem - fromE);
            }
            if (eRem === 0 && oRem >= 1) {
                return true;
            }
        }
        return false;
    }

    private async _evacuateStar(
        game: Game,
        player: Player,
        doomedIdx: number,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        ownGraph: { ticks: Float32Array; nextHop: Int16Array },
        idleCarriersAt: Map<number, Carrier[]>,
        ownCarrierCount: number,
        reserveCredits = 0,
    ): Promise<number> {
        const S = game.galaxy.stars.length;
        const star = game.galaxy.stars[doomedIdx];
        const idle = idleCarriersAt.get(doomedIdx);
        const hasOrbitingCarrier = (idle?.length ?? 0) > 0;
        const poolWithFirstCarrier =
            Math.floor(star.shipsActual ?? star.ships ?? 0) +
            (idle?.[0]?.ships ?? 0);

        // Rule 1 (Rear Guard): Always leave 1 ship on the doomed star so the
        // attacker never gets a 0-casualty walk-in and takes the `1 + B` hit.
        const evacShips = poolWithFirstCarrier - 1;
        if (evacShips < 1) return ownCarrierCount;

        // Rule 2 ($25 Carrier Gate): Do not spend $25 building a new carrier
        // for tiny stacks (< 10 ships), while evacuating already-orbiting
        // carriers freely (saving both the carrier and its ships for $0).
        if (!hasOrbitingCarrier && evacShips < 10) {
            return ownCarrierCount;
        }

        let bestSafe = -1;
        let bestTicks = Infinity;
        for (const v of ownStarIndices) {
            if (v === doomedIdx || doomedStars.has(v)) continue;
            const t = ownGraph.ticks[doomedIdx * S + v];
            if (t < bestTicks) {
                bestTicks = t;
                bestSafe = v;
            }
        }
        if (bestSafe < 0 || !Number.isFinite(bestTicks)) return ownCarrierCount;

        const hop = ownGraph.nextHop[doomedIdx * S + bestSafe];
        if (hop < 0) return ownCarrierCount;

        const waypoints: CarrierWaypointBase<DBObjectId>[] = [
            {
                source: star._id,
                destination: game.galaxy.stars[hop]._id,
                action: "dropAll",
                actionShips: 0,
                delayTicks: 0,
            },
        ];
        const res = await this._launchShips(
            game,
            player,
            doomedIdx,
            evacShips,
            waypoints,
            idleCarriersAt,
            ownCarrierCount,
            reserveCredits,
        );
        return res.ownCarrierCount;
    }

    private _buildPathWaypoints(
        game: Game,
        srcIdx: number,
        dstIdx: number,
        nextHop: Int16Array,
        arrivalAction: "nothing" | "dropAll" = "nothing",
        returnAfterDrop = false,
        delayFirstHop = 0,
        prev?: Int16Array,
    ): CarrierWaypointBase<DBObjectId>[] {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const path: number[] = [];
        if (prev) {
            let cur = dstIdx;
            let guard = 0;
            path.push(cur);
            while (cur !== srcIdx && guard++ < 28) {
                const p = prev[srcIdx * S + cur];
                if (p < 0) return [];
                path.push(p);
                cur = p;
            }
            if (cur !== srcIdx || path.length < 2) return [];
            path.reverse();
        } else {
            path.push(srcIdx);
            let cur = srcIdx;
            let guard = 0;
            while (cur !== dstIdx && guard++ < 28) {
                const nxt = nextHop[cur * S + dstIdx];
                if (nxt < 0) return [];
                path.push(nxt);
                cur = nxt;
            }
            if (cur !== dstIdx || path.length < 2) return [];
        }

        const wps: CarrierWaypointBase<DBObjectId>[] = [];
        for (let i = 1; i < path.length; i++) {
            const isLast = i === path.length - 1;
            wps.push({
                source: stars[path[i - 1]]._id,
                destination: stars[path[i]]._id,
                action: isLast ? arrivalAction : "nothing",
                actionShips: 0,
                delayTicks: i === 1 ? delayFirstHop : 0,
            });
        }
        if (returnAfterDrop && wps.length * 2 <= 30) {
            for (let i = path.length - 1; i >= 1; i--) {
                wps.push({
                    source: stars[path[i]]._id,
                    destination: stars[path[i - 1]]._id,
                    action: "nothing",
                    actionShips: 0,
                    delayTicks: 0,
                });
            }
        }
        return wps;
    }

    private async _launchShips(
        game: Game,
        player: Player,
        srcIdx: number,
        shipsToSend: number,
        waypoints: CarrierWaypointBase<DBObjectId>[],
        idleCarriersAt: Map<number, Carrier[]>,
        ownCarrierCount: number,
        reserveCredits: number,
    ): Promise<{
        launched: boolean;
        carrier: Carrier | null;
        shipsSent: number;
        ownCarrierCount: number;
    }> {
        if (!waypoints.length || shipsToSend < 1) {
            return {
                launched: false,
                carrier: null,
                shipsSent: 0,
                ownCarrierCount,
            };
        }
        const star = game.galaxy.stars[srcIdx];
        const idle = idleCarriersAt.get(srcIdx);
        let carrier: Carrier | undefined;
        if (this.cfg.stripNegativeWeaponCarriers && idle && idle.length > 1) {
            const lastDestId =
                waypoints[waypoints.length - 1].destination.toString();
            const destStar = game.galaxy.stars.find(
                (s) => s._id.toString() === lastDestId,
            );
            const isEnemyDest =
                destStar != null &&
                this._isEnemy(game, player, destStar.ownedByPlayerId);
            if (isEnemyDest) {
                const safeIdx = idle.findIndex((c) => {
                    if (c.specialistId == null) return true;
                    const spec =
                        this.container.specialistService.getByIdCarrier(
                            c.specialistId,
                        );
                    return Number(spec?.modifiers?.local?.weapons ?? 0) >= 0;
                });
                if (safeIdx >= 0) {
                    carrier = idle.splice(safeIdx, 1)[0];
                }
            }
        }
        if (!carrier) {
            carrier = idle?.shift();
        }
        if (
            this.cfg.stripNegativeWeaponCarriers &&
            carrier &&
            carrier.specialistId != null
        ) {
            const spec = this.container.specialistService.getByIdCarrier(
                carrier.specialistId,
            );
            if (Number(spec?.modifiers?.local?.weapons ?? 0) < 0) {
                const lastWp = waypoints[waypoints.length - 1];
                if (lastWp.action === "nothing") {
                    lastWp.action = "dropAll";
                }
            }
        }

        if (!carrier) {
            if (
                !this._canBuildCarrier(
                    game,
                    player,
                    star,
                    ownCarrierCount,
                    reserveCredits,
                )
            ) {
                return {
                    launched: false,
                    carrier: null,
                    shipsSent: 0,
                    ownCarrierCount,
                };
            }
            try {
                const built =
                    await this.container.starUpgradeService.buildCarrier(
                        game,
                        player,
                        star._id,
                        1,
                        false,
                        this.container.statisticsService,
                    );
                carrier = this.container.carrierService.getById(
                    game,
                    built.carrier._id,
                );
                ownCarrierCount++;
            } catch (e: any) {
                if (!(e instanceof ValidationError)) throw e;
                return {
                    launched: false,
                    carrier: null,
                    shipsSent: 0,
                    ownCarrierCount,
                };
            }
        }

        const totalPool = (carrier.ships ?? 0) + (star.ships ?? 0);
        const actualSend = Math.min(Math.floor(shipsToSend), totalPool);
        if (actualSend < 1) {
            return {
                launched: false,
                carrier: null,
                shipsSent: 0,
                ownCarrierCount,
            };
        }

        const remStar = totalPool - actualSend;
        if (carrier.ships !== actualSend) {
            try {
                await this.container.shipTransferService.transfer(
                    game,
                    player,
                    carrier._id,
                    actualSend,
                    star._id,
                    remStar,
                    false,
                );
            } catch (e: any) {
                if (!(e instanceof ValidationError)) throw e;
                return {
                    launched: false,
                    carrier: null,
                    shipsSent: 0,
                    ownCarrierCount,
                };
            }
        }

        try {
            await this.container.saveWaypointsService.saveWaypointsForCarrier(
                game,
                player,
                carrier,
                waypoints,
                false,
                false,
            );
        } catch (e: any) {
            if (!(e instanceof ValidationError)) throw e;
            return {
                launched: false,
                carrier: null,
                shipsSent: 0,
                ownCarrierCount,
            };
        }

        return {
            launched: true,
            carrier,
            shipsSent: actualSend,
            ownCarrierCount,
        };
    }

    private _upgradeCost(
        game: Game,
        star: Star,
        type: InfrastructureType,
    ): number | null {
        const expenseKey = game.settings.player.developmentCost[type];
        if (expenseKey === "none") return null;
        if (this.container.starDataService.isDeadStar(star)) return null;
        const ic = this.container.infrastructureCostService;
        const fn =
            type === "economy"
                ? ic.calculateEconomyCost.bind(ic)
                : type === "industry"
                  ? ic.calculateIndustryCost.bind(ic)
                  : ic.calculateScienceCost.bind(ic);
        return this.container.starUpgradeService._calculateUpgradeInfrastructureCost(
            game,
            star,
            expenseKey,
            type,
            fn,
        );
    }

    private _warpGateCost(game: Game, star: Star): number | null {
        const key = game.settings.specialGalaxy.warpgateCost;
        if (key === "none" || star.warpGate) return null;
        if (this.container.starDataService.isDeadStar(star)) return null;
        const mult = game.constants.star.infrastructureExpenseMultipliers[key];
        const techs =
            this.container.technologyService.getStarEffectiveTechnologyLevels(
                game,
                star,
            );
        const tr = this.container.starService.calculateTerraformedResources(
            star,
            techs.terraforming,
        );
        const avg =
            this.container.infrastructureCostService.calculateAverageTerraformedResources(
                tr,
            );
        return this.container.infrastructureCostService.calculateWarpGateCost(
            game,
            mult,
            avg,
        );
    }

    private _canAffordStarSpecialist(
        game: Game,
        player: Player,
        specId: number,
        allowReserveDip = false,
    ): boolean {
        if (game.settings.specialGalaxy.specialistCost === "none") return false;
        if (
            this.container.specialistBanService.isStarSpecialistBanned(
                game,
                specId,
            )
        ) {
            return false;
        }
        const spec = this.container.specialistService.getByIdStar(specId);
        if (!spec) return false;
        const currency = game.settings.specialGalaxy.specialistsCurrency;
        const cost = this.container.specialistService.getSpecialistActualCost(
            game,
            spec,
        )[currency];
        const balance = (player as any)[currency] ?? 0;
        if (balance < cost) return false;
        if (!allowReserveDip) {
            if (currency === "creditsSpecialists") {
                const reserve = Math.max(
                    0,
                    Math.floor(
                        this.activeOptions?.specialistReserveTokens ?? 0,
                    ),
                );
                if (balance - cost < reserve) return false;
            } else if (currency === "credits") {
                const reserve = Math.max(
                    0,
                    Math.floor(
                        (this.activeOptions?.cashReserveCredits ?? 0) +
                            (this.activeOptions?.scheduledActionCredits ?? 0),
                    ),
                );
                if (balance - cost < reserve) return false;
            }
        }
        return true;
    }

    private async _tryMineralExtractorDiscount(
        game: Game,
        player: Player,
        star: Star,
        budget: number,
        mode: InfrastructureType | "warpGate",
        minSavings = 150,
    ): Promise<boolean> {
        if (star.specialistId != null) return false;
        if (
            game.settings.specialGalaxy.specialistsCurrency !==
            "creditsSpecialists"
        ) {
            return false;
        }
        const maxTerra = mode === "warpGate" ? 3 : 4;
        if ((player.research?.terraforming?.level ?? 1) > maxTerra) {
            return false;
        }
        if (
            !this._canAffordStarSpecialist(
                game,
                player,
                SPEC_STAR_MINERAL_EXTRACTOR,
            )
        ) {
            return false;
        }

        let savings = 0;
        const origSpec = star.specialistId;
        if (mode === "warpGate") {
            const curCost = this._warpGateCost(game, star);
            if (curCost == null || curCost <= 0) return false;
            let discCost: number | null = null;
            try {
                star.specialistId = SPEC_STAR_MINERAL_EXTRACTOR;
                discCost = this._warpGateCost(game, star);
            } finally {
                star.specialistId = origSpec;
            }
            if (discCost != null && discCost > 0 && discCost <= budget) {
                savings = curCost - discCost;
            }
        } else {
            const origLvl = star.infrastructure[mode] ?? 0;
            let baseSpend = 0;
            let discSpend = 0;
            try {
                for (let step = 0; step < 4; step++) {
                    star.infrastructure[mode] = origLvl + step;
                    star.specialistId = origSpec;
                    const c0 = this._upgradeCost(game, star, mode);
                    star.specialistId = SPEC_STAR_MINERAL_EXTRACTOR;
                    const c1 = this._upgradeCost(game, star, mode);
                    if (
                        c0 == null ||
                        c1 == null ||
                        c1 <= 0 ||
                        discSpend + c1 > budget
                    ) {
                        break;
                    }
                    baseSpend += c0;
                    discSpend += c1;
                }
            } finally {
                star.infrastructure[mode] = origLvl;
                star.specialistId = origSpec;
            }
            savings = baseSpend - discSpend;
        }

        if (savings < minSavings) return false;

        try {
            await this.container.specialistHireService.hireStarSpecialist(
                game,
                player,
                star._id,
                SPEC_STAR_MINERAL_EXTRACTOR,
                this.container.statisticsService,
            );
            return true;
        } catch (e: any) {
            if (!(e instanceof ValidationError)) throw e;
            return false;
        }
    }

    private async _spendPoolOnInfra(
        game: Game,
        player: Player,
        budget: number,
        type: InfrastructureType,
        candidates: number[],
        weights: (idx: number) => number,
    ) {
        const respectIgnore = Boolean(
            this.activeOptions?.respectIgnoreBulkUpgrade,
        );
        let remaining = Math.min(budget, player.credits ?? 0);
        let triedExtractor = false;
        while (remaining > 0) {
            let bestIdx = -1;
            let bestScore = 0;
            let bestCost = Infinity;

            for (const idx of candidates) {
                const starCand = game.galaxy.stars[idx];
                if (
                    respectIgnore &&
                    (starCand.ignoreBulkUpgrade as any)?.[type]
                ) {
                    continue;
                }
                const w = weights(idx);
                if (w <= 0) continue;
                const cost = this._upgradeCost(game, starCand, type);
                if (cost == null || cost <= 0 || cost > remaining) continue;
                const score = w / cost;
                if (score > bestScore) {
                    bestScore = score;
                    bestIdx = idx;
                    bestCost = cost;
                }
            }
            if (bestIdx < 0 || bestCost > (player.credits ?? 0)) break;

            const star = game.galaxy.stars[bestIdx];
            if (
                !triedExtractor &&
                remaining >= this.cfg.mineralExtractorMinBudget &&
                star.specialistId == null
            ) {
                triedExtractor = true;
                const minSave =
                    type === "economy"
                        ? this.cfg.mineralExtractorEcoMinSavings
                        : this.cfg.mineralExtractorMinSavings;
                const hired = await this._tryMineralExtractorDiscount(
                    game,
                    player,
                    star,
                    remaining,
                    type,
                    minSave,
                );
                if (hired) {
                    const discCost = this._upgradeCost(game, star, type);
                    if (
                        discCost != null &&
                        discCost > 0 &&
                        discCost <= remaining
                    ) {
                        bestCost = discCost;
                    }
                }
            }

            star.infrastructure[type] = (star.infrastructure[type] ?? 0) + 1;
            player.credits -= bestCost;
            remaining -= bestCost;
        }
    }

    private _edgeWarpTicksSaved(
        game: Game,
        distMatrix: Float64Array,
        S: number,
        hsDist: number,
        u: number,
        v: number,
    ): number {
        const stars = game.galaxy.stars;
        if (
            this.container.starDataService.isStarPairWormHole(
                stars[u],
                stars[v],
            )
        ) {
            return 0;
        }
        const d = distMatrix[u * S + v];
        if (d > hsDist) return 0;
        const baseSpeed = game.settings.specialGalaxy.carrierSpeed;
        const warpMult = game.constants.distances.warpSpeedMultiplier || 3;
        const tNormal = Math.max(1, Math.ceil(d / baseSpeed));
        const tWarp = Math.max(1, Math.ceil(d / (baseSpeed * warpMult)));
        return Math.max(0, tNormal - tWarp);
    }

    private _computeWarpGateTraffic(
        game: Game,
        player: Player,
        safeOwn: number[],
        hostileBorder: Uint8Array,
        ownGraph: {
            ticks: Float32Array;
            nextHop: Int16Array;
            prev?: Int16Array;
        },
        distMatrix: Float64Array,
        hsDist: number,
        starIndexById: Map<string, number>,
    ): {
        starTraffic: Float64Array;
        edgeTraffic: Map<string, number>;
    } {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const pid = player._id.toString();
        const starTraffic = new Float64Array(S);
        const edgeTraffic = new Map<string, number>();

        const addEdgeTraffic = (u: number, v: number, weight: number) => {
            if (weight <= 0 || u === v) return;
            const saved = this._edgeWarpTicksSaved(
                game,
                distMatrix,
                S,
                hsDist,
                u,
                v,
            );
            if (saved <= 0) return;
            const val = weight * saved;
            starTraffic[u] += val;
            starTraffic[v] += val;
            const key = u < v ? `${u}-${v}` : `${v}-${u}`;
            edgeTraffic.set(key, (edgeTraffic.get(key) ?? 0) + val);
        };

        // 1. Current active carrier waypoints weighted by ship count.
        for (const c of game.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() !== pid) continue;
            if (!c.waypoints.length) continue;
            const ships = Math.max(1, c.ships ?? 1);
            for (const wp of c.waypoints) {
                const u = starIndexById.get(wp.source.toString());
                const v = starIndexById.get(wp.destination.toString());
                if (u !== undefined && v !== undefined) {
                    addEdgeTraffic(u, v, ships);
                }
            }
        }

        // 2. Projected interior -> front shortest-path ship flow per cycle.
        const frontSinks: number[] = [];
        for (const u of safeOwn) {
            if (hostileBorder[u]) frontSinks.push(u);
        }
        if (frontSinks.length === 0 && safeOwn.length >= 2) {
            const scored = safeOwn
                .map((u) => {
                    let minE = Infinity;
                    for (let t = 0; t < S; t++) {
                        if (
                            !this._isEnemy(
                                game,
                                player,
                                stars[t].ownedByPlayerId,
                            )
                        ) {
                            continue;
                        }
                        const d = distMatrix[u * S + t];
                        if (d < minE) minE = d;
                    }
                    return { u, minE };
                })
                .filter((x) => Number.isFinite(x.minE))
                .sort((a, b) => a.minE - b.minE);
            const k = Math.max(1, Math.round(safeOwn.length * 0.25));
            for (let idx = 0; idx < k && idx < scored.length; idx++) {
                frontSinks.push(scored[idx].u);
            }
        }

        const frontSet = new Set(frontSinks);
        for (const u of safeOwn) {
            if (frontSet.has(u)) continue;
            const prod = this._starShipsPerCycle(game, stars[u]);
            if (prod <= 0) continue;
            let bestF = -1;
            let bestT = Infinity;
            for (const f of frontSinks) {
                const t = ownGraph.ticks[u * S + f];
                if (t < bestT) {
                    bestT = t;
                    bestF = f;
                }
            }
            if (bestF < 0 || !Number.isFinite(bestT)) continue;
            if (ownGraph.prev) {
                let cur = bestF;
                let guard = 0;
                while (cur !== u && guard++ < 14) {
                    const p = ownGraph.prev[u * S + cur];
                    if (p < 0) break;
                    addEdgeTraffic(p, cur, prod);
                    cur = p;
                }
            } else {
                let cur = u;
                let guard = 0;
                while (cur !== bestF && guard++ < 14) {
                    const nxt = ownGraph.nextHop[cur * S + bestF];
                    if (nxt < 0) break;
                    addEdgeTraffic(cur, nxt, prod);
                    cur = nxt;
                }
            }
        }

        return { starTraffic, edgeTraffic };
    }

    private async _rerouteCarriersAfterWarpGate(
        game: Game,
        player: Player,
        starIndexById: Map<string, number>,
        distMatrix: Float64Array,
        ownGraph: {
            ticks: Float32Array;
            nextHop: Int16Array;
            prev?: Int16Array;
        },
    ): Promise<number> {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const pid = player._id.toString();
        let rerouted = 0;

        for (const c of game.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() !== pid) continue;
            if (this._isCarrierPinned(c) || c.isGift || c.waypointsLooped) {
                continue;
            }
            if (c.waypoints.length < 2) continue;
            if (c.waypoints.some((w) => (w.delayTicks ?? 0) > 0)) continue;

            const startIdx = c.orbiting == null ? 1 : 0;
            if (c.waypoints.length - startIdx < 2) continue;

            const anchorId =
                startIdx === 1
                    ? c.waypoints[0].destination.toString()
                    : c.orbiting!.toString();
            const anchorIdx = starIndexById.get(anchorId);
            if (anchorIdx === undefined) continue;

            // Find the first `dropAll` (or final own-star return leg) reachable via
            // pure transit (`action === "nothing"`) so we never drop `collectAll` stops.
            let targetWpIdx = -1;
            for (let wi = startIdx; wi < c.waypoints.length; wi++) {
                const act = c.waypoints[wi].action;
                if (act === "dropAll") {
                    targetWpIdx = wi;
                    break;
                }
                if (act !== "nothing") {
                    break;
                }
                if (wi === c.waypoints.length - 1) {
                    targetWpIdx = wi;
                }
            }
            if (targetWpIdx < startIdx + 1) continue;

            const targetStarIdx = starIndexById.get(
                c.waypoints[targetWpIdx].destination.toString(),
            );
            if (
                targetStarIdx === undefined ||
                stars[targetStarIdx].ownedByPlayerId?.toString() !== pid
            ) {
                continue;
            }

            // Compute current tick cost across `startIdx .. targetWpIdx`.
            let oldTicks = 0;
            let validOld = true;
            for (let wi = startIdx; wi <= targetWpIdx; wi++) {
                const u = starIndexById.get(c.waypoints[wi].source.toString());
                const v = starIndexById.get(
                    c.waypoints[wi].destination.toString(),
                );
                if (u === undefined || v === undefined) {
                    validOld = false;
                    break;
                }
                oldTicks += this._hopTicks(game, player, distMatrix, S, u, v);
            }
            if (!validOld) continue;

            const newTicks = ownGraph.ticks[anchorIdx * S + targetStarIdx];
            if (!Number.isFinite(newTicks) || newTicks >= oldTicks) continue;

            const targetWp = c.waypoints[targetWpIdx];
            const finalAction: "dropAll" | "nothing" =
                targetWp.action === "dropAll" ? "dropAll" : "nothing";
            const rebuiltSegment = this._buildPathWaypoints(
                game,
                anchorIdx,
                targetStarIdx,
                ownGraph.nextHop,
                finalAction,
                false,
                0,
                ownGraph.prev,
            );
            if (!rebuiltSegment.length) continue;

            const newWaypoints: CarrierWaypointBase<DBObjectId>[] = [
                ...c.waypoints.slice(0, startIdx).map((w) => ({
                    source: w.source,
                    destination: w.destination,
                    action: w.action,
                    actionShips: w.actionShips,
                    delayTicks: w.delayTicks,
                })),
                ...rebuiltSegment,
                ...c.waypoints.slice(targetWpIdx + 1).map((w) => ({
                    source: w.source,
                    destination: w.destination,
                    action: w.action,
                    actionShips: w.actionShips,
                    delayTicks: w.delayTicks,
                })),
            ];
            if (newWaypoints.length > 30) continue;

            try {
                await this.container.saveWaypointsService.saveWaypointsForCarrier(
                    game,
                    player,
                    c,
                    newWaypoints,
                    false,
                    false,
                );
                rerouted++;
            } catch (e: any) {
                if (!(e instanceof ValidationError)) throw e;
            }
        }

        return rerouted;
    }

    private async _spendCycleCredits(
        game: Game,
        player: Player,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        hostileBorder: Uint8Array,
        decision: AdmiralDecision,
        normSplit: number[],
        claimReserve: number,
        isFirstTick: boolean,
        isLastTick: boolean,
        ownGraph: {
            ticks: Float32Array;
            nextHop: Int16Array;
            prev?: Int16Array;
        },
        distMatrix: Float64Array,
        hsDist: number,
        starIndexById: Map<string, number>,
    ): Promise<number> {
        const safeOwn = ownStarIndices.filter((i) => !doomedStars.has(i));
        if (!safeOwn.length) return 0;
        const stars = game.galaxy.stars;
        const S = stars.length;
        const pid = player._id.toString();
        let builtWarpGates = 0;

        if (isFirstTick) {
            const totalCredits = player.credits ?? 0;
            this.cycleEcoHold.set(
                player,
                Math.floor(totalCredits * normSplit[2]),
            );
            const maxFirstSpend = Math.max(0, totalCredits - claimReserve);
            const firstShare = normSplit[0] + normSplit[1] + normSplit[3];
            if (maxFirstSpend <= 0 || firstShare <= 0) return 0;

            let sciBudget = Math.floor(totalCredits * normSplit[0]);
            let indBudget = Math.floor(totalCredits * normSplit[1]);
            let wgBudget = Math.floor(totalCredits * normSplit[3]);
            const plannedFirst = sciBudget + indBudget + wgBudget;
            if (plannedFirst > maxFirstSpend && plannedFirst > 0) {
                const scale = maxFirstSpend / plannedFirst;
                sciBudget = Math.floor(sciBudget * scale);
                indBudget = Math.floor(indBudget * scale);
                wgBudget = Math.floor(wgBudget * scale);
            }

            // Science: strongly prefer Research Stations (2x multiplier!),
            // Binary Stars, and safe interior core stars.
            await this._spendPoolOnInfra(
                game,
                player,
                sciBudget,
                "science",
                safeOwn,
                (i) => {
                    const base = decision.sciencePriority?.[i] ?? 1.0;
                    const specBoost = stars[i].specialistId === 11 ? 2.2 : 1.0;
                    const binBoost = stars[i].isBinaryStar ? 1.15 : 1.0;
                    const borderPenalty = hostileBorder[i] ? 0.5 : 1.0;
                    return base * specBoost * binBoost * borderPenalty;
                },
            );

            // Industry: prefer Space Docks (2), War Machines (7) & frontier staging hubs.
            await this._spendPoolOnInfra(
                game,
                player,
                indBudget,
                "industry",
                safeOwn,
                (i) => {
                    const base = decision.industryPriority?.[i] ?? 1.0;
                    const specBoost =
                        stars[i].specialistId === 2 ||
                        stars[i].specialistId === 7
                            ? 2.2
                            : 1.0;
                    const borderBoost = hostileBorder[i] ? 1.25 : 1.0;
                    return base * specBoost * borderBoost;
                },
            );

            // Warp Gates: weight by actual carrier waypoint + interior->front ship
            // traffic on >=2-tick edges, with a lower threshold & 3x boost for stars
            // within hyperspace range of an existing own or allied Warp Gate.
            let wgRem = Math.min(
                wgBudget,
                Math.max(0, (player.credits ?? 0) - claimReserve),
            );
            if (wgRem > 0 && safeOwn.length >= 2) {
                const { starTraffic, edgeTraffic } =
                    this._computeWarpGateTraffic(
                        game,
                        player,
                        safeOwn,
                        hostileBorder,
                        ownGraph,
                        distMatrix,
                        hsDist,
                        starIndexById,
                    );
                const traversable: number[] = [];
                for (let j = 0; j < S; j++) {
                    const owner = stars[j].ownedByPlayerId;
                    if (!owner) continue;
                    const ok = this.activeOptions?.diplomacy
                        ? this._isAllied(game, player, owner)
                        : owner.toString() === pid ||
                          !this._isEnemy(game, player, owner);
                    if (ok) traversable.push(j);
                }

                while (wgRem > 0) {
                    // Check if we already have an orphaned own Warp Gate that can be paired.
                    let hasUnpairedOrphan = false;
                    for (const gIdx of safeOwn) {
                        if (!stars[gIdx].warpGate) continue;
                        let hasGatedNbr = false;
                        let hasUngatedPair = false;
                        for (const j of traversable) {
                            if (j === gIdx) continue;
                            if (
                                this._edgeWarpTicksSaved(
                                    game,
                                    distMatrix,
                                    S,
                                    hsDist,
                                    gIdx,
                                    j,
                                ) <= 0
                            ) {
                                continue;
                            }
                            if (stars[j].warpGate) hasGatedNbr = true;
                            else if (
                                stars[j].ownedByPlayerId?.toString() === pid
                            )
                                hasUngatedPair = true;
                        }
                        if (!hasGatedNbr && hasUngatedPair) {
                            hasUnpairedOrphan = true;
                            break;
                        }
                    }

                    let bestIdx = -1;
                    let bestScore = 0;
                    let bestCost = Infinity;
                    for (const i of safeOwn) {
                        const cost = this._warpGateCost(game, stars[i]);
                        if (cost == null || cost <= 0 || cost > wgRem) continue;

                        let hasGatedNeighbor = false;
                        let hasPairableNeighbor = false;
                        let connectedTraffic = 0;
                        for (const j of traversable) {
                            if (j === i) continue;
                            if (
                                this._edgeWarpTicksSaved(
                                    game,
                                    distMatrix,
                                    S,
                                    hsDist,
                                    i,
                                    j,
                                ) <= 0
                            ) {
                                continue;
                            }
                            hasPairableNeighbor = true;
                            if (stars[j].warpGate) {
                                hasGatedNeighbor = true;
                                const key = i < j ? `${i}-${j}` : `${j}-${i}`;
                                connectedTraffic += edgeTraffic.get(key) ?? 0;
                            }
                        }
                        if (!hasPairableNeighbor) continue;

                        const ind = stars[i].infrastructure?.industry ?? 0;
                        const traf = starTraffic[i];
                        const prior = decision.warpGatePriority?.[i] ?? 1.0;

                        let w = 0;
                        if (hasGatedNeighbor) {
                            // Lower threshold & 3x boost: pays off immediately!
                            if (traf <= 0 && ind < 2) continue;
                            w =
                                prior *
                                3.0 *
                                (1 +
                                    0.15 * connectedTraffic +
                                    0.08 * traf +
                                    0.2 * ind);
                        } else {
                            // Higher threshold to seed an isolated ("first") Warp Gate.
                            if (traf < 12 && !(traf >= 4 && ind >= 4)) continue;
                            const orphanPenalty = hasUnpairedOrphan
                                ? 0.35
                                : 1.0;
                            w =
                                prior *
                                orphanPenalty *
                                (1 + 0.08 * traf + 0.2 * ind);
                        }

                        const score = w / cost;
                        if (score > bestScore) {
                            bestScore = score;
                            bestIdx = i;
                            bestCost = cost;
                        }
                    }
                    if (bestIdx < 0 || bestCost > (player.credits ?? 0)) break;
                    if (
                        bestCost >= this.cfg.mineralExtractorWgMinCost &&
                        stars[bestIdx].specialistId == null
                    ) {
                        const hired = await this._tryMineralExtractorDiscount(
                            game,
                            player,
                            stars[bestIdx],
                            wgRem,
                            "warpGate",
                            this.cfg.mineralExtractorMinSavings,
                        );
                        if (hired) {
                            const discWg = this._warpGateCost(
                                game,
                                stars[bestIdx],
                            );
                            if (
                                discWg != null &&
                                discWg > 0 &&
                                discWg <= wgRem
                            ) {
                                bestCost = discWg;
                            }
                        }
                    }
                    stars[bestIdx].warpGate = true;
                    player.credits -= bestCost;
                    wgRem -= bestCost;
                    builtWarpGates++;
                }
            }

            // Roll 60% of unspent Warp-Gate budget into Industry now and leave
            // 40% to compound into Economy on `isLastTick`.
            const rollInd = Math.floor(wgRem * 0.6);
            if (rollInd > 0 && (player.credits ?? 0) > claimReserve) {
                await this._spendPoolOnInfra(
                    game,
                    player,
                    Math.min(rollInd, (player.credits ?? 0) - claimReserve),
                    "industry",
                    safeOwn,
                    (i) => {
                        const base = decision.industryPriority?.[i] ?? 1.0;
                        const specBoost =
                            stars[i].specialistId === 2 ||
                            stars[i].specialistId === 7
                                ? 2.2
                                : 1.0;
                        return base * specBoost;
                    },
                );
            }
        }

        if (isLastTick) {
            // Right before Tick 20's production payout (1 tick away!), compound
            // remaining credits into Economy on safe interior stars unless the
            // policy explicitly holds a large cross-cycle war chest (`normSplit[4] > 0.05`).
            const saveFrac =
                normSplit[4] <= 0.05
                    ? 0
                    : normSplit[4] /
                      Math.max(1e-6, normSplit[2] + normSplit[4]);
            const lastReserve = Math.floor(
                (player.credits ?? 0) * Math.min(0.5, saveFrac),
            );
            const ecoBudget = Math.max(0, (player.credits ?? 0) - lastReserve);
            const hasInteriorSafe = safeOwn.some((i) => !hostileBorder[i]);

            await this._spendPoolOnInfra(
                game,
                player,
                ecoBudget,
                "economy",
                safeOwn,
                (i) => {
                    const base = decision.economyPriority?.[i] ?? 1.0;
                    const borderPenalty =
                        hostileBorder[i] && hasInteriorSafe ? 0.08 : 1.0;
                    return base * borderPenalty;
                },
            );
            this.cycleEcoHold.set(player, 0);
        }

        return builtWarpGates;
    }

    private _starStrategicValue(star: Star): number {
        const nr = star.naturalResources ?? {
            economy: 0,
            industry: 0,
            science: 0,
        };
        const infra = star.infrastructure ?? {
            economy: 0,
            industry: 0,
            science: 0,
        };
        let v =
            10 +
            0.4 * ((nr.economy || 0) + (nr.industry || 0) + (nr.science || 0)) +
            4.0 * (infra.economy || 0) +
            6.0 * (infra.industry || 0) +
            5.0 * (infra.science || 0);
        if (star.isBinaryStar) v *= 1.4;
        if (star.wormHoleToStarId) v *= 1.35;
        if (star.isPulsar) v *= 1.2;
        if (star.isBlackHole) v *= 1.25;
        if (star.warpGate) v += 15;
        return v;
    }

    private async _executeClaims(
        game: Game,
        player: Player,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        lockedShips: Float32Array,
        garrisonTarget: Float32Array,
        committedTargets: Map<number, number>,
        claimGraph: {
            ticks: Float32Array;
            nextHop: Int16Array;
            prev: Int16Array;
        },
        distMatrix: Float64Array,
        hsDist: number,
        decision: AdmiralDecision,
        idleCarriersAt: Map<number, Carrier[]>,
        ownCarrierCount: number,
        carrierReserve: number,
        maxAttackTicks: number,
    ): Promise<number> {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const pid = player._id.toString();
        const sds = this.container.starDataService;

        // Precompute other players' owned stars for frontier contestation distance (#3).
        const otherOwned: number[] = [];
        for (let i = 0; i < S; i++) {
            const owner = stars[i].ownedByPlayerId;
            if (owner && owner.toString() !== pid) {
                otherOwned.push(i);
            }
        }

        // Precompute which unclaimed stars are already 1-hop reachable from own stars (#6).
        const withinOwnHs = new Uint8Array(S);
        for (let t = 0; t < S; t++) {
            for (const u of ownStarIndices) {
                if (distMatrix[u * S + t] <= hsDist) {
                    withinOwnHs[t] = 1;
                    break;
                }
            }
        }

        const candidates: { target: number; score: number }[] = [];
        // Earliest tick any own star can reach each candidate (claim graph).
        const bestEtaAt = new Float32Array(S).fill(Infinity);
        for (let t = 0; t < S; t++) {
            if (stars[t].ownedByPlayerId || sds.isDeadStar(stars[t])) continue;
            if (this.activeContestedStars?.has(t)) continue;
            if ((committedTargets.get(t) ?? 0) > 0) continue;
            const desire = decision.attackDesire?.[t] ?? 1.0;
            if (desire <= 0) continue;

            let bestEta = Infinity;
            let myMinDist = Infinity;
            for (const u of ownStarIndices) {
                if (claimGraph.ticks[u * S + t] < bestEta) {
                    bestEta = claimGraph.ticks[u * S + t];
                }
                const d = distMatrix[u * S + t];
                if (d < myMinDist) myMinDist = d;
            }
            if (bestEta > maxAttackTicks) continue;

            let otherMinDist = Infinity;
            for (const o of otherOwned) {
                const d = distMatrix[o * S + t];
                if (d < otherMinDist) otherMinDist = d;
            }

            // #3: Frontier-first contestation multiplier — stake out contested border
            // stars near neighbors ahead of safe backline stars nobody else can reach.
            let frontierMult = 1.0;
            if (Number.isFinite(otherMinDist) && myMinDist > 0) {
                const ratio = otherMinDist / myMinDist;
                if (ratio <= 1.15) frontierMult = this.cfg.frontierNearMult;
                else if (ratio <= 1.5) frontierMult = this.cfg.frontierMidMult;
                else if (ratio >= 2.2) frontierMult = this.cfg.backlinePenalty;
                if (this.cfg.frontierFurthestFirstBonus > 0 && ratio <= 1.5) {
                    frontierMult *=
                        1 +
                        this.cfg.frontierFurthestFirstBonus *
                            Math.min(1.5, myMinDist / Math.max(1, hsDist));
                }
            }

            // #4: Star-quality weighting — prioritize Binary Stars and high natural-resource
            // stars (stacking with `_starStrategicValue`'s base special-star multipliers).
            const nr = stars[t].naturalResources ?? {
                economy: 0,
                industry: 0,
                science: 0,
            };
            const nrSum =
                (nr.economy || 0) + (nr.industry || 0) + (nr.science || 0);
            let qualityMult = 1.0;
            if (stars[t].isBinaryStar) {
                qualityMult *= this.cfg.binaryStarClaimMult;
            }
            if (nrSum >= 90) qualityMult *= this.cfg.highNatResClaimMult;
            else if (nrSum >= 70) qualityMult *= 1.12;

            bestEtaAt[t] = bestEta;
            candidates.push({
                target: t,
                score:
                    (this._starStrategicValue(stars[t]) *
                        desire *
                        frontierMult *
                        qualityMult) /
                    Math.pow(Math.max(1, bestEta), 0.8),
            });
        }
        candidates.sort((a, b) => b.score - a.score);
        const scoreAt = new Float32Array(S);
        for (const c of candidates) scoreAt[c.target] = c.score;
        const scannedOk = this._waypointScanFilter(game, player);
        const starIndexOf = new Map<string, number>();
        for (let i = 0; i < S; i++) starIndexOf.set(stars[i]._id.toString(), i);
        // The own star that reaches each candidate soonest.
        const fastestSrc = new Int32Array(S).fill(-1);
        for (const { target } of candidates) {
            let best = Infinity;
            for (const u of ownStarIndices) {
                if (doomedStars.has(u)) continue;
                const eta = claimGraph.ticks[u * S + target];
                if (eta < best) {
                    best = eta;
                    fastestSrc[target] = u;
                }
            }
        }

        for (const { target } of candidates) {
            if ((committedTargets.get(target) ?? 0) > 0) continue;
            let bestSrc = -1;
            let bestEta = Infinity;
            for (const u of ownStarIndices) {
                if (doomedStars.has(u)) continue;
                const eta = claimGraph.ticks[u * S + target];
                if (eta > maxAttackTicks || eta >= bestEta) continue;
                // Neutral claims take 1 ship; never block expansion behind passive
                // border garrisonTarget — only hold active incoming-attack locks.
                const surplus = this._availableShipsAt(
                    stars[u],
                    idleCarriersAt.get(u),
                    lockedShips[u],
                );
                const canCarry =
                    (idleCarriersAt.get(u)?.length ?? 0) > 0 ||
                    this._canBuildCarrier(
                        game,
                        player,
                        stars[u],
                        ownCarrierCount,
                        carrierReserve,
                    );
                if (surplus >= 1 && canCarry) {
                    bestEta = eta;
                    bestSrc = u;
                }
            }
            if (bestSrc < 0) continue;

            const wps = this._buildPathWaypoints(
                game,
                bestSrc,
                target,
                claimGraph.nextHop,
                "nothing",
                false,
                0,
                claimGraph.prev,
            );
            if (!wps.length) continue;

            // Chain-to-leaf: one carrier keeps going past `target` along stars it
            // reaches at their earliest possible tick, toward the farthest one, so
            // each star on the chain doesn't get its own carrier from the interior.
            const leaf = this._extendClaimChain(
                game,
                player,
                bestSrc,
                target,
                wps,
                claimGraph.ticks[bestSrc * S + target],
                bestEtaAt,
                scoreAt,
                committedTargets,
                distMatrix,
                hsDist,
                maxAttackTicks,
                scannedOk,
            );

            // #6 / #68: Multi-ship subtree sizing & intermediate bridge seed drops —
            // count unclaimed pocket stars reachable within 3 hops of `target` beyond
            // our current hyperspace reach so breakout carriers can seed branches
            // immediately upon arrival instead of stranding 1-ship carriers.
            const subtreeBeyond = this._countUnclaimedSubtree(
                game,
                distMatrix,
                leaf,
                hsDist,
                withinOwnHs,
                committedTargets,
                3,
            );
            const branchShips =
                subtreeBeyond >= 1 ? Math.min(4, 1 + subtreeBeyond) : 1;

            // Identify intermediate unclaimed waypoints on a multi-hop bridge that
            // have additional unclaimed side-branches outside `withinOwnHs`.
            const bridgeDropIndices: number[] = [];
            if (wps.length >= 2) {
                const wpStarIdx = wps.map((w) =>
                    stars.findIndex(
                        (s) => s._id.toString() === w.destination.toString(),
                    ),
                );
                const wpSet = new Set(wpStarIdx);
                for (let m = 0; m < wps.length - 1; m++) {
                    const midIdx = wpStarIdx[m];
                    if (midIdx < 0 || stars[midIdx].ownedByPlayerId) continue;
                    let sideBranches = 0;
                    for (let k = 0; k < S; k++) {
                        if (k === midIdx || wpSet.has(k) || withinOwnHs[k]) {
                            continue;
                        }
                        if (
                            stars[k].ownedByPlayerId ||
                            sds.isDeadStar(stars[k]) ||
                            this.activeContestedStars?.has(k) ||
                            (committedTargets.get(k) ?? 0) > 0
                        ) {
                            continue;
                        }
                        if (distMatrix[midIdx * S + k] <= hsDist) {
                            sideBranches++;
                            break;
                        }
                    }
                    if (sideBranches > 0) {
                        bridgeDropIndices.push(m);
                    }
                }
            }

            const surplus = this._availableShipsAt(
                stars[bestSrc],
                idleCarriersAt.get(bestSrc),
                lockedShips[bestSrc],
            );
            // Capturing a neutral star costs no ships, so one ship carries the
            // whole route; extra ships only seed planned drops and the leaf's
            // out-of-range subtree.
            const desiredShips = Math.min(
                this.cfg.maxSubtreeSeedShips,
                branchShips + bridgeDropIndices.length,
            );
            // Seed ships are a hedge; never let them starve another claim this
            // star is the fastest source for (each needs one ship to leave on
            // time), which would push it to a slower source.
            const routeStars = new Set<number>();
            for (const w of wps) {
                const i = starIndexOf.get(w.destination.toString());
                if (i !== undefined) routeStars.add(i);
            }
            let pending = 0;
            for (const c of candidates) {
                if (routeStars.has(c.target)) continue;
                if ((committedTargets.get(c.target) ?? 0) > 0) continue;
                if (fastestSrc[c.target] === bestSrc) pending++;
            }
            const seedRoom = Math.max(0, surplus - 1 - pending);
            const send = Math.min(
                surplus,
                1 + Math.min(Math.max(0, desiredShips - 1), seedRoom),
            );

            // Only emit `drop 1` seed waypoints when the carrier has surplus ships
            // to still arrive at the final `target` with >= 1 ship.
            let spareForDrops = Math.max(0, send - 1);
            for (const m of bridgeDropIndices) {
                if (spareForDrops <= 0) break;
                wps[m].action = "drop";
                wps[m].actionShips = 1;
                spareForDrops--;
            }

            const res = await this._launchShips(
                game,
                player,
                bestSrc,
                send,
                wps,
                idleCarriersAt,
                ownCarrierCount,
                carrierReserve,
            );
            if (res.launched) {
                ownCarrierCount = res.ownCarrierCount;
                for (const wp of wps) {
                    const idx = stars.findIndex(
                        (s) => s._id.toString() === wp.destination.toString(),
                    );
                    if (idx >= 0) committedTargets.set(idx, res.shipsSent);
                }
            }
        }

        // Optional Pathfinder (1t, +1 HS) / Explorer (3t, +3 HS) specialist outreach
        // for unclaimed pockets beyond normal hyperspace range.
        if (decision.autoCarrierSpecialist !== false) {
            ownCarrierCount = await this._dispatchExplorers(
                game,
                player,
                ownStarIndices,
                doomedStars,
                committedTargets,
                distMatrix,
                hsDist,
                idleCarriersAt,
                lockedShips,
                withinOwnHs,
                ownCarrierCount,
                candidates.length > 0,
            );
        }

        return ownCarrierCount;
    }

    // Extends `wps` (a claim route ending at `target`) hop by hop along unclaimed
    // candidate stars that this carrier reaches no later than any own star could
    // (`arrival + hop <= bestEtaAt[next]`), always toward the subtree with the
    // farthest such star. Returns the final star index.
    private _extendClaimChain(
        game: Game,
        player: Player,
        src: number,
        target: number,
        wps: CarrierWaypointBase<DBObjectId>[],
        targetArrival: number,
        bestEtaAt: Float32Array,
        scoreAt: Float32Array,
        committedTargets: Map<number, number>,
        distMatrix: Float64Array,
        hsDist: number,
        maxAttackTicks: number,
        scannedOk: (idx: number) => boolean,
    ): number {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const maxExtra = Math.min(this.cfg.claimChainMaxHops, 30 - wps.length);
        if (maxExtra <= 0 || !Number.isFinite(targetArrival)) return target;

        const onPath = new Set<number>([src]);
        for (const w of wps) {
            const i = stars.findIndex(
                (s) => s._id.toString() === w.destination.toString(),
            );
            if (i >= 0) onPath.add(i);
        }

        const eligible = (k: number) =>
            scoreAt[k] > 0 &&
            !onPath.has(k) &&
            (committedTargets.get(k) ?? 0) <= 0 &&
            Number.isFinite(bestEtaAt[k]) &&
            scannedOk(k);
        const hop = (a: number, b: number) =>
            distMatrix[a * S + b] <= hsDist &&
            !this.activeBlockedEdges?.has(`${a}->${b}`)
                ? this._hopTicks(game, player, distMatrix, S, a, b)
                : Infinity;
        const children = (a: number, arrival: number) => {
            const out: { k: number; arrival: number }[] = [];
            for (let k = 0; k < S; k++) {
                if (k === a || !eligible(k)) continue;
                const t = arrival + hop(a, k);
                if (t <= bestEtaAt[k] && t <= maxAttackTicks) {
                    out.push({ k, arrival: t });
                }
            }
            return out;
        };
        // Farthest earliest-arrival tick reachable below `k` (k reached on time,
        // so its arrival is bestEtaAt[k]). Arrival strictly increases per hop.
        const farMemo = new Map<number, number>();
        const farthest = (k: number, depth: number): number => {
            const hit = farMemo.get(k);
            if (hit !== undefined) return hit;
            let best = bestEtaAt[k];
            if (depth < maxExtra) {
                for (const c of children(k, bestEtaAt[k])) {
                    best = Math.max(best, farthest(c.k, depth + 1));
                }
            }
            farMemo.set(k, best);
            return best;
        };

        let cur = target;
        let arrival = targetArrival;
        for (let extra = 0; extra < maxExtra; extra++) {
            let next = -1;
            let nextArrival = Infinity;
            let bestFar = -Infinity;
            let bestScore = -Infinity;
            for (const c of children(cur, arrival)) {
                const far = farthest(c.k, extra + 1);
                if (
                    far > bestFar ||
                    (far === bestFar && scoreAt[c.k] > bestScore)
                ) {
                    next = c.k;
                    nextArrival = c.arrival;
                    bestFar = far;
                    bestScore = scoreAt[c.k];
                }
            }
            if (next < 0) break;
            wps.push({
                source: stars[cur]._id,
                destination: stars[next]._id,
                action: "nothing",
                actionShips: 0,
                delayTicks: 0,
            });
            onPath.add(next);
            cur = next;
            arrival = nextArrival;
        }
        return cur;
    }

    // In dark-mode games a waypoint must be inside the player's scanning range;
    // returns the matching per-star check (always true otherwise).
    private _waypointScanFilter(
        game: Game,
        player: Player,
    ): (idx: number) => boolean {
        if (!this.container.gameTypeService.isDarkMode(game)) return () => true;
        const sc = this.container.scanningService;
        const scanned = sc.getStarSetByScanningRange(
            game,
            [player],
            sc.starTree(game),
        );
        const stars = game.galaxy.stars;
        return (idx: number) => scanned.has(stars[idx]);
    }

    private _countUnclaimedSubtree(
        game: Game,
        distMatrix: Float64Array,
        startIdx: number,
        stepDist: number,
        withinOwnHs: Uint8Array | null,
        committedTargets: Map<number, number>,
        maxHops = 3,
    ): number {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const sds = this.container.starDataService;
        const visited = new Set<number>([startIdx]);
        const queue: { idx: number; depth: number }[] = [
            { idx: startIdx, depth: 0 },
        ];
        const maxVisited = 12;

        while (queue.length > 0 && visited.size < maxVisited) {
            const cur = queue.shift()!;
            if (cur.depth >= maxHops) continue;
            const row = cur.idx * S;
            for (let k = 0; k < S; k++) {
                if (visited.has(k)) continue;
                if (withinOwnHs && withinOwnHs[k]) continue;
                if (
                    stars[k].ownedByPlayerId ||
                    sds.isDeadStar(stars[k]) ||
                    this.activeContestedStars?.has(k) ||
                    (committedTargets.get(k) ?? 0) > 0
                ) {
                    continue;
                }
                if (distMatrix[row + k] <= stepDist) {
                    visited.add(k);
                    if (visited.size >= maxVisited) break;
                    queue.push({ idx: k, depth: cur.depth + 1 });
                }
            }
        }
        return Math.max(0, visited.size - 1);
    }

    private async _dispatchExplorers(
        game: Game,
        player: Player,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        committedTargets: Map<number, number>,
        distMatrix: Float64Array,
        nearDist: number,
        idleCarriersAt: Map<number, Carrier[]>,
        lockedShips: Float32Array,
        withinOwnHs: Uint8Array,
        ownCarrierCount: number,
        hasNormalCandidates = false,
    ): Promise<number> {
        const c = this.container;
        const pid = player._id.toString();
        const stars = game.galaxy.stars;
        const S = stars.length;
        const pathfinderDist = c.distanceService.getHyperspaceDistance(
            game,
            player.research.hyperspace.level + 1,
        );
        const farDist = c.distanceService.getHyperspaceDistance(
            game,
            player.research.hyperspace.level + 3,
        );

        const freeIndices: number[] = [];
        for (let i = 0; i < S; i++) {
            if (
                !stars[i].ownedByPlayerId &&
                !c.starDataService.isDeadStar(stars[i]) &&
                !this.activeContestedStars?.has(i) &&
                !(committedTargets.get(i) ?? 0)
            ) {
                freeIndices.push(i);
            }
        }
        if (!freeIndices.length) return ownCarrierCount;

        // Reuse existing idle Pathfinder (id=14) and Explorer (id=6) carriers first,
        // topping up ships from the orbiting star for multi-star pocket seeding.
        const scouts = game.galaxy.carriers.filter(
            (car) =>
                car.ownedByPlayerId?.toString() === pid &&
                (car.specialistId === SPEC_EXPLORER ||
                    car.specialistId === SPEC_PATHFINDER) &&
                !this._isCarrierPinned(car),
        );

        for (const car of scouts) {
            if (!car.orbiting || car.waypoints?.length) continue;
            const fromIdx = stars.findIndex(
                (s) => s._id.toString() === car.orbiting!.toString(),
            );
            if (fromIdx < 0) continue;
            const maxJump =
                car.specialistId === SPEC_EXPLORER ? farDist : pathfinderDist;
            let bestTarget = -1;
            let bestD = Infinity;
            for (const t of freeIndices) {
                if ((committedTargets.get(t) ?? 0) > 0) continue;
                if (this.activeBlockedEdges?.has(`${fromIdx}->${t}`)) continue;
                const d = distMatrix[fromIdx * S + t];
                if (d <= maxJump && d < bestD) {
                    bestD = d;
                    bestTarget = t;
                }
            }
            if (bestTarget >= 0) {
                const subtree = this._countUnclaimedSubtree(
                    game,
                    distMatrix,
                    bestTarget,
                    nearDist,
                    withinOwnHs,
                    committedTargets,
                    3,
                );
                const desiredShips = Math.min(
                    this.cfg.maxSubtreeSeedShips,
                    Math.max(1, 1 + subtree),
                );
                const star = stars[fromIdx];
                const curCarShips = car.ships ?? 1;
                if (
                    star.ownedByPlayerId?.toString() === pid &&
                    curCarShips < desiredShips
                ) {
                    const starAvail = Math.max(
                        0,
                        Math.floor(
                            (star.ships ?? 0) - (lockedShips[fromIdx] ?? 0),
                        ),
                    );
                    const targetCarShips = Math.min(
                        desiredShips,
                        curCarShips + starAvail,
                    );
                    if (targetCarShips > curCarShips) {
                        const remStar =
                            (star.ships ?? 0) - (targetCarShips - curCarShips);
                        try {
                            await c.shipTransferService.transfer(
                                game,
                                player,
                                car._id,
                                targetCarShips,
                                star._id,
                                remStar,
                                false,
                            );
                        } catch (e: any) {
                            if (!(e instanceof ValidationError)) throw e;
                        }
                    }
                }
                try {
                    await c.saveWaypointsService.saveWaypointsForCarrier(
                        game,
                        player,
                        car,
                        [
                            {
                                source: stars[fromIdx]._id,
                                destination: stars[bestTarget]._id,
                                action:
                                    this.cfg.stripNegativeWeaponCarriers &&
                                    car.specialistId === SPEC_EXPLORER
                                        ? "dropAll"
                                        : "nothing",
                                actionShips: 0,
                                delayTicks: 0,
                            },
                        ],
                        false,
                        false,
                    );
                    committedTargets.set(bestTarget, car.ships ?? 1);
                    const idle = idleCarriersAt.get(fromIdx);
                    if (idle) {
                        const k = idle.indexOf(car);
                        if (k >= 0) idle.splice(k, 1);
                    }
                } catch (e: any) {
                    if (!(e instanceof ValidationError)) throw e;
                }
            }
        }

        if (scouts.length > 0) return ownCarrierCount;

        const specCurrency = game.settings.specialGalaxy.specialistsCurrency;
        const curSpecBudget = (player as any)[specCurrency] ?? 0;
        const prodTicks = game.settings.galaxy.productionTicks;
        const pastCycle0 = (game.state.tick ?? 0) >= prodTicks;

        // Scan unclaimed pockets beyond `nearDist`:
        // 1. `bestPathfinder` in `(nearDist, pathfinderDist]` (1-token Pathfinder, +1 HS, 0 W penalty)
        // 2. `bestExplorer` in `(nearDist, farDist]` (3-token Explorer, +3 HS)
        type OutreachPair = {
            src: number;
            dst: number;
            d: number;
            subtree: number;
        };
        let bestPathfinder: OutreachPair | null = null;
        let bestExplorer: OutreachPair | null = null;

        const betterPair = (a: OutreachPair, b: OutreachPair | null) =>
            !b ||
            a.subtree > b.subtree ||
            (a.subtree === b.subtree && a.d < b.d);

        for (const t of freeIndices) {
            let minOwnD = Infinity;
            let closestOwn = -1;
            for (const u of ownStarIndices) {
                if (doomedStars.has(u)) continue;
                if (this.activeBlockedEdges?.has(`${u}->${t}`)) continue;
                const d = distMatrix[u * S + t];
                if (d < minOwnD) {
                    minOwnD = d;
                    closestOwn = u;
                }
            }
            if (closestOwn < 0 || minOwnD <= nearDist || minOwnD > farDist) {
                continue;
            }
            const subtree = this._countUnclaimedSubtree(
                game,
                distMatrix,
                t,
                nearDist,
                withinOwnHs,
                committedTargets,
                3,
            );
            const cand: OutreachPair = {
                src: closestOwn,
                dst: t,
                d: minOwnD,
                subtree,
            };
            if (minOwnD <= pathfinderDist && betterPair(cand, bestPathfinder)) {
                bestPathfinder = cand;
            }
            if (betterPair(cand, bestExplorer)) {
                bestExplorer = cand;
            }
        }

        // Prefer 1-token Pathfinder when a pocket lies within +1 HS (preserves 2 tokens
        // and avoids Explorer's -3 weapons penalty). Otherwise consider 3-token Explorer.
        let chosenSpec = 0;
        let chosenPair: OutreachPair | null = null;

        const canPathfinder =
            bestPathfinder != null &&
            this._canAffordCarrierSpecialist(game, player, SPEC_PATHFINDER) &&
            (!hasNormalCandidates ||
                curSpecBudget >= 6 ||
                (bestPathfinder.subtree >= this.cfg.pathfinderMinSubtree &&
                    (pastCycle0 || curSpecBudget !== 5)));

        if (canPathfinder && bestPathfinder) {
            chosenSpec = SPEC_PATHFINDER;
            chosenPair = bestPathfinder;
        } else if (
            bestExplorer != null &&
            this._canAffordCarrierSpecialist(game, player, SPEC_EXPLORER) &&
            (!hasNormalCandidates ||
                curSpecBudget >= 8 ||
                (bestExplorer.subtree >= this.cfg.explorerMinSubtree &&
                    pastCycle0 &&
                    curSpecBudget >= 4))
        ) {
            chosenSpec = SPEC_EXPLORER;
            chosenPair = bestExplorer;
        }

        if (!chosenPair || chosenSpec <= 0) return ownCarrierCount;

        // Load multi-ship subtree seed count (capped at maxSubtreeSeedShips) instead of 1 ship so
        // island breakout carriers can immediately branch across the pocket.
        const desiredShips = Math.min(
            this.cfg.maxSubtreeSeedShips,
            Math.max(1, 1 + chosenPair.subtree),
        );
        const srcStar = stars[chosenPair.src];
        const starAvail = Math.max(
            1,
            Math.floor(
                (srcStar.ships ?? 1) - (lockedShips[chosenPair.src] ?? 0),
            ),
        );

        let car = idleCarriersAt
            .get(chosenPair.src)
            ?.find((x) => x.specialistId == null);
        if (!car) {
            if (
                !this._canBuildCarrier(
                    game,
                    player,
                    srcStar,
                    ownCarrierCount,
                    0,
                )
            ) {
                return ownCarrierCount;
            }
            const buildShips = Math.min(
                desiredShips,
                Math.max(1, Math.min(starAvail, srcStar.ships ?? 1)),
            );
            try {
                const built = await c.starUpgradeService.buildCarrier(
                    game,
                    player,
                    srcStar._id,
                    buildShips,
                    false,
                    c.statisticsService,
                );
                car = c.carrierService.getById(game, built.carrier._id);
                ownCarrierCount++;
            } catch (e: any) {
                if (!(e instanceof ValidationError)) throw e;
                return ownCarrierCount;
            }
        } else {
            const idle = idleCarriersAt.get(chosenPair.src)!;
            idle.splice(idle.indexOf(car), 1);
            const curCarShips = car.ships ?? 1;
            const targetCarShips = Math.min(
                desiredShips,
                curCarShips +
                    Math.max(
                        0,
                        Math.floor(
                            (srcStar.ships ?? 0) -
                                (lockedShips[chosenPair.src] ?? 0),
                        ),
                    ),
            );
            if (targetCarShips > curCarShips) {
                const remStar =
                    (srcStar.ships ?? 0) - (targetCarShips - curCarShips);
                try {
                    await c.shipTransferService.transfer(
                        game,
                        player,
                        car._id,
                        targetCarShips,
                        srcStar._id,
                        remStar,
                        false,
                    );
                } catch (e: any) {
                    if (!(e instanceof ValidationError)) throw e;
                }
            }
        }

        try {
            await c.specialistHireService.hireCarrierSpecialist(
                game,
                player,
                car._id,
                chosenSpec,
                c.statisticsService,
            );
            await c.saveWaypointsService.saveWaypointsForCarrier(
                game,
                player,
                car,
                [
                    {
                        source: srcStar._id,
                        destination: stars[chosenPair.dst]._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
                false,
                false,
            );
            committedTargets.set(chosenPair.dst, car.ships ?? 1);
        } catch (e: any) {
            if (!(e instanceof ValidationError)) throw e;
        }

        return ownCarrierCount;
    }

    private _canAffordCarrierSpecialist(
        game: Game,
        player: Player,
        specId: number,
        allowReserveDip = false,
    ): boolean {
        if (game.settings.specialGalaxy.specialistCost === "none") return false;
        if (
            this.container.specialistBanService.isCarrierSpecialistBanned(
                game,
                specId,
            )
        ) {
            return false;
        }
        const spec = this.container.specialistService.getByIdCarrier(specId);
        if (!spec) return false;
        const currency = game.settings.specialGalaxy.specialistsCurrency;
        const cost = this.container.specialistService.getSpecialistActualCost(
            game,
            spec,
        )[currency];
        const balance = (player as any)[currency] ?? 0;
        if (balance < cost) return false;
        if (!allowReserveDip) {
            if (currency === "creditsSpecialists") {
                const reserve = Math.max(
                    0,
                    Math.floor(
                        this.activeOptions?.specialistReserveTokens ?? 0,
                    ),
                );
                if (balance - cost < reserve) return false;
            } else if (currency === "credits") {
                const reserve = Math.max(
                    0,
                    Math.floor(
                        (this.activeOptions?.cashReserveCredits ?? 0) +
                            (this.activeOptions?.scheduledActionCredits ?? 0),
                    ),
                );
                if (balance - cost < reserve) return false;
            }
        }
        return true;
    }

    private async _tryDefensiveStarSpecialistSwing(
        game: Game,
        player: Player,
        defStar: Star,
        defIdx: number,
        wave: IncomingWave,
        committedDefShips: number,
        totalReachable: number,
    ): Promise<number | null> {
        if (game.settings.specialGalaxy.specialistCost === "none") return null;
        if (defStar.specialistId != null) return null;

        const currency = game.settings.specialGalaxy.specialistsCurrency;
        const balance = (player as any)[currency] ?? 0;
        const reserve =
            currency === "creditsSpecialists"
                ? Math.max(
                      0,
                      Math.floor(
                          this.activeOptions?.specialistReserveTokens ?? 0,
                      ),
                  )
                : Math.max(
                      0,
                      Math.floor(
                          (this.activeOptions?.cashReserveCredits ?? 0) +
                              (this.activeOptions?.scheduledActionCredits ?? 0),
                      ),
                  );

        const candidates = this.container.specialistService
            .listStar(game)
            .filter((spec) => {
                if (
                    this.container.specialistBanService.isStarSpecialistBanned(
                        game,
                        spec.id,
                    )
                ) {
                    return false;
                }
                const loc = (spec.modifiers?.local ?? {}) as any;
                const sp = (spec.modifiers?.special ?? {}) as any;
                const hasDefCombat =
                    (loc.weapons ?? 0) > 0 ||
                    (loc.defenderBonus ?? 0) > 0 ||
                    (sp.defenderBonus ?? 0) > 0 ||
                    (sp.weapons ?? 0) > 0 ||
                    (sp.deductEnemyWeapons ?? 0) > 0;
                if (!hasDefCombat) return false;
                const cost =
                    this.container.specialistService.getSpecialistActualCost(
                        game,
                        spec,
                    )[currency];
                return cost > 0 && balance >= cost;
            })
            .map((spec) => ({
                spec,
                cost: this.container.specialistService.getSpecialistActualCost(
                    game,
                    spec,
                )[currency],
            }))
            .sort((a, b) => a.cost - b.cost);

        for (const { spec, cost } of candidates) {
            const prevSpecId = defStar.specialistId;
            defStar.specialistId = spec.id;
            const newNeeded = this._shipsNeededToHold(
                game,
                player,
                defStar,
                defIdx,
                wave.ticksUntil,
                wave.carriers,
                committedDefShips,
            );
            defStar.specialistId = prevSpecId;

            if (newNeeded <= totalReachable) {
                try {
                    await this.container.specialistHireService.hireStarSpecialist(
                        game,
                        player,
                        defStar._id,
                        spec.id,
                        this.container.statisticsService,
                    );
                    const dipped = balance - cost < reserve;
                    if (dipped) {
                        this.activeOptions?.onAlert?.({
                            kind: "emergency_specialist_dip",
                            starIndex: defIdx,
                            starId: defStar._id.toString(),
                            starName: defStar.name,
                            specialistId: spec.id,
                            specialistName: spec.name,
                            ships: defStar.ships ?? 0,
                            ticksUntil: wave.ticksUntil,
                            message: `Emergency specialist dip: hired '${spec.name}' on ${defStar.name} (cost ${cost} ${currency === "creditsSpecialists" ? "token(s)" : "cr"}) to swing defense against inbound wave (ETA ${wave.ticksUntil}t).`,
                        });
                    }
                    return newNeeded;
                } catch (e: any) {
                    if (!(e instanceof ValidationError)) throw e;
                }
            }
        }
        return null;
    }

    private async _tryOffensiveCarrierSpecialistSwing(
        game: Game,
        player: Player,
        starIndexById: Map<string, number>,
        distMatrix: Float64Array,
        hsDist: number,
    ): Promise<void> {
        if (game.settings.specialGalaxy.specialistCost === "none") return;
        const stars = game.galaxy.stars;
        const S = stars.length;
        const pid = player._id.toString();
        const currency = game.settings.specialGalaxy.specialistsCurrency;
        const reserve =
            currency === "creditsSpecialists"
                ? Math.max(
                      0,
                      Math.floor(
                          this.activeOptions?.specialistReserveTokens ?? 0,
                      ),
                  )
                : Math.max(
                      0,
                      Math.floor(
                          (this.activeOptions?.cashReserveCredits ?? 0) +
                              (this.activeOptions?.scheduledActionCredits ?? 0),
                      ),
                  );

        const combatSpecs = this.container.specialistService
            .listCarrier(game)
            .filter((spec) => {
                if (
                    this.container.specialistBanService.isCarrierSpecialistBanned(
                        game,
                        spec.id,
                    )
                ) {
                    return false;
                }
                const loc = (spec.modifiers?.local ?? {}) as any;
                const sp = (spec.modifiers?.special ?? {}) as any;
                return (
                    (loc.weapons ?? 0) > 0 ||
                    (sp.weapons ?? 0) > 0 ||
                    (sp.deductEnemyWeapons ?? 0) > 0 ||
                    (sp.starCaptureRewardMultiplier ?? 0) > 1
                );
            })
            .map((spec) => ({
                spec,
                cost: this.container.specialistService.getSpecialistActualCost(
                    game,
                    spec,
                )[currency],
            }))
            .filter((x) => x.cost > 0)
            .sort((a, b) => a.cost - b.cost);

        if (!combatSpecs.length) return;

        for (const c of game.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() !== pid) continue;
            if (
                !c.orbiting ||
                c.specialistId != null ||
                c.isGift ||
                this._isCarrierPinned(c)
            ) {
                continue;
            }
            if (!c.waypoints.length) continue;

            const orbStar =
                stars[starIndexById.get(c.orbiting.toString()) ?? -1];
            if (!orbStar || orbStar.ownedByPlayerId?.toString() !== pid) {
                continue;
            }
            const dstIdx = starIndexById.get(
                c.waypoints[0].destination.toString(),
            );
            if (dstIdx === undefined) continue;
            const dstStar = stars[dstIdx];
            if (
                !dstStar.ownedByPlayerId ||
                !this._isEnemy(game, player, dstStar.ownedByPlayerId)
            ) {
                continue;
            }

            // Simulate current outcome at `dstStar` (including any visible enemy
            // reinforcement carriers arriving at `dstStar` within our ETA).
            const eta =
                this.container.waypointService.calculateWaypointTicksEta(
                    game,
                    c,
                    c.waypoints[0],
                ) || 1;
            const arriving = [c];
            for (const oc of game.galaxy.carriers) {
                if (oc === c || !oc.waypoints.length) continue;
                if (
                    oc.waypoints[0].destination.toString() !==
                    dstStar._id.toString()
                ) {
                    continue;
                }
                const oEta =
                    this.container.waypointService.calculateWaypointTicksEta(
                        game,
                        oc,
                        oc.waypoints[0],
                    ) || 1;
                if (oEta <= eta) arriving.push(oc);
            }

            const myWins = (res: any): boolean => {
                const defGroup =
                    this.container.combatService.getDefenderDetailed(res);
                const myGroup = (res.groups ?? []).find((g: any) =>
                    (g.players ?? []).some(
                        (p: any) => p._id?.toString() === pid,
                    ),
                );
                return (
                    (myGroup?.shipsAfter ?? 0) > 0 &&
                    (defGroup?.shipsAfter ?? 0) <= 0
                );
            };

            const baseRes = this.container.combatService.computeStar(
                game,
                dstStar,
                arriving,
            );
            if (!baseRes || myWins(baseRes)) continue; // Already winning!

            const balance = (player as any)[currency] ?? 0;
            const orbIdx = starIndexById.get(c.orbiting.toString())!;
            const hopDist = distMatrix[orbIdx * S + dstIdx];

            for (const { spec, cost } of combatSpecs) {
                if (balance < cost) continue;
                // Check hyperspace range if specialist reduces carrier hyperspace (e.g., Lieutenant -1 HS).
                const hsMod = Number(
                    (spec.modifiers?.local as any)?.hyperspace ?? 0,
                );
                if (hsMod < 0) {
                    const effHsLvl = Math.max(
                        1,
                        (player.research.hyperspace.level ?? 1) + hsMod,
                    );
                    const effHsDist =
                        this.container.distanceService.getHyperspaceDistance(
                            game,
                            effHsLvl,
                        );
                    if (hopDist > effHsDist && hopDist <= hsDist) continue;
                }

                const prevSpec = c.specialistId;
                c.specialistId = spec.id;
                const testRes = this.container.combatService.computeStar(
                    game,
                    dstStar,
                    arriving,
                );
                c.specialistId = prevSpec;
                if (!testRes || !myWins(testRes)) continue;

                if (true) {
                    try {
                        await this.container.specialistHireService.hireCarrierSpecialist(
                            game,
                            player,
                            c._id,
                            spec.id,
                            this.container.statisticsService,
                        );
                        const dipped = balance - cost < reserve;
                        if (dipped) {
                            this.activeOptions?.onAlert?.({
                                kind: "emergency_specialist_dip",
                                starIndex: dstIdx,
                                starId: dstStar._id.toString(),
                                starName: dstStar.name,
                                specialistId: spec.id,
                                specialistName: spec.name,
                                ships: c.ships ?? 0,
                                ticksUntil: eta,
                                carrierIds: [c._id.toString()],
                                message: `Emergency specialist dip: hired '${spec.name}' on carrier '${c.name}' (cost ${cost} ${currency === "creditsSpecialists" ? "token(s)" : "cr"}) to swing attack on ${dstStar.name}.`,
                            });
                        }
                        break;
                    } catch (e: any) {
                        if (!(e instanceof ValidationError)) throw e;
                    }
                }
            }
        }
    }

    private _requiredShipsForTarget(
        game: Game,
        player: Player,
        targetStar: Star,
        targetIdx: number,
        ticksToArrival: number,
        attackMargin: number,
        believedIndustry?: (starIndex: number) => number | undefined,
        extraAttackerWeapons = 0,
    ): number {
        const starId = targetStar._id.toString();
        const orbitingEnemy = game.galaxy.carriers.filter(
            (c) =>
                c.orbiting?.toString() === starId &&
                (this.activeOptions?.diplomacy
                    ? !this._isAllied(game, player, c.ownedByPlayerId)
                    : this._isEnemy(game, player, c.ownedByPlayerId)),
        );
        const shipsOnCarriers = orbitingEnemy.reduce(
            (s, c) => s + (c.ships ?? 0),
            0,
        );
        const techs =
            this.container.technologyService.getStarEffectiveTechnologyLevels(
                game,
                targetStar,
                true,
            );
        const ind =
            believedIndustry?.(targetIdx) ??
            targetStar.infrastructure?.industry ??
            0;
        const produced = this.container.shipService.calculateStarShipsByTicks(
            techs.manufacturing,
            ind,
            ticksToArrival,
            game.settings.galaxy.productionTicks,
        );
        const defenderShips = Math.ceil(
            (targetStar.shipsActual ?? targetStar.ships ?? 0) +
                shipsOnCarriers +
                produced,
        );
        const attackerWeapons = Math.max(
            1,
            player.research.weapons.level + extraAttackerWeapons,
        );
        const defBonus =
            game.settings.specialGalaxy.defenderBonus === "enabled";
        const needed =
            this.container.combatService.calculateBasic(
                {
                    ships: defenderShips,
                    weaponsLevel: Math.max(1, techs.weapons),
                },
                {
                    ships: 1,
                    weaponsLevel: attackerWeapons,
                },
                true,
                defBonus,
            ).attacker.shipsNeeded ?? 1;
        return Math.max(1, Math.ceil(needed * attackMargin));
    }

    // Hybrid Coordinated Invasions:
    // - Mode A: 1..3 direct border stars with synchronized Time-on-Target
    //   (`delayTicks <= 8` ticks) to crack fortified targets together.
    // - Mode B: Single-armada multi-hop strike along `ownGraph` (e.g. across
    //   Warp-Gate highways) when a single rear shipyard holds `>= req` ships.
    private async _executeCoordinatedInvasions(
        game: Game,
        player: Player,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        lockedShips: Float32Array,
        garrisonTarget: Float32Array,
        committedTargets: Map<number, number>,
        ownGraph: {
            ticks: Float32Array;
            nextHop: Int16Array;
            prev?: Int16Array;
        },
        distMatrix: Float64Array,
        hsDist: number,
        enemyRangeByPid: Map<string, number>,
        decision: AdmiralDecision,
        believedIndustry:
            ((starIndex: number) => number | undefined) | undefined,
        starVisibility: Uint8Array | null | undefined,
        idleCarriersAt: Map<number, Carrier[]>,
        ownCarrierCount: number,
        upgradeReserve: number,
        maxAttackTicks: number,
    ): Promise<number> {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const baseMargin = decision.attackMargin ?? 3.2;
        const directTickCap = Math.min(maxAttackTicks, 26);

        // Optional single-rival knockout concentration (exact no-op when 0).
        const enemyStarCount = new Map<string, number>();
        const committedByEnemy = new Map<string, number>();
        let medianEnemyStars = 0;
        if (this.cfg.rivalKnockoutBonus > 0) {
            for (let i = 0; i < S; i++) {
                const owner = stars[i].ownedByPlayerId;
                if (!this._isEnemy(game, player, owner)) continue;
                const k = owner!.toString();
                enemyStarCount.set(k, (enemyStarCount.get(k) ?? 0) + 1);
                const comm = committedTargets.get(i) ?? 0;
                if (comm > 0) {
                    committedByEnemy.set(
                        k,
                        (committedByEnemy.get(k) ?? 0) + comm,
                    );
                }
            }
            const counts = Array.from(enemyStarCount.values()).sort(
                (a, b) => a - b,
            );
            if (counts.length > 0) {
                medianEnemyStars = counts[Math.floor(counts.length / 2)];
            }
        }

        // Optional topology-aware border deterrence scaling (exact no-op when 0).
        let borderGuardScale = 1.0;
        if (this.cfg.voronoiBorderGuardScale > 0) {
            const activeFronts = new Set<string>();
            for (const u of ownStarIndices) {
                for (let e = 0; e < S; e++) {
                    const eOwner = stars[e].ownedByPlayerId;
                    if (!this._isEnemy(game, player, eOwner)) continue;
                    const ePid = eOwner!.toString();
                    if (activeFronts.has(ePid)) continue;
                    const eRange = enemyRangeByPid.get(ePid) ?? 0;
                    if (distMatrix[u * S + e] <= Math.max(hsDist, eRange)) {
                        activeFronts.add(ePid);
                    }
                }
            }
            const nFronts = activeFronts.size;
            if (nFronts >= 3) {
                borderGuardScale =
                    1 +
                    this.cfg.voronoiBorderGuardScale * Math.min(2, nFronts - 2);
            } else if (nFronts <= 1) {
                borderGuardScale = Math.max(
                    0.4,
                    1 - 0.5 * this.cfg.voronoiBorderGuardScale,
                );
            }
        }

        const targets: {
            target: number;
            score: number;
            effMargin: number;
            launchers: { src: number; eta: number }[];
        }[] = [];

        for (let t = 0; t < S; t++) {
            if (!this._isEnemy(game, player, stars[t].ownedByPlayerId))
                continue;
            const desire = decision.attackDesire?.[t] ?? 1.0;
            if (desire <= 0) continue;

            const launchers: { src: number; eta: number }[] = [];
            let minEta = Infinity;
            for (const u of ownStarIndices) {
                if (doomedStars.has(u)) continue;
                if (this.activeBlockedEdges?.has(`${u}->${t}`)) continue;
                if (distMatrix[u * S + t] <= hsDist) {
                    const hopEta = this._hopTicks(
                        game,
                        player,
                        distMatrix,
                        S,
                        u,
                        t,
                    );
                    if (hopEta <= directTickCap) {
                        launchers.push({ src: u, eta: hopEta });
                        if (hopEta < minEta) minEta = hopEta;
                    }
                }
            }
            if (!launchers.length) continue;
            launchers.sort((a, b) => a.eta - b.eta);

            const effMargin =
                starVisibility == null
                    ? baseMargin
                    : starVisibility[t] === VISIBLE
                      ? Math.min(baseMargin, Math.max(1.3, 0.65 * baseMargin))
                      : baseMargin;

            const baseRequired = this._requiredShipsForTarget(
                game,
                player,
                stars[t],
                t,
                minEta,
                1.0,
                believedIndustry,
            );
            if ((committedTargets.get(t) ?? 0) >= baseRequired) continue;

            let value = this._starStrategicValue(stars[t]) * desire;
            if (this.cfg.rivalKnockoutBonus > 0 && stars[t].ownedByPlayerId) {
                const ePid = stars[t].ownedByPlayerId!.toString();
                const eStars = enemyStarCount.get(ePid) ?? medianEnemyStars;
                let bleed = 0;
                if (medianEnemyStars > 0 && eStars <= medianEnemyStars * 0.75) {
                    bleed += Math.min(
                        1.0,
                        (medianEnemyStars - eStars) /
                            Math.max(1, medianEnemyStars),
                    );
                }
                if ((committedByEnemy.get(ePid) ?? 0) > 0) {
                    bleed += 0.5;
                }
                if (bleed > 0) {
                    value *=
                        1 + this.cfg.rivalKnockoutBonus * Math.min(1.5, bleed);
                }
            }
            const costFactor = Math.max(5, baseRequired) * Math.sqrt(minEta);
            targets.push({
                target: t,
                score: value / costFactor,
                effMargin,
                launchers,
            });
        }

        targets.sort((a, b) => b.score - a.score);

        const curTick = Number(game.state.tick ?? 0);

        for (const { target, effMargin, launchers } of targets) {
            const targetOwnerId = stars[target].ownedByPlayerId?.toString();
            const scheduledStartTick =
                targetOwnerId &&
                this.activeOptions?.diplomacy?.getAttackStartTick
                    ? this.activeOptions.diplomacy.getAttackStartTick(
                          targetOwnerId,
                      )
                    : null;
            const minTicksUntilLanding =
                scheduledStartTick != null && scheduledStartTick > curTick
                    ? scheduledStartTick - curTick
                    : 0;

            const availLaunchers: {
                src: number;
                eta: number;
                surplus: number;
                needsBuy: boolean;
            }[] = [];

            for (const l of launchers) {
                let guard = 0;
                if (decision.garrisonTarget?.[l.src] != null) {
                    guard = decision.garrisonTarget[l.src] * 0.5;
                } else {
                    // Hold a modest local guard if OTHER enemy stars (excluding `target`)
                    // can actually jump onto `l.src` so a neighbor cannot backstab `l.src`.
                    let otherEnemyShips = 0;
                    for (let e = 0; e < S; e++) {
                        const eOwner = stars[e].ownedByPlayerId;
                        if (
                            e === target ||
                            !this._isEnemy(game, player, eOwner)
                        ) {
                            continue;
                        }
                        const eRange =
                            enemyRangeByPid.get(eOwner!.toString()) ?? 0;
                        if (distMatrix[l.src * S + e] <= eRange) {
                            otherEnemyShips += stars[e].ships ?? 0;
                        }
                    }
                    guard = Math.min(
                        Math.round(this.cfg.borderGuardCap * borderGuardScale),
                        Math.ceil(
                            otherEnemyShips *
                                this.cfg.borderGuardFrac *
                                borderGuardScale,
                        ),
                    );
                }
                const reserve = Math.max(lockedShips[l.src], guard);
                const surplus = this._availableShipsAt(
                    stars[l.src],
                    idleCarriersAt.get(l.src),
                    reserve,
                );
                if (surplus < 2) continue;
                const hasIdle = (idleCarriersAt.get(l.src)?.length ?? 0) > 0;
                availLaunchers.push({
                    src: l.src,
                    eta: l.eta,
                    surplus,
                    needsBuy: !hasIdle,
                });
            }
            if (!availLaunchers.length) continue;

            // Coordinate at most 3 close border stars (`eta_k - eta_0 <= 8` ticks)
            // so ships aren't locked in long `delayTicks` orbits.
            const maxK = Math.min(availLaunchers.length, 3);
            const firstEta = availLaunchers[0].eta;

            let cumShips = committedTargets.get(target) ?? 0;
            let carriersToBuy = 0;
            let chosenK = -1;
            let syncTick = 0;
            let neededAtSync = 0;
            let useSiegeBreaker = false;
            let deferredForSchedule = false;

            const canSiege =
                decision.autoCarrierSpecialist !== false &&
                this._canAffordCarrierSpecialist(
                    game,
                    player,
                    SPEC_SIEGE_BREAKER,
                );

            for (let k = 0; k < maxK; k++) {
                const item = availLaunchers[k];
                if (k > 0 && item.eta - firstEta > 8) break;
                if (item.needsBuy) carriersToBuy++;
                const buyCost = carriersToBuy * this._carrierCost(game);
                if (
                    carriersToBuy > 0 &&
                    ((player.credits ?? 0) - upgradeReserve < buyCost ||
                        ownCarrierCount + carriersToBuy >
                            this.container.carrierService.getCarrierLimit(
                                game,
                                player,
                            ))
                ) {
                    break;
                }

                cumShips += item.surplus;
                const tSync = item.eta;
                let req = this._requiredShipsForTarget(
                    game,
                    player,
                    stars[target],
                    target,
                    tSync,
                    effMargin,
                    believedIndustry,
                    0,
                );

                let withSiege = false;
                if (
                    cumShips < req &&
                    canSiege &&
                    tSync <= 14 &&
                    req >= this.cfg.siegeBreakerReqMin
                ) {
                    const siegeReq = this._requiredShipsForTarget(
                        game,
                        player,
                        stars[target],
                        target,
                        tSync,
                        effMargin,
                        believedIndustry,
                        4,
                    );
                    if (cumShips >= siegeReq) {
                        req = siegeReq;
                        withSiege = true;
                    }
                }

                if (cumShips >= req) {
                    if (
                        minTicksUntilLanding > 0 &&
                        tSync < minTicksUntilLanding
                    ) {
                        // Border launchers already hold enough ships, but launching now
                        // would land before `scheduledStartTick` — hold them on the star
                        // until `curTick + tSync >= scheduledStartTick` for surprise & liquidity.
                        deferredForSchedule = true;
                        break;
                    }
                    chosenK = k;
                    syncTick = tSync;
                    neededAtSync = Math.max(
                        1,
                        req - (committedTargets.get(target) ?? 0),
                    );
                    useSiegeBreaker = withSiege;
                    break;
                }
            }

            if (deferredForSchedule) {
                continue;
            }

            if (chosenK < 0) {
                // Mode B fallback: check if a SINGLE rear shipyard `u` can strike
                // through a border jump star along `ownGraph` within `maxAttackTicks`
                // without locking up border garrisons!
                const directSet = new Set(launchers.map((l) => l.src));
                let bestRear = -1;
                let bestBorder = -1;
                let bestRearEta = Infinity;
                let bestRearReq = 0;

                for (const u of ownStarIndices) {
                    if (doomedStars.has(u) || directSet.has(u)) continue;
                    const hasIdle = (idleCarriersAt.get(u)?.length ?? 0) > 0;
                    if (
                        !hasIdle &&
                        !this._canBuildCarrier(
                            game,
                            player,
                            stars[u],
                            ownCarrierCount,
                            upgradeReserve,
                        )
                    ) {
                        continue;
                    }
                    const guard =
                        decision.garrisonTarget?.[u] != null
                            ? decision.garrisonTarget[u] * 0.5
                            : 0;
                    const surplus = this._availableShipsAt(
                        stars[u],
                        idleCarriersAt.get(u),
                        Math.max(lockedShips[u], guard),
                    );
                    if (surplus < 10) continue;

                    for (const b of launchers) {
                        const pTicks = ownGraph.ticks[u * S + b.src];
                        if (!Number.isFinite(pTicks)) continue;
                        const totEta = pTicks + b.eta;
                        if (
                            totEta > maxAttackTicks ||
                            totEta >= bestRearEta ||
                            (minTicksUntilLanding > 0 &&
                                totEta < minTicksUntilLanding)
                        ) {
                            continue;
                        }
                        const req = this._requiredShipsForTarget(
                            game,
                            player,
                            stars[target],
                            target,
                            totEta,
                            effMargin,
                            believedIndustry,
                            0,
                        );
                        const need = Math.max(
                            1,
                            req - (committedTargets.get(target) ?? 0),
                        );
                        if (surplus >= need) {
                            bestRear = u;
                            bestBorder = b.src;
                            bestRearEta = totEta;
                            bestRearReq = need;
                        }
                    }
                }

                if (bestRear >= 0 && bestBorder >= 0) {
                    const prefix = this._buildPathWaypoints(
                        game,
                        bestRear,
                        bestBorder,
                        ownGraph.nextHop,
                        "nothing",
                        false,
                        0,
                        ownGraph.prev,
                    );
                    if (prefix.length > 0 && prefix.length < 28) {
                        prefix.push({
                            source: stars[bestBorder]._id,
                            destination: stars[target]._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        });
                        const res = await this._launchShips(
                            game,
                            player,
                            bestRear,
                            bestRearReq,
                            prefix,
                            idleCarriersAt,
                            ownCarrierCount,
                            upgradeReserve,
                        );
                        if (res.launched) {
                            ownCarrierCount = res.ownCarrierCount;
                            committedTargets.set(
                                target,
                                (committedTargets.get(target) ?? 0) +
                                    res.shipsSent,
                            );
                        }
                    }
                }
                continue;
            }

            let shipsRemaining = neededAtSync;
            let largestCarrier: Carrier | null = null;
            let largestSent = 0;
            let largestSrc = -1;

            for (let k = 0; k <= chosenK && shipsRemaining > 0; k++) {
                const item = availLaunchers[k];
                const send = Math.min(item.surplus, shipsRemaining);
                if (send < 1) continue;
                const delay = Math.max(0, syncTick - item.eta);
                const wps: CarrierWaypointBase<DBObjectId>[] = [
                    {
                        source: stars[item.src]._id,
                        destination: stars[target]._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: delay,
                    },
                ];

                const res = await this._launchShips(
                    game,
                    player,
                    item.src,
                    send,
                    wps,
                    idleCarriersAt,
                    ownCarrierCount,
                    upgradeReserve,
                );
                if (res.launched && res.carrier) {
                    ownCarrierCount = res.ownCarrierCount;
                    shipsRemaining -= res.shipsSent;
                    committedTargets.set(
                        target,
                        (committedTargets.get(target) ?? 0) + res.shipsSent,
                    );
                    if (
                        res.shipsSent > largestSent &&
                        res.carrier.specialistId == null
                    ) {
                        largestSent = res.shipsSent;
                        largestCarrier = res.carrier;
                        largestSrc = item.src;
                    }
                }
            }

            if (largestCarrier && decision.autoCarrierSpecialist !== false) {
                const targetStar = stars[target];
                const targetStarSpec =
                    targetStar.specialistId != null
                        ? this.container.specialistService.getByIdStar(
                              targetStar.specialistId,
                          )
                        : null;
                const targetIsFortified =
                    Number(
                        targetStarSpec?.modifiers?.special?.defenderBonus ?? 0,
                    ) > 0 ||
                    Number(targetStarSpec?.modifiers?.local?.weapons ?? 0) >
                        0 ||
                    Boolean(targetStar.isAsteroidField) ||
                    Boolean(targetStar.isNebula);

                const reducedHsDist =
                    largestSrc >= 0
                        ? this.container.distanceService.getHyperspaceDistance(
                              game,
                              Math.max(
                                  1,
                                  (player.research.hyperspace.level ?? 1) - 1,
                              ),
                          )
                        : 0;
                const withinReducedHs =
                    largestSrc >= 0 &&
                    distMatrix[largestSrc * S + target] <= reducedHsDist;

                let specId = 0;
                if (
                    useSiegeBreaker &&
                    this._canAffordCarrierSpecialist(
                        game,
                        player,
                        SPEC_SIEGE_BREAKER,
                    )
                ) {
                    specId = SPEC_SIEGE_BREAKER;
                } else if (
                    largestSent >= this.cfg.siegeBreakerProactiveMinShips &&
                    syncTick <= 14 &&
                    targetIsFortified &&
                    this._canAffordCarrierSpecialist(
                        game,
                        player,
                        SPEC_SIEGE_BREAKER,
                    )
                ) {
                    specId = SPEC_SIEGE_BREAKER;
                } else if (
                    largestSent >= this.cfg.colonelMinShips &&
                    chosenK === 0 &&
                    withinReducedHs &&
                    this._canAffordCarrierSpecialist(game, player, SPEC_COLONEL)
                ) {
                    specId = SPEC_COLONEL;
                } else if (
                    largestSent >= this.cfg.infiltratorMinShips &&
                    this._canAffordCarrierSpecialist(
                        game,
                        player,
                        SPEC_INFILTRATOR,
                    )
                ) {
                    specId = SPEC_INFILTRATOR;
                } else if (
                    largestSent >= this.cfg.lieutenantMinShips &&
                    withinReducedHs &&
                    this._canAffordCarrierSpecialist(
                        game,
                        player,
                        SPEC_LIEUTENANT,
                    )
                ) {
                    specId = SPEC_LIEUTENANT;
                }

                if (specId > 0) {
                    try {
                        await this.container.specialistHireService.hireCarrierSpecialist(
                            game,
                            player,
                            largestCarrier._id,
                            specId,
                            this.container.statisticsService,
                        );
                    } catch (e: any) {
                        if (!(e instanceof ValidationError)) throw e;
                    }
                }
            }
        }

        return ownCarrierCount;
    }

    private _starShipsPerCycle(game: Game, star: Star): number {
        const ind = star.infrastructure?.industry ?? 0;
        if (ind <= 0) return 0;
        const techs =
            this.container.technologyService.getStarEffectiveTechnologyLevels(
                game,
                star,
                true,
            );
        const prodTicks = game.settings.galaxy.productionTicks;
        return this.container.shipService.calculateStarShipsByTicks(
            techs.manufacturing,
            ind,
            prodTicks,
            prodTicks,
        );
    }

    private _buildLogisticsWaypoints(
        game: Game,
        srcIdx: number,
        dstIdx: number,
        nextHop: Int16Array,
        canSweepStar: (idx: number) => boolean,
        prev?: Int16Array,
    ): {
        waypoints: CarrierWaypointBase<DBObjectId>[];
        sweptIndices: number[];
    } {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const path: number[] = [];
        if (prev) {
            let cur = dstIdx;
            let guard = 0;
            path.push(cur);
            while (cur !== srcIdx && guard++ < 14) {
                const p = prev[srcIdx * S + cur];
                if (p < 0) return { waypoints: [], sweptIndices: [] };
                path.push(p);
                cur = p;
            }
            if (cur !== srcIdx || path.length < 2) {
                return { waypoints: [], sweptIndices: [] };
            }
            path.reverse();
        } else {
            path.push(srcIdx);
            let cur = srcIdx;
            let guard = 0;
            while (cur !== dstIdx && guard++ < 14) {
                const nxt = nextHop[cur * S + dstIdx];
                if (nxt < 0) return { waypoints: [], sweptIndices: [] };
                path.push(nxt);
                cur = nxt;
            }
            if (cur !== dstIdx || path.length < 2) {
                return { waypoints: [], sweptIndices: [] };
            }
        }

        const wps: CarrierWaypointBase<DBObjectId>[] = [];
        const sweptIndices: number[] = [];
        for (let i = 1; i < path.length; i++) {
            const node = path[i];
            const isLast = i === path.length - 1;
            const sweep = !isLast && canSweepStar(node);
            if (sweep) sweptIndices.push(node);
            wps.push({
                source: stars[path[i - 1]]._id,
                destination: stars[node]._id,
                action: isLast ? "dropAll" : sweep ? "collectAll" : "nothing",
                actionShips: 0,
                delayTicks: 0,
            });
        }
        if (wps.length * 2 <= 30) {
            for (let i = path.length - 1; i >= 1; i--) {
                wps.push({
                    source: stars[path[i]]._id,
                    destination: stars[path[i - 1]]._id,
                    action: "nothing",
                    actionShips: 0,
                    delayTicks: 0,
                });
            }
        }
        return { waypoints: wps, sweptIndices };
    }

    // Reclaims idle, unpinned own carriers parked on peaceful allied stars back
    // to the highest-priority reachable own star (1-hop or multi-hop through
    // own/scanned-allied stars, respecting specialist hyperspace modifiers,
    // wormholes, and C2C-blocked edges). Leaves carriers in place if the allied
    // star is currently under visible enemy attack (Issue #96).
    private async _reclaimAlliedParkedCarriers(
        game: Game,
        player: Player,
        ownStarIndices: number[],
        starIndexById: Map<string, number>,
        doomedStars: Set<number>,
        garrisonTarget: Float32Array,
        hostileBorder: Uint8Array,
        committedTargets: Map<number, number>,
        distMatrix: Float64Array,
        starVisibility?: Uint8Array | null,
    ): Promise<void> {
        const pid = player._id.toString();
        const stars = game.galaxy.stars;
        const S = stars.length;

        const stranded: {
            carrier: Carrier;
            orbIdx: number;
            orbOwnerStr: string;
        }[] = [];
        for (const c of game.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() !== pid) continue;
            if (c.isGift || c.isScuttled) continue;
            if (this._isCarrierPinned(c)) continue;
            if (!c.orbiting || (c.waypoints && c.waypoints.length > 0))
                continue;

            const orbIdx = starIndexById.get(c.orbiting.toString());
            if (orbIdx === undefined) continue;
            const orbOwner = stars[orbIdx].ownedByPlayerId;
            if (!orbOwner) continue;
            const orbOwnerStr = orbOwner.toString();
            if (orbOwnerStr === pid) continue;
            if (!this._isAllied(game, player, orbOwner)) continue;

            stranded.push({ carrier: c, orbIdx, orbOwnerStr });
        }
        if (!stranded.length) return;

        const sds = this.container.starDataService;

        for (const { carrier, orbIdx, orbOwnerStr } of stranded) {
            const orbStarId = stars[orbIdx]._id.toString();

            // Do not pull our carrier off an allied star that is actively under
            // visible attack by a non-allied player.
            const allyStarUnderAttack = game.galaxy.carriers.some((other) => {
                if (
                    other.orbiting != null ||
                    !other.waypoints?.length ||
                    other.isGift
                ) {
                    return false;
                }
                const oPid = other.ownedByPlayerId?.toString();
                if (!oPid || oPid === pid || oPid === orbOwnerStr) return false;
                if (this._isAllied(game, player, other.ownedByPlayerId)) {
                    return false;
                }
                return other.waypoints[0].destination.toString() === orbStarId;
            });
            if (allyStarUnderAttack) continue;

            // Compute carrier's effective hyperspace range (including specialist mods).
            let carrierHsLevel = player.research.hyperspace.level ?? 1;
            if (carrier.specialistId != null) {
                const spec = this.container.specialistService.getByIdCarrier(
                    carrier.specialistId,
                );
                const hsMod = Number(
                    (spec?.modifiers?.local as any)?.hyperspace ?? 0,
                );
                carrierHsLevel = Math.max(1, carrierHsLevel + hsMod);
            }
            const carrierHsDist =
                this.container.distanceService.getHyperspaceDistance(
                    game,
                    carrierHsLevel,
                );

            // Single-source Dijkstra from `orbIdx` over own + scanned allied stars.
            const canTransit = new Uint8Array(S);
            canTransit[orbIdx] = 1;
            for (let i = 0; i < S; i++) {
                if (i === orbIdx) continue;
                const owner = stars[i].ownedByPlayerId;
                if (!owner) continue;
                const ownerStr = owner.toString();
                if (ownerStr === pid) {
                    canTransit[i] = 1;
                } else if (
                    this._isAllied(game, player, owner) &&
                    (starVisibility == null || starVisibility[i] === VISIBLE)
                ) {
                    canTransit[i] = 1;
                }
            }

            const ticks = new Float32Array(S).fill(Infinity);
            const prev = new Int16Array(S).fill(-1);
            const visited = new Uint8Array(S);
            ticks[orbIdx] = 0;

            for (let step = 0; step < S; step++) {
                let u = -1;
                let best = Infinity;
                for (let v = 0; v < S; v++) {
                    if (!visited[v] && ticks[v] < best) {
                        best = ticks[v];
                        u = v;
                    }
                }
                if (u < 0) break;
                visited[u] = 1;
                if (!canTransit[u]) continue;

                for (let v = 0; v < S; v++) {
                    if (v === u || visited[v] || !canTransit[v]) continue;
                    if (this.activeBlockedEdges?.has(`${u}->${v}`)) continue;
                    const inRange =
                        distMatrix[u * S + v] <= carrierHsDist ||
                        sds.isStarPairWormHole(stars[u], stars[v]);
                    if (!inRange) continue;
                    const nd =
                        best +
                        this._hopTicks(game, player, distMatrix, S, u, v);
                    if (nd < ticks[v]) {
                        ticks[v] = nd;
                        prev[v] = u;
                    }
                }
            }

            // Pick best reachable own star (prefer non-doomed, fallback to any own).
            const pickBest = (allowDoomed: boolean): number => {
                let bestDst = -1;
                let bestScore = -1;
                for (const u of ownStarIndices) {
                    if (!allowDoomed && doomedStars.has(u)) continue;
                    const eta = ticks[u];
                    if (!Number.isFinite(eta) || eta <= 0) continue;
                    const curShips =
                        Math.floor(
                            stars[u].shipsActual ?? stars[u].ships ?? 0,
                        ) + (committedTargets.get(u) ?? 0);
                    const deficit = Math.max(0, garrisonTarget[u] - curShips);
                    const frontBonus = hostileBorder[u] ? 15 : 0;
                    const score = (10 + deficit + frontBonus) / (eta * eta);
                    if (score > bestScore) {
                        bestScore = score;
                        bestDst = u;
                    }
                }
                return bestDst;
            };

            let bestDst = pickBest(false);
            if (bestDst < 0) bestDst = pickBest(true);
            if (bestDst < 0) continue;

            // Reconstruct hop sequence `orbIdx -> ... -> bestDst`.
            const revPath: number[] = [];
            let cur = bestDst;
            let guard = 0;
            while (cur >= 0 && cur !== orbIdx && guard++ < 20) {
                revPath.push(cur);
                cur = prev[cur];
            }
            if (cur !== orbIdx || !revPath.length) continue;
            revPath.push(orbIdx);
            revPath.reverse();

            const waypoints: CarrierWaypointBase<DBObjectId>[] = [];
            for (let i = 1; i < revPath.length; i++) {
                const isLast = i === revPath.length - 1;
                waypoints.push({
                    source: stars[revPath[i - 1]]._id,
                    destination: stars[revPath[i]]._id,
                    action: isLast ? "dropAll" : "nothing",
                    actionShips: 0,
                    delayTicks: 0,
                });
            }

            try {
                await this.container.saveWaypointsService.saveWaypointsForCarrier(
                    game,
                    player,
                    carrier,
                    waypoints,
                    false,
                    false,
                );
                committedTargets.set(
                    bestDst,
                    (committedTargets.get(bestDst) ?? 0) + (carrier.ships ?? 0),
                );
            } catch (e: any) {
                if (!(e instanceof ValidationError)) throw e;
            }
        }
    }

    // Routes surplus ships from interior stars along shortest tick-cost paths
    // (using Warp Gates & Wormholes) toward frontier stars that are below their
    // `garrisonTarget` or staging for enemy fronts, while strictly protecting
    // cycle upgrade cash (`totalEconomy * 5`) and reusing returning ferries.
    private async _executeLogistics(
        game: Game,
        player: Player,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        lockedShips: Float32Array,
        garrisonTarget: Float32Array,
        hostileBorder: Uint8Array,
        nearbyEnemyShipsAt: Float32Array,
        committedTargets: Map<number, number>,
        activeLogisticsRoutes: Set<string>,
        busyLogisticsStars: Set<number>,
        ownGraph: {
            ticks: Float32Array;
            nextHop: Int16Array;
            prev?: Int16Array;
        },
        distMatrix: Float64Array,
        hsDist: number,
        enemyRangeByPid: Map<string, number>,
        decision: AdmiralDecision,
        idleCarriersAt: Map<number, Carrier[]>,
        ownCarrierCount: number,
        logisticsCreditReserve: number,
    ): Promise<number> {
        const stars = game.galaxy.stars;
        const S = stars.length;
        const pid = player._id.toString();

        // Compute distance from every own star to the nearest enemy star so
        // front-facing perimeter stars ("advance hubs" with no own neighbor
        // closer to an enemy) stage ships forward even before range contact.
        const minEnemyDist = new Float32Array(S).fill(Infinity);
        let anyEnemy = false;
        for (const u of ownStarIndices) {
            for (let t = 0; t < S; t++) {
                if (!this._isEnemy(game, player, stars[t].ownedByPlayerId))
                    continue;
                anyEnemy = true;
                const d = distMatrix[u * S + t];
                if (d < minEnemyDist[u]) minEnemyDist[u] = d;
            }
        }

        const isFrontSink = new Uint8Array(S);
        const demand = new Float32Array(S);
        for (const u of ownStarIndices) {
            if (doomedStars.has(u)) continue;
            const current =
                Math.floor(stars[u].shipsActual ?? stars[u].ships ?? 0) +
                (committedTargets.get(u) ?? 0);
            let want = garrisonTarget[u];

            if (hostileBorder[u] || minEnemyDist[u] <= hsDist) {
                isFrontSink[u] = 1;
                let maxDesire = 0;
                let strikeShips = nearbyEnemyShipsAt[u];
                for (let t = 0; t < S; t++) {
                    const eOwner = stars[t].ownedByPlayerId;
                    if (!this._isEnemy(game, player, eOwner)) continue;
                    const eRange = enemyRangeByPid.get(eOwner!.toString()) ?? 0;
                    const reach = Math.max(hsDist, eRange);
                    if (distMatrix[u * S + t] <= reach) {
                        const d = decision.attackDesire?.[t] ?? 1.0;
                        if (d > maxDesire) maxDesire = d;
                        if (distMatrix[u * S + t] > eRange) {
                            strikeShips += stars[t].ships ?? 0;
                        }
                    }
                }
                want = Math.max(want, 20 + strikeShips * 0.65 + 25 * maxDesire);
            } else if (anyEnemy && Number.isFinite(minEnemyDist[u])) {
                // Advance perimeter hub: no 1-hop safe own neighbor sits closer to the enemy.
                let hasCloserOwnNeighbor = false;
                for (const v of ownStarIndices) {
                    if (v === u || doomedStars.has(v)) continue;
                    if (
                        distMatrix[u * S + v] <= hsDist &&
                        minEnemyDist[v] < minEnemyDist[u] - 0.5
                    ) {
                        hasCloserOwnNeighbor = true;
                        break;
                    }
                }
                if (!hasCloserOwnNeighbor) {
                    isFrontSink[u] = 1;
                    want = Math.max(want, 40);
                }
            }
            demand[u] = Math.max(0, want - current);
        }

        const sinks = ownStarIndices.filter(
            (u) => !doomedStars.has(u) && demand[u] >= 5,
        );
        if (!sinks.length) return ownCarrierCount;

        // Sources: safe interior own stars (not front sinks) with surplus.
        const sources: { src: number; surplus: number; hasIdle: boolean }[] =
            [];
        for (const u of ownStarIndices) {
            if (doomedStars.has(u) || demand[u] > 0 || isFrontSink[u]) continue;
            const reserve = Math.max(lockedShips[u], garrisonTarget[u]);
            const surplus = this._availableShipsAt(
                stars[u],
                idleCarriersAt.get(u),
                reserve,
            );
            const hasIdle = (idleCarriersAt.get(u)?.length ?? 0) > 0;
            if (!hasIdle) {
                if (busyLogisticsStars.has(u)) continue;
                const prodCycle = this._starShipsPerCycle(game, stars[u]);
                const minBuyStockpile = Math.max(8, Math.ceil(prodCycle * 0.7));
                if (surplus < minBuyStockpile) continue;
            } else if (surplus < 4) {
                continue;
            }
            sources.push({ src: u, surplus, hasIdle });
        }
        sources.sort((a, b) => b.surplus - a.surplus);

        const canSweepStar = (m: number) =>
            stars[m].ownedByPlayerId?.toString() === pid &&
            !isFrontSink[m] &&
            !doomedStars.has(m) &&
            lockedShips[m] <= 0 &&
            garrisonTarget[m] <= 0 &&
            demand[m] <= 0;

        for (const { src, surplus, hasIdle } of sources) {
            if (!hasIdle && busyLogisticsStars.has(src)) continue;

            let bestSink = -1;
            let bestScore = 0;
            for (const dst of sinks) {
                if (dst === src || demand[dst] < 2) continue;
                const eta = ownGraph.ticks[src * S + dst];
                if (!Number.isFinite(eta) || eta <= 0) continue;
                const score = demand[dst] / (eta * eta);
                if (score > bestScore) {
                    bestScore = score;
                    bestSink = dst;
                }
            }
            if (bestSink < 0) continue;

            const hop = ownGraph.nextHop[src * S + bestSink];
            if (hop < 0 || activeLogisticsRoutes.has(`${src}->${hop}`))
                continue;

            const { waypoints, sweptIndices } = this._buildLogisticsWaypoints(
                game,
                src,
                bestSink,
                ownGraph.nextHop,
                canSweepStar,
                ownGraph.prev,
            );
            if (!waypoints.length) continue;

            const res = await this._launchShips(
                game,
                player,
                src,
                surplus,
                waypoints,
                idleCarriersAt,
                ownCarrierCount,
                logisticsCreditReserve,
            );
            if (res.launched) {
                ownCarrierCount = res.ownCarrierCount;
                demand[bestSink] = Math.max(
                    0,
                    demand[bestSink] - res.shipsSent,
                );
                activeLogisticsRoutes.add(`${src}->${hop}`);
                activeLogisticsRoutes.add(`${hop}->${src}`);
                busyLogisticsStars.add(src);
                for (const m of sweptIndices) {
                    busyLogisticsStars.add(m);
                }
                if (
                    this.cfg.smugglerFerryMinShips > 0 &&
                    res.carrier &&
                    res.carrier.specialistId == null &&
                    decision.autoCarrierSpecialist !== false &&
                    res.shipsSent >= this.cfg.smugglerFerryMinShips &&
                    ownGraph.ticks[src * S + bestSink] >=
                        this.cfg.smugglerFerryMinEta &&
                    this._canAffordCarrierSpecialist(
                        game,
                        player,
                        SPEC_SMUGGLER,
                    )
                ) {
                    const reducedHsDist =
                        this.container.distanceService.getHyperspaceDistance(
                            game,
                            Math.max(
                                1,
                                (player.research.hyperspace.level ?? 1) - 1,
                            ),
                        );
                    let allHopsWithinReduced = true;
                    for (const wp of waypoints) {
                        const a = stars.findIndex(
                            (s) => s._id.toString() === wp.source.toString(),
                        );
                        const b = stars.findIndex(
                            (s) =>
                                s._id.toString() === wp.destination.toString(),
                        );
                        if (
                            a < 0 ||
                            b < 0 ||
                            distMatrix[a * S + b] > reducedHsDist
                        ) {
                            allHopsWithinReduced = false;
                            break;
                        }
                    }
                    if (allHopsWithinReduced) {
                        try {
                            await this.container.specialistHireService.hireCarrierSpecialist(
                                game,
                                player,
                                res.carrier._id,
                                SPEC_SMUGGLER,
                                this.container.statisticsService,
                            );
                        } catch (e: any) {
                            if (!(e instanceof ValidationError)) throw e;
                        }
                    }
                }
            }
        }

        return ownCarrierCount;
    }
}
