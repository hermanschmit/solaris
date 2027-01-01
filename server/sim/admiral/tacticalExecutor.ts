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
import { VISIBLE, VISIBLE_NO_SHIPS } from "../beliefData";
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

    // Tactical scenario strategy switches & scale-invariant relative thresholds
    // S1: Generalized defensive specialist hiring (star + orbiting carrier, cheapest winning tier)
    defensiveSpecialistTriage: boolean;
    // S1 threshold: min share of empire ships or infra to trigger defensive specialist triage (>=1.0 disables)
    defensiveSpecMinEmpireShare: number;
    // S2: Explorer (+3 HS, 1.5x speed) emergency defensive rush + drop & escape/scuttle
    explorerDefensiveRush: boolean;
    // S2 threshold: min share of empire ships (attackers) or infra to spend 3 tokens on Explorer rush (>=1.0 disables)
    explorerRushMinEmpireShare: number;
    // S3: Strip & evacuate/scuttle orbiting negative-weapons carriers before combat
    evacuateDebuffCarriers: boolean;
    // S3 scuttle threshold: min share of empire ships on star to scuttle a trapped debuff carrier (>=1.0 never scuttles)
    scuttleDebuffMinEmpireShare: number;
    // S4: Avoid head-on carrier-to-carrier intercept when evacuating doomed stars
    evacuateAvoidC2c: boolean;
    // S5: Evaluate staggered multi-wave inbound attacks sequentially (reinforce between waves)
    multiWaveDefense: boolean;
    // S6: Build emergency Warp Gate on threatened high-value star when a 3x helper can save it
    emergencyWarpGateDefense: boolean;
    // S6 budget ratio: max wgCost / estimated star infra replacement value (<=0 disables)
    emergencyWarpGateMaxCostRatio: number;
    // S7: Destroy Warp Gate (free) and hire Demolition Controller on doomed high-infra stars
    scorchedEarthDoomedStar: boolean;
    // S7 Demolition Controller threshold: min share of empire infra on doomed star to spend 3 tokens (>=1.0 disables)
    demolitionControllerMinEmpireShare: number;
    // S8: Account for evident enemy reinforcements (abort doomed strikes, overwhelm, or dual-feint)
    offenseReinforcementAware: boolean;
    // S8 reserve weight: fraction of visible enemy reserves counted in offense sizing (0.0 disables, 1.0 full)
    offenseEnemyReserveWeight: number;
    // S9: Exact defender bonus sizing (computeStar / Asteroid + spec) & cautious hidden-garrison floor
    exactCombatAndFogSizing: boolean;
    // S9 hidden garrison multiplier on mean visible enemy star ships (0.0 treats hidden ships=null as 0)
    hiddenGarrisonEnemyMeanMult: number;
    // S10a: Fraction of explicit garrisonTarget preserved on border stars during invasions (legacy 0.5, strict 1.0)
    invasionKeepGarrisonFrac: number;
    // S10b: Skip targets where enemyNearestIndDist / ownNearestIndDist < cutoff (0 = disabled, PR #92 = 0.5)
    holdExposureCutoff: number;
    // S10c: Hedge contested neutral claim chains above visible enemy claimer ships (PR #90)
    contestedClaimHedge: boolean;
    // S10c hedge multiplier on visible racing enemy claim carrier ships (0.0 disables)
    contestedClaimHedgeMult: number;
    // S11: Suppress upgrades on dying War Machine stars & forecast War Machine death in defense triage
    warMachineLifecycle: boolean;
    // S11 upgrade-freeze horizon in production cycles before War Machine death (0.0 never freezes)
    warMachineFreezeCycles: number;
    // S12: Dispatch idle carriers in logistics to retrieve ships stranded on dead stars
    deadStarShipRetrieval: boolean;
    // S12 buy-carrier threshold: min share of empire ships stranded on a dead star before buying a carrier (>=1.0 idle only)
    deadStarBuyCarrierMinShare: number;
    // S13: Build emergency Industry on a threatened star when pre-combat ship production saves the star
    emergencyIndustryDefense: boolean;
    // S13 budget ratio: max totalIndustryCost / estimated star save value (<=0 disables)
    emergencyIndustryMaxCostRatio: number;
    // S14: Defer fork claim-carrier purchases to the fork star's capture tick (piggyback seed ships on trunk carrier)
    deferForkClaimCarriers: boolean;
    // S15: Carry unpaid Tick-19 Economy shortfall into next cycle's Tick-1 E/I/S split
    ecoDeficitCatchup: boolean;
    // S15 max fraction of next cycle's Tick-1 (Sci+Ind+WG) budget shifted into Economy catch-up (0.0 disables)
    ecoDeficitMaxShiftFrac: number;
    // S16: Abort/bounce inbound reinforcements & ferries heading into doomed stars and avoid launching Wave-1 helpers when a later visible wave dooms the star
    abortDoomedReinforcements: boolean;
    // S17: Reuse nearby idle carriers in logistics and proactively stage stranded zero-industry idle carriers onto shipyards/fronts instead of buying new $25 carriers
    reuseIdleCarriers: boolean;
    // S17 max travel ticks to pull/reposition an idle carrier instead of buying a new carrier (0 disables)
    idleCarrierPullMaxTicks: number;
    // S18: Protect non-combat utility specialists (Pathfinder, Explorer, Smuggler, Scrambler, Stellar Bomb, etc.) from enemy combat selection, buy a plain carrier instead when sole orbiting carrier, and evacuate them off attacked stars before combat
    protectUtilitySpecialists: boolean;
    // S19a: Pre-takeover AFK seat blitz (zero reserves, tight margin, zero border guard vs untouched AFK humans)
    afkBlitzMeta: boolean;
    // S19b: Built-in AI seat blitz meta (BACKLOG #8 / New Kenor; off by default until Optuna-tuned)
    aiBlitzMeta: boolean;
    // S19b multiplier on S8 evident enemy reserves for built-in AI seats (0.0 ignores AI reserves, 1.0 treats like human)
    aiEnemyReserveScale: number;
    // S19b multiplier on effective offense attack margin against built-in AI seats (1.0 treats like human)
    aiAttackMarginScale: number;
    // S19b multiplier on border-guard hold contributed by built-in AI neighbor stars (0.0 holds nothing vs AI, 1.0 treats like human)
    aiBorderGuardScale: number;
    // S19b send 1-ship plain-carrier pinning probes to freeze adjacent AI reserve stars (ai.ts:1077) when striking a built-in AI star
    aiPinningProbes: boolean;
}

/**
 * Returns true if `opp` is controlled by Solaris's built-in AI (kicked/AFK
 * takeover or non-human slot). Uses Solaris's explicit `isAIControlled` view
 * field when present (live `/galaxy`), falling back to `!opp.userId` in
 * `SimEngine` so live human opponents (whose `userId` is stripped) are never
 * misclassified as AI.
 */
export function isAIControlledPlayer(opp: Player | undefined): boolean {
    if (!opp) return false;
    const explicit = (opp as any).isAIControlled;
    if (typeof explicit === "boolean") {
        return explicit || Boolean(opp.afk);
    }
    return Boolean(opp.defeated || opp.afk || !opp.userId);
}

/**
 * Detects a human seat that appears AFK *before* Solaris's AFK timeout hands
 * control to the built-in AI (BACKLOG #8 / New Kenor): past Cycle 1
 * (`tick >= prodTicks + 2`), the player is still not AI-controlled, has no
 * visible moving carriers, and their public scoreboard `E/I/S`, star count,
 * and carrier count remain stuck at initial values.
 */
export function isSuspectedAfkPlayer(
    game: Game,
    opp: Player | undefined,
): boolean {
    if (!opp || opp.defeated || isAIControlledPlayer(opp)) return false;
    const prodTicks = Math.max(
        1,
        game.settings?.galaxy?.productionTicks ?? 20,
    );
    const tick = Number(game.state?.tick ?? 0);
    if (tick < prodTicks + 2) return false;

    const pid = opp._id.toString();
    // Any visible in-flight carrier owned by `opp` proves they are active.
    for (const c of game.galaxy.carriers) {
        if (c.ownedByPlayerId?.toString() === pid && !c.orbiting) {
            return false;
        }
    }

    const startStars = Math.max(
        1,
        Number(game.settings?.player?.startingStars ?? 6),
    );
    const startEco = Number(
        game.settings?.player?.startingInfrastructure?.economy ?? 5,
    );
    const startInd = Number(
        game.settings?.player?.startingInfrastructure?.industry ?? 5,
    );
    const startSci = Number(
        game.settings?.player?.startingInfrastructure?.science ?? 1,
    );
    if (startEco + startInd + startSci <= 0) return false;

    // Prefer authoritative public scoreboard `opp.stats` (live `/galaxy`).
    const stats = (opp as any).stats;
    let totalStars: number;
    let totalEco: number;
    let totalInd: number;
    let totalSci: number;
    let totalCarriers: number;
    if (
        stats &&
        typeof stats.totalStars === "number" &&
        typeof stats.totalEconomy === "number" &&
        typeof stats.totalIndustry === "number" &&
        typeof stats.totalScience === "number" &&
        typeof stats.totalCarriers === "number"
    ) {
        totalStars = stats.totalStars;
        totalEco = stats.totalEconomy;
        totalInd = stats.totalIndustry;
        totalSci = stats.totalScience;
        totalCarriers = stats.totalCarriers;
    } else {
        // Never infer AFK from fogged placeholder stars in live shadow mode
        // or ultra-dark galaxies if public `stats` are unavailable.
        if (
            (game as any).__isLiveShadow ||
            game.settings?.specialGalaxy?.darkGalaxy === "extra"
        ) {
            return false;
        }
        totalStars = 0;
        totalEco = 0;
        totalInd = 0;
        totalSci = 0;
        for (const s of game.galaxy.stars) {
            if (s.ownedByPlayerId?.toString() !== pid) continue;
            totalStars++;
            totalEco += s.infrastructure?.economy ?? 0;
            totalInd += s.infrastructure?.industry ?? 0;
            totalSci += s.infrastructure?.science ?? 0;
        }
        totalCarriers = 0;
        for (const c of game.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() === pid) totalCarriers++;
        }
    }

    // Require star count within [startStars - 2, startStars] (still matches
    // after 1-2 undefended outer 0/0/0 stars are captured, but avoids flagging
    // near-eliminated late-game players or tiny synthetic test fixtures).
    const minStars = Math.max(2, startStars - 2);
    return (
        totalStars >= minStars &&
        totalStars <= startStars &&
        totalEco === startEco &&
        totalInd === startInd &&
        totalSci === startSci &&
        totalCarriers <= 1
    );
}

interface EmpireScaleMetrics {
    myTotalShips: number;
    myMeanStarShips: number;
    myShipsPerCycle: number;
    myTotalInfra: number;
    meanVisibleEnemyStarShips: number;
    ownStarCount: number;
}

const DEFAULT_EMPIRE_SCALE: EmpireScaleMetrics = {
    myTotalShips: 1,
    myMeanStarShips: 1,
    myShipsPerCycle: 0,
    myTotalInfra: 1,
    meanVisibleEnemyStarShips: 0,
    ownStarCount: 1,
};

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

    // Tactical scenario strategy switches & scale-invariant relative thresholds
    // (promoted from Optuna --tactical-only run + holdExposureCutoff=0.75 sweep;
    // +0.456 ± 0.099 vs v1 / +0.164 ± 0.101 vs Axis-1 baseline, +0.143 at 0.75).
    defensiveSpecialistTriage: true,
    defensiveSpecMinEmpireShare: 0.9022,
    explorerDefensiveRush: true,
    explorerRushMinEmpireShare: 0.8427,
    evacuateDebuffCarriers: true,
    scuttleDebuffMinEmpireShare: 0.2562,
    evacuateAvoidC2c: false,
    multiWaveDefense: true,
    emergencyWarpGateDefense: true,
    emergencyWarpGateMaxCostRatio: 0.4137,
    scorchedEarthDoomedStar: true,
    demolitionControllerMinEmpireShare: 0.441,
    offenseReinforcementAware: true,
    offenseEnemyReserveWeight: 0.6605,
    exactCombatAndFogSizing: true,
    hiddenGarrisonEnemyMeanMult: 0.3804,
    invasionKeepGarrisonFrac: 0.9516,
    holdExposureCutoff: 0.75,
    contestedClaimHedge: true,
    contestedClaimHedgeMult: 1.8169,
    warMachineLifecycle: true,
    warMachineFreezeCycles: 1.9849,
    deadStarShipRetrieval: true,
    deadStarBuyCarrierMinShare: 0.0971,
    emergencyIndustryDefense: true,
    emergencyIndustryMaxCostRatio: 1.0,
    deferForkClaimCarriers: true,
    ecoDeficitCatchup: true,
    ecoDeficitMaxShiftFrac: 0.75,
    abortDoomedReinforcements: true,
    reuseIdleCarriers: true,
    idleCarrierPullMaxTicks: 12,
    protectUtilitySpecialists: true,
    afkBlitzMeta: true,
    aiBlitzMeta: false,
    aiEnemyReserveScale: 0.25,
    aiAttackMarginScale: 0.72,
    aiBorderGuardScale: 0.35,
    aiPinningProbes: true,
};

/** Full-activation tactical scenario override used by synthetic unit scenario specs. */
export const ALL_TACTICAL_SCENARIOS_ON: Partial<TacticalExecutorConfig> = {
    defensiveSpecialistTriage: true,
    defensiveSpecMinEmpireShare: 0.02,
    explorerDefensiveRush: true,
    explorerRushMinEmpireShare: 0.03,
    evacuateDebuffCarriers: true,
    scuttleDebuffMinEmpireShare: 0.02,
    evacuateAvoidC2c: true,
    multiWaveDefense: true,
    emergencyWarpGateDefense: true,
    emergencyWarpGateMaxCostRatio: 0.8,
    scorchedEarthDoomedStar: true,
    demolitionControllerMinEmpireShare: 0.08,
    offenseReinforcementAware: true,
    offenseEnemyReserveWeight: 1.0,
    exactCombatAndFogSizing: true,
    hiddenGarrisonEnemyMeanMult: 1.5,
    invasionKeepGarrisonFrac: 1.0,
    holdExposureCutoff: 0.5,
    contestedClaimHedge: true,
    contestedClaimHedgeMult: 1.6,
    warMachineLifecycle: true,
    warMachineFreezeCycles: 1.0,
    deadStarShipRetrieval: true,
    deadStarBuyCarrierMinShare: 0.03,
    emergencyIndustryDefense: true,
    emergencyIndustryMaxCostRatio: 1.0,
    deferForkClaimCarriers: true,
    ecoDeficitCatchup: true,
    ecoDeficitMaxShiftFrac: 0.75,
    abortDoomedReinforcements: true,
    reuseIdleCarriers: true,
    idleCarrierPullMaxTicks: 12,
    protectUtilitySpecialists: true,
    afkBlitzMeta: true,
    aiBlitzMeta: true,
    aiEnemyReserveScale: 0.25,
    aiAttackMarginScale: 0.72,
    aiBorderGuardScale: 0.35,
    aiPinningProbes: true,
};

/** Exact legacy no-op values for all tactical scenario switches (bit-identical to pre-PR defaults). */
export const LEGACY_TACTICAL_SCENARIOS_OFF: Partial<TacticalExecutorConfig> = {
    defensiveSpecialistTriage: false,
    defensiveSpecMinEmpireShare: 1.0,
    explorerDefensiveRush: false,
    explorerRushMinEmpireShare: 1.0,
    evacuateDebuffCarriers: false,
    scuttleDebuffMinEmpireShare: 1.0,
    evacuateAvoidC2c: false,
    multiWaveDefense: false,
    emergencyWarpGateDefense: false,
    emergencyWarpGateMaxCostRatio: 0.0,
    scorchedEarthDoomedStar: false,
    demolitionControllerMinEmpireShare: 1.0,
    offenseReinforcementAware: false,
    offenseEnemyReserveWeight: 0.0,
    exactCombatAndFogSizing: false,
    hiddenGarrisonEnemyMeanMult: 0.0,
    invasionKeepGarrisonFrac: 0.5,
    holdExposureCutoff: 0,
    contestedClaimHedge: false,
    contestedClaimHedgeMult: 0.0,
    warMachineLifecycle: false,
    warMachineFreezeCycles: 0.0,
    deadStarShipRetrieval: false,
    deadStarBuyCarrierMinShare: 1.0,
    emergencyIndustryDefense: false,
    emergencyIndustryMaxCostRatio: 0.0,
    deferForkClaimCarriers: false,
    ecoDeficitCatchup: false,
    ecoDeficitMaxShiftFrac: 0.0,
    abortDoomedReinforcements: false,
    reuseIdleCarriers: false,
    idleCarrierPullMaxTicks: 0,
    protectUtilitySpecialists: false,
    afkBlitzMeta: false,
    aiBlitzMeta: false,
    aiEnemyReserveScale: 1.0,
    aiAttackMarginScale: 1.0,
    aiBorderGuardScale: 1.0,
    aiPinningProbes: false,
};

export interface TacticalOffenseTraceEntry {
    starIndex: number;
    starId: string;
    starName: string;
    ownerId: string | null;
    isNebula: boolean;
    visibility: number | null;
    starShipsInShadow: number | null;
    believedShips: number | null;
    believedIndustry: number | null;
    attackDesire: number;
    effMargin: number;
    score: number;
    minEta: number | null;
    tSync: number | null;
    baseRequired: number;
    reqBase: number | null;
    extraEnemyReserves: number;
    reserveBreakdown: {
        starIndex: number;
        starName: string;
        isNebula: boolean;
        visibility: number | null;
        ships: number;
    }[];
    req: number | null;
    cumAvailSurplus: number;
    launchers: {
        starIndex: number;
        starName: string;
        eta: number;
        surplus: number;
        guard: number;
    }[];
    outcome:
        | "launched"
        | "launched_rear"
        | "launched_feint"
        | "deferred_schedule"
        | "deferred_feint"
        | "skipped_insufficient_surplus"
        | "skipped_no_surplus"
        | "skipped_out_of_range"
        | "skipped_already_committed";
    sentShips?: number;
    usedSiegeBreaker?: boolean;
}

export interface TacticalDefenseTraceEntry {
    starIndex: number;
    garrisonTarget: number;
    lockedShips: number;
    hostileBorder: boolean;
    isDoomed: boolean;
}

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
    /** Persisted Economy cash hold from `isFirstTick` of the current cycle (for stateless live ticks). */
    cycleEcoHoldCredits?: number;
    /** Fired after cycle credit evaluation with the updated `cycleEcoHold` to persist across ticks. */
    onCycleEcoHoldChange?: (credits: number) => void;
    /** Persisted unpaid Economy shortfall carried from the previous cycle's Tick-19 spend. */
    cycleEcoDeficitCredits?: number;
    /** Fired when the cross-cycle Economy deficit is updated on Tick 1 or Tick 19. */
    onCycleEcoDeficitChange?: (credits: number) => void;
    onAlert?: (alert: TacticalAlertEvent) => void;
    onOffenseTrace?: (entry: TacticalOffenseTraceEntry) => void;
    onDefenseTrace?: (entry: TacticalDefenseTraceEntry) => void;
}

export class TacticalExecutor {
    container: DependencyContainer;

    // Cached static pairwise Euclidean distances per game (non-orbital).
    private distCache = new WeakMap<Game, Float64Array>();
    // Policy-controlled credits held across the cycle for `isLastTick` Economy
    // compounding (replacing AIService's rigid `totalEconomy * 5` rule).
    private cycleEcoHold = new WeakMap<Player, number>();
    // Unpaid Economy shortfall carried from a prior cycle's Tick-19 spend so the
    // next cycle shifts part of its Tick-1 (Sci/Ind/WG) budget back into Economy.
    private cycleEcoDeficit = new WeakMap<Player, number>();
    // Tracks the cycle index on which `isFirstTick` spending already ran so
    // executing at Tick 0 (`preStartOrders` / live pre-start window) does not
    // double-spend Cycle-0 Science/Industry/WarpGate budgets again at Tick 1.
    private firstTickSpentCycle = new WeakMap<Player, number>();
    private activeOptions?: TacticalExecutionOptions;
    private defaultCfg: TacticalExecutorConfig =
        DEFAULT_TACTICAL_EXECUTOR_CONFIG;
    private cfg: TacticalExecutorConfig = DEFAULT_TACTICAL_EXECUTOR_CONFIG;
    private activeBlockedEdges?: Set<string>;
    private activeContestedStars?: Set<number>;
    private activeEmpireScale: EmpireScaleMetrics = DEFAULT_EMPIRE_SCALE;

    constructor(
        container: DependencyContainer,
        config?: Partial<TacticalExecutorConfig>,
    ) {
        this.container = container;
        if (config) {
            this.setConfig(config);
        }
    }

    setConfig(config: Partial<TacticalExecutorConfig>) {
        this.defaultCfg = {
            ...DEFAULT_TACTICAL_EXECUTOR_CONFIG,
            ...config,
        };
        this.cfg = this.defaultCfg;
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
        avoidStars?: ReadonlySet<number>,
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
            if (avoidStars?.has(i)) continue;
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

    /**
     * Re-evaluates queued waypoints on all unpinned own carriers whenever star
     * ownership or diplomatic status changes:
     * - Truncates future hops into stars that flipped to an enemy garrison the
     *   combined friendly force heading to that star cannot defeat (e.g. a lost
     *   frontier ferry stop like Alkonost -> Arietis, a stolen neutral star in
     *   an expansion claim chain, or an ally-turned-enemy transit stop).
     * - Truncates future hops into stars owned by `ALLIED` / `PROTECTED` players
     *   (outside valid allied transit hops) or contested neutrals when diplomacy
     *   forbids them.
     * - Respects Solaris's mid-flight lock on `waypoints[0]`: when a carrier is
     *   in transit (`!c.orbiting`), `waypoints[0]` is never altered, and only
     *   `waypoints[1..]` / `waypointsLooped` are pruned.
     */
    private _pruneStaleCarrierWaypoints(
        game: Game,
        player: Player,
        pid: string,
        stars: Star[],
        starIndexById: Map<string, number>,
        decision: AdmiralDecision,
        believedIndustry?: (starIndex: number) => number | undefined,
        starVisibility?: Uint8Array | null,
    ): void {
        const dip = this.activeOptions?.diplomacy;

        // Precompute total own ships committed to each star across all own
        // carriers so synchronized multi-carrier assaults are not misclassified
        // as underpowered solo strikes.
        const committedOwnByStar = new Map<number, number>();
        for (const c of game.galaxy.carriers) {
            if (
                c.ownedByPlayerId?.toString() !== pid ||
                c.isGift ||
                c.isScuttled ||
                !c.waypoints?.length
            ) {
                continue;
            }
            const seen = new Set<number>();
            const cShips = c.ships ?? 0;
            for (const wp of c.waypoints) {
                const dIdx = starIndexById.get(wp.destination.toString());
                if (dIdx !== undefined && !seen.has(dIdx)) {
                    seen.add(dIdx);
                    committedOwnByStar.set(
                        dIdx,
                        (committedOwnByStar.get(dIdx) ?? 0) + cShips,
                    );
                }
            }
        }

        const isForbiddenDestRaw = (starIdx: number): boolean => {
            if (!dip) return false;
            const s = stars[starIdx];
            const owner = s.ownedByPlayerId?.toString() ?? null;
            if (!owner) {
                return Boolean(this.activeContestedStars?.has(starIdx));
            }
            if (owner === pid) return false;
            return dip.isProtected(owner) || dip.isAllied(owner);
        };

        const isForbiddenDiplomaticHop = (
            starIdx: number,
            waypoints: any[],
            hopIdx: number,
        ): boolean => {
            if (!dip) return false;
            const s = stars[starIdx];
            const owner = s.ownedByPlayerId?.toString() ?? null;
            if (!owner) {
                return Boolean(this.activeContestedStars?.has(starIdx));
            }
            if (owner === pid) return false;
            if (dip.isProtected(owner)) return true;
            if (dip.isAllied(owner)) {
                if (
                    hopIdx < waypoints.length - 1 &&
                    (waypoints[hopIdx]?.action ?? "nothing") === "nothing"
                ) {
                    const lastIdx = starIndexById.get(
                        waypoints[waypoints.length - 1].destination.toString(),
                    );
                    if (lastIdx !== undefined && !isForbiddenDestRaw(lastIdx)) {
                        return false;
                    }
                }
                return true;
            }
            return false;
        };

        for (const c of game.galaxy.carriers) {
            if (
                c.ownedByPlayerId?.toString() !== pid ||
                c.isGift ||
                c.isScuttled ||
                !c.waypoints?.length ||
                this._isCarrierPinned(c)
            ) {
                continue;
            }

            let extraAttackerWep = 0;
            if (c.specialistId != null) {
                const spec =
                    this.container.specialistService.getByIdCarrier(
                        c.specialistId,
                    );
                extraAttackerWep = spec?.modifiers?.local?.weapons ?? 0;
            }

            let badHop = -1;
            for (let k = 0; k < c.waypoints.length; k++) {
                const wp = c.waypoints[k];
                const dIdx = starIndexById.get(wp.destination.toString());
                if (dIdx === undefined) continue;

                if (isForbiddenDiplomaticHop(dIdx, c.waypoints, k)) {
                    badHop = k;
                    break;
                }

                const dStar = stars[dIdx];
                const dOwner = dStar.ownedByPlayerId?.toString() ?? null;
                if (
                    dOwner &&
                    dOwner !== pid &&
                    this._isEnemy(game, player, dStar.ownedByPlayerId)
                ) {
                    const isVisible =
                        starVisibility == null ||
                        starVisibility[dIdx] === VISIBLE;
                    const belShips = decision.beliefs?.ships?.[dIdx] ?? null;
                    const knownShips = dStar.shipsActual ?? dStar.ships;
                    const hasGarrisonInfo =
                        (isVisible && knownShips != null) ||
                        belShips != null ||
                        (this.cfg.exactCombatAndFogSizing &&
                            this.cfg.hiddenGarrisonEnemyMeanMult > 0);
                    if (!hasGarrisonInfo) continue;

                    const req = this._requiredShipsForTarget(
                        game,
                        player,
                        dStar,
                        dIdx,
                        0,
                        1.0,
                        believedIndustry,
                        extraAttackerWep,
                        0,
                        belShips,
                    );
                    const committed =
                        committedOwnByStar.get(dIdx) ?? c.ships ?? 0;
                    if (req > 0 && committed < req) {
                        badHop = k;
                        break;
                    }
                }
            }

            if (badHop < 0) continue;

            if (c.orbiting != null) {
                c.waypoints = c.waypoints.slice(0, badHop);
                c.waypointsLooped = false;
            } else if (badHop === 0) {
                if (c.waypoints.length > 1 || c.waypointsLooped) {
                    c.waypoints = [c.waypoints[0]];
                    c.waypointsLooped = false;
                }
            } else {
                c.waypoints = c.waypoints.slice(0, badHop);
                c.waypointsLooped = false;
            }
        }
    }

    /**
     * S16: Post-triage abort & bounce-out for own carriers heading into `doomedStars`.
     * - Orbiting carriers whose first hop targets a doomed star cancel completely
     *   (and re-enter `idleCarriersAt` with ships pooled back onto the star).
     * - Multi-hop carriers (orbiting or in transit) with a subsequent hop (`badHop >= 1`)
     *   targeting a doomed star truncate before that hop (`action: "dropAll"` at the
     *   last safe intermediate stop-off, `waypointsLooped = false`).
     * - In-transit carriers already on their final leg (`badHop === 0`) directly into a
     *   doomed star `D` whose `leg0Eta < fatalTick` (landing BEFORE the fatal wave)
     *   switch `waypoints[0].action` to `"collectAll"` (or `"nothing"` under stand-and-bleed)
     *   and append a bounce-out leg `D -> safeNeighbor` (`"dropAll"`), respecting Solaris's
     *   mid-flight lock on `waypoints[0].source/destination/delayTicks`.
     * - In-transit carriers already locked on `badHop === 0` with `leg0Eta >= fatalTick`
     *   cannot legally divert in Solaris; strip any subsequent hops and loop flag.
     */
    private _abortDoomedStarCarriers(
        game: Game,
        player: Player,
        pid: string,
        stars: Star[],
        starIndexById: Map<string, number>,
        ownStarIndices: number[],
        doomedStars: ReadonlySet<number>,
        doomedFatalTick: ReadonlyMap<number, number>,
        doomedStandAndBleed: ReadonlySet<number>,
        distMatrix: Float64Array,
        idleCarriersAt: Map<number, Carrier[]>,
        committedTargets: Map<number, number>,
        committedArrivals: Map<number, { eta: number; ships: number }[]>,
    ): void {
        if (doomedStars.size === 0) return;
        const S = stars.length;
        const sds = this.container.starDataService;

        for (const c of game.galaxy.carriers) {
            if (
                c.ownedByPlayerId?.toString() !== pid ||
                c.isGift ||
                c.isScuttled ||
                !c.waypoints?.length ||
                this._isCarrierPinned(c)
            ) {
                continue;
            }

            let badHop = -1;
            let doomedDestIdx = -1;
            for (let k = 0; k < c.waypoints.length; k++) {
                const dIdx = starIndexById.get(
                    c.waypoints[k].destination.toString(),
                );
                if (dIdx !== undefined && doomedStars.has(dIdx)) {
                    badHop = k;
                    doomedDestIdx = dIdx;
                    break;
                }
            }
            if (badHop < 0 || doomedDestIdx < 0) continue;

            const cShips = c.ships ?? 0;

            if (c.orbiting != null) {
                if (badHop === 0) {
                    const prevDest = starIndexById.get(
                        c.waypoints[0].destination.toString(),
                    );
                    c.waypoints = [];
                    c.waypointsLooped = false;
                    if (prevDest !== undefined) {
                        committedTargets.set(
                            prevDest,
                            Math.max(
                                0,
                                (committedTargets.get(prevDest) ?? 0) - cShips,
                            ),
                        );
                        committedArrivals.delete(prevDest);
                    }
                    const orbIdx = starIndexById.get(c.orbiting.toString());
                    if (
                        orbIdx !== undefined &&
                        stars[orbIdx].ownedByPlayerId?.toString() === pid
                    ) {
                        if ((c.ships ?? 0) > 1) {
                            const add = c.ships! - 1;
                            c.ships = 1;
                            stars[orbIdx].shipsActual =
                                (stars[orbIdx].shipsActual ??
                                    stars[orbIdx].ships ??
                                    0) + add;
                            stars[orbIdx].ships = Math.floor(
                                stars[orbIdx].shipsActual!,
                            );
                        }
                        let list = idleCarriersAt.get(orbIdx);
                        if (!list) {
                            list = [];
                            idleCarriersAt.set(orbIdx, list);
                        }
                        if (!list.includes(c)) list.push(c);
                    }
                } else {
                    c.waypoints = c.waypoints.slice(0, badHop);
                    c.waypointsLooped = false;
                    c.waypoints[badHop - 1].action = "dropAll";
                    c.waypoints[badHop - 1].actionShips = 0;
                    committedTargets.set(
                        doomedDestIdx,
                        Math.max(
                            0,
                            (committedTargets.get(doomedDestIdx) ?? 0) - cShips,
                        ),
                    );
                }
                continue;
            }

            // Carrier is in transit (`c.orbiting == null`): `waypoints[0]` course is locked.
            if (badHop >= 1) {
                c.waypoints = c.waypoints.slice(0, badHop);
                c.waypointsLooped = false;
                c.waypoints[badHop - 1].action = "dropAll";
                c.waypoints[badHop - 1].actionShips = 0;
                committedTargets.set(
                    doomedDestIdx,
                    Math.max(
                        0,
                        (committedTargets.get(doomedDestIdx) ?? 0) - cShips,
                    ),
                );
                continue;
            }

            // `badHop === 0` in transit directly into doomed star `doomedDestIdx`.
            const w0 = c.waypoints[0];
            const leg0Eta =
                this.container.waypointService.calculateWaypointTicksEta(
                    game,
                    c,
                    w0,
                ) || 1;
            const fatalTick = doomedFatalTick.get(doomedDestIdx) ?? 1;

            if (leg0Eta < fatalTick) {
                // Carrier arrives BEFORE the fatal wave: check if it already has a valid
                // non-dropping bounce-out waypoint to a safe own star.
                if (
                    c.waypoints.length === 2 &&
                    !c.waypointsLooped &&
                    w0.action !== "dropAll" &&
                    w0.action !== "drop"
                ) {
                    const hop1Idx = starIndexById.get(
                        c.waypoints[1].destination.toString(),
                    );
                    if (
                        hop1Idx !== undefined &&
                        !doomedStars.has(hop1Idx) &&
                        stars[hop1Idx].ownedByPlayerId?.toString() === pid
                    ) {
                        continue;
                    }
                }

                // Pick best safe reachable own neighbor from `doomedDestIdx`.
                let carrierHsLevel = player.research.hyperspace.level ?? 1;
                if (c.specialistId != null) {
                    const spec =
                        this.container.specialistService.getByIdCarrier(
                            c.specialistId,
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

                let bestSafe = -1;
                let bestScore = Infinity;
                for (const u of ownStarIndices) {
                    if (u === doomedDestIdx || doomedStars.has(u)) continue;
                    const inRange =
                        distMatrix[doomedDestIdx * S + u] <= carrierHsDist ||
                        sds.isStarPairWormHole(stars[doomedDestIdx], stars[u]);
                    if (!inRange) continue;
                    if (
                        this.cfg.evacuateAvoidC2c &&
                        this.activeBlockedEdges?.has(`${doomedDestIdx}->${u}`)
                    ) {
                        continue;
                    }
                    const etaOut = this._hopTicks(
                        game,
                        player,
                        distMatrix,
                        S,
                        doomedDestIdx,
                        u,
                    );
                    const score =
                        etaOut - (stars[u].warpGate ? 1.5 : 0);
                    if (score < bestScore) {
                        bestScore = score;
                        bestSafe = u;
                    }
                }

                if (bestSafe >= 0) {
                    const standBleed = doomedStandAndBleed.has(doomedDestIdx);
                    w0.action = standBleed ? "nothing" : "collectAll";
                    w0.actionShips = 0;
                    const bounceWp = {
                        _id: new mongoose.Types.ObjectId(),
                        source: stars[doomedDestIdx]._id,
                        destination: stars[bestSafe]._id,
                        action: "dropAll" as const,
                        actionShips: 0,
                        delayTicks: 0,
                    };
                    c.waypoints = [w0, bounceWp as any];
                    c.waypointsLooped = false;
                    committedTargets.set(
                        doomedDestIdx,
                        Math.max(
                            0,
                            (committedTargets.get(doomedDestIdx) ?? 0) - cShips,
                        ),
                    );
                    committedTargets.set(
                        bestSafe,
                        (committedTargets.get(bestSafe) ?? 0) + cShips,
                    );
                } else if (c.waypoints.length > 1 || c.waypointsLooped) {
                    c.waypoints = [w0];
                    c.waypointsLooped = false;
                }
            } else {
                // `leg0Eta >= fatalTick`: course locked on final leg into combat/capture.
                if (c.waypoints.length > 1 || c.waypointsLooped) {
                    c.waypoints = [w0];
                    c.waypointsLooped = false;
                }
                w0.action = "nothing";
                w0.actionShips = 0;
            }
        }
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
        const prevScale = this.activeEmpireScale;
        this.activeOptions = options;
        this.cfg = options?.executorConfig
            ? {
                  ...this.defaultCfg,
                  ...options.executorConfig,
              }
            : this.defaultCfg;

        try {
            const pid = player._id.toString();
            const stars = game.galaxy.stars;
            const S = stars.length;
            const starIndexById = new Map<string, number>();
            const ownStarIndices: number[] = [];
            let myTotalShips = 0;
            let myShipsPerCycle = 0;
            let myTotalInfra = 0;
            let visEnemyShips = 0;
            let visEnemyCount = 0;

            for (let i = 0; i < S; i++) {
                const s = stars[i];
                starIndexById.set(s._id.toString(), i);
                if (s.ownedByPlayerId?.toString() === pid) {
                    ownStarIndices.push(i);
                    myTotalShips += Math.floor(s.shipsActual ?? s.ships ?? 0);
                    myShipsPerCycle += this._starShipsPerCycle(game, s);
                    myTotalInfra +=
                        (s.infrastructure?.economy ?? 0) +
                        (s.infrastructure?.industry ?? 0) +
                        (s.infrastructure?.science ?? 0);
                } else if (
                    s.ownedByPlayerId &&
                    this._isEnemy(game, player, s.ownedByPlayerId) &&
                    (starVisibility == null || starVisibility[i] === VISIBLE) &&
                    (s.shipsActual != null || s.ships != null)
                ) {
                    visEnemyShips += Math.floor(s.shipsActual ?? s.ships ?? 0);
                    visEnemyCount++;
                }
            }
            if (!ownStarIndices.length) return;
            for (const c of game.galaxy.carriers) {
                if (
                    c.ownedByPlayerId?.toString() === pid &&
                    !c.isGift &&
                    !c.isScuttled
                ) {
                    myTotalShips += c.ships ?? 0;
                }
            }
            this.activeEmpireScale = {
                myTotalShips: Math.max(1, myTotalShips),
                myMeanStarShips:
                    Math.max(1, myTotalShips) /
                    Math.max(1, ownStarIndices.length),
                myShipsPerCycle,
                myTotalInfra: Math.max(1, myTotalInfra),
                meanVisibleEnemyStarShips:
                    visEnemyCount > 0 ? visEnemyShips / visEnemyCount : 0,
                ownStarCount: ownStarIndices.length,
            };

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
            const cycleIndex = Math.floor(
                game.state.tick / Math.max(1, prodTicks),
            );
            const ticksToPayout =
                cycleRem === 0 ? prodTicks : prodTicks - cycleRem;
            const alreadySpentCycle0AtTick0 =
                turnJumps === 1 &&
                game.state.tick <= 1 &&
                (this.firstTickSpentCycle.get(player) === 0 ||
                    options?.cycleEcoHoldCredits != null);
            const isFirstTick =
                turnJumps > 1
                    ? cycleRem < turnJumps
                    : (game.state.tick === 0 || cycleRem === 1) &&
                      !alreadySpentCycle0AtTick0;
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

            // 0. Prune stale multi-hop carrier waypoints whenever star ownership
            //    or diplomatic status changed (lost frontier ferry stops, stolen
            //    expansion-chain neutrals, or diplomatic flips).
            this._pruneStaleCarrierWaypoints(
                game,
                player,
                pid,
                stars,
                starIndexById,
                decision,
                believedIndustry,
                starVisibility,
            );

            // 1. Pool ships on idle orbiting own carriers back onto their stars so
            //    garrison/attack/defense allocation sees one unified ship pool.
            //    Also track active outbound AND returning logistics ferries so
            //    interior stars wait for their returning ferry instead of spamming
            //    new $25 carriers every cycle.
            const idleCarriersAt = new Map<number, Carrier[]>();
            let ownCarrierCount = 0;
            const committedTargets = new Map<number, number>(); // starIdx -> own ships en route
            const committedArrivals = new Map<
                number,
                { eta: number; ships: number }[]
            >();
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
                        const contributed =
                            w0.action === "dropAll" && c.waypoints.length >= 2
                                ? Math.max(0, cShips - 1)
                                : cShips;
                        committedTargets.set(
                            destIdx,
                            (committedTargets.get(destIdx) ?? 0) +
                                (this.cfg.explorerDefensiveRush &&
                                c.specialistId === SPEC_EXPLORER
                                    ? contributed
                                    : cShips),
                        );
                        if (this.cfg.multiWaveDefense) {
                            const eta =
                                this.container.waypointService.calculateWaypointTicksEta(
                                    game,
                                    c,
                                    w0,
                                ) || 1;
                            let arrList = committedArrivals.get(destIdx);
                            if (!arrList) {
                                arrList = [];
                                committedArrivals.set(destIdx, arrList);
                            }
                            arrList.push({ eta, ships: contributed });
                        }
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
            const doomedFatalTick = new Map<number, number>();
            const doomedStandAndBleed = new Set<number>();
            const lockedShips = new Float32Array(S);

            const incomingWaves = this._findIncomingAttacks(
                game,
                player,
                starIndexById,
            );
            const wavesByStar = new Map<number, IncomingWave[]>();
            if (this.cfg.abortDoomedReinforcements) {
                for (const w of incomingWaves) {
                    let list = wavesByStar.get(w.starIndex);
                    if (!list) {
                        list = [];
                        wavesByStar.set(w.starIndex, list);
                    }
                    list.push(w);
                }
            }
            const triageThreshold = decision.triageThreshold ?? 0.85;
            const priorWavesByStar = new Map<number, IncomingWave[]>();

            for (const wave of incomingWaves) {
                const defIdx = wave.starIndex;
                const defStar = wave.star;
                if (this.cfg.multiWaveDefense && doomedStars.has(defIdx)) {
                    continue;
                }

                // S3 / S18: Evacuate/scuttle orbiting negative-weapons carriers and
                // evacuate non-combat utility specialists off threatened stars before combat.
                if (
                    (this.cfg.evacuateDebuffCarriers ||
                        this.cfg.protectUtilitySpecialists) &&
                    wave.ticksUntil <= 3
                ) {
                    await this._evacuateDebuffCarriersAtStar(
                        game,
                        player,
                        defIdx,
                        wave,
                        ownStarIndices,
                        doomedStars,
                        distMatrix,
                        idleCarriersAt,
                    );
                }

                const priorWaves = priorWavesByStar.get(defIdx) ?? [];
                let neededExtra =
                    this.cfg.multiWaveDefense && priorWaves.length > 0
                        ? this._shipsNeededToHoldSequential(
                              game,
                              player,
                              defStar,
                              defIdx,
                              priorWaves,
                              wave,
                              committedArrivals.get(defIdx) ?? [],
                          )
                        : this._shipsNeededToHold(
                              game,
                              player,
                              defStar,
                              defIdx,
                              wave.ticksUntil,
                              wave.carriers,
                              this.cfg.multiWaveDefense
                                  ? (committedArrivals.get(defIdx) ?? [])
                                        .filter((a) => a.eta <= wave.ticksUntil)
                                        .reduce((s, a) => s + a.ships, 0)
                                  : (committedTargets.get(defIdx) ?? 0),
                          );

                if (neededExtra <= 0) {
                    lockedShips[defIdx] = Math.max(
                        lockedShips[defIdx],
                        defStar.ships ?? 0,
                    );
                    if (this.cfg.multiWaveDefense) {
                        priorWaves.push(wave);
                        priorWavesByStar.set(defIdx, priorWaves);
                    }
                    continue;
                }

                const defReserveFloor =
                    allowEmergencyDip && !emergencyDipUsed
                        ? scheduledOnlyCash
                        : protectedCash;

                const collectHelpers = () => {
                    const list: { src: number; eta: number; avail: number }[] =
                        [];
                    let reach = 0;
                    for (const u of ownStarIndices) {
                        if (u === defIdx || doomedStars.has(u)) continue;
                        const eta = ownGraph.ticks[u * S + defIdx];
                        if (eta <= wave.ticksUntil) {
                            const idleList = idleCarriersAt.get(u);
                            const free = this._availableShipsAt(
                                stars[u],
                                idleList,
                                lockedShips[u],
                            );
                            const hasSafeIdle =
                                this.cfg.protectUtilitySpecialists &&
                                eta >= wave.ticksUntil
                                    ? (idleList ?? []).some(
                                          (c) =>
                                              !this._isNegativeWeaponsCarrier(
                                                  game,
                                                  c,
                                              ),
                                      )
                                    : (idleList?.length ?? 0) > 0;
                            const canCarry =
                                hasSafeIdle ||
                                this._canBuildCarrier(
                                    game,
                                    player,
                                    stars[u],
                                    ownCarrierCount,
                                    defReserveFloor,
                                );
                            if (free > 1 && canCarry) {
                                list.push({ src: u, eta, avail: free });
                                reach += free;
                            }
                        }
                    }
                    return { list, reach };
                };

                let { list: helpers, reach: totalReachable } = collectHelpers();

                // S13: Emergency Industry build on threatened star when pre-combat ship
                // production can save the star (alone or combined with reachable helpers).
                if (
                    this.cfg.emergencyIndustryDefense &&
                    this.cfg.emergencyIndustryMaxCostRatio > 0 &&
                    totalReachable < neededExtra * triageThreshold
                ) {
                    const indNeeded = await this._tryEmergencyIndustryDefense(
                        game,
                        player,
                        defStar,
                        defIdx,
                        wave,
                        totalReachable,
                        this.cfg.multiWaveDefense
                            ? (committedArrivals.get(defIdx) ?? [])
                                  .filter((a) => a.eta <= wave.ticksUntil)
                                  .reduce((s, a) => s + a.ships, 0)
                            : (committedTargets.get(defIdx) ?? 0),
                        priorWaves,
                        committedArrivals.get(defIdx) ?? [],
                        defReserveFloor,
                        helpers,
                        idleCarriersAt,
                    );
                    if (indNeeded != null) {
                        neededExtra = indNeeded;
                        if (
                            allowEmergencyDip &&
                            !emergencyDipUsed &&
                            (player.credits ?? 0) < protectedCash
                        ) {
                            emergencyDipUsed = true;
                            options?.onAlert?.({
                                kind: "emergency_reserve_dip",
                                starIndex: defIdx,
                                starId: defStar._id.toString(),
                                starName: defStar.name,
                                ships: 0,
                                ticksUntil: wave.ticksUntil,
                                message: `Emergency Industry built at ${defStar.name} dipping into cash reserve to repel incoming attack.`,
                            });
                        }
                    }
                }

                // S6: Emergency Warp Gate on threatened high-value star when a 3x-speed
                // helper with an existing Warp Gate can then reach it in time.
                let builtEmergencyWg = false;
                if (
                    this.cfg.emergencyWarpGateDefense &&
                    this.cfg.emergencyWarpGateMaxCostRatio > 0 &&
                    totalReachable < neededExtra * triageThreshold
                ) {
                    builtEmergencyWg =
                        await this._tryEmergencyWarpGateDefense(
                            game,
                            player,
                            defStar,
                            defIdx,
                            wave,
                            neededExtra,
                            totalReachable,
                            ownStarIndices,
                            doomedStars,
                            distMatrix,
                            hsDist,
                            idleCarriersAt,
                            lockedShips,
                            ownCarrierCount,
                            defReserveFloor,
                        );
                    if (builtEmergencyWg) {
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
                        ({ list: helpers, reach: totalReachable } =
                            collectHelpers());
                    }
                }

                // S1: Generalized defensive specialist swing (star + orbiting carrier,
                // cheapest winning tier). Legacy mode only ran star specs when `options != null`.
                const s1Active =
                    this.cfg.defensiveSpecialistTriage &&
                    this.cfg.defensiveSpecMinEmpireShare < 1.0;
                if (
                    totalReachable < neededExtra * triageThreshold &&
                    (s1Active
                        ? options?.allowEmergencySpecialistDip !== false
                        : options != null &&
                          options.allowEmergencySpecialistDip !== false)
                ) {
                    const swungNeeded =
                        await this._tryDefensiveStarSpecialistSwing(
                            game,
                            player,
                            defStar,
                            defIdx,
                            wave,
                            this.cfg.multiWaveDefense
                                ? (committedArrivals.get(defIdx) ?? [])
                                      .filter((a) => a.eta <= wave.ticksUntil)
                                      .reduce((s, a) => s + a.ships, 0)
                                : (committedTargets.get(defIdx) ?? 0),
                            totalReachable,
                            decision.autoCarrierSpecialist !== false,
                            priorWaves,
                            committedArrivals.get(defIdx) ?? [],
                        );
                    if (swungNeeded != null) {
                        neededExtra = swungNeeded;
                    }
                }

                // S2: Explorer (+3 HS, 1.5x speed) emergency rush + drop & escape before combat.
                if (
                    this.cfg.explorerDefensiveRush &&
                    this.cfg.explorerRushMinEmpireShare < 1.0 &&
                    totalReachable < neededExtra * triageThreshold &&
                    decision.autoCarrierSpecialist !== false &&
                    wave.ticksUntil >= 2
                ) {
                    const rushRes = await this._tryExplorerDefensiveRush(
                        game,
                        player,
                        defStar,
                        defIdx,
                        wave,
                        neededExtra,
                        totalReachable,
                        ownStarIndices,
                        doomedStars,
                        distMatrix,
                        idleCarriersAt,
                        lockedShips,
                        ownCarrierCount,
                        defReserveFloor,
                    );
                    if (rushRes.launched) {
                        ownCarrierCount = rushRes.ownCarrierCount;
                        neededExtra = Math.max(
                            0,
                            neededExtra - rushRes.shipsContributed,
                        );
                        committedTargets.set(
                            defIdx,
                            (committedTargets.get(defIdx) ?? 0) +
                                rushRes.shipsContributed,
                        );
                        if (this.cfg.multiWaveDefense) {
                            let arrList = committedArrivals.get(defIdx);
                            if (!arrList) {
                                arrList = [];
                                committedArrivals.set(defIdx, arrList);
                            }
                            arrList.push({
                                eta: rushRes.eta,
                                ships: rushRes.shipsContributed,
                            });
                        }
                    }
                }

                // S16: Look ahead at any later visible waves targeting this same star
                // before committing helpers to an earlier wave. If a later wave is already
                // unwinnable even with all reachable helpers, do not sacrifice Wave-1 helpers.
                let doomedByLaterWave = false;
                if (
                    this.cfg.abortDoomedReinforcements &&
                    this.cfg.multiWaveDefense &&
                    totalReachable >= neededExtra * triageThreshold
                ) {
                    const allStarWaves = wavesByStar.get(defIdx);
                    const laterWaves = allStarWaves
                        ? allStarWaves.filter(
                              (w) => w.ticksUntil > wave.ticksUntil,
                          )
                        : [];
                    if (laterWaves.length > 0) {
                        const simUsed = new Map<number, number>();
                        const simArrivals = (
                            committedArrivals.get(defIdx) ?? []
                        ).slice();
                        const sortedWaveHelpers = helpers
                            .slice()
                            .sort((a, b) => a.eta - b.eta);
                        const acctRet =
                            builtEmergencyWg || this.cfg.multiWaveDefense;
                        let remWaveNeed = neededExtra;
                        for (const h of sortedWaveHelpers) {
                            if (remWaveNeed <= 0) break;
                            const send = acctRet
                                ? Math.min(remWaveNeed + 1, h.avail)
                                : Math.min(remWaveNeed, h.avail);
                            if (send <= 0) continue;
                            const deliv = acctRet
                                ? Math.max(0, send - 1)
                                : send;
                            simUsed.set(h.src, (simUsed.get(h.src) ?? 0) + send);
                            simArrivals.push({ eta: h.eta, ships: deliv });
                            remWaveNeed -= deliv;
                        }
                        const simPrior = [...priorWaves, wave];
                        for (const lw of laterWaves) {
                            const laterNeed =
                                this._shipsNeededToHoldSequential(
                                    game,
                                    player,
                                    defStar,
                                    defIdx,
                                    simPrior,
                                    lw,
                                    simArrivals,
                                );
                            if (laterNeed <= 0) {
                                simPrior.push(lw);
                                continue;
                            }
                            let laterReach = 0;
                            const laterHelpers: {
                                src: number;
                                eta: number;
                                avail: number;
                            }[] = [];
                            for (const u of ownStarIndices) {
                                if (u === defIdx || doomedStars.has(u))
                                    continue;
                                const eta = ownGraph.ticks[u * S + defIdx];
                                if (eta <= lw.ticksUntil) {
                                    const free =
                                        this._availableShipsAt(
                                            stars[u],
                                            idleCarriersAt.get(u),
                                            lockedShips[u],
                                        ) - (simUsed.get(u) ?? 0);
                                    const canCarry =
                                        (idleCarriersAt.get(u)?.length ?? 0) >
                                            0 ||
                                        this._canBuildCarrier(
                                            game,
                                            player,
                                            stars[u],
                                            ownCarrierCount,
                                            defReserveFloor,
                                        );
                                    if (free > 1 && canCarry) {
                                        laterHelpers.push({
                                            src: u,
                                            eta,
                                            avail: free,
                                        });
                                        laterReach += free;
                                    }
                                }
                            }
                            if (laterReach < laterNeed * triageThreshold) {
                                doomedByLaterWave = true;
                                break;
                            }
                            laterHelpers.sort((a, b) => a.eta - b.eta);
                            let remLater = laterNeed;
                            for (const lh of laterHelpers) {
                                if (remLater <= 0) break;
                                const send = acctRet
                                    ? Math.min(remLater + 1, lh.avail)
                                    : Math.min(remLater, lh.avail);
                                if (send <= 0) continue;
                                const deliv = acctRet
                                    ? Math.max(0, send - 1)
                                    : send;
                                simUsed.set(
                                    lh.src,
                                    (simUsed.get(lh.src) ?? 0) + send,
                                );
                                simArrivals.push({
                                    eta: lh.eta,
                                    ships: deliv,
                                });
                                remLater -= deliv;
                            }
                            simPrior.push(lw);
                        }
                    }
                }

                if (
                    doomedByLaterWave ||
                    totalReachable < neededExtra * triageThreshold
                ) {
                    doomedStars.add(defIdx);
                    doomedFatalTick.set(
                        defIdx,
                        Math.min(
                            doomedFatalTick.get(defIdx) ?? Infinity,
                            wave.ticksUntil,
                        ),
                    );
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
                        doomedStandAndBleed.add(defIdx);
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
                            wave,
                        );
                        lockedShips[defIdx] = Math.max(lockedShips[defIdx], 1);
                    }
                    // S7: Scorched earth on doomed star right before impact (free Warp Gate
                    // destruction + Demolition Controller on doomed massive core stars).
                    if (
                        this.cfg.scorchedEarthDoomedStar &&
                        wave.ticksUntil <= Math.max(1, turnJumps)
                    ) {
                        await this._applyScorchedEarthOnDoomedStar(
                            game,
                            player,
                            defStar,
                        );
                    }
                    continue;
                }

                lockedShips[defIdx] = Math.max(
                    lockedShips[defIdx],
                    defStar.ships ?? 0,
                );
                helpers.sort((a, b) => a.eta - b.eta);
                const accountReturnShip =
                    builtEmergencyWg || this.cfg.multiWaveDefense;
                let remainingNeed = neededExtra;
                for (const h of helpers) {
                    if (remainingNeed <= 0) break;
                    const send = accountReturnShip
                        ? Math.min(remainingNeed + 1, h.avail)
                        : Math.min(remainingNeed, h.avail);
                    if (send <= 0) continue;

                    if (wave.ticksUntil - h.eta > 1) {
                        lockedShips[h.src] += send;
                        remainingNeed -= accountReturnShip
                            ? Math.max(0, send - 1)
                            : send;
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
                        const hadIdle = this.cfg.protectUtilitySpecialists
                            ? (idleCarriersAt.get(h.src) ?? []).some(
                                  (c) => !this._isUtilitySpecialistCarrier(game, c),
                              )
                            : (idleCarriersAt.get(h.src)?.length ?? 0) > 0;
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
                            h.eta >= wave.ticksUntil
                                ? "defense_at_impact"
                                : "defense_early",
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
                            const delivered = accountReturnShip
                                ? Math.max(0, launched.shipsSent - 1)
                                : launched.shipsSent;
                            remainingNeed -= delivered;
                            committedTargets.set(
                                defIdx,
                                (committedTargets.get(defIdx) ?? 0) + delivered,
                            );
                            if (this.cfg.multiWaveDefense) {
                                let arrList = committedArrivals.get(defIdx);
                                if (!arrList) {
                                    arrList = [];
                                    committedArrivals.set(defIdx, arrList);
                                }
                                arrList.push({
                                    eta: h.eta,
                                    ships: delivered,
                                });
                            }
                        }
                    }
                }

                if (this.cfg.multiWaveDefense) {
                    priorWaves.push(wave);
                    priorWavesByStar.set(defIdx, priorWaves);
                }
            }

            // S16: Abort/truncate multi-hop & orbiting launches into doomed stars,
            // and bounce in-transit carriers arriving before the fatal wave.
            if (this.cfg.abortDoomedReinforcements && doomedStars.size > 0) {
                this._abortDoomedStarCarriers(
                    game,
                    player,
                    pid,
                    stars,
                    starIndexById,
                    ownStarIndices,
                    doomedStars,
                    doomedFatalTick,
                    doomedStandAndBleed,
                    distMatrix,
                    idleCarriersAt,
                    committedTargets,
                    committedArrivals,
                );
            }

            if (options?.onDefenseTrace) {
                for (const i of ownStarIndices) {
                    options.onDefenseTrace({
                        starIndex: i,
                        garrisonTarget: Number(garrisonTarget[i] ?? 0),
                        lockedShips: Number(lockedShips[i] ?? 0),
                        hostileBorder: hostileBorder[i] === 1,
                        isDoomed: doomedStars.has(i),
                    });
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

            const isPreFirstPayoutTick =
                turnJumps === 1 &&
                game.state.tick > 0 &&
                game.state.tick % prodTicks === 0;
            if (
                options?.cycleEcoHoldCredits != null &&
                !isFirstTick &&
                !isPreFirstPayoutTick
            ) {
                this.cycleEcoHold.set(
                    player,
                    Math.max(0, Math.floor(options.cycleEcoHoldCredits)),
                );
            }
            if (options?.cycleEcoDeficitCredits != null) {
                this.cycleEcoDeficit.set(
                    player,
                    Math.max(0, Math.floor(options.cycleEcoDeficitCredits)),
                );
            }

            try {
                // 3. Targeted cycle infrastructure & Warp Gate spending FIRST (skipping
                //    doomed stars) right when cycle payouts arrive (`isFirstTick` for
                //    Science/Industry/WarpGates, `isLastTick` for Economy compounding),
                //    while reserving carrier cash for immediate reachable neutral claims.
                if (isFirstTick || isLastTick) {
                    if (isFirstTick) {
                        this.firstTickSpentCycle.set(player, cycleIndex);
                    }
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
                // - During ticks 1..N-2, hold the exact `cycleEcoHold` recorded on
                //   `isFirstTick` from `normSplit[2]` so `normSplit[4]` (`carrierCash`)
                //   is 100% liquid for carrier surges whenever the policy wants them.
                // - If `cycleEcoHold` was not captured on `isFirstTick` (e.g. live daemon
                //   joined mid-cycle), Science/Industry/Warp-Gate were already spent on
                //   Tick 1, so protect `eco / (eco + save)` of remaining spendable cash
                //   and latch it for the remainder of the cycle instead of re-multiplying
                //   by `normSplit[2]` every tick.
                let ecoHold = this.cycleEcoHold.get(player);
                if (ecoHold === undefined && !isPreFirstPayoutTick) {
                    const ecoPlusSave = normSplit[2] + normSplit[4];
                    const midCycleEcoFrac =
                        ecoPlusSave > 1e-6
                            ? normSplit[2] / ecoPlusSave
                            : normSplit[2];
                    ecoHold = Math.floor(
                        Math.max(0, player.credits ?? 0) * midCycleEcoFrac,
                    );
                    this.cycleEcoHold.set(player, ecoHold);
                }
                if (
                    options?.onCycleEcoHoldChange &&
                    !isPreFirstPayoutTick &&
                    this.cycleEcoHold.has(player)
                ) {
                    options.onCycleEcoHoldChange(
                        this.cycleEcoHold.get(player)!,
                    );
                }
                const upgradeReserve = isPreFirstPayoutTick
                    ? Math.floor(
                          (player.credits ?? 0) *
                              Math.min(0.95, Math.max(0, 1.0 - normSplit[4])),
                      )
                    : Math.min(player.credits ?? 0, ecoHold ?? 0);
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
                const logisticsGraph =
                    this.cfg.abortDoomedReinforcements && doomedStars.size > 0
                        ? this._shortestPathsFromOwn(
                              game,
                              player,
                              distMatrix,
                              hsDist,
                              false,
                              doomedStars,
                          )
                        : ownGraph;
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
                    logisticsGraph,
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
            this.activeEmpireScale = prevScale;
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

    private _warMachineTicksLeft(star: Star): number | null {
        if (star.specialistId !== 7) return null;
        const nr = star.naturalResources;
        if (!nr) return 0;
        return Math.max(
            0,
            Math.ceil(Math.max(nr.economy ?? 0, nr.industry ?? 0, nr.science ?? 0)),
        );
    }

    private _isDyingWarMachine(game: Game, star: Star): boolean {
        if (this.cfg.warMachineFreezeCycles <= 0) return false;
        const ticksLeft = this._warMachineTicksLeft(star);
        if (ticksLeft === null) return false;
        const prodTicks = game.settings.galaxy.productionTicks ?? 20;
        return ticksLeft < prodTicks * this.cfg.warMachineFreezeCycles;
    }

    private _isNegativeWeaponsCarrier(game: Game, carrier: Carrier): boolean {
        if (carrier.specialistId == null) return false;
        const spec = this.container.specialistService.getByIdCarrier(
            carrier.specialistId,
        );
        if (!spec?.modifiers?.local) return false;
        const loc = spec.modifiers.local as any;
        if ((loc.weapons ?? 0) < 0) return true;
        if ((loc.carrierToStarCombat?.defender?.weapons ?? 0) < 0) return true;
        return false;
    }

    /**
     * S18: Returns true for non-combat utility carrier specialists that should be
     * kept out of combat when possible: all negative-weapons carriers (Admiral,
     * Smuggler, Explorer, Raider, Pirate, Marauder) plus 0-weapon utility carriers
     * without combat bonuses (Pathfinder, Scrambler, Warp Stabilizer, Coward,
     * Stellar Bomb). Returns false for plain carriers and combat specialists
     * (Lieutenant, Colonel, General, Destroyer, Infiltrator, Saboteur, Joker,
     * War Hero, Siege Breaker, Plunderer).
     */
    private _isUtilitySpecialistCarrier(game: Game, carrier: Carrier): boolean {
        if (carrier.specialistId == null) return false;
        const spec = this.container.specialistService.getByIdCarrier(
            carrier.specialistId,
        );
        if (!spec?.modifiers) return false;
        const loc = (spec.modifiers.local ?? {}) as any;
        const sp = (spec.modifiers.special ?? {}) as any;
        if (
            (loc.weapons ?? 0) < 0 ||
            (loc.carrierToStarCombat?.defender?.weapons ?? 0) < 0 ||
            (loc.carrierToStarCombat?.attacker?.weapons ?? 0) < 0
        ) {
            return true;
        }
        if (
            (loc.weapons ?? 0) > 0 ||
            (loc.carrierToStarCombat?.attacker?.weapons ?? 0) > 0 ||
            (loc.carrierToStarCombat?.defender?.weapons ?? 0) > 0 ||
            Boolean(loc.carrierToStarCombat?.attacker?.perAlly) ||
            (sp.deductEnemyWeapons ?? 0) > 0 ||
            Boolean(sp.combatSwapWeaponsTechnology) ||
            (sp.starCaptureRewardMultiplier ?? 0) > 1
        ) {
            return false;
        }
        return true;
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
        const ignoreDeparting =
            this.cfg.evacuateDebuffCarriers ||
            this.cfg.explorerDefensiveRush ||
            this.cfg.protectUtilitySpecialists;
        const orbitingFriendly = game.galaxy.carriers.filter(
            (c) =>
                c.orbiting?.toString() === defStar._id.toString() &&
                c.ownedByPlayerId?.toString() === pid &&
                !(this.activeOptions && c.isGift) &&
                !(
                    ignoreDeparting &&
                    c.waypoints &&
                    c.waypoints.length > 0 &&
                    (c.waypoints[0].delayTicks ?? 0) === 0
                ),
        );

        // S11: Forecast War Machine death if the star will drain to 0 natural resources
        // BEFORE combat resolves (movement/combat runs before specialist resource drain).
        const wmTicksLeft = this.cfg.warMachineLifecycle
            ? this._warMachineTicksLeft(defStar)
            : null;
        const wmDiesBeforeArrival =
            wmTicksLeft !== null && ticksUntil > wmTicksLeft;

        const origSpecId = defStar.specialistId;
        const origWarpGate = defStar.warpGate;
        const origShips = defStar.ships;
        const origActual = defStar.shipsActual;

        const prodTicksBeforeCombat =
            this.cfg.emergencyWarpGateDefense ||
            this.cfg.multiWaveDefense ||
            this.cfg.warMachineLifecycle ||
            this.cfg.emergencyIndustryDefense
                ? Math.max(0, ticksUntil - 1)
                : ticksUntil;

        try {
            let projected: number;
            if (this.cfg.emergencyIndustryDefense) {
                const cap = this.container.shipService.calculatePopulationCap(
                    game,
                    player._id,
                );
                const maxAllowed = cap ? Math.max(cap.difference, 0) : null;
                let effectiveProdTicks = prodTicksBeforeCombat;
                let mfgLevel: number;
                if (wmDiesBeforeArrival) {
                    const aliveTechs =
                        this.container.technologyService.getStarEffectiveTechnologyLevels(
                            game,
                            defStar,
                            true,
                        );
                    mfgLevel = aliveTechs.manufacturing;
                    effectiveProdTicks = Math.min(
                        wmTicksLeft!,
                        prodTicksBeforeCombat,
                    );
                    defStar.specialistId = null;
                    defStar.warpGate = false;
                } else {
                    const techs =
                        this.container.technologyService.getStarEffectiveTechnologyLevels(
                            game,
                            defStar,
                            true,
                        );
                    mfgLevel = techs.manufacturing;
                }
                const ind = defStar.infrastructure?.industry ?? 0;
                const rawPerTick =
                    ind > 0 && !cap?.isPopulationCapped
                        ? this.container.shipService.calculateStarShipsByTicks(
                              mfgLevel,
                              ind,
                              1,
                              game.settings.galaxy.productionTicks,
                          )
                        : 0;
                let accActual = origActual ?? origShips ?? 0;
                let capRem = maxAllowed;
                for (let t = 0; t < effectiveProdTicks; t++) {
                    if (rawPerTick <= 0) break;
                    const stepProd =
                        capRem != null
                            ? Math.min(rawPerTick, Math.max(0, capRem))
                            : rawPerTick;
                    accActual += stepProd;
                    if (capRem != null) capRem -= stepProd;
                }
                projected = Math.floor(accActual) + friendlyEnRouteShips;
            } else {
                let produced: number;
                if (wmDiesBeforeArrival) {
                    // Only produces ships while War Machine is still alive, then infra wipes to 0.
                    const aliveTechs =
                        this.container.technologyService.getStarEffectiveTechnologyLevels(
                            game,
                            defStar,
                            true,
                        );
                    produced = Math.floor(
                        this.container.shipService.calculateStarShipsByTicks(
                            aliveTechs.manufacturing,
                            defStar.infrastructure?.industry ?? 0,
                            Math.min(wmTicksLeft!, prodTicksBeforeCombat),
                            game.settings.galaxy.productionTicks,
                        ),
                    );
                    defStar.specialistId = null;
                    defStar.warpGate = false;
                } else {
                    const techs =
                        this.container.technologyService.getStarEffectiveTechnologyLevels(
                            game,
                            defStar,
                            true,
                        );
                    produced = Math.floor(
                        this.container.shipService.calculateStarShipsByTicks(
                            techs.manufacturing,
                            defStar.infrastructure?.industry ?? 0,
                            prodTicksBeforeCombat,
                            game.settings.galaxy.productionTicks,
                        ),
                    );
                }

                // Temporarily project star ships at arrival for combatService.computeStar.
                projected =
                    Math.floor(origActual ?? origShips ?? 0) +
                    produced +
                    friendlyEnRouteShips;
            }
            defStar.ships = projected;
            defStar.shipsActual = projected;

            const result = this.container.combatService.computeStar(
                game,
                defStar,
                attackers.concat(orbitingFriendly),
            );
            if (!result) return 0;
            const defGroup =
                this.container.combatService.getDefenderDetailed(result);
            if (!defGroup || defGroup.shipsAfter > 0) return 0;
            if (this.cfg.emergencyIndustryDefense) {
                const allAttackersEliminated = result.groups.every(
                    (g) => g === defGroup || g.shipsAfter <= 0,
                );
                if (allAttackersEliminated) return 0;
                const totalNeeded = this.container.combatService.estimateNeeded(
                    result,
                    defGroup,
                    "eliminateOtherGroups",
                );
                return Math.max(0, totalNeeded - defGroup.shipsBefore);
            }
            const totalNeeded = this.container.combatService.estimateNeeded(
                result,
                defGroup,
            );
            return Math.max(0, totalNeeded - defGroup.shipsBefore);
        } finally {
            defStar.specialistId = origSpecId;
            defStar.warpGate = origWarpGate;
            defStar.ships = origShips;
            defStar.shipsActual = origActual;
        }
    }

    // S5: Sequential multi-wave defense simulator — replays surviving ships through
    // earlier waves before computing extra ships needed for `currentWave`.
    private _shipsNeededToHoldSequential(
        game: Game,
        player: Player,
        defStar: Star,
        defIdx: number,
        priorWaves: IncomingWave[],
        currentWave: IncomingWave,
        arrivals: { eta: number; ships: number }[],
    ): number {
        const pid = player._id.toString();
        const ignoreDeparting =
            this.cfg.evacuateDebuffCarriers ||
            this.cfg.explorerDefensiveRush ||
            this.cfg.protectUtilitySpecialists;
        const orbitingFriendly = game.galaxy.carriers.filter(
            (c) =>
                c.orbiting?.toString() === defStar._id.toString() &&
                c.ownedByPlayerId?.toString() === pid &&
                !(this.activeOptions && c.isGift) &&
                !(
                    ignoreDeparting &&
                    c.waypoints &&
                    c.waypoints.length > 0 &&
                    (c.waypoints[0].delayTicks ?? 0) === 0
                ),
        );

        const wmTicksLeft = this.cfg.warMachineLifecycle
            ? this._warMachineTicksLeft(defStar)
            : null;
        const origSpecId = defStar.specialistId;
        const origWarpGate = defStar.warpGate;
        const origShips = defStar.ships;
        const origActual = defStar.shipsActual;
        const prodTicks = game.settings.galaxy.productionTicks;

        try {
            const cap = this.cfg.emergencyIndustryDefense
                ? this.container.shipService.calculatePopulationCap(
                      game,
                      player._id,
                  )
                : null;
            let curShipsActual = this.cfg.emergencyIndustryDefense
                ? (origActual ?? origShips ?? 0)
                : Math.floor(origActual ?? origShips ?? 0);
            let prevTick = 0;

            const addProdBetween = (t0: number, t1: number): void => {
                if (t1 <= t0) return;
                const aliveEnd =
                    wmTicksLeft !== null ? Math.min(t1, wmTicksLeft) : t1;
                if (aliveEnd <= t0) return;
                const techs =
                    this.container.technologyService.getStarEffectiveTechnologyLevels(
                        game,
                        defStar,
                        true,
                    );
                if (this.cfg.emergencyIndustryDefense) {
                    const ind = defStar.infrastructure?.industry ?? 0;
                    if (ind <= 0 || cap?.isPopulationCapped) return;
                    const perTick =
                        this.container.shipService.calculateStarShipsByTicks(
                            techs.manufacturing,
                            ind,
                            1,
                            prodTicks,
                        );
                    const dt = aliveEnd - t0;
                    for (let t = 0; t < dt; t++) {
                        curShipsActual += perTick;
                    }
                } else {
                    curShipsActual += Math.floor(
                        this.container.shipService.calculateStarShipsByTicks(
                            techs.manufacturing,
                            defStar.infrastructure?.industry ?? 0,
                            aliveEnd - t0,
                            prodTicks,
                        ),
                    );
                }
            };

            const arrivalsBetween = (t0: number, t1: number): number =>
                arrivals
                    .filter((a) => a.eta > t0 && a.eta <= t1)
                    .reduce((s, a) => s + a.ships, 0);

            for (let wi = 0; wi < priorWaves.length; wi++) {
                const pw = priorWaves[wi];
                const prodEnd =
                    this.cfg.emergencyIndustryDefense && wi === 0
                        ? Math.max(0, pw.ticksUntil - 1)
                        : pw.ticksUntil;
                addProdBetween(prevTick, prodEnd);
                curShipsActual += arrivalsBetween(prevTick, pw.ticksUntil);
                if (wmTicksLeft !== null && pw.ticksUntil > wmTicksLeft) {
                    defStar.specialistId = null;
                    defStar.warpGate = false;
                }
                const wholeBefore = Math.floor(curShipsActual);
                const frac = curShipsActual - wholeBefore;
                defStar.ships = wholeBefore;
                defStar.shipsActual = wholeBefore;
                const res = this.container.combatService.computeStar(
                    game,
                    defStar,
                    wi === 0
                        ? pw.carriers.concat(orbitingFriendly)
                        : pw.carriers,
                );
                const defGroup = res
                    ? this.container.combatService.getDefenderDetailed(res)
                    : null;
                curShipsActual = defGroup
                    ? Math.max(0, defGroup.shipsAfter) +
                      (this.cfg.emergencyIndustryDefense ? frac : 0)
                    : curShipsActual;
                prevTick = this.cfg.emergencyIndustryDefense
                    ? Math.max(0, pw.ticksUntil - 1)
                    : pw.ticksUntil;
            }

            const finalProdEnd = this.cfg.emergencyIndustryDefense
                ? Math.max(0, currentWave.ticksUntil - 1)
                : currentWave.ticksUntil;
            addProdBetween(prevTick, finalProdEnd);
            curShipsActual += arrivalsBetween(
                priorWaves.length > 0
                    ? priorWaves[priorWaves.length - 1].ticksUntil
                    : 0,
                currentWave.ticksUntil,
            );
            if (wmTicksLeft !== null && currentWave.ticksUntil > wmTicksLeft) {
                defStar.specialistId = null;
                defStar.warpGate = false;
            }
            const finalWhole = Math.floor(curShipsActual);
            defStar.ships = finalWhole;
            defStar.shipsActual = finalWhole;

            const result = this.container.combatService.computeStar(
                game,
                defStar,
                currentWave.carriers,
            );
            if (!result) return 0;
            const defGroup =
                this.container.combatService.getDefenderDetailed(result);
            if (!defGroup || defGroup.shipsAfter > 0) return 0;
            if (this.cfg.emergencyIndustryDefense) {
                const allAttackersEliminated = result.groups.every(
                    (g) => g === defGroup || g.shipsAfter <= 0,
                );
                if (allAttackersEliminated) return 0;
                const totalNeeded = this.container.combatService.estimateNeeded(
                    result,
                    defGroup,
                    "eliminateOtherGroups",
                );
                return Math.max(0, totalNeeded - defGroup.shipsBefore);
            }
            const totalNeeded = this.container.combatService.estimateNeeded(
                result,
                defGroup,
            );
            return Math.max(0, totalNeeded - defGroup.shipsBefore);
        } finally {
            defStar.specialistId = origSpecId;
            defStar.warpGate = origWarpGate;
            defStar.ships = origShips;
            defStar.shipsActual = origActual;
        }
    }

    // S3: Strip ships off orbiting negative-weapons carriers and launch them out of
    // orbit (or scuttle if trapped with 1 tick left) so they don't penalize star defense.
    private async _evacuateDebuffCarriersAtStar(
        game: Game,
        player: Player,
        defIdx: number,
        wave: IncomingWave,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        distMatrix: Float64Array,
        idleCarriersAt: Map<number, Carrier[]>,
    ): Promise<void> {
        const pid = player._id.toString();
        const stars = game.galaxy.stars;
        const S = stars.length;
        const defStar = stars[defIdx];
        const defId = defStar._id.toString();

        const sds = this.container.starDataService;
        const debuffCarriers = game.galaxy.carriers.filter((c) => {
            if (
                c.orbiting?.toString() !== defId ||
                c.ownedByPlayerId?.toString() !== pid ||
                c.isGift ||
                this._isCarrierPinned(c) ||
                (c.waypoints &&
                    c.waypoints.length > 0 &&
                    (c.waypoints[0].delayTicks ?? 0) <= 0)
            ) {
                return false;
            }
            const isNegWep = this._isNegativeWeaponsCarrier(game, c);
            if (this.cfg.evacuateDebuffCarriers && isNegWep) return true;
            if (
                this.cfg.protectUtilitySpecialists &&
                this._isUtilitySpecialistCarrier(game, c)
            ) {
                return true;
            }
            return false;
        });
        if (!debuffCarriers.length) return;

        // Avoid flying head-on into inbound enemy carriers if C2C is enabled.
        const blockedSources = new Set<string>();
        if (game.settings.specialGalaxy.carrierToCarrierCombat === "enabled") {
            for (const ec of wave.carriers) {
                const srcId = ec.waypoints?.[0]?.source?.toString();
                if (srcId) blockedSources.add(srcId);
            }
        }

        for (const c of debuffCarriers) {
            const isNegWep = this._isNegativeWeaponsCarrier(game, c);
            const cSpec =
                c.specialistId != null
                    ? this.container.specialistService.getByIdCarrier(
                          c.specialistId,
                      )
                    : null;
            const cHsLevel = Math.max(
                1,
                (player.research.hyperspace.level ?? 1) +
                    ((cSpec?.modifiers?.local as any)?.hyperspace ?? 0),
            );
            const cHsDist =
                this.container.distanceService.getHyperspaceDistance(
                    game,
                    cHsLevel,
                );

            let bestEsc = -1;
            let bestDist = Infinity;
            for (const v of ownStarIndices) {
                if (v === defIdx || doomedStars.has(v)) continue;
                const d = distMatrix[defIdx * S + v];
                const inRange =
                    d <= cHsDist || sds.isStarPairWormHole(defStar, stars[v]);
                if (!inRange) continue;
                const isBlocked = blockedSources.has(stars[v]._id.toString());
                const scoreDist = isBlocked ? d + 1e9 : d;
                if (scoreDist < bestDist) {
                    bestDist = scoreDist;
                    bestEsc = v;
                }
            }

            // 0-weapon utility specialists (e.g. Pathfinder, Stellar Bomb) do not debuff
            // defense — if no safe escape neighbor exists, leave them untouched (never scuttle).
            if (!isNegWep && bestEsc < 0) {
                continue;
            }

            // Transfer all but 1 ship to the defended star first.
            if ((c.ships ?? 1) > 1) {
                const drop = (c.ships ?? 1) - 1;
                const newStarShips =
                    Math.floor(defStar.shipsActual ?? defStar.ships ?? 0) + drop;
                try {
                    await this.container.shipTransferService.transfer(
                        game,
                        player,
                        c._id,
                        1,
                        defStar._id,
                        newStarShips,
                        false,
                    );
                } catch (e: any) {
                    if (!(e instanceof ValidationError)) throw e;
                }
            }

            if (bestEsc >= 0) {
                const wps: CarrierWaypointBase<DBObjectId>[] = [
                    {
                        source: defStar._id,
                        destination: stars[bestEsc]._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ];
                try {
                    await this.container.saveWaypointsService.saveWaypointsForCarrier(
                        game,
                        player,
                        c,
                        wps,
                        false,
                        false,
                    );
                } catch (e: any) {
                    if (!(e instanceof ValidationError)) throw e;
                }
            } else if (
                isNegWep &&
                this.cfg.evacuateDebuffCarriers &&
                wave.ticksUntil <= 1 &&
                this.cfg.scuttleDebuffMinEmpireShare < 1.0 &&
                (defStar.ships ?? 0) >=
                    Math.max(
                        5,
                        Math.floor(
                            this.activeEmpireScale.myTotalShips *
                                this.cfg.scuttleDebuffMinEmpireShare,
                        ),
                    )
            ) {
                // Mark negative-weapons carrier scuttled in memory (Solaris GameTickService._scuttleCarriers removes it).
                c.isScuttled = true;
            }

            const list = idleCarriersAt.get(defIdx);
            if (list) {
                const idx = list.indexOf(c);
                if (idx >= 0) list.splice(idx, 1);
            }
        }
    }

    // S13: Build emergency Industry on a threatened star when pre-combat ship
    // production can save the star (alone or combined with already-reachable helpers)
    // within `emergencyIndustryMaxCostRatio` of the star's estimated save value.
    private async _tryEmergencyIndustryDefense(
        game: Game,
        player: Player,
        defStar: Star,
        defIdx: number,
        wave: IncomingWave,
        totalReachable: number,
        friendlyEnRouteShips: number,
        priorWaves: IncomingWave[],
        arrivals: { eta: number; ships: number }[],
        reserveFloor: number,
        helpers: { src: number; eta: number; avail: number }[],
        idleCarriersAt: Map<number, Carrier[]>,
    ): Promise<number | null> {
        if (
            !this.cfg.emergencyIndustryDefense ||
            this.cfg.emergencyIndustryMaxCostRatio <= 0
        ) {
            return null;
        }
        if (this.container.starDataService.isDeadStar(defStar)) return null;
        if (
            this.cfg.warMachineLifecycle &&
            this._isDyingWarMachine(game, defStar)
        ) {
            return null;
        }
        const prodTicksBeforeCombat = Math.max(0, wave.ticksUntil - 1);
        if (prodTicksBeforeCombat <= 0) return null;

        const popCap = this.container.shipService.calculatePopulationCap(
            game,
            player._id,
        );
        if (popCap?.isPopulationCapped) return null;

        const availableCash = Math.max(
            0,
            (player.credits ?? 0) - reserveFloor,
        );
        if (availableCash <= 0) return null;

        const nr = defStar.naturalResources ?? {
            economy: 0,
            industry: 0,
            science: 0,
        };
        const nrAvg =
            ((nr.economy ?? 0) + (nr.industry ?? 0) + (nr.science ?? 0)) / 3;
        const infraTotal =
            (defStar.infrastructure?.economy ?? 0) +
            (defStar.infrastructure?.industry ?? 0) +
            (defStar.infrastructure?.science ?? 0);
        const starSaveValue =
            30 +
            nrAvg * 1.5 +
            infraTotal * 30 +
            (defStar.warpGate ? 100 : 0) +
            (defStar.homeStar || defStar.isBinaryStar ? 200 : 0);
        const maxBudget = Math.min(
            availableCash,
            starSaveValue * this.cfg.emergencyIndustryMaxCostRatio,
        );
        if (maxBudget <= 0) return null;

        const carrierCost = this._carrierCost(game);
        const sortedHelpers = [...helpers].sort((a, b) => a.eta - b.eta);
        const helperCarrierCostFor = (need: number): number => {
            if (need <= 0) return 0;
            let covered = 0;
            let cost = 0;
            for (const h of sortedHelpers) {
                if (covered >= need) break;
                const hasIdle = (idleCarriersAt.get(h.src)?.length ?? 0) > 0;
                if (!hasIdle) cost += carrierCost;
                const contrib = this.cfg.multiWaveDefense
                    ? Math.max(0, h.avail - 1)
                    : h.avail;
                covered += contrib;
            }
            return covered >= need ? cost : Infinity;
        };

        if (!defStar.infrastructure) {
            defStar.infrastructure = { economy: 0, industry: 0, science: 0 };
        }
        const origInd = defStar.infrastructure.industry ?? 0;
        let bestAdd = 0;
        let bestCost = 0;
        let bestNeeded = Infinity;

        try {
            let totalCost = 0;
            for (let addInd = 1; addInd <= 5; addInd++) {
                const stepCost = this._upgradeCost(game, defStar, "industry");
                if (stepCost == null || stepCost <= 0) break;
                totalCost += stepCost;
                if (totalCost > maxBudget) break;

                defStar.infrastructure.industry = origInd + addInd;

                const newNeeded =
                    this.cfg.multiWaveDefense && priorWaves.length > 0
                        ? this._shipsNeededToHoldSequential(
                              game,
                              player,
                              defStar,
                              defIdx,
                              priorWaves,
                              wave,
                              arrivals,
                          )
                        : this._shipsNeededToHold(
                              game,
                              player,
                              defStar,
                              defIdx,
                              wave.ticksUntil,
                              wave.carriers,
                              friendlyEnRouteShips,
                          );

                const extraCarrierCost = helperCarrierCostFor(newNeeded);
                if (
                    newNeeded <= 0 ||
                    (totalReachable >= newNeeded &&
                        totalCost + extraCarrierCost <= availableCash)
                ) {
                    bestAdd = addInd;
                    bestCost = totalCost;
                    bestNeeded = newNeeded;
                    break;
                }
            }
        } finally {
            defStar.infrastructure.industry = origInd;
        }

        if (bestAdd <= 0) return null;

        defStar.infrastructure.industry = origInd + bestAdd;
        player.credits = (player.credits ?? 0) - bestCost;
        return bestNeeded;
    }

    // S6: Build an emergency Warp Gate on a threatened high-value star when doing so
    // unlocks 3x-speed reinforcements from own Warp-Gate stars to hold the star.
    private async _tryEmergencyWarpGateDefense(
        game: Game,
        player: Player,
        defStar: Star,
        defIdx: number,
        wave: IncomingWave,
        neededExtra: number,
        totalReachable: number,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        distMatrix: Float64Array,
        hsDist: number,
        idleCarriersAt: Map<number, Carrier[]>,
        lockedShips: Float32Array,
        ownCarrierCount: number,
        reserveFloor: number,
    ): Promise<boolean> {
        if (defStar.warpGate) return false;
        if (this.container.starDataService.isDeadStar(defStar)) return false;
        if (
            this.cfg.warMachineLifecycle &&
            this._isDyingWarMachine(game, defStar)
        ) {
            return false;
        }
        if (this.cfg.emergencyWarpGateMaxCostRatio <= 0) return false;
        const scale = this.activeEmpireScale;
        const infraTotal =
            (defStar.infrastructure?.economy ?? 0) +
            (defStar.infrastructure?.industry ?? 0) +
            (defStar.infrastructure?.science ?? 0);
        const minInfra = Math.max(8, Math.floor(scale.myTotalInfra * 0.04));
        if (
            infraTotal < minInfra &&
            !defStar.homeStar &&
            !defStar.isBinaryStar
        ) {
            return false;
        }
        const waveAttackerShips = wave.carriers.reduce(
            (s, c) => s + (c.ships ?? 0),
            0,
        );
        const minAttackers = Math.max(15, Math.floor(scale.myTotalShips * 0.02));
        if (waveAttackerShips < minAttackers) return false;
        const wgCost = this._warpGateCost(game, defStar);
        if (wgCost == null || wgCost <= 0) return false;
        const starInfraValue =
            infraTotal * 25 +
            (defStar.homeStar || defStar.isBinaryStar ? 200 : 0);
        if (wgCost > starInfraValue * this.cfg.emergencyWarpGateMaxCostRatio) {
            return false;
        }

        const stars = game.galaxy.stars;
        const S = stars.length;
        const speed = game.settings.specialGalaxy.carrierSpeed;
        const warpMult = game.constants.distances.warpSpeedMultiplier;
        const carrierCost = this._carrierCost(game);

        // Check whether building the gate unlocks helpers with Warp Gates that can
        // arrive in time and bring reachable ships up to neededExtra.
        let extraShips = 0;
        let carrierBuyNeeded = 0;
        for (const u of ownStarIndices) {
            if (u === defIdx || doomedStars.has(u) || !stars[u].warpGate) {
                continue;
            }
            const d = distMatrix[u * S + defIdx];
            if (d > hsDist) continue;
            const normalEta = Math.max(1, Math.ceil(d / speed));
            if (normalEta <= wave.ticksUntil) continue; // already counted
            const warpEta = Math.max(1, Math.ceil(d / (speed * warpMult)));
            if (warpEta > wave.ticksUntil) continue;
            const free = this._availableShipsAt(
                stars[u],
                idleCarriersAt.get(u),
                lockedShips[u],
            );
            if (free <= 1) continue;
            const hasIdle = (idleCarriersAt.get(u)?.length ?? 0) > 0;
            if (!hasIdle) carrierBuyNeeded += carrierCost;
            extraShips += free;
        }

        if (extraShips <= 0 || totalReachable + extraShips < neededExtra) {
            return false;
        }
        if (
            (player.credits ?? 0) - reserveFloor <
            wgCost + carrierBuyNeeded
        ) {
            return false;
        }

        defStar.warpGate = true;
        player.credits = (player.credits ?? 0) - wgCost;
        return true;
    }

    // S2: Buy/dispatch an Explorer (+3 HS, 1.5x speed, -3 wep) from a staging star to
    // arrive >= 1 tick BEFORE combat, drop ships, and depart to an escape star before combat.
    private async _tryExplorerDefensiveRush(
        game: Game,
        player: Player,
        defStar: Star,
        defIdx: number,
        wave: IncomingWave,
        neededExtra: number,
        totalReachable: number,
        ownStarIndices: number[],
        doomedStars: Set<number>,
        distMatrix: Float64Array,
        idleCarriersAt: Map<number, Carrier[]>,
        lockedShips: Float32Array,
        ownCarrierCount: number,
        reserveFloor: number,
    ): Promise<{
        launched: boolean;
        ownCarrierCount: number;
        shipsContributed: number;
        eta: number;
    }> {
        const fail = {
            launched: false,
            ownCarrierCount,
            shipsContributed: 0,
            eta: 0,
        };
        if (
            !this._canAffordCarrierSpecialist(
                game,
                player,
                SPEC_EXPLORER,
                this.activeOptions?.allowEmergencySpecialistDip !== false,
            )
        ) {
            return fail;
        }
        // Only spend 3 specialist tokens on an Explorer defensive rush when the
        // battle or star represents a meaningful share of the empire.
        if (this.cfg.explorerRushMinEmpireShare >= 1.0) return fail;
        const scale = this.activeEmpireScale;
        const attackerShips = wave.carriers.reduce(
            (s, c) => s + (c.ships ?? 0),
            0,
        );
        const infraTotal =
            (defStar.infrastructure?.economy ?? 0) +
            (defStar.infrastructure?.industry ?? 0) +
            (defStar.infrastructure?.science ?? 0);
        const minAttackers = Math.max(
            15,
            Math.floor(scale.myTotalShips * this.cfg.explorerRushMinEmpireShare),
        );
        const minInfra = Math.max(
            4,
            Math.floor(scale.myTotalInfra * this.cfg.explorerRushMinEmpireShare),
        );
        if (
            attackerShips < minAttackers &&
            infraTotal < minInfra &&
            !defStar.warpGate &&
            !defStar.homeStar
        ) {
            return fail;
        }

        const stars = game.galaxy.stars;
        const S = stars.length;
        const expHsLevel = (player.research.hyperspace.level ?? 1) + 3;
        const expHsDist = this.container.distanceService.getHyperspaceDistance(
            game,
            expHsLevel,
        );
        const speed = game.settings.specialGalaxy.carrierSpeed;
        const expSpeed = speed * 1.5;

        let bestSrc = -1;
        let bestEta = Infinity;
        let bestAvail = 0;

        for (const u of ownStarIndices) {
            if (u === defIdx || doomedStars.has(u)) continue;
            const d = distMatrix[u * S + defIdx];
            if (d > expHsDist) continue;
            const expEta = Math.max(1, Math.ceil(d / expSpeed));
            // Must arrive strictly BEFORE combat (at least 1 tick early) so dropAll + escape completes!
            if (expEta > wave.ticksUntil - 1) continue;

            const free = this._availableShipsAt(
                stars[u],
                idleCarriersAt.get(u),
                lockedShips[u],
            );
            // Explorer keeps 1 ship when escaping after dropAll.
            if (free - 1 <= 0) continue;
            if (totalReachable + (free - 1) < neededExtra) continue;

            const idleNoSpec = (idleCarriersAt.get(u) ?? []).some(
                (c) => c.specialistId == null,
            );
            const canBuy = this._canBuildCarrier(
                game,
                player,
                stars[u],
                ownCarrierCount,
                reserveFloor,
            );
            if (!idleNoSpec && !canBuy) continue;

            if (expEta < bestEta || (expEta === bestEta && free > bestAvail)) {
                bestSrc = u;
                bestEta = expEta;
                bestAvail = free;
            }
        }
        if (bestSrc < 0) return fail;

        // Pick an escape star within Explorer's HS range from defStar.
        let escapeIdx = -1;
        let escapeDist = Infinity;
        for (const v of ownStarIndices) {
            if (v === defIdx || doomedStars.has(v)) continue;
            const d = distMatrix[defIdx * S + v];
            if (d <= expHsDist && d < escapeDist) {
                escapeDist = d;
                escapeIdx = v;
            }
        }

        const sendShips = Math.min(
            bestAvail,
            Math.max(2, neededExtra - totalReachable + 2),
        );
        const wps: CarrierWaypointBase<DBObjectId>[] = [
            {
                source: stars[bestSrc]._id,
                destination: defStar._id,
                action: "dropAll",
                actionShips: 0,
                delayTicks: 0,
            },
        ];
        if (escapeIdx >= 0) {
            wps.push({
                source: defStar._id,
                destination: stars[escapeIdx]._id,
                action: "nothing",
                actionShips: 0,
                delayTicks: 0,
            });
        }

        // Reuse an idle specialist-free carrier or build a new one, hire Explorer BEFORE
        // saving waypoints so hyperspace range validation sees the +3 HS bonus!
        const c = this.container;
        const idleList = idleCarriersAt.get(bestSrc);
        const noSpecIdx = idleList
            ? idleList.findIndex((car) => car.specialistId == null)
            : -1;
        let carrier: Carrier;
        let newCarrierCount = ownCarrierCount;
        let actualSent = sendShips;

        try {
            if (noSpecIdx >= 0 && idleList) {
                carrier = idleList.splice(noSpecIdx, 1)[0];
                const cur = carrier.ships ?? 1;
                const needFromStar = Math.max(0, sendShips - cur);
                const availStar = Math.floor(
                    stars[bestSrc].shipsActual ?? stars[bestSrc].ships ?? 0,
                );
                const take = Math.min(availStar, needFromStar);
                if (take > 0) {
                    await c.shipTransferService.transfer(
                        game,
                        player,
                        carrier._id,
                        cur + take,
                        stars[bestSrc]._id,
                        availStar - take,
                        false,
                    );
                }
                actualSent = carrier.ships ?? cur + take;
            } else {
                const availStar = Math.floor(
                    stars[bestSrc].shipsActual ?? stars[bestSrc].ships ?? 0,
                );
                actualSent = Math.min(availStar, sendShips);
                if (actualSent < 2) return fail;
                const built = await c.starUpgradeService.buildCarrier(
                    game,
                    player,
                    stars[bestSrc]._id,
                    actualSent,
                    false,
                    c.statisticsService,
                );
                carrier = built.carrier;
                newCarrierCount++;
            }

            await c.specialistHireService.hireCarrierSpecialist(
                game,
                player,
                carrier._id,
                SPEC_EXPLORER,
                c.statisticsService,
            );
            await c.saveWaypointsService.saveWaypointsForCarrier(
                game,
                player,
                carrier,
                wps,
                false,
                false,
            );
            return {
                launched: true,
                ownCarrierCount: newCarrierCount,
                shipsContributed: Math.max(0, actualSent - 1),
                eta: bestEta,
            };
        } catch (e: any) {
            if (!(e instanceof ValidationError)) throw e;
            return fail;
        }
    }

    // S7: Scorched earth on a doomed star right before capture:
    // (1) destroy Warp Gate for free, (2) hire Demolition Controller (id=9, 3t) on
    // massive core stars (E+I+S >= 20) to wipe all infrastructure on enemy capture.
    private async _applyScorchedEarthOnDoomedStar(
        game: Game,
        player: Player,
        defStar: Star,
    ): Promise<void> {
        if (defStar.warpGate) {
            defStar.warpGate = false;
        }
        const infraTotal =
            (defStar.infrastructure?.economy ?? 0) +
            (defStar.infrastructure?.industry ?? 0) +
            (defStar.infrastructure?.science ?? 0);
        const minDemoInfra = Math.max(
            12,
            Math.floor(
                this.activeEmpireScale.myTotalInfra *
                    this.cfg.demolitionControllerMinEmpireShare,
            ),
        );
        if (
            this.cfg.demolitionControllerMinEmpireShare < 1.0 &&
            infraTotal >= minDemoInfra &&
            defStar.specialistId == null &&
            !this.container.starDataService.isDeadStar(defStar) &&
            this._canAffordStarSpecialist(game, player, 9)
        ) {
            try {
                await this.container.specialistHireService.hireStarSpecialist(
                    game,
                    player,
                    defStar._id,
                    9, // Demolition Controller
                    this.container.statisticsService,
                );
            } catch (e: any) {
                if (!(e instanceof ValidationError)) throw e;
            }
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
        wave?: IncomingWave,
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

        // S4: When C2C is enabled, avoid evacuating head-on along an inbound enemy carrier's edge.
        const c2cDangerSources = new Set<string>();
        const c2cInboundCarriers: Carrier[] = [];
        if (
            this.cfg.evacuateAvoidC2c &&
            game.settings.specialGalaxy.carrierToCarrierCombat === "enabled"
        ) {
            const doomedId = star._id.toString();
            const inbound = wave?.carriers ?? [];
            for (const ec of inbound) {
                const srcId = ec.waypoints?.[0]?.source?.toString();
                if (srcId) c2cDangerSources.add(srcId);
                c2cInboundCarriers.push(ec);
            }
            for (const ec of game.galaxy.carriers) {
                if (ec.orbiting != null || !ec.waypoints?.length || ec.isGift) {
                    continue;
                }
                if (!this._isEnemy(game, player, ec.ownedByPlayerId)) continue;
                if (ec.waypoints[0].destination.toString() === doomedId) {
                    const srcId = ec.waypoints[0].source?.toString();
                    if (srcId) c2cDangerSources.add(srcId);
                    if (!c2cInboundCarriers.includes(ec)) {
                        c2cInboundCarriers.push(ec);
                    }
                }
            }
        }

        const isHopC2cDangerous = (hopIdx: number): boolean => {
            if (!this.cfg.evacuateAvoidC2c || c2cInboundCarriers.length === 0) {
                return false;
            }
            const hopStar = game.galaxy.stars[hopIdx];
            if (c2cDangerSources.has(hopStar._id.toString())) return true;
            // Also check geometric collinearity along doomed -> hop segment.
            const hx = hopStar.location.x - star.location.x;
            const hy = hopStar.location.y - star.location.y;
            const hLen = Math.hypot(hx, hy);
            if (hLen < 1e-6) return false;
            for (const ec of c2cInboundCarriers) {
                const ex = ec.location.x - star.location.x;
                const ey = ec.location.y - star.location.y;
                const eLen = Math.hypot(ex, ey);
                if (eLen < 1e-6 || eLen > hLen * 1.1) continue;
                const cos = (hx * ex + hy * ey) / (hLen * eLen);
                if (cos > 0.92) return true;
            }
            return false;
        };

        let bestSafe = -1;
        let bestTicks = Infinity;
        let fallbackSafe = -1;
        let fallbackTicks = Infinity;
        for (const v of ownStarIndices) {
            if (v === doomedIdx || doomedStars.has(v)) continue;
            const t = ownGraph.ticks[doomedIdx * S + v];
            if (!Number.isFinite(t)) continue;
            const firstHop = ownGraph.nextHop[doomedIdx * S + v];
            if (firstHop < 0) continue;
            if (isHopC2cDangerous(firstHop)) {
                if (t < fallbackTicks) {
                    fallbackTicks = t;
                    fallbackSafe = v;
                }
                continue;
            }
            if (t < bestTicks) {
                bestTicks = t;
                bestSafe = v;
            }
        }
        if (bestSafe < 0) {
            bestSafe = fallbackSafe;
            bestTicks = fallbackTicks;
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
        arrivalAction: "nothing" | "dropAll" | "collectAll" | "collectAllBut" = "nothing",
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
        missionKind: "auto" | "defense_at_impact" | "defense_early" = "auto",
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
        const lastDestId =
            waypoints[waypoints.length - 1].destination.toString();
        const destStar = game.galaxy.stars.find(
            (s) => s._id.toString() === lastDestId,
        );
        const isEnemyDest =
            destStar != null &&
            this._isEnemy(game, player, destStar.ownedByPlayerId);
        const isDefenseMission =
            missionKind === "defense_at_impact" ||
            missionKind === "defense_early";

        if (
            this.cfg.protectUtilitySpecialists &&
            (isEnemyDest || isDefenseMission)
        ) {
            // S18 (Gaps #1 & #2): Never pick a utility specialist (negative-weapon OR
            // 0-weapon like Pathfinder/Scrambler/Stellar Bomb) while any plain or
            // combat carrier orbits `srcIdx`.
            if (idle && idle.length > 0) {
                let safeIdx = -1;
                if (isDefenseMission) {
                    // For defense, prefer a plain carrier first, then any non-utility carrier.
                    safeIdx = idle.findIndex((c) => c.specialistId == null);
                    if (safeIdx < 0) {
                        safeIdx = idle.findIndex(
                            (c) => !this._isUtilitySpecialistCarrier(game, c),
                        );
                    }
                } else {
                    // For enemy assaults, pick any non-utility carrier (combat specialist or plain).
                    safeIdx = idle.findIndex(
                        (c) => !this._isUtilitySpecialistCarrier(game, c),
                    );
                }
                if (safeIdx >= 0) {
                    carrier = idle.splice(safeIdx, 1)[0];
                }
            }
            // If only utility specialist(s) remain in `idle`:
            // - For enemy assaults: leave `carrier = undefined` so we buy a plain $25
            //   carrier below (or refuse the assault if unaffordable) rather than
            //   sacrificing a token utility specialist or debuffing combat.
            // - For defense: prefer buying a plain $25 carrier if affordable; only fall
            //   back to an orbiting utility carrier on zero-cash emergencies when it
            //   won't debuff defense at impact.
            if (
                !carrier &&
                isDefenseMission &&
                idle &&
                idle.length > 0 &&
                !this._canBuildCarrier(
                    game,
                    player,
                    star,
                    ownCarrierCount,
                    reserveCredits,
                )
            ) {
                const fallbackIdx =
                    missionKind === "defense_at_impact"
                        ? idle.findIndex(
                              (c) => !this._isNegativeWeaponsCarrier(game, c),
                          )
                        : idle.findIndex(
                              (c) => !this._isNegativeWeaponsCarrier(game, c),
                          ) >= 0
                          ? idle.findIndex(
                                (c) => !this._isNegativeWeaponsCarrier(game, c),
                            )
                          : 0;
                if (fallbackIdx >= 0) {
                    carrier = idle.splice(fallbackIdx, 1)[0];
                }
            }
        } else {
            if (
                this.cfg.stripNegativeWeaponCarriers &&
                idle &&
                idle.length > 1 &&
                isEnemyDest
            ) {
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
            if (!carrier) {
                carrier = idle?.shift();
            }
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
        const stars = game.galaxy.stars;
        const safeOwn = ownStarIndices.filter(
            (i) =>
                !doomedStars.has(i) &&
                !(
                    this.cfg.warMachineLifecycle &&
                    this._isDyingWarMachine(game, stars[i])
                ),
        );
        if (!safeOwn.length) return 0;
        const S = stars.length;
        const pid = player._id.toString();
        let builtWarpGates = 0;

        if (isFirstTick) {
            const totalCredits = player.credits ?? 0;
            const baseEcoHold = Math.floor(totalCredits * normSplit[2]);
            let sciBudget = Math.floor(totalCredits * normSplit[0]);
            let indBudget = Math.floor(totalCredits * normSplit[1]);
            let wgBudget = Math.floor(totalCredits * normSplit[3]);
            let plannedFirst = sciBudget + indBudget + wgBudget;

            // S15: Economy deficit catch-up — if Tick-19 Economy fell short of its
            // planned hold in the previous cycle (e.g., mid-cycle emergency spending
            // or reserve overspend), shift up to `ecoDeficitMaxShiftFrac` of this
            // cycle's Tick-1 (Sci+Ind+WG) budget back into `cycleEcoHold`.
            let ecoHoldTarget = baseEcoHold;
            if (
                this.cfg.ecoDeficitCatchup &&
                this.cfg.ecoDeficitMaxShiftFrac > 0
            ) {
                const priorDeficit = Math.max(
                    0,
                    Math.floor(this.cycleEcoDeficit.get(player) ?? 0),
                );
                if (priorDeficit > 0) {
                    const shiftFrac = Math.min(
                        1.0,
                        Math.max(0, this.cfg.ecoDeficitMaxShiftFrac),
                    );
                    const maxShiftFromFirst = Math.floor(
                        plannedFirst * shiftFrac,
                    );
                    const headroom = Math.max(0, totalCredits - baseEcoHold);
                    const catchup = Math.min(
                        priorDeficit,
                        maxShiftFromFirst,
                        headroom,
                    );
                    if (catchup > 0 && plannedFirst > 0) {
                        const keepScale = Math.max(
                            0,
                            (plannedFirst - catchup) / plannedFirst,
                        );
                        sciBudget = Math.floor(sciBudget * keepScale);
                        indBudget = Math.floor(indBudget * keepScale);
                        wgBudget = Math.floor(wgBudget * keepScale);
                        plannedFirst = sciBudget + indBudget + wgBudget;
                        ecoHoldTarget = baseEcoHold + catchup;
                    }
                    const remainingDeficit = Math.max(
                        0,
                        priorDeficit - catchup,
                    );
                    this.cycleEcoDeficit.set(player, remainingDeficit);
                    this.activeOptions?.onCycleEcoDeficitChange?.(
                        remainingDeficit,
                    );
                }
            }
            this.cycleEcoHold.set(player, ecoHoldTarget);

            const maxFirstSpend = Math.max(0, totalCredits - claimReserve);
            const firstShare = normSplit[0] + normSplit[1] + normSplit[3];
            if (maxFirstSpend <= 0 || firstShare <= 0) return 0;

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
            const plannedEcoHold = Math.max(
                0,
                Math.floor(this.cycleEcoHold.get(player) ?? 0),
            );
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

            // S15: Measure unpaid Economy shortfall relative to Tick-1's planned
            // `cycleEcoHold` (ignoring unspent upgrade-cost rounding dust inside
            // `ecoBudget`, which carries into next cycle's cash balance anyway).
            if (
                this.cfg.ecoDeficitCatchup &&
                this.cfg.ecoDeficitMaxShiftFrac > 0 &&
                plannedEcoHold > 0
            ) {
                const shortfall = Math.max(0, plannedEcoHold - ecoBudget);
                const carried = Math.max(
                    0,
                    Math.floor(this.cycleEcoDeficit.get(player) ?? 0),
                );
                const maxCarry = Math.max(
                    plannedEcoHold,
                    Math.floor(plannedEcoHold * 1.5),
                );
                const nextDeficit = Math.min(maxCarry, carried + shortfall);
                this.cycleEcoDeficit.set(player, nextDeficit);
                this.activeOptions?.onCycleEcoDeficitChange?.(nextDeficit);
            }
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

        // Precompute other players' owned stars for frontier contestation distance (#3)
        // and industry-star arrays for S10b (`holdExposureCutoff`).
        const otherOwned: number[] = [];
        const ownIndStars: number[] = [];
        const enemyIndStars: number[] = [];
        for (let i = 0; i < S; i++) {
            const owner = stars[i].ownedByPlayerId;
            if (!owner) continue;
            if (owner.toString() === pid) {
                if ((stars[i].infrastructure?.industry ?? 0) > 0) {
                    ownIndStars.push(i);
                }
            } else {
                otherOwned.push(i);
                if (
                    this._isEnemy(game, player, owner) &&
                    (stars[i].infrastructure?.industry ?? 0) > 0
                ) {
                    enemyIndStars.push(i);
                }
            }
        }
        const ownHoldRef = ownIndStars.length > 0 ? ownIndStars : ownStarIndices;
        const enemyHoldRef =
            enemyIndStars.length > 0
                ? enemyIndStars
                : otherOwned.filter((o) =>
                      this._isEnemy(game, player, stars[o].ownedByPlayerId),
                  );

        // S10c: Precompute visible enemy claim carriers inbound to unowned neutral stars.
        const enemyInboundToNeutral = new Map<
            number,
            { ships: number; eta: number }
        >();
        if (
            this.cfg.contestedClaimHedge &&
            this.cfg.contestedClaimHedgeMult > 0
        ) {
            const starIdxById = new Map<string, number>();
            for (let i = 0; i < S; i++) {
                starIdxById.set(stars[i]._id.toString(), i);
            }
            for (const c of game.galaxy.carriers) {
                if (c.orbiting != null || !c.waypoints?.length || c.isGift) {
                    continue;
                }
                if (!this._isEnemy(game, player, c.ownedByPlayerId)) continue;
                const dIdx = starIdxById.get(
                    c.waypoints[0].destination.toString(),
                );
                if (dIdx === undefined || stars[dIdx].ownedByPlayerId) continue;
                const eta =
                    this.container.waypointService.calculateWaypointTicksEta(
                        game,
                        c,
                        c.waypoints[0],
                    ) || 1;
                const prev = enemyInboundToNeutral.get(dIdx);
                const ships = c.ships ?? 1;
                if (!prev) {
                    enemyInboundToNeutral.set(dIdx, { ships, eta });
                } else {
                    enemyInboundToNeutral.set(dIdx, {
                        ships: prev.ships + ships,
                        eta: Math.min(prev.eta, eta),
                    });
                }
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

            // S10b: Skip indefensible overextensions where an enemy industry star is
            // much closer than BOTH our nearest industry star and nearest owned star (PR #92 cutoff).
            if (this.cfg.holdExposureCutoff > 0 && enemyHoldRef.length > 0) {
                let myIndDist = Infinity;
                for (const u of ownHoldRef) {
                    const d = distMatrix[u * S + t];
                    if (d < myIndDist) myIndDist = d;
                }
                let myAnyOwnDist = Infinity;
                for (const u of ownStarIndices) {
                    const d = distMatrix[u * S + t];
                    if (d < myAnyOwnDist) myAnyOwnDist = d;
                }
                let enemyIndDist = Infinity;
                for (const e of enemyHoldRef) {
                    const d = distMatrix[e * S + t];
                    if (d < enemyIndDist) enemyIndDist = d;
                }
                if (
                    Number.isFinite(enemyIndDist) &&
                    Number.isFinite(myIndDist) &&
                    myIndDist > 0 &&
                    myAnyOwnDist > 0 &&
                    enemyIndDist / myIndDist < this.cfg.holdExposureCutoff &&
                    enemyIndDist / myAnyOwnDist < this.cfg.holdExposureCutoff
                ) {
                    continue;
                }
            }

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

        const contestNeedFor = (c: { ships: number; eta: number }) =>
            Math.max(
                c.ships + 2,
                Math.ceil(c.ships * this.cfg.contestedClaimHedgeMult) + 1,
            );

        // S14: Track earliest arrival ETA and scheduled dropped/parked seed ships
        // at each unowned star from already-committed claim carriers so redundant
        // fork carriers are deferred until the fork star is actually captured.
        const committedArrivalEta = new Map<number, number>();
        const committedDropShipsAt = new Map<number, number>();
        const deferredBranchesAt = new Map<number, Set<number>>();
        const deferredShipsAt = new Map<number, number>();
        if (this.cfg.deferForkClaimCarriers) {
            const ws = this.container.waypointService;
            for (const car of game.galaxy.carriers) {
                if (
                    car.ownedByPlayerId?.toString() !== pid ||
                    car.isGift ||
                    !car.waypoints?.length
                ) {
                    continue;
                }
                let cumEta = 0;
                let remShips = Math.max(1, Math.floor(car.ships ?? 1));
                let prevIdx = -1;
                for (let wi = 0; wi < car.waypoints.length; wi++) {
                    const wp = car.waypoints[wi];
                    const dstIdx = starIndexOf.get(wp.destination.toString());
                    if (dstIdx === undefined) break;
                    if (wi === 0) {
                        cumEta +=
                            ws.calculateWaypointTicksEta(game, car, wp) || 1;
                    } else if (prevIdx >= 0) {
                        cumEta += this._hopTicks(
                            game,
                            player,
                            distMatrix,
                            S,
                            prevIdx,
                            dstIdx,
                        );
                    }
                    const isLastWp = wi === car.waypoints.length - 1;
                    let droppedHere = 0;
                    if (isLastWp) {
                        // Carrier stops at its final waypoint, leaving all remaining
                        // ships (and the carrier itself) available there.
                        if (
                            wp.action !== "collectAll" &&
                            wp.action !== "collect" &&
                            wp.action !== "collectAllBut"
                        ) {
                            droppedHere = remShips;
                        }
                    } else if (wp.action === "drop") {
                        droppedHere = Math.min(
                            Math.max(0, remShips - 1),
                            Math.max(0, Math.floor(wp.actionShips ?? 0)),
                        );
                        remShips -= droppedHere;
                    } else if (wp.action === "dropAll") {
                        droppedHere = Math.max(0, remShips - 1);
                        remShips -= droppedHere;
                    }
                    if (!stars[dstIdx].ownedByPlayerId) {
                        const prevEta = committedArrivalEta.get(dstIdx);
                        if (prevEta === undefined || cumEta < prevEta) {
                            committedArrivalEta.set(dstIdx, cumEta);
                        }
                        if (droppedHere > 0) {
                            committedDropShipsAt.set(
                                dstIdx,
                                (committedDropShipsAt.get(dstIdx) ?? 0) +
                                    droppedHere,
                            );
                        }
                    }
                    prevIdx = dstIdx;
                }
            }
        }

        // Helper: reconstruct [src, ..., dst] star index path from `claimGraph.prev`.
        const traceClaimPath = (src: number, dst: number): number[] | null => {
            if (src < 0 || dst < 0 || !claimGraph.prev) return null;
            const row = src * S;
            const rev: number[] = [dst];
            let cur = dst;
            for (let step = 0; step < S && cur !== src; step++) {
                const p = claimGraph.prev[row + cur];
                if (p < 0) return null;
                rev.push(p);
                cur = p;
            }
            if (cur !== src) return null;
            rev.reverse();
            return rev;
        };

        for (const { target } of candidates) {
            if ((committedTargets.get(target) ?? 0) > 0) continue;
            const contestedTarget =
                this.cfg.contestedClaimHedge &&
                this.cfg.contestedClaimHedgeMult > 0
                    ? enemyInboundToNeutral.get(target)
                    : undefined;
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
                const minNeeded =
                    contestedTarget && eta >= contestedTarget.eta - 1
                        ? contestNeedFor(contestedTarget)
                        : 1;
                const canCarry =
                    (idleCarriersAt.get(u)?.length ?? 0) > 0 ||
                    this._canBuildCarrier(
                        game,
                        player,
                        stars[u],
                        ownCarrierCount,
                        carrierReserve,
                    );
                if (surplus >= minNeeded && canCarry) {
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

            // S14: Defer buying a fork carrier if `wps` traverses an already-committed
            // unowned intermediate star `r_m` that our existing/trunk carrier reaches
            // no later than we would AND is already scheduled to drop seed ships there.
            // Only bypass deferral when `bestSrc` has a truly spare free idle carrier
            // beyond all remaining distinct direct first-hop trunks from `bestSrc`.
            if (this.cfg.deferForkClaimCarriers && wps.length >= 2) {
                let cumEta = 0;
                let prevNode = bestSrc;
                let deferred = false;
                for (let wi = 0; wi < wps.length - 1; wi++) {
                    const midIdx = starIndexOf.get(
                        wps[wi].destination.toString(),
                    );
                    if (midIdx === undefined) break;
                    cumEta += this._hopTicks(
                        game,
                        player,
                        distMatrix,
                        S,
                        prevNode,
                        midIdx,
                    );
                    prevNode = midIdx;
                    if (stars[midIdx].ownedByPlayerId) continue;
                    const commEta = committedArrivalEta.get(midIdx);
                    if (commEta === undefined || commEta > cumEta) continue;

                    const exitChild = starIndexOf.get(
                        wps[wi + 1].destination.toString(),
                    );
                    const needForBranch =
                        contestedTarget && bestEta >= contestedTarget.eta - 1
                            ? contestNeedFor(contestedTarget)
                            : 1;
                    const branches = deferredBranchesAt.get(midIdx);
                    const alreadyCoveringChild =
                        exitChild !== undefined &&
                        (branches?.has(exitChild) ?? false);
                    const extraNeed =
                        alreadyCoveringChild && needForBranch <= 1
                            ? 0
                            : needForBranch;
                    const availDrop =
                        (committedDropShipsAt.get(midIdx) ?? 0) -
                        (deferredShipsAt.get(midIdx) ?? 0);
                    if (availDrop < extraNeed) continue;

                    const idleHere = idleCarriersAt.get(bestSrc)?.length ?? 0;
                    let hasSpareFreeCarrier = false;
                    if (idleHere > 0) {
                        const directFirstHops = new Set<number>();
                        for (const c of candidates) {
                            if ((committedTargets.get(c.target) ?? 0) > 0) {
                                continue;
                            }
                            if (fastestSrc[c.target] !== bestSrc) continue;
                            const firstHop =
                                claimGraph.nextHop[bestSrc * S + c.target];
                            if (
                                firstHop >= 0 &&
                                (committedTargets.get(firstHop) ?? 0) <= 0
                            ) {
                                directFirstHops.add(firstHop);
                            }
                        }
                        hasSpareFreeCarrier = idleHere > directFirstHops.size;
                    }
                    if (!hasSpareFreeCarrier) {
                        if (exitChild !== undefined) {
                            let set = deferredBranchesAt.get(midIdx);
                            if (!set) {
                                set = new Set<number>();
                                deferredBranchesAt.set(midIdx, set);
                            }
                            set.add(exitChild);
                        }
                        if (extraNeed > 0) {
                            deferredShipsAt.set(
                                midIdx,
                                (deferredShipsAt.get(midIdx) ?? 0) + extraNeed,
                            );
                        }
                        deferred = true;
                        break;
                    }
                }
                if (deferred) continue;
            }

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

            const wpStarIdx = wps.map(
                (w) => starIndexOf.get(w.destination.toString()) ?? -1,
            );
            const wpSet = new Set(wpStarIdx);

            // Identify intermediate unclaimed waypoints on a multi-hop bridge that
            // have additional unclaimed side-branches outside `withinOwnHs`.
            let bridgeDropIndices: number[] = [];
            if (wps.length >= 2) {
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

            // S14: Count exact deferred fork leaf drops required at each unowned
            // intermediate waypoint on `wps` so all exiting side-branches receive
            // seed ships on the fork star's capture tick with zero ETA penalty.
            const deferredDropNeeds = new Map<number, number>();
            const deferredByThisRoute = new Set<number>();
            if (this.cfg.deferForkClaimCarriers && wps.length >= 2) {
                const wpIndexByStar = new Map<number, number>();
                const wpArrivalEta = new Float32Array(wps.length);
                let accEta = 0;
                let prevN = bestSrc;
                for (let m = 0; m < wps.length; m++) {
                    const sIdx = wpStarIdx[m];
                    if (sIdx >= 0) {
                        accEta += this._hopTicks(
                            game,
                            player,
                            distMatrix,
                            S,
                            prevN,
                            sIdx,
                        );
                        wpArrivalEta[m] = accEta;
                        wpIndexByStar.set(sIdx, m);
                        prevN = sIdx;
                    }
                }
                const exitingByWp = new Map<number, Set<number>>();
                for (const c of candidates) {
                    if (wpSet.has(c.target)) continue;
                    if ((committedTargets.get(c.target) ?? 0) > 0) continue;
                    const srcC = fastestSrc[c.target];
                    if (srcC < 0) continue;
                    const path = traceClaimPath(srcC, c.target);
                    if (!path || path.length < 3) continue;
                    // Find deepest unowned intermediate waypoint on `wps` along `path`
                    // that this carrier reaches no later than `srcC`.
                    let forkWp = -1;
                    for (let pi = 1; pi < path.length - 1; pi++) {
                        const node = path[pi];
                        const m = wpIndexByStar.get(node);
                        if (
                            m !== undefined &&
                            m < wps.length - 1 &&
                            !stars[node].ownedByPlayerId &&
                            wpArrivalEta[m] <=
                                claimGraph.ticks[srcC * S + node]
                        ) {
                            forkWp = m;
                        }
                    }
                    if (forkWp >= 0) {
                        let set = exitingByWp.get(forkWp);
                        if (!set) {
                            set = new Set<number>();
                            exitingByWp.set(forkWp, set);
                        }
                        set.add(c.target);
                        deferredByThisRoute.add(c.target);
                    }
                }
                // Count leaves (nodes not acting as parent of another node in `exitSet`)
                // so a 3-star linear side-chain drops 1 ship, while 3 separate leaves drop 3.
                for (const [m, exitSet] of exitingByWp.entries()) {
                    const parentsInSet = new Set<number>();
                    for (const k of exitSet) {
                        const srcK = fastestSrc[k];
                        const p =
                            srcK >= 0 && claimGraph.prev
                                ? claimGraph.prev[srcK * S + k]
                                : -1;
                        if (p >= 0 && exitSet.has(p)) {
                            parentsInSet.add(p);
                        }
                    }
                    let shipsAtFork = 0;
                    for (const k of exitSet) {
                        if (parentsInSet.has(k)) continue;
                        const contK =
                            this.cfg.contestedClaimHedge &&
                            this.cfg.contestedClaimHedgeMult > 0
                                ? enemyInboundToNeutral.get(k)
                                : undefined;
                        shipsAtFork +=
                            contK && bestEtaAt[k] >= contK.eta - 1
                                ? contestNeedFor(contK)
                                : 1;
                    }
                    if (shipsAtFork > 0) {
                        deferredDropNeeds.set(m, shipsAtFork);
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
            let totalPlannedDrops = 0;
            const combinedDropNeeds = new Map<number, number>();
            for (const m of bridgeDropIndices) {
                combinedDropNeeds.set(m, 1);
            }
            for (const [m, need] of deferredDropNeeds.entries()) {
                combinedDropNeeds.set(
                    m,
                    Math.max(combinedDropNeeds.get(m) ?? 0, need),
                );
            }
            for (const need of combinedDropNeeds.values()) {
                totalPlannedDrops += need;
            }
            const seedCap = this.cfg.deferForkClaimCarriers
                ? Math.max(
                      this.cfg.maxSubtreeSeedShips,
                      1 + Math.min(totalPlannedDrops, 8),
                  )
                : this.cfg.maxSubtreeSeedShips;
            let desiredShips = Math.min(
                seedCap,
                branchShips + totalPlannedDrops,
            );

            // S10c: If a visible enemy carrier is racing to any unowned star on this
            // claim route, hedge with enough ships to win the tie-breaker/combat AND
            // survive with >= 1 ship to keep claiming downstream stars. If the source
            // cannot meet `needToWin`, truncate the route before that contested hop
            // (or abort completely if hop 0 is unwinnable).
            let contestMinShips = 1;
            let abortClaim = false;
            if (
                this.cfg.contestedClaimHedge &&
                this.cfg.contestedClaimHedgeMult > 0 &&
                enemyInboundToNeutral.size > 0
            ) {
                let cumEta = 0;
                let prevNode = bestSrc;
                for (let wi = 0; wi < wps.length; wi++) {
                    const dstIdx = starIndexOf.get(
                        wps[wi].destination.toString(),
                    );
                    if (dstIdx === undefined) break;
                    cumEta += this._hopTicks(
                        game,
                        player,
                        distMatrix,
                        S,
                        prevNode,
                        dstIdx,
                    );
                    const contested = enemyInboundToNeutral.get(dstIdx);
                    if (contested && cumEta >= contested.eta - 1) {
                        // Need enough ships to beat `contested.ships` cleanly (even if
                        // enemy gets defender bonus) and still have >= 1 ship left.
                        const needToWin = contestNeedFor(contested);
                        if (surplus < needToWin) {
                            if (wi === 0) {
                                abortClaim = true;
                            } else {
                                wps.splice(wi);
                                bridgeDropIndices = bridgeDropIndices.filter(
                                    (m) => m < wps.length - 1,
                                );
                                for (const m of Array.from(
                                    combinedDropNeeds.keys(),
                                )) {
                                    if (m >= wps.length - 1) {
                                        combinedDropNeeds.delete(m);
                                    }
                                }
                            }
                            break;
                        }
                        if (needToWin > contestMinShips) {
                            contestMinShips = needToWin;
                        }
                    }
                    prevNode = dstIdx;
                }
                if (contestMinShips > desiredShips) {
                    desiredShips = contestMinShips;
                }
            }
            if (abortClaim || !wps.length) continue;

            // Seed ships are a hedge; never let them starve another claim this
            // star is the fastest source for (each needs one ship to leave on
            // time), which would push it to a slower source. With S14 enabled,
            // candidates riding on this carrier as deferred forks are passengers,
            // not separate pending launches from `bestSrc`.
            const routeStars = new Set<number>();
            for (const w of wps) {
                const i = starIndexOf.get(w.destination.toString());
                if (i !== undefined) routeStars.add(i);
            }
            let pending = 0;
            for (const c of candidates) {
                if (routeStars.has(c.target)) continue;
                if ((committedTargets.get(c.target) ?? 0) > 0) continue;
                if (deferredByThisRoute.has(c.target)) continue;
                if (fastestSrc[c.target] === bestSrc) pending++;
            }
            const seedRoom = Math.max(0, surplus - 1 - pending);
            const postTruncDrops = Array.from(
                combinedDropNeeds.values(),
            ).reduce((a, b) => a + b, 0);
            const contestPlusDrops =
                this.cfg.deferForkClaimCarriers && contestMinShips > 1
                    ? Math.min(surplus, contestMinShips + postTruncDrops)
                    : contestMinShips;
            const send =
                contestMinShips > 1
                    ? Math.min(
                          surplus,
                          Math.max(
                              contestPlusDrops,
                              1 +
                                  Math.min(
                                      Math.max(0, desiredShips - 1),
                                      seedRoom,
                                  ),
                          ),
                      )
                    : Math.min(
                          surplus,
                          1 + Math.min(Math.max(0, desiredShips - 1), seedRoom),
                      );

            // Emit `drop` seed waypoints when the carrier has surplus ships to still
            // arrive at the final `target` with >= 1 ship.
            let spareForDrops = Math.max(0, send - 1);
            const dropEntries = Array.from(combinedDropNeeds.entries()).sort(
                (a, b) => a[0] - b[0],
            );
            for (const [m, need] of dropEntries) {
                if (spareForDrops <= 0 || m >= wps.length - 1) break;
                const dropAmt = Math.min(spareForDrops, need);
                if (dropAmt > 0) {
                    wps[m].action = "drop";
                    wps[m].actionShips = dropAmt;
                    spareForDrops -= dropAmt;
                }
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
                let cumEta = 0;
                let prevNode = bestSrc;
                let remShips = res.shipsSent;
                for (let wi = 0; wi < wps.length; wi++) {
                    const wp = wps[wi];
                    const idx =
                        starIndexOf.get(wp.destination.toString()) ?? -1;
                    if (idx >= 0) {
                        committedTargets.set(idx, res.shipsSent);
                        if (this.cfg.deferForkClaimCarriers) {
                            cumEta += this._hopTicks(
                                game,
                                player,
                                distMatrix,
                                S,
                                prevNode,
                                idx,
                            );
                            const isLast = wi === wps.length - 1;
                            let dropped = 0;
                            if (isLast) {
                                dropped = remShips;
                            } else if (wp.action === "drop") {
                                dropped = Math.min(
                                    Math.max(0, remShips - 1),
                                    Math.max(0, wp.actionShips ?? 0),
                                );
                                remShips -= dropped;
                            }
                            if (!stars[idx].ownedByPlayerId) {
                                const prevEta = committedArrivalEta.get(idx);
                                if (prevEta === undefined || cumEta < prevEta) {
                                    committedArrivalEta.set(idx, cumEta);
                                }
                                if (dropped > 0) {
                                    committedDropShipsAt.set(
                                        idx,
                                        (committedDropShipsAt.get(idx) ?? 0) +
                                            dropped,
                                    );
                                }
                            }
                            prevNode = idx;
                        }
                    }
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
            let routeIndices: number[] | null = null;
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
                routeIndices = [fromIdx, bestTarget];
            } else {
                // Multi-hop repositioning fallback: if no unclaimed star is
                // directly reachable from `fromIdx`, search over friendly
                // non-doomed stars using this scout's boosted `maxJump` to find
                // the fastest route `fromIdx -> ... -> launchStar -> target`.
                const ownNodes: number[] = [fromIdx];
                const seenOwn = new Set<number>([fromIdx]);
                for (const u of ownStarIndices) {
                    if (doomedStars.has(u) || seenOwn.has(u)) continue;
                    seenOwn.add(u);
                    ownNodes.push(u);
                }
                const M = ownNodes.length;
                const distToNode = new Float64Array(M).fill(Infinity);
                const prevNode = new Int32Array(M).fill(-1);
                const visited = new Uint8Array(M);
                distToNode[0] = 0;

                for (let step = 0; step < M; step++) {
                    let cur = -1;
                    let curBest = Infinity;
                    for (let i = 0; i < M; i++) {
                        if (!visited[i] && distToNode[i] < curBest) {
                            curBest = distToNode[i];
                            cur = i;
                        }
                    }
                    if (cur < 0 || !Number.isFinite(curBest)) break;
                    visited[cur] = 1;
                    const u = ownNodes[cur];
                    for (let j = 0; j < M; j++) {
                        if (visited[j]) continue;
                        const v = ownNodes[j];
                        if (distMatrix[u * S + v] > maxJump) continue;
                        if (this.activeBlockedEdges?.has(`${u}->${v}`)) continue;
                        const nd =
                            curBest +
                            this._hopTicks(game, player, distMatrix, S, u, v);
                        if (nd < distToNode[j]) {
                            distToNode[j] = nd;
                            prevNode[j] = cur;
                        }
                    }
                }

                let bestLaunchNode = -1;
                let bestBeyondHs = false;
                let bestTotalTicks = Infinity;
                for (const t of freeIndices) {
                    if ((committedTargets.get(t) ?? 0) > 0) continue;
                    const isBeyondHs = withinOwnHs[t] === 0;
                    if (bestBeyondHs && !isBeyondHs) continue;
                    for (let i = 1; i < M; i++) {
                        if (!Number.isFinite(distToNode[i])) continue;
                        const u = ownNodes[i];
                        if (distMatrix[u * S + t] > maxJump) continue;
                        if (this.activeBlockedEdges?.has(`${u}->${t}`)) continue;
                        const totalTicks =
                            distToNode[i] +
                            this._hopTicks(game, player, distMatrix, S, u, t);
                        if (
                            (isBeyondHs && !bestBeyondHs) ||
                            totalTicks < bestTotalTicks
                        ) {
                            bestBeyondHs = isBeyondHs;
                            bestTotalTicks = totalTicks;
                            bestLaunchNode = i;
                            bestTarget = t;
                        }
                    }
                }

                if (bestTarget >= 0 && bestLaunchNode >= 0) {
                    const rev: number[] = [bestTarget];
                    let cur = bestLaunchNode;
                    while (cur >= 0) {
                        rev.push(ownNodes[cur]);
                        cur = prevNode[cur];
                    }
                    rev.reverse();
                    routeIndices = rev;
                }
            }

            if (bestTarget >= 0 && routeIndices && routeIndices.length >= 2) {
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
                const waypoints = routeIndices.slice(0, -1).map((fromNode, h) => {
                    const isLastHop = h === routeIndices!.length - 2;
                    return {
                        source: stars[fromNode]._id,
                        destination: stars[routeIndices![h + 1]]._id,
                        action: (isLastHop &&
                        this.cfg.stripNegativeWeaponCarriers &&
                        car.specialistId === SPEC_EXPLORER
                            ? "dropAll"
                            : "nothing") as "dropAll" | "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    };
                });
                try {
                    await c.saveWaypointsService.saveWaypointsForCarrier(
                        game,
                        player,
                        car,
                        waypoints,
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
        allowCarrierSpec = false,
        priorWaves: IncomingWave[] = [],
        committedArrivals: { eta: number; ships: number }[] = [],
    ): Promise<number | null> {
        if (game.settings.specialGalaxy.specialistCost === "none") return null;
        const generalized =
            this.cfg.defensiveSpecialistTriage &&
            this.cfg.defensiveSpecMinEmpireShare < 1.0;
        if (!generalized && defStar.specialistId != null) return null;

        const pid = player._id.toString();
        const defId = defStar._id.toString();
        const orbitingNoSpec =
            generalized && allowCarrierSpec
                ? game.galaxy.carriers.find(
                      (c) =>
                          c.orbiting?.toString() === defId &&
                          c.ownedByPlayerId?.toString() === pid &&
                          c.specialistId == null &&
                          !c.isGift &&
                          !this._isCarrierPinned(c) &&
                          !(
                              c.waypoints &&
                              c.waypoints.length > 0 &&
                              (c.waypoints[0].delayTicks ?? 0) === 0
                          ),
                  )
                : undefined;

        const canTryStar =
            defStar.specialistId == null &&
            !this.container.starDataService.isDeadStar(defStar);
        if (!canTryStar && !orbitingNoSpec) return null;

        if (generalized) {
            const scale = this.activeEmpireScale;
            const orbitingShips = game.galaxy.carriers
                .filter(
                    (c) =>
                        c.orbiting?.toString() === defId &&
                        c.ownedByPlayerId?.toString() === pid &&
                        !c.isGift,
                )
                .reduce((a, c) => a + (c.ships ?? 0), 0);
            const totalDefShips =
                Math.floor(defStar.shipsActual ?? defStar.ships ?? 0) +
                orbitingShips +
                committedDefShips;
            const infraTotal =
                (defStar.infrastructure?.economy ?? 0) +
                (defStar.infrastructure?.industry ?? 0) +
                (defStar.infrastructure?.science ?? 0);
            const minShips = Math.max(
                6,
                Math.floor(
                    scale.myTotalShips * this.cfg.defensiveSpecMinEmpireShare,
                ),
            );
            const minInfra = Math.max(
                2,
                Math.floor(
                    scale.myTotalInfra * this.cfg.defensiveSpecMinEmpireShare,
                ),
            );
            if (
                !this.activeOptions &&
                totalDefShips < minShips &&
                infraTotal < minInfra &&
                !defStar.warpGate &&
                !defStar.homeStar
            ) {
                return null;
            }
        }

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

        type DefSpecCandidate = {
            kind: "star" | "carrier";
            spec: any;
            cost: number;
            tieBreak: number;
        };
        const candidates: DefSpecCandidate[] = [];

        if (canTryStar) {
            for (const spec of this.container.specialistService.listStar(
                game,
            )) {
                if (
                    this.container.specialistBanService.isStarSpecialistBanned(
                        game,
                        spec.id,
                    )
                ) {
                    continue;
                }
                const loc = (spec.modifiers?.local ?? {}) as any;
                const sp = (spec.modifiers?.special ?? {}) as any;
                const hasDefCombat =
                    (loc.weapons ?? 0) > 0 ||
                    (loc.defenderBonus ?? 0) > 0 ||
                    (sp.defenderBonus ?? 0) > 0 ||
                    (sp.weapons ?? 0) > 0 ||
                    (sp.deductEnemyWeapons ?? 0) > 0;
                if (!hasDefCombat) continue;
                const cost =
                    this.container.specialistService.getSpecialistActualCost(
                        game,
                        spec,
                    )[currency];
                if (cost <= 0 || balance < cost) continue;
                // Prefer non-self-destructing specialists over War Machine (id=7) on ties.
                const isDestructive = (sp.addNaturalResourcesOnTick ?? 0) < 0;
                candidates.push({
                    kind: "star",
                    spec,
                    cost,
                    tieBreak: isDestructive ? 2 : 1,
                });
            }
        }

        if (orbitingNoSpec) {
            for (const spec of this.container.specialistService.listCarrier(
                game,
            )) {
                if (
                    this.container.specialistBanService.isCarrierSpecialistBanned(
                        game,
                        spec.id,
                    )
                ) {
                    continue;
                }
                const loc = (spec.modifiers?.local ?? {}) as any;
                const sp = (spec.modifiers?.special ?? {}) as any;
                const hasDefCombat =
                    (loc.weapons ?? 0) > 0 ||
                    (loc.carrierToStarCombat?.defender?.weapons ?? 0) > 0 ||
                    (sp.deductEnemyWeapons ?? 0) > 0 ||
                    Boolean(sp.combatSwapWeaponsTechnology);
                if (!hasDefCombat) continue;
                const cost =
                    this.container.specialistService.getSpecialistActualCost(
                        game,
                        spec,
                    )[currency];
                if (cost <= 0 || balance < cost) continue;
                candidates.push({
                    kind: "carrier",
                    spec,
                    cost,
                    tieBreak: 0,
                });
            }
        }

        candidates.sort(
            (a, b) => a.cost - b.cost || a.tieBreak - b.tieBreak,
        );

        const evalNeed = () =>
            this.cfg.multiWaveDefense && priorWaves.length > 0
                ? this._shipsNeededToHoldSequential(
                      game,
                      player,
                      defStar,
                      defIdx,
                      priorWaves,
                      wave,
                      committedArrivals,
                  )
                : this._shipsNeededToHold(
                      game,
                      player,
                      defStar,
                      defIdx,
                      wave.ticksUntil,
                      wave.carriers,
                      committedDefShips,
                  );

        for (const { kind, spec, cost } of candidates) {
            let newNeeded: number;
            if (kind === "star") {
                const prevSpecId = defStar.specialistId;
                defStar.specialistId = spec.id;
                newNeeded = evalNeed();
                defStar.specialistId = prevSpecId;
            } else {
                const prevSpecId = orbitingNoSpec!.specialistId;
                orbitingNoSpec!.specialistId = spec.id;
                newNeeded = evalNeed();
                orbitingNoSpec!.specialistId = prevSpecId;
            }

            if (newNeeded <= totalReachable) {
                try {
                    if (kind === "star") {
                        await this.container.specialistHireService.hireStarSpecialist(
                            game,
                            player,
                            defStar._id,
                            spec.id,
                            this.container.statisticsService,
                        );
                    } else {
                        await this.container.specialistHireService.hireCarrierSpecialist(
                            game,
                            player,
                            orbitingNoSpec!._id,
                            spec.id,
                            this.container.statisticsService,
                        );
                    }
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
                            message: `Emergency specialist dip: hired '${spec.name}' on ${kind === "star" ? defStar.name : orbitingNoSpec!.name} (cost ${cost} ${currency === "creditsSpecialists" ? "token(s)" : "cr"}) to swing defense against inbound wave (ETA ${wave.ticksUntil}t).`,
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
        extraDefenderShips = 0,
        believedShips?: number | null,
    ): number {
        const starId = targetStar._id.toString();
        const targetOwnerStr = targetStar.ownedByPlayerId?.toString() ?? null;
        const targetOwnerPlayer = targetOwnerStr
            ? game.galaxy.players.find(
                  (p) => p._id.toString() === targetOwnerStr,
              ) ?? null
            : null;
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

        // Account for visible in-transit enemy/allied-defender carriers heading to
        // `targetStar` that will arrive on or before `ticksToArrival`.
        let inboundEnemyShips = 0;
        const defendingCarriers: Carrier[] = orbitingEnemy.slice();
        if (
            ticksToArrival > 0 &&
            (this.cfg.offenseReinforcementAware ||
                this.cfg.exactCombatAndFogSizing)
        ) {
            for (const c of game.galaxy.carriers) {
                if (
                    c.orbiting != null ||
                    !c.waypoints?.length ||
                    c.isGift ||
                    c.isScuttled
                ) {
                    continue;
                }
                const wp0 = c.waypoints[0];
                if (wp0.destination.toString() !== starId) continue;
                const cOwnerStr = c.ownedByPlayerId?.toString() ?? null;
                if (!cOwnerStr) continue;
                const defendsTarget = targetOwnerStr
                    ? cOwnerStr === targetOwnerStr ||
                      (targetOwnerPlayer != null &&
                          this._isAllied(
                              game,
                              targetOwnerPlayer,
                              c.ownedByPlayerId,
                          ))
                    : this.activeOptions?.diplomacy
                      ? !this._isAllied(game, player, c.ownedByPlayerId)
                      : this._isEnemy(game, player, c.ownedByPlayerId);
                if (!defendsTarget) continue;

                const eta =
                    this.container.waypointService.calculateWaypointTicksEta(
                        game,
                        c,
                        wp0,
                    ) || 1;
                if (eta > ticksToArrival) continue;

                const cShips = Math.max(0, c.ships ?? 0);
                if (eta === ticksToArrival || c.waypoints.length === 1) {
                    inboundEnemyShips += cShips;
                    defendingCarriers.push(c);
                } else {
                    // Carrier continues past `targetStar` before our arrival; only count
                    // ships explicitly dropped at `targetStar` (carriers must keep >= 1 ship).
                    const maxDrop = Math.max(0, cShips - 1);
                    if (wp0.action === "dropAll") {
                        inboundEnemyShips += maxDrop;
                    } else if (wp0.action === "drop") {
                        inboundEnemyShips += Math.min(
                            maxDrop,
                            Math.max(0, wp0.actionShips ?? 0),
                        );
                    } else if (wp0.action === "dropAllBut") {
                        inboundEnemyShips += Math.max(
                            0,
                            cShips - Math.max(1, wp0.actionShips ?? 1),
                        );
                    }
                }
            }
        }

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

        // S9: Do NOT treat hidden Nebula/Scrambler garrisons (ships === null) as 0!
        let baseStarShips = targetStar.shipsActual ?? targetStar.ships;
        if (baseStarShips == null) {
            if (
                this.cfg.exactCombatAndFogSizing &&
                this.cfg.hiddenGarrisonEnemyMeanMult > 0
            ) {
                if (believedShips != null && believedShips > 0) {
                    baseStarShips = believedShips;
                } else {
                    const mult = this.cfg.hiddenGarrisonEnemyMeanMult;
                    const scale = this.activeEmpireScale;
                    const cycleEst = Math.ceil(
                        this._starShipsPerCycle(game, targetStar) * mult,
                    );
                    const refStarShips =
                        scale.meanVisibleEnemyStarShips > 0
                            ? scale.meanVisibleEnemyStarShips
                            : scale.myMeanStarShips;
                    const epochEst = Math.ceil(refStarShips * mult);
                    baseStarShips = Math.max(10, cycleEst, epochEst);
                }
            } else {
                baseStarShips = 0;
            }
        }

        const defenderShips = Math.ceil(
            baseStarShips +
                shipsOnCarriers +
                inboundEnemyShips +
                produced +
                extraDefenderShips,
        );
        const defBonus =
            game.settings.specialGalaxy.defenderBonus === "enabled";

        let defWeapons = Math.max(1, techs.weapons);
        let attackerWeapons = Math.max(
            1,
            player.research.weapons.level + extraAttackerWeapons,
        );

        // S9: Account for exact Solaris defender bonus (Asteroid Field +1, star specialist
        // defenderBonus like Orbital Cannon +1, homeStar multiplier) and exact non-stacking
        // star + orbiting/inbound defending carrier weapons buffs/debuffs (max positive + min negative).
        if (this.cfg.exactCombatAndFogSizing) {
            const exactDefBonus =
                this.container.technologyService.getDefenderBonus(
                    game,
                    targetStar,
                );
            const extraDefBonus = exactDefBonus - (defBonus ? 1 : 0);
            const ownerPlayer = targetOwnerPlayer;
            const baseOwnerWep =
                ownerPlayer?.research?.weapons?.level ?? techs.weapons;
            let maxPosBuff = 0;
            let minNegDebuff = 0;
            if (targetStar.specialistId != null) {
                const starSpec = this.container.specialistService.getByIdStar(
                    targetStar.specialistId,
                );
                const sWep = (starSpec?.modifiers?.local?.weapons ?? 0) as number;
                if (sWep > maxPosBuff) maxPosBuff = sWep;
                if (sWep < minNegDebuff) minNegDebuff = sWep;
            }
            let bestEnemyDeduct = 0;
            for (const c of defendingCarriers) {
                if (c.specialistId == null) continue;
                const cSpec = this.container.specialistService.getByIdCarrier(
                    c.specialistId,
                );
                if (!cSpec?.modifiers) continue;
                const loc = (cSpec.modifiers.local ?? {}) as any;
                const sp = (cSpec.modifiers.special ?? {}) as any;
                const mod =
                    (loc.weapons ?? 0) +
                    (loc.carrierToStarCombat?.defender?.weapons ?? 0);
                if (mod > maxPosBuff) maxPosBuff = mod;
                if (mod < minNegDebuff) minNegDebuff = mod;
                if ((sp.deductEnemyWeapons ?? 0) > bestEnemyDeduct) {
                    bestEnemyDeduct = sp.deductEnemyWeapons;
                }
            }
            defWeapons = Math.max(
                1,
                baseOwnerWep + maxPosBuff + minNegDebuff + extraDefBonus,
            );
            attackerWeapons = Math.max(1, attackerWeapons - bestEnemyDeduct);
        }

        const needed =
            this.container.combatService.calculateBasic(
                {
                    ships: defenderShips,
                    weaponsLevel: defWeapons,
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

    // S8: Estimate evident visible enemy reserves belonging to `targetStar`'s owner
    // that can reinforce `targetIdx` strictly before `strikeEta`, including scanned
    // Nebula/Scrambler neighbors (`VISIBLE_NO_SHIPS`) and believed Nebula cluster stars.
    private _evidentEnemyReserves(
        game: Game,
        player: Player,
        targetIdx: number,
        strikeEta: number,
        distMatrix: Float64Array,
        enemyRangeByPid: Map<string, number>,
        starVisibility?: Uint8Array | null,
        believedShips?: (number | null)[] | null,
    ): {
        totalReserveShips: number;
        reserveShipsByStar: Map<number, number>;
        rawReserveShipsByStar: Map<number, number>;
    } {
        const reserveShipsByStar = new Map<number, number>();
        const rawReserveShipsByStar = new Map<number, number>();
        let totalReserveShips = 0;
        const baseWeight = this.cfg.offenseEnemyReserveWeight;
        if (strikeEta <= 1 || baseWeight <= 0) {
            return {
                totalReserveShips,
                reserveShipsByStar,
                rawReserveShipsByStar,
            };
        }
        const stars = game.galaxy.stars;
        const S = stars.length;
        const targetOwner = stars[targetIdx].ownedByPlayerId;
        if (!targetOwner) {
            return {
                totalReserveShips,
                reserveShipsByStar,
                rawReserveShipsByStar,
            };
        }
        const ePid = targetOwner.toString();
        const eRange = enemyRangeByPid.get(ePid) ?? 0;
        if (eRange <= 0) {
            return {
                totalReserveShips,
                reserveShipsByStar,
                rawReserveShipsByStar,
            };
        }
        const ePlayer = game.galaxy.players.find(
            (p) => p._id.toString() === ePid,
        );
        if (!ePlayer) {
            return {
                totalReserveShips,
                reserveShipsByStar,
                rawReserveShipsByStar,
            };
        }

        // S19a/S19b: Pre-takeover AFK seats do not dispatch reinforcements;
        // built-in AI seats optionally use a discounted reserve scale when aiBlitzMeta is enabled.
        let weight = baseWeight;
        if (this.cfg.afkBlitzMeta && isSuspectedAfkPlayer(game, ePlayer)) {
            return {
                totalReserveShips: 0,
                reserveShipsByStar,
                rawReserveShipsByStar,
            };
        }
        if (this.cfg.aiBlitzMeta && isAIControlledPlayer(ePlayer)) {
            weight =
                baseWeight *
                Math.max(0, Math.min(1, this.cfg.aiEnemyReserveScale));
        }

        const orbitingByStarId = new Map<string, number>();
        for (const c of game.galaxy.carriers) {
            if (!c.orbiting || c.ownedByPlayerId?.toString() !== ePid) continue;
            const sid = c.orbiting.toString();
            orbitingByStarId.set(
                sid,
                (orbitingByStarId.get(sid) ?? 0) + (c.ships ?? 0),
            );
        }

        const hiddenReserveEstimate = (r: number): number => {
            const b = believedShips?.[r];
            if (b != null && b > 0) return Math.ceil(b);
            const raw = stars[r].shipsActual ?? stars[r].ships;
            if (raw != null && raw > 0) return Math.floor(raw);
            if (
                this.cfg.exactCombatAndFogSizing &&
                this.cfg.hiddenGarrisonEnemyMeanMult > 0
            ) {
                const mult = this.cfg.hiddenGarrisonEnemyMeanMult;
                const scale = this.activeEmpireScale;
                const cycleEst = Math.ceil(
                    this._starShipsPerCycle(game, stars[r]) * mult,
                );
                const refStarShips =
                    scale.meanVisibleEnemyStarShips > 0
                        ? scale.meanVisibleEnemyStarShips
                        : scale.myMeanStarShips;
                return Math.max(10, cycleEst, Math.ceil(refStarShips * mult));
            }
            return 0;
        };

        const targetBaseShips =
            stars[targetIdx].shipsActual ??
            stars[targetIdx].ships ??
            believedShips?.[targetIdx] ??
            0;
        const targetDefShips =
            Math.floor(targetBaseShips) +
            (orbitingByStarId.get(stars[targetIdx]._id.toString()) ?? 0);
        const minReserveShips = Math.max(5, Math.floor(targetDefShips * 0.15));

        for (let r = 0; r < S; r++) {
            if (r === targetIdx) continue;
            if (stars[r].ownedByPlayerId?.toString() !== ePid) continue;
            const visR = starVisibility != null ? starVisibility[r] : VISIBLE;
            const isVisibleFull = visR === VISIBLE;
            const isVisibleHiddenShips = visR === VISIBLE_NO_SHIPS;
            const isBelievedNebula =
                Boolean(stars[r].isNebula) &&
                ((believedShips?.[r] ?? 0) > 0 ||
                    (stars[r].ships == null && stars[r].shipsActual == null));
            if (
                !isVisibleFull &&
                !isVisibleHiddenShips &&
                !isBelievedNebula
            ) {
                continue;
            }
            if (
                isVisibleFull &&
                stars[r].ships == null &&
                stars[r].shipsActual == null &&
                !isBelievedNebula
            ) {
                continue;
            }
            const rSid = stars[r]._id.toString();
            if (distMatrix[r * S + targetIdx] > eRange) continue;
            const rEta = this._hopTicks(
                game,
                ePlayer,
                distMatrix,
                S,
                r,
                targetIdx,
            );
            // Reactive defender needs at least 1 tick to dispatch after observing launch.
            if (rEta >= strikeEta) continue;
            const hasKnownShips =
                isVisibleFull &&
                (stars[r].shipsActual != null || stars[r].ships != null);
            const baseR = hasKnownShips
                ? Math.floor(stars[r].shipsActual ?? stars[r].ships ?? 0)
                : hiddenReserveEstimate(r);
            const rShips = baseR + (orbitingByStarId.get(rSid) ?? 0);
            if (rShips >= minReserveShips) {
                rawReserveShipsByStar.set(r, rShips);
                const weighted = Math.round(rShips * weight);
                if (weighted > 0) {
                    reserveShipsByStar.set(r, weighted);
                    totalReserveShips += weighted;
                }
            }
        }
        return {
            totalReserveShips,
            reserveShipsByStar,
            rawReserveShipsByStar,
        };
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

        // S19a/S19b: Precompute pre-takeover AFK and built-in AI enemy sets once per tick.
        const aiControlledPids = new Set<string>();
        const suspectedAfkPids = new Set<string>();
        if (this.cfg.afkBlitzMeta || this.cfg.aiBlitzMeta) {
            const myPid = player._id.toString();
            for (const opp of game.galaxy.players) {
                const oPid = opp._id.toString();
                if (oPid === myPid || opp.defeated) continue;
                if (this.cfg.aiBlitzMeta && isAIControlledPlayer(opp)) {
                    aiControlledPids.add(oPid);
                } else if (
                    this.cfg.afkBlitzMeta &&
                    isSuspectedAfkPlayer(game, opp)
                ) {
                    suspectedAfkPids.add(oPid);
                }
            }
        }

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

        const traceHook = this.activeOptions?.onOffenseTrace;
        const traceByTarget = traceHook
            ? new Map<number, TacticalOffenseTraceEntry>()
            : null;
        const formatReserveBreakdown = (
            rm: Map<number, number> | null | undefined,
        ) => {
            if (!rm) return [];
            const out: TacticalOffenseTraceEntry["reserveBreakdown"] = [];
            for (const [rIdx, rShips] of rm) {
                out.push({
                    starIndex: rIdx,
                    starName: stars[rIdx].name,
                    isNebula: Boolean(stars[rIdx].isNebula),
                    visibility:
                        starVisibility != null ? starVisibility[rIdx] : null,
                    ships: rShips,
                });
            }
            return out;
        };

        const targets: {
            target: number;
            score: number;
            desire: number;
            baseRequired: number;
            minEta: number;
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
            let effMargin =
                starVisibility == null
                    ? baseMargin
                    : starVisibility[t] === VISIBLE
                      ? Math.min(baseMargin, Math.max(1.3, 0.65 * baseMargin))
                      : baseMargin;
            const tOwnerPid = stars[t].ownedByPlayerId?.toString();
            if (tOwnerPid) {
                if (suspectedAfkPids.has(tOwnerPid)) {
                    effMargin = Math.min(effMargin, 1.15);
                } else if (aiControlledPids.has(tOwnerPid)) {
                    const mScale = Math.max(
                        0.4,
                        Math.min(1.0, this.cfg.aiAttackMarginScale),
                    );
                    effMargin = Math.max(
                        1.15,
                        Math.min(effMargin, effMargin * mScale),
                    );
                }
            }
            if (!launchers.length) {
                if (traceByTarget) {
                    traceByTarget.set(t, {
                        starIndex: t,
                        starId: stars[t]._id.toString(),
                        starName: stars[t].name,
                        ownerId: stars[t].ownedByPlayerId?.toString() ?? null,
                        isNebula: Boolean(stars[t].isNebula),
                        visibility:
                            starVisibility != null ? starVisibility[t] : null,
                        starShipsInShadow:
                            stars[t].shipsActual ?? stars[t].ships ?? null,
                        believedShips: decision.beliefs?.ships?.[t] ?? null,
                        believedIndustry: believedIndustry?.(t) ?? null,
                        attackDesire: desire,
                        effMargin,
                        score: 0,
                        minEta: null,
                        tSync: null,
                        baseRequired: 0,
                        reqBase: null,
                        extraEnemyReserves: 0,
                        reserveBreakdown: [],
                        req: null,
                        cumAvailSurplus: 0,
                        launchers: [],
                        outcome: "skipped_out_of_range",
                    });
                }
                continue;
            }
            launchers.sort((a, b) => a.eta - b.eta);

            const baseRequired = this._requiredShipsForTarget(
                game,
                player,
                stars[t],
                t,
                minEta,
                1.0,
                believedIndustry,
                0,
                0,
                decision.beliefs?.ships?.[t],
            );
            if ((committedTargets.get(t) ?? 0) >= baseRequired) {
                if (traceByTarget) {
                    traceByTarget.set(t, {
                        starIndex: t,
                        starId: stars[t]._id.toString(),
                        starName: stars[t].name,
                        ownerId: stars[t].ownedByPlayerId?.toString() ?? null,
                        isNebula: Boolean(stars[t].isNebula),
                        visibility:
                            starVisibility != null ? starVisibility[t] : null,
                        starShipsInShadow:
                            stars[t].shipsActual ?? stars[t].ships ?? null,
                        believedShips: decision.beliefs?.ships?.[t] ?? null,
                        believedIndustry: believedIndustry?.(t) ?? null,
                        attackDesire: desire,
                        effMargin,
                        score: 0,
                        minEta,
                        tSync: null,
                        baseRequired,
                        reqBase: null,
                        extraEnemyReserves: 0,
                        reserveBreakdown: [],
                        req: null,
                        cumAvailSurplus: committedTargets.get(t) ?? 0,
                        launchers: [],
                        outcome: "skipped_already_committed",
                    });
                }
                continue;
            }

            let value = this._starStrategicValue(stars[t]) * desire;
            if (tOwnerPid) {
                if (suspectedAfkPids.has(tOwnerPid)) {
                    value *= 1.35;
                } else if (aiControlledPids.has(tOwnerPid)) {
                    value *= 1.15;
                }
            }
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
                desire,
                baseRequired,
                minEta,
                effMargin,
                launchers,
            });
        }

        targets.sort((a, b) => b.score - a.score);

        const curTick = Number(game.state.tick ?? 0);
        const keepGarrisonFrac = this.cfg.invasionKeepGarrisonFrac;

        type FeintCandidate = {
            target: number;
            ownerId: string;
            effMargin: number;
            tSync: number;
            reqBase: number;
            reqFull: number;
            launchers: { src: number; eta: number }[];
            reserveShipsByStar: Map<number, number>;
        };
        const feintCandidates: FeintCandidate[] = [];

        const computeGuard = (srcIdx: number, targetIdx: number): number => {
            if (decision.garrisonTarget?.[srcIdx] != null) {
                return decision.garrisonTarget[srcIdx] * keepGarrisonFrac;
            }
            let otherEnemyShips = 0;
            for (let e = 0; e < S; e++) {
                const eOwner = stars[e].ownedByPlayerId;
                if (
                    e === targetIdx ||
                    !this._isEnemy(game, player, eOwner)
                ) {
                    continue;
                }
                const ePid = eOwner!.toString();
                const eRange = enemyRangeByPid.get(ePid) ?? 0;
                if (distMatrix[srcIdx * S + e] <= eRange) {
                    const eShips = stars[e].ships ?? 0;
                    if (suspectedAfkPids.has(ePid)) {
                        // Pre-takeover AFK seat cannot counter-attack.
                        continue;
                    }
                    const guardMult = aiControlledPids.has(ePid)
                        ? Math.max(0, Math.min(1, this.cfg.aiBorderGuardScale))
                        : 1.0;
                    otherEnemyShips += eShips * guardMult;
                }
            }
            return Math.min(
                Math.round(this.cfg.borderGuardCap * borderGuardScale),
                Math.ceil(
                    otherEnemyShips *
                        this.cfg.borderGuardFrac *
                        borderGuardScale,
                ),
            );
        };

        for (const {
            target,
            score,
            desire,
            baseRequired,
            minEta,
            effMargin,
            launchers,
        } of targets) {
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
                guard: number;
                needsBuy: boolean;
            }[] = [];

            for (const l of launchers) {
                const guard = computeGuard(l.src, target);
                const reserve = Math.max(lockedShips[l.src], guard);
                const rawIdle = idleCarriersAt.get(l.src);
                const combatIdle = this.cfg.protectUtilitySpecialists
                    ? (rawIdle ?? []).filter(
                          (c) => !this._isUtilitySpecialistCarrier(game, c),
                      )
                    : rawIdle;
                const surplus = this._availableShipsAt(
                    stars[l.src],
                    combatIdle,
                    reserve,
                );
                if (surplus < 2) continue;
                const hasIdle = (combatIdle?.length ?? 0) > 0;
                availLaunchers.push({
                    src: l.src,
                    eta: l.eta,
                    surplus,
                    guard,
                    needsBuy: !hasIdle,
                });
            }
            if (!availLaunchers.length && keepGarrisonFrac <= 0.5) {
                if (traceByTarget) {
                    traceByTarget.set(target, {
                        starIndex: target,
                        starId: stars[target]._id.toString(),
                        starName: stars[target].name,
                        ownerId: targetOwnerId ?? null,
                        isNebula: Boolean(stars[target].isNebula),
                        visibility:
                            starVisibility != null
                                ? starVisibility[target]
                                : null,
                        starShipsInShadow:
                            stars[target].shipsActual ??
                            stars[target].ships ??
                            null,
                        believedShips:
                            decision.beliefs?.ships?.[target] ?? null,
                        believedIndustry: believedIndustry?.(target) ?? null,
                        attackDesire: desire,
                        effMargin,
                        score,
                        minEta,
                        tSync: null,
                        baseRequired,
                        reqBase: null,
                        extraEnemyReserves: 0,
                        reserveBreakdown: [],
                        req: null,
                        cumAvailSurplus: 0,
                        launchers: [],
                        outcome: "skipped_no_surplus",
                    });
                }
                continue;
            }

            // Coordinate at most 3 close border stars (`eta_k - eta_0 <= 8` ticks)
            // so ships aren't locked in long `delayTicks` orbits.
            const maxK = Math.min(availLaunchers.length, 3);
            const firstEta = availLaunchers[0]?.eta ?? Infinity;

            let cumShips = committedTargets.get(target) ?? 0;
            let carriersToBuy = 0;
            let chosenK = -1;
            let syncTick = 0;
            let neededAtSync = 0;
            let useSiegeBreaker = false;
            let deferredForSchedule = false;
            let bestFeint: FeintCandidate | null = null;
            let lastTSync: number | null = null;
            let lastReqBase: number | null = null;
            let lastExtraRes = 0;
            let lastReserveMap: Map<number, number> | null = null;
            let lastRawReserveMap: Map<number, number> | null = null;
            let lastReq: number | null = null;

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
                const reqBase = this._requiredShipsForTarget(
                    game,
                    player,
                    stars[target],
                    target,
                    tSync,
                    effMargin,
                    believedIndustry,
                    0,
                    0,
                    decision.beliefs?.ships?.[target],
                );

                let req = reqBase;
                let extraEnemyReserves = 0;
                let reserveMap: Map<number, number> | null = null;
                let rawReserveMap: Map<number, number> | null = null;
                const resMargin = Math.min(effMargin, 1.15);
                if (this.cfg.offenseReinforcementAware) {
                    const resInfo = this._evidentEnemyReserves(
                        game,
                        player,
                        target,
                        tSync,
                        distMatrix,
                        enemyRangeByPid,
                        starVisibility,
                        decision.beliefs?.ships,
                    );
                    rawReserveMap = resInfo.rawReserveShipsByStar;
                    extraEnemyReserves = resInfo.totalReserveShips;
                    if (extraEnemyReserves > 0) {
                        reserveMap = resInfo.reserveShipsByStar;
                        req = Math.max(
                            reqBase,
                            this._requiredShipsForTarget(
                                game,
                                player,
                                stars[target],
                                target,
                                tSync,
                                resMargin,
                                believedIndustry,
                                0,
                                extraEnemyReserves,
                                decision.beliefs?.ships?.[target],
                            ),
                        );
                    }
                }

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
                        extraEnemyReserves > 0 ? resMargin : effMargin,
                        believedIndustry,
                        4,
                        extraEnemyReserves,
                        decision.beliefs?.ships?.[target],
                    );
                    if (cumShips >= siegeReq) {
                        req = siegeReq;
                        withSiege = true;
                    }
                }

                lastTSync = tSync;
                lastReqBase = reqBase;
                lastExtraRes = extraEnemyReserves;
                lastReserveMap = reserveMap;
                lastRawReserveMap = rawReserveMap;
                lastReq = req;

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
                } else if (
                    !bestFeint &&
                    this.cfg.offenseReinforcementAware &&
                    extraEnemyReserves > 0 &&
                    reserveMap &&
                    cumShips >= reqBase &&
                    targetOwnerId &&
                    (minTicksUntilLanding === 0 ||
                        tSync >= minTicksUntilLanding)
                ) {
                    bestFeint = {
                        target,
                        ownerId: targetOwnerId,
                        effMargin,
                        tSync,
                        reqBase,
                        reqFull: req,
                        launchers: availLaunchers.map((a) => ({
                            src: a.src,
                            eta: a.eta,
                        })),
                        reserveShipsByStar: reserveMap,
                    };
                }
            }

            const makeTrace = (
                outcome: TacticalOffenseTraceEntry["outcome"],
                sentShips?: number,
                overrideTSync?: number | null,
                overrideReq?: number | null,
            ): TacticalOffenseTraceEntry => ({
                starIndex: target,
                starId: stars[target]._id.toString(),
                starName: stars[target].name,
                ownerId: targetOwnerId ?? null,
                isNebula: Boolean(stars[target].isNebula),
                visibility:
                    starVisibility != null ? starVisibility[target] : null,
                starShipsInShadow:
                    stars[target].shipsActual ?? stars[target].ships ?? null,
                believedShips: decision.beliefs?.ships?.[target] ?? null,
                believedIndustry: believedIndustry?.(target) ?? null,
                attackDesire: desire,
                effMargin,
                score,
                minEta,
                tSync: overrideTSync !== undefined ? overrideTSync : lastTSync,
                baseRequired,
                reqBase: lastReqBase,
                extraEnemyReserves: lastExtraRes,
                reserveBreakdown: formatReserveBreakdown(lastReserveMap),
                req: overrideReq !== undefined ? overrideReq : lastReq,
                cumAvailSurplus: cumShips,
                launchers: availLaunchers.slice(0, 6).map((a) => ({
                    starIndex: a.src,
                    starName: stars[a.src].name,
                    eta: a.eta,
                    surplus: a.surplus,
                    guard: a.guard,
                })),
                outcome,
                sentShips,
                usedSiegeBreaker: useSiegeBreaker || undefined,
            });

            if (deferredForSchedule) {
                if (traceByTarget) {
                    traceByTarget.set(target, makeTrace("deferred_schedule"));
                }
                continue;
            }

            if (chosenK < 0) {
                if (bestFeint) {
                    feintCandidates.push(bestFeint);
                }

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
                    const rawIdle = idleCarriersAt.get(u);
                    const combatIdle = this.cfg.protectUtilitySpecialists
                        ? (rawIdle ?? []).filter(
                              (c) => !this._isUtilitySpecialistCarrier(game, c),
                          )
                        : rawIdle;
                    const hasIdle = (combatIdle?.length ?? 0) > 0;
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
                            ? decision.garrisonTarget[u] * keepGarrisonFrac
                            : 0;
                    const surplus = this._availableShipsAt(
                        stars[u],
                        combatIdle,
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
                        const reqBaseRear = this._requiredShipsForTarget(
                            game,
                            player,
                            stars[target],
                            target,
                            totEta,
                            effMargin,
                            believedIndustry,
                            0,
                            0,
                            decision.beliefs?.ships?.[target],
                        );
                        const extraRes = this.cfg.offenseReinforcementAware
                            ? this._evidentEnemyReserves(
                                  game,
                                  player,
                                  target,
                                  totEta,
                                  distMatrix,
                                  enemyRangeByPid,
                                  starVisibility,
                                  decision.beliefs?.ships,
                              ).totalReserveShips
                            : 0;
                        const req =
                            extraRes > 0
                                ? Math.max(
                                      reqBaseRear,
                                      this._requiredShipsForTarget(
                                          game,
                                          player,
                                          stars[target],
                                          target,
                                          totEta,
                                          Math.min(effMargin, 1.15),
                                          believedIndustry,
                                          0,
                                          extraRes,
                                          decision.beliefs?.ships?.[target],
                                      ),
                                  )
                                : reqBaseRear;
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

                let rearLaunchedShips = 0;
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
                            rearLaunchedShips = res.shipsSent;
                            committedTargets.set(
                                target,
                                (committedTargets.get(target) ?? 0) +
                                    res.shipsSent,
                            );
                        }
                    }
                }
                if (traceByTarget) {
                    if (rearLaunchedShips > 0) {
                        traceByTarget.set(
                            target,
                            makeTrace(
                                "launched_rear",
                                rearLaunchedShips,
                                bestRearEta,
                                bestRearReq,
                            ),
                        );
                    } else if (bestFeint) {
                        traceByTarget.set(target, makeTrace("deferred_feint"));
                    } else {
                        traceByTarget.set(
                            target,
                            makeTrace(
                                availLaunchers.length === 0
                                    ? "skipped_no_surplus"
                                    : "skipped_insufficient_surplus",
                            ),
                        );
                    }
                }
                continue;
            }

            let shipsRemaining = neededAtSync;
            let totalSentDirect = 0;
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
                    totalSentDirect += res.shipsSent;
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
            if (traceByTarget) {
                traceByTarget.set(
                    target,
                    makeTrace(
                        totalSentDirect > 0
                            ? "launched"
                            : "skipped_insufficient_surplus",
                        totalSentDirect,
                        syncTick,
                    ),
                );
            }

            // S19: 1-ship pinning probes against built-in AI reserve stars (`ai.ts:1077-1081`).
            // Any inbound carrier on an AI star triggers `assignments.delete(order.star)`,
            // freezing that star from reinforcing `target` while our strike is in flight.
            if (
                totalSentDirect > 0 &&
                this.cfg.aiBlitzMeta &&
                this.cfg.aiPinningProbes &&
                targetOwnerId &&
                aiControlledPids.has(targetOwnerId) &&
                lastRawReserveMap &&
                lastRawReserveMap.size > 0
            ) {
                const pinTargets = Array.from(lastRawReserveMap.entries())
                    .filter(
                        ([rIdx, rShips]) =>
                            rShips >= 20 &&
                            (committedTargets.get(rIdx) ?? 0) === 0 &&
                            (starVisibility == null ||
                                starVisibility[rIdx] === VISIBLE),
                    )
                    .sort((a, b) => b[1] - a[1])
                    .slice(0, 2);

                const aiOwner = game.galaxy.players.find(
                    (p) => p._id.toString() === targetOwnerId,
                );
                for (const [rIdx] of pinTargets) {
                    const rEta = aiOwner
                        ? this._hopTicks(
                              game,
                              aiOwner,
                              distMatrix,
                              S,
                              rIdx,
                              target,
                          )
                        : 1;
                    let bestPinSrc = -1;
                    let bestPinScore = -Infinity;
                    for (const u of ownStarIndices) {
                        if (doomedStars.has(u)) continue;
                        if (this.activeBlockedEdges?.has(`${u}->${rIdx}`))
                            continue;
                        if (distMatrix[u * S + rIdx] > hsDist) continue;
                        const idleList = idleCarriersAt.get(u);
                        if (
                            !idleList?.some(
                                (c) => c.specialistId == null && !c.isGift,
                            )
                        ) {
                            continue;
                        }
                        const availU = this._availableShipsAt(
                            stars[u],
                            idleList,
                            Math.max(lockedShips[u], computeGuard(u, rIdx)),
                        );
                        if (availU < 1) continue;
                        const pinEta = this._hopTicks(
                            game,
                            player,
                            distMatrix,
                            S,
                            u,
                            rIdx,
                        );
                        // Only pin if the 1-ship carrier stays in flight long enough
                        // that even after it dies at `t + pinEta`, `rIdx` cannot reach
                        // `target` before our strike lands at `t + syncTick`.
                        if (pinEta + rEta <= syncTick) continue;
                        // Prefer pins that stay in flight past `syncTick`, else longest valid pinEta.
                        const pinScore =
                            pinEta >= syncTick
                                ? 1000 - Math.abs(pinEta - syncTick)
                                : pinEta;
                        if (pinScore > bestPinScore) {
                            bestPinScore = pinScore;
                            bestPinSrc = u;
                        }
                    }
                    if (bestPinSrc < 0) continue;

                    const idleList = idleCarriersAt.get(bestPinSrc)!;
                    const plainIdx = idleList.findIndex(
                        (c) => c.specialistId == null && !c.isGift,
                    );
                    if (plainIdx < 0) continue;
                    const pinCarrier = idleList.splice(plainIdx, 1)[0];
                    const pinWps: CarrierWaypointBase<DBObjectId>[] = [
                        {
                            source: stars[bestPinSrc]._id,
                            destination: stars[rIdx]._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                    ];
                    try {
                        await this.container.saveWaypointsService.saveWaypointsForCarrier(
                            game,
                            player,
                            pinCarrier,
                            pinWps,
                            false,
                            false,
                        );
                        committedTargets.set(
                            rIdx,
                            (committedTargets.get(rIdx) ?? 0) +
                                Math.max(1, pinCarrier.ships ?? 1),
                        );
                    } catch (e: any) {
                        idleList.push(pinCarrier);
                        if (!(e instanceof ValidationError)) throw e;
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

        // S8 Dual-Target Feint: when two deferred targets share an enemy reserve that
        // cannot save both simultaneously, launch disjoint strikes against both!
        if (
            this.cfg.offenseReinforcementAware &&
            feintCandidates.length >= 2
        ) {
            const launchedFeintTargets = new Set<number>();
            const defBonus =
                game.settings.specialGalaxy.defenderBonus === "enabled";
            const attWep = Math.max(1, player.research.weapons.level);

            const extraDefToRepel = (
                cand: FeintCandidate,
                attShips: number,
            ): number => {
                const tStar = stars[cand.target];
                const techs =
                    this.container.technologyService.getStarEffectiveTechnologyLevels(
                        game,
                        tStar,
                        true,
                    );
                const defNeeded =
                    this.container.combatService.calculateBasic(
                        { ships: 1, weaponsLevel: Math.max(1, techs.weapons) },
                        { ships: attShips, weaponsLevel: attWep },
                        true,
                        defBonus,
                    ).defender.shipsNeeded ?? 1;
                const baseDef = Math.floor(
                    tStar.shipsActual ?? tStar.ships ?? 0,
                );
                return Math.max(0, defNeeded - baseDef);
            };

            for (let i = 0; i < feintCandidates.length; i++) {
                const a = feintCandidates[i];
                if (
                    launchedFeintTargets.has(a.target) ||
                    (committedTargets.get(a.target) ?? 0) > 0
                ) {
                    continue;
                }
                for (let j = i + 1; j < feintCandidates.length; j++) {
                    const b = feintCandidates[j];
                    if (
                        b.ownerId !== a.ownerId ||
                        launchedFeintTargets.has(b.target) ||
                        (committedTargets.get(b.target) ?? 0) > 0
                    ) {
                        continue;
                    }
                    // Verify shared reserve exists (excluding the two attacked targets
                    // themselves, which are pinned by the simultaneous strikes).
                    let hasShared = false;
                    const unionRes = new Map<number, number>();
                    for (const [rIdx, rShips] of a.reserveShipsByStar) {
                        if (rIdx === b.target) continue;
                        unionRes.set(rIdx, rShips);
                    }
                    for (const [rIdx, rShips] of b.reserveShipsByStar) {
                        if (rIdx === a.target) continue;
                        if (unionRes.has(rIdx)) hasShared = true;
                        unionRes.set(rIdx, rShips);
                    }
                    if (!hasShared) continue;
                    let totalUnionReserve = 0;
                    for (const s of unionRes.values()) totalUnionReserve += s;

                    // Pick minimal disjoint launcher prefixes: each prong claims only
                    // enough closest launchers to clear its `reqBase`, leaving the rest
                    // free for the partner prong!
                    const liveA = a.launchers
                        .map((l) => ({
                            src: l.src,
                            eta: l.eta,
                            surplus: this._availableShipsAt(
                                stars[l.src],
                                idleCarriersAt.get(l.src),
                                Math.max(
                                    lockedShips[l.src],
                                    computeGuard(l.src, a.target),
                                ),
                            ),
                        }))
                        .filter((l) => l.surplus >= 2);
                    const aLaunch: {
                        src: number;
                        eta: number;
                        surplus: number;
                    }[] = [];
                    let availA = 0;
                    for (const l of liveA) {
                        aLaunch.push(l);
                        availA += l.surplus;
                        if (availA >= a.reqBase) break;
                    }
                    const usedA = new Set(aLaunch.map((l) => l.src));
                    const liveB = b.launchers
                        .filter((l) => !usedA.has(l.src))
                        .map((l) => ({
                            src: l.src,
                            eta: l.eta,
                            surplus: this._availableShipsAt(
                                stars[l.src],
                                idleCarriersAt.get(l.src),
                                Math.max(
                                    lockedShips[l.src],
                                    computeGuard(l.src, b.target),
                                ),
                            ),
                        }))
                        .filter((l) => l.surplus >= 2);
                    const bLaunch: {
                        src: number;
                        eta: number;
                        surplus: number;
                    }[] = [];
                    let availB = 0;
                    for (const l of liveB) {
                        bLaunch.push(l);
                        availB += l.surplus;
                        if (availB >= b.reqBase) break;
                    }

                    if (availA < a.reqBase || availB < b.reqBase) continue;

                    const sendA = Math.min(availA, a.reqFull);
                    const sendB = Math.min(availB, b.reqFull);
                    const needFromResA = extraDefToRepel(a, sendA);
                    const needFromResB = extraDefToRepel(b, sendB);
                    if (needFromResA + needFromResB <= totalUnionReserve) {
                        continue;
                    }

                    // Ensure we can afford carriers for both prongs before launching either.
                    const hasCombatIdleAt = (sIdx: number) =>
                        this.cfg.protectUtilitySpecialists
                            ? (idleCarriersAt.get(sIdx) ?? []).some(
                                  (c) =>
                                      !this._isUtilitySpecialistCarrier(
                                          game,
                                          c,
                                      ),
                              )
                            : (idleCarriersAt.get(sIdx)?.length ?? 0) > 0;
                    let buysNeeded = 0;
                    for (const l of aLaunch) {
                        if (!hasCombatIdleAt(l.src)) {
                            buysNeeded++;
                        }
                    }
                    for (const l of bLaunch) {
                        if (!hasCombatIdleAt(l.src)) {
                            buysNeeded++;
                        }
                    }
                    const limit = this.container.carrierService.getCarrierLimit(
                        game,
                        player,
                    );
                    if (
                        ownCarrierCount + buysNeeded > limit ||
                        (player.credits ?? 0) - upgradeReserve <
                            buysNeeded * this._carrierCost(game)
                    ) {
                        continue;
                    }

                    const maxEta = Math.max(a.tSync, b.tSync);
                    const launchProng = async (
                        cand: FeintCandidate,
                        prong: { src: number; eta: number; surplus: number }[],
                        totalSend: number,
                    ): Promise<number> => {
                        let rem = totalSend;
                        let sent = 0;
                        for (const item of prong) {
                            if (rem <= 0) break;
                            const s = Math.min(item.surplus, rem);
                            if (s < 1) continue;
                            const delay = Math.max(0, maxEta - item.eta);
                            const wps: CarrierWaypointBase<DBObjectId>[] = [
                                {
                                    source: stars[item.src]._id,
                                    destination: stars[cand.target]._id,
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: delay,
                                },
                            ];
                            const res = await this._launchShips(
                                game,
                                player,
                                item.src,
                                s,
                                wps,
                                idleCarriersAt,
                                ownCarrierCount,
                                upgradeReserve,
                            );
                            if (res.launched) {
                                ownCarrierCount = res.ownCarrierCount;
                                rem -= res.shipsSent;
                                sent += res.shipsSent;
                                committedTargets.set(
                                    cand.target,
                                    (committedTargets.get(cand.target) ?? 0) +
                                        res.shipsSent,
                                );
                            }
                        }
                        return sent;
                    };

                    const sentA = await launchProng(a, aLaunch, sendA);
                    const sentB = await launchProng(b, bLaunch, sendB);
                    launchedFeintTargets.add(a.target);
                    launchedFeintTargets.add(b.target);
                    if (traceByTarget) {
                        const ta = traceByTarget.get(a.target);
                        if (ta) {
                            ta.outcome = "launched_feint";
                            ta.sentShips = sentA;
                            ta.tSync = maxEta;
                        }
                        const tb = traceByTarget.get(b.target);
                        if (tb) {
                            tb.outcome = "launched_feint";
                            tb.sentShips = sentB;
                            tb.tSync = maxEta;
                        }
                    }
                    break;
                }
            }
        }

        if (traceHook && traceByTarget) {
            for (const entry of traceByTarget.values()) {
                traceHook(entry);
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
            if (
                this.cfg.deadStarShipRetrieval &&
                this.container.starDataService.isDeadStar(stars[u]) &&
                garrisonTarget[u] <= 0
            ) {
                continue;
            }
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

        const s17Active =
            this.cfg.reuseIdleCarriers && this.cfg.idleCarrierPullMaxTicks > 0;

        const hasFullRangeIdleCarrier = (starIdx: number): boolean => {
            const list = idleCarriersAt.get(starIdx);
            if (!list?.length) return false;
            return list.some((c) => {
                if (c.specialistId == null) return true;
                const spec = this.container.specialistService.getByIdCarrier(
                    c.specialistId,
                );
                return (
                    Number((spec?.modifiers?.local as any)?.hyperspace ?? 0) >= 0
                );
            });
        };

        const sinks = ownStarIndices.filter(
            (u) => !doomedStars.has(u) && demand[u] >= 5,
        );

        if (sinks.length > 0) {
            // Sources: safe interior own stars (not front sinks) with surplus.
            const sources: { src: number; surplus: number; hasIdle: boolean }[] =
                [];
            for (const u of ownStarIndices) {
                if (doomedStars.has(u) || demand[u] > 0 || isFrontSink[u])
                    continue;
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
                    const minBuyStockpile = Math.max(
                        8,
                        Math.ceil(prodCycle * 0.7),
                    );
                    if (surplus < minBuyStockpile) continue;
                } else if (surplus < 4) {
                    continue;
                }
                sources.push({ src: u, surplus, hasIdle });
            }
            sources.sort((a, b) => b.surplus - a.surplus);
            const activeIdleSources = new Set<number>(
                sources.filter((s) => s.hasIdle).map((s) => s.src),
            );

            const canSweepStar = (m: number) =>
                stars[m].ownedByPlayerId?.toString() === pid &&
                !isFrontSink[m] &&
                !doomedStars.has(m) &&
                lockedShips[m] <= 0 &&
                garrisonTarget[m] <= 0 &&
                demand[m] <= 0;

            for (const { src, surplus, hasIdle } of sources) {
                const srcHasIdleNow =
                    hasIdle && (idleCarriersAt.get(src)?.length ?? 0) > 0;
                if (!srcHasIdleNow && busyLogisticsStars.has(src)) continue;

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

                const { waypoints, sweptIndices } =
                    this._buildLogisticsWaypoints(
                        game,
                        src,
                        bestSink,
                        ownGraph.nextHop,
                        canSweepStar,
                        ownGraph.prev,
                    );
                if (!waypoints.length) continue;

                if (
                    this.cfg.deadStarShipRetrieval &&
                    !srcHasIdleNow &&
                    this.container.starDataService.isDeadStar(stars[src])
                ) {
                    // Dead stars cannot build carriers — dispatch a nearby carrier to collectAll
                    // the stranded fleet and deliver it to `bestSink`.
                    let bestHub = -1;
                    let bestHubScore = Infinity;
                    for (const h of ownStarIndices) {
                        if (h === src || doomedStars.has(h)) continue;
                        const etaToDead = ownGraph.ticks[h * S + src];
                        if (!Number.isFinite(etaToDead) || etaToDead <= 0)
                            continue;
                        const hubHasIdle =
                            (idleCarriersAt.get(h)?.length ?? 0) > 0;
                        const hubAvail = this._availableShipsAt(
                            stars[h],
                            idleCarriersAt.get(h),
                            lockedShips[h],
                        );
                        if (hubAvail < 1) continue;
                        const minBuySurplus = Math.max(
                            10,
                            Math.floor(
                                this.activeEmpireScale.myTotalShips *
                                    this.cfg.deadStarBuyCarrierMinShare,
                            ),
                        );
                        if (
                            !hubHasIdle &&
                            (this.cfg.deadStarBuyCarrierMinShare >= 1.0 ||
                                surplus < minBuySurplus ||
                                !this._canBuildCarrier(
                                    game,
                                    player,
                                    stars[h],
                                    ownCarrierCount,
                                    logisticsCreditReserve,
                                ))
                        ) {
                            continue;
                        }
                        // Prefer an existing idle carrier over buying a new carrier.
                        const score = etaToDead + (hubHasIdle ? 0 : 100);
                        if (score < bestHubScore) {
                            bestHubScore = score;
                            bestHub = h;
                        }
                    }
                    if (bestHub >= 0) {
                        const leg1 = this._buildPathWaypoints(
                            game,
                            bestHub,
                            src,
                            ownGraph.nextHop,
                            "collectAll",
                            false,
                            0,
                            ownGraph.prev,
                        );
                        const leg2 = this._buildPathWaypoints(
                            game,
                            src,
                            bestSink,
                            ownGraph.nextHop,
                            "dropAll",
                            false,
                            0,
                            ownGraph.prev,
                        );
                        const shuttleWps = [...leg1, ...leg2];
                        if (
                            leg1.length > 0 &&
                            leg2.length > 0 &&
                            shuttleWps.length <= 30
                        ) {
                            const res = await this._launchShips(
                                game,
                                player,
                                bestHub,
                                1,
                                shuttleWps,
                                idleCarriersAt,
                                ownCarrierCount,
                                logisticsCreditReserve,
                            );
                            if (res.launched) {
                                ownCarrierCount = res.ownCarrierCount;
                                demand[bestSink] = Math.max(
                                    0,
                                    demand[bestSink] - surplus,
                                );
                                busyLogisticsStars.add(src);
                            }
                        }
                    }
                    continue;
                }

                // S17: Before buying a brand-new $25 carrier on a carrier-less
                // interior shipyard `src`, try pulling a nearby idle carrier
                // (`eta <= idleCarrierPullMaxTicks`) to run the `src -> bestSink`
                // shuttle instead.
                if (
                    s17Active &&
                    !srcHasIdleNow &&
                    !this.container.starDataService.isDeadStar(stars[src])
                ) {
                    let bestHub = -1;
                    let bestHubScore = Infinity;
                    for (const h of ownStarIndices) {
                        if (h === src || doomedStars.has(h)) continue;
                        if (!hasFullRangeIdleCarrier(h)) continue;
                        const idleCount = idleCarriersAt.get(h)?.length ?? 0;
                        if (activeIdleSources.has(h) && idleCount <= 1)
                            continue;
                        const etaToSrc = ownGraph.ticks[h * S + src];
                        if (
                            !Number.isFinite(etaToSrc) ||
                            etaToSrc <= 0 ||
                            etaToSrc > this.cfg.idleCarrierPullMaxTicks
                        ) {
                            continue;
                        }
                        const hubAvail = this._availableShipsAt(
                            stars[h],
                            idleCarriersAt.get(h),
                            lockedShips[h],
                        );
                        if (hubAvail < 1) continue;
                        const score =
                            etaToSrc +
                            (h === bestSink
                                ? -2
                                : !isFrontSink[h] &&
                                    (stars[h].infrastructure?.industry ?? 0) ===
                                        0
                                  ? -1
                                  : hostileBorder[h] && idleCount <= 1
                                    ? 4
                                    : 0);
                        if (score < bestHubScore) {
                            bestHubScore = score;
                            bestHub = h;
                        }
                    }
                    if (bestHub >= 0) {
                        const srcReserve = Math.max(
                            lockedShips[src],
                            garrisonTarget[src],
                        );
                        const leg1 = this._buildPathWaypoints(
                            game,
                            bestHub,
                            src,
                            ownGraph.nextHop,
                            srcReserve > 0 ? "collectAllBut" : "collectAll",
                            false,
                            0,
                            ownGraph.prev,
                        );
                        if (leg1.length > 0 && srcReserve > 0) {
                            leg1[leg1.length - 1].actionShips =
                                Math.ceil(srcReserve);
                        }
                        let tailWps = waypoints;
                        if (leg1.length + tailWps.length > 30) {
                            // Drop return leg if needed to stay within Solaris's 30-waypoint cap.
                            const outOnly = this._buildPathWaypoints(
                                game,
                                src,
                                bestSink,
                                ownGraph.nextHop,
                                "dropAll",
                                false,
                                0,
                                ownGraph.prev,
                            );
                            tailWps = outOnly;
                        }
                        const shuttleWps = [...leg1, ...tailWps];
                        if (
                            leg1.length > 0 &&
                            tailWps.length > 0 &&
                            shuttleWps.length <= 30
                        ) {
                            const res = await this._launchShips(
                                game,
                                player,
                                bestHub,
                                1,
                                shuttleWps,
                                idleCarriersAt,
                                ownCarrierCount,
                                Number.POSITIVE_INFINITY,
                            );
                            if (res.launched) {
                                ownCarrierCount = res.ownCarrierCount;
                                demand[bestSink] = Math.max(
                                    0,
                                    demand[bestSink] - surplus,
                                );
                                activeLogisticsRoutes.add(`${src}->${hop}`);
                                activeLogisticsRoutes.add(`${hop}->${src}`);
                                busyLogisticsStars.add(src);
                                for (const m of sweptIndices) {
                                    busyLogisticsStars.add(m);
                                }
                                continue;
                            }
                        }
                    }
                }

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
                                    s._id.toString() ===
                                    wp.destination.toString(),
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
        }

        // S17b: Proactively stage stranded idle carriers parked on quiet 0-industry
        // interior stars, OR excess idle carriers (>= 2 stacked on any safe own star),
        // onto nearby carrier-less shipyards or populated front stars so future defense,
        // offense, claims, and logistics reuse them instead of buying new $25 carriers.
        if (s17Active) {
            const sds = this.container.starDataService;
            for (const u of ownStarIndices) {
                if (doomedStars.has(u)) continue;
                const idleList = idleCarriersAt.get(u);
                if (!idleList?.length || !hasFullRangeIdleCarrier(u)) continue;

                const indU = stars[u].infrastructure?.industry ?? 0;
                const surplusU = this._availableShipsAt(
                    stars[u],
                    idleList,
                    Math.max(lockedShips[u], garrisonTarget[u]),
                );
                const isQuietInterior = !isFrontSink[u] && !hostileBorder[u];
                const isStrandedZeroInd =
                    isQuietInterior && indU === 0 && surplusU < 4;
                const isExcessStack = idleList.length >= 2;
                if (!isStrandedZeroInd && !isExcessStack) continue;

                // Do not pull the sole carrier off a frontier expansion leaf while
                // reachable unclaimed non-dead stars are still adjacent to `u`.
                if (isStrandedZeroInd && idleList.length === 1) {
                    let hasAdjUnclaimed = false;
                    for (let t = 0; t < S; t++) {
                        if (
                            !stars[t].ownedByPlayerId &&
                            !sds.isDeadStar(stars[t]) &&
                            (distMatrix[u * S + t] <= hsDist ||
                                sds.isStarPairWormHole(stars[u], stars[t]))
                        ) {
                            hasAdjUnclaimed = true;
                            break;
                        }
                    }
                    if (hasAdjUnclaimed) continue;
                }

                // Release excess carriers (down to 1 left on `u`), or the 1 stranded carrier.
                const maxToSend = isExcessStack
                    ? idleList.length - 1
                    : 1;
                for (let sentIdx = 0; sentIdx < maxToSend; sentIdx++) {
                    if (!hasFullRangeIdleCarrier(u)) break;
                    const availU = this._availableShipsAt(
                        stars[u],
                        idleCarriersAt.get(u),
                        lockedShips[u],
                    );
                    if (availU < 1) break;

                    let bestDst = -1;
                    let bestScore = 0;
                    for (const dst of ownStarIndices) {
                        if (dst === u || doomedStars.has(dst)) continue;
                        if (busyLogisticsStars.has(dst)) continue;
                        if ((idleCarriersAt.get(dst)?.length ?? 0) > 0)
                            continue;
                        const indD = stars[dst].infrastructure?.industry ?? 0;
                        const shipsD = Math.floor(
                            stars[dst].shipsActual ?? stars[dst].ships ?? 0,
                        );
                        const needsCarrier =
                            indD >= 2 ||
                            (indD >= 1 && shipsD >= 4) ||
                            (isFrontSink[dst] === 1 && shipsD >= 6);
                        if (!needsCarrier) continue;
                        const eta = ownGraph.ticks[u * S + dst];
                        if (
                            !Number.isFinite(eta) ||
                            eta <= 0 ||
                            eta > this.cfg.idleCarrierPullMaxTicks
                        ) {
                            continue;
                        }
                        const score =
                            (indD * 10 +
                                (isFrontSink[dst] ? 14 : 0) +
                                Math.min(25, shipsD * 0.5)) /
                            (eta * eta);
                        if (score > bestScore) {
                            bestScore = score;
                            bestDst = dst;
                        }
                    }
                    if (bestDst < 0) break;

                    const stageWps = this._buildPathWaypoints(
                        game,
                        u,
                        bestDst,
                        ownGraph.nextHop,
                        "nothing",
                        false,
                        0,
                        ownGraph.prev,
                    );
                    if (!stageWps.length || stageWps.length > 30) break;

                    const res = await this._launchShips(
                        game,
                        player,
                        u,
                        1,
                        stageWps,
                        idleCarriersAt,
                        ownCarrierCount,
                        Number.POSITIVE_INFINITY,
                    );
                    if (!res.launched) break;
                    ownCarrierCount = res.ownCarrierCount;
                    busyLogisticsStars.add(bestDst);
                }
            }
        }

        return ownCarrierCount;
    }
}
