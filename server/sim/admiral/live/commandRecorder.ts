import crypto from "crypto";
import { ValidationError } from "@solaris/common";
import { SimEngine } from "../../engine";
import { SeatMemory, applyFog } from "../../fog";
import { SeatView } from "../../beliefData";
import {
    AdmiralDecision,
    TacticalExecutor,
    TacticalExecutorConfig,
    TacticalExecutionOptions,
    TacticalOffenseTraceEntry,
} from "../tacticalExecutor";
import { installFastCombat } from "../fastDefense";
import { Game } from "../../../services/types/Game";
import { InfrastructureType } from "../../../services/types/Star";
import {
    DiplomaticPolicy,
    buildPeaceCancellationActions,
} from "./diplomaticPolicy";
import { hashWaypoints, normalizeWaypoints } from "./sharedSeat";
import { SolarisHttpError, SolarisLiveClient } from "./solarisClient";
import { LiveAction, LiveAlert } from "./types";

export interface ShadowPlanOutput {
    actions: LiveAction[];
    postShadowGame: Game;
    alerts: LiveAlert[];
    offenseTrace: TacticalOffenseTraceEntry[];
    cycleEcoHoldCredits?: number;
}

export interface DispatchBatchResult {
    dispatchedCount: number;
    skippedDuplicateCount: number;
    deferredByDeadline: boolean;
    abortedOnConflict: boolean;
    conflictError?: string;
    remappedCarrierIds: Map<string, string>;
}

/**
 * Prepares a shadow `SimEngine` whose in-memory upgrade/carrier services never
 * touch Mongoose repositories.
 */
export function createShadowEngine(): {
    engine: SimEngine;
    executor: TacticalExecutor;
} {
    const engine = new SimEngine();
    installFastCombat(engine.container.combatService);
    const starUpgrade = engine.container.starUpgradeService as any;
    starUpgrade.gameRepo = {
        bulkWrite: async () => {},
        updateOne: async () => {},
    };
    const executor = new TacticalExecutor(engine.container);
    return { engine, executor };
}

/**
 * Runs `TacticalExecutor.executeTick` inside fog on `shadowGame` while enforcing
 * all diplomatic, treasury, research, and shared-seat constraints, and records a
 * coalesced, dependency-ordered `LiveAction[]` list:
 *
 * 1. `SetResearchNow` / `SetResearchQueue`
 * 2. Pre-execution Invariant 2 peace/alliance waypoint cancellations
 * 3. `HireStarSpecialist` -> `UpgradeStar` / `BuildWarpGate`
 * 4. Coalesced star ship pool unloads (`TransferShips` where `after < before`)
 *    -> `BuildCarrier(starId, finalShips)` -> `TransferShips` (`after > before`)
 * 5. `HireCarrierSpecialist` (before `SaveWaypoints` so Explorer `+3` range validates!)
 * 6. `SaveWaypoints`
 */
export async function recordShadowTickActions(params: {
    engine: SimEngine;
    executor: TacticalExecutor;
    shadowGame: Game;
    mySeatIndex: number;
    seatMemory: SeatMemory;
    view: SeatView;
    decision: AdmiralDecision;
    researchActions: LiveAction[];
    diplomacy: DiplomaticPolicy;
    pinnedCarrierIds: ReadonlySet<string>;
    overrideCarrierIds?: ReadonlySet<string>;
    cashReserveCredits: number;
    scheduledActionCredits: number;
    allowEmergencyDefenseReserveDip?: boolean;
    specialistReserveTokens?: number;
    allowEmergencySpecialistDip?: boolean;
    bannedStarSpecialists?: ReadonlySet<number>;
    executorConfig?: Partial<TacticalExecutorConfig>;
    cycleEcoHoldCredits?: number;
    collectOffenseTrace?: boolean;
}): Promise<ShadowPlanOutput> {
    const {
        engine,
        executor,
        shadowGame,
        mySeatIndex,
        seatMemory,
        view,
        diplomacy,
        pinnedCarrierIds,
    } = params;
    const player = shadowGame.galaxy.players[mySeatIndex];
    const myId = player._id.toString();
    const tick = shadowGame.state.tick;
    const alerts: LiveAlert[] = [];
    const offenseTrace: TacticalOffenseTraceEntry[] = [];
    let updatedCycleEcoHold: number | undefined = undefined;

    const emitAlert = (a: LiveAlert) => alerts.push(a);

    const starNameById = new Map<string, string>();
    for (const s of shadowGame.galaxy.stars) {
        starNameById.set(s._id.toString(), s.name);
    }

    // Hard-disable autonomous diplomacy & mask `attackDesire` on ALLIED / PROTECTED stars.
    const safeDecision: AdmiralDecision = structuredClone(
        params.decision ?? {},
    );
    safeDecision.court = false;
    safeDecision.betray = false;

    const S = shadowGame.galaxy.stars.length;
    const maskedDesire = new Array<number>(S);
    for (let i = 0; i < S; i++) {
        const rawD = safeDecision.attackDesire?.[i] ?? 1.0;
        const ownerStr = shadowGame.galaxy.stars[i].ownedByPlayerId?.toString();
        if (ownerStr && ownerStr !== myId && !diplomacy.isHostile(ownerStr)) {
            maskedDesire[i] = 0;
        } else {
            maskedDesire[i] = rawD;
        }
    }
    safeDecision.attackDesire = maskedDesire;

    // Stage 0: Invariant 2 — cancel staged delayed attacks & truncate in-flight multi-hop
    // attacks on any player who is currently `ALLIED` or `PROTECTED`.
    const peaceActions = buildPeaceCancellationActions({
        game: shadowGame,
        policy: diplomacy,
        pinnedCarrierIds,
        tick,
        calculateEta: (car, wp) =>
            engine.container.waypointService.calculateWaypointTicksEta(
                shadowGame,
                car,
                wp,
            ) || 1,
        onAlert: emitAlert,
        mutateShadow: true,
    });

    // Apply research decisions onto shadow player so ETA/tech checks stay consistent.
    for (const rAct of params.researchActions) {
        if (rAct.type === "SetResearchNow") {
            player.researchingNow = rAct.preference as any;
        } else if (rAct.type === "SetResearchQueue") {
            player.researchQueue = [...rAct.queue] as any;
        }
    }

    // Snapshot pre-execution star & carrier state on our own stars/carriers.
    const beforeStars = new Map<
        string,
        {
            economy: number;
            industry: number;
            science: number;
            warpGate: boolean;
            specialistId: number | null;
            ships: number;
            name: string;
        }
    >();
    for (const s of shadowGame.galaxy.stars) {
        if (s.ownedByPlayerId?.toString() !== myId) continue;
        beforeStars.set(s._id.toString(), {
            economy: Number(s.infrastructure?.economy ?? 0),
            industry: Number(s.infrastructure?.industry ?? 0),
            science: Number(s.infrastructure?.science ?? 0),
            warpGate: Boolean(s.warpGate),
            specialistId:
                s.specialistId != null ? Number(s.specialistId) : null,
            ships: Math.floor(s.shipsActual ?? s.ships ?? 0),
            name: s.name,
        });
    }

    const beforeCarriers = new Map<
        string,
        {
            ships: number;
            orbiting: string | null;
            waypointsHash: string;
            looped: boolean;
            specialistId: number | null;
        }
    >();
    for (const c of shadowGame.galaxy.carriers) {
        if (c.ownedByPlayerId?.toString() !== myId) continue;
        const wps = normalizeWaypoints(c.waypoints);
        beforeCarriers.set(c._id.toString(), {
            ships: Number(c.ships ?? 0),
            orbiting: c.orbiting ? c.orbiting.toString() : null,
            waypointsHash: hashWaypoints(wps),
            looped: Boolean(c.waypointsLooped),
            specialistId:
                c.specialistId != null ? Number(c.specialistId) : null,
        });
    }

    // In `mode: override`, wipe manual/looped carrier plans on the shadow game
    // AFTER snapshotting `beforeCarriers` (so `SaveWaypoints` diffs emit cleanly)
    // and BEFORE `TacticalExecutor.executeTick` runs (so freed orbiting carriers
    // and ships are fully re-pooled and re-routed from scratch).
    if (params.overrideCarrierIds && params.overrideCarrierIds.size > 0) {
        for (const c of shadowGame.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() !== myId) continue;
            const cid = c._id.toString();
            if (pinnedCarrierIds.has(cid) || c.isGift) continue;
            if (!params.overrideCarrierIds.has(cid)) continue;
            c.waypointsLooped = false;
            if (c.orbiting != null) {
                c.waypoints = [];
            } else if (c.waypoints && c.waypoints.length > 1) {
                c.waypoints = [c.waypoints[0]];
                c.waypoints[0].delayTicks = 0;
            }
        }
    }

    // Stage 2a: Star Specialist hires (validated against bans, visibility value & specialist reserve).
    const starHireActions: LiveAction[] = [];
    const hiredStarIds = new Set<string>();
    const specReserve = Math.max(
        0,
        Math.floor(params.specialistReserveTokens ?? 0),
    );
    for (const { star, specialist } of safeDecision.hire ?? []) {
        const target = shadowGame.galaxy.stars[star];
        if (!target || target.ownedByPlayerId?.toString() !== myId) continue;
        if (params.bannedStarSpecialists?.has(specialist)) continue;
        if (
            engine.container.specialistBanService.isStarSpecialistBanned(
                shadowGame,
                specialist,
            )
        ) {
            continue;
        }
        const specObj =
            engine.container.specialistService.getByIdStar(specialist);
        if (!specObj) continue;

        // Logical guard (#8): skip pure `+scanning` star specialists (e.g., Orbital Array)
        // unless the boosted scanning range actually reveals >= 1 currently hidden non-own star.
        const locMods = (specObj.modifiers?.local ?? {}) as Record<
            string,
            number
        >;
        const spMods = (specObj.modifiers?.special ?? {}) as Record<
            string,
            any
        >;
        const scanBonus = Number(locMods.scanning ?? 0);
        const hasNonScanBenefit =
            Object.entries(locMods).some(
                ([k, v]) => k !== "scanning" && Number(v ?? 0) > 0,
            ) ||
            Object.values(spMods).some(
                (v) =>
                    (typeof v === "number" && v > 0) ||
                    (typeof v === "boolean" && v),
            );
        if (scanBonus > 0 && !hasNonScanBenefit) {
            const curScanLvl = Number(player.research?.scanning?.level ?? 1);
            const boostedDist =
                engine.container.distanceService.getScanningDistance(
                    shadowGame,
                    curScanLvl + scanBonus,
                );
            let revealsNewStar = false;
            for (let j = 0; j < S; j++) {
                if (view.stars[j] !== 0) continue; // Already visible!
                const other = shadowGame.galaxy.stars[j];
                if (other.ownedByPlayerId?.toString() === myId) continue;
                const d = Math.hypot(
                    other.location.x - target.location.x,
                    other.location.y - target.location.y,
                );
                if (d <= boostedDist) {
                    revealsNewStar = true;
                    break;
                }
            }
            if (!revealsNewStar) continue;
        }

        // Guard specialist reserve (`specialistReserveTokens` for tokens, `cashReserve` for credits).
        const specCurrency =
            shadowGame.settings.specialGalaxy.specialistsCurrency;
        const specCost =
            engine.container.specialistService.getSpecialistActualCost(
                shadowGame,
                specObj,
            )[specCurrency];
        if (specCurrency === "creditsSpecialists") {
            if ((player.creditsSpecialists ?? 0) - specCost < specReserve) {
                continue;
            }
        } else if (specCurrency === "credits") {
            const minKeep =
                params.cashReserveCredits + params.scheduledActionCredits;
            if ((player.credits ?? 0) - specCost < minKeep) continue;
        }
        try {
            await engine.container.specialistHireService.hireStarSpecialist(
                shadowGame,
                player,
                target._id,
                specialist,
                engine.container.statisticsService,
            );
            hiredStarIds.add(target._id.toString());
            starHireActions.push({
                type: "HireStarSpecialist",
                starId: target._id.toString(),
                starName: target.name,
                specialistId: specialist,
                specialistName: specObj.name,
            });
        } catch (e: any) {
            if (!(e instanceof ValidationError)) throw e;
        }
    }

    // Run `TacticalExecutor.executeTick` inside `applyFog` with full live constraints!
    const believedShips = (idx: number) =>
        safeDecision.beliefs?.ships?.[idx] ?? undefined;
    const believedIndustry = safeDecision.beliefs?.industry
        ? (idx: number) => safeDecision.beliefs!.industry![idx] ?? undefined
        : undefined;

    const execOptions: TacticalExecutionOptions = {
        diplomacy: diplomacy.toExecutorHooks(),
        pinnedCarrierIds,
        respectIgnoreBulkUpgrade: true,
        cashReserveCredits: params.cashReserveCredits,
        scheduledActionCredits: params.scheduledActionCredits,
        allowEmergencyDefenseReserveDip:
            params.allowEmergencyDefenseReserveDip ?? true,
        specialistReserveTokens: specReserve,
        allowEmergencySpecialistDip: params.allowEmergencySpecialistDip ?? true,
        executorConfig: params.executorConfig,
        cycleEcoHoldCredits: params.cycleEcoHoldCredits,
        onCycleEcoHoldChange: (credits) => {
            updatedCycleEcoHold = credits;
        },
        onOffenseTrace: params.collectOffenseTrace
            ? (entry) => offenseTrace.push(entry)
            : undefined,
        onAlert: (ev) => {
            if (ev.kind === "surprise_attack") {
                emitAlert({
                    timestamp: new Date().toISOString(),
                    tick,
                    severity: "urgent",
                    code: "SURPRISE_ATTACK",
                    message: ev.message,
                    details: ev,
                });
            } else if (ev.kind === "emergency_reserve_dip") {
                emitAlert({
                    timestamp: new Date().toISOString(),
                    tick,
                    severity: "warn",
                    code: "EMERGENCY_RESERVE_DIP",
                    message: ev.message,
                    details: ev,
                });
            } else if (ev.kind === "emergency_specialist_dip") {
                emitAlert({
                    timestamp: new Date().toISOString(),
                    tick,
                    severity: "warn",
                    code: "EMERGENCY_SPECIALIST_DIP",
                    message: ev.message,
                    details: ev,
                });
            }
        },
    };

    // Deterministic temp ObjectId generator for newly built shadow carriers so
    // `tempCarrierId`s are distinct from live Mongo ObjectIds and stable in dry-runs.
    const restoreFog = applyFog(shadowGame, player, seatMemory, believedShips);
    try {
        await executor.executeTick(
            shadowGame,
            player,
            safeDecision,
            believedIndustry,
            view.stars,
            execOptions,
        );
    } finally {
        restoreFog();
    }

    // Stage 2b: Diff infrastructure upgrades, warp gates, and emergency star specialists.
    const infraActions: LiveAction[] = [];
    const infraOrder: InfrastructureType[] = ["science", "industry", "economy"];
    for (const s of shadowGame.galaxy.stars) {
        const sid = s._id.toString();
        const before = beforeStars.get(sid);
        if (!before) continue;
        const afterStarSpec =
            s.specialistId != null ? Number(s.specialistId) : null;
        if (
            afterStarSpec != null &&
            afterStarSpec !== before.specialistId &&
            !hiredStarIds.has(sid)
        ) {
            const specObj =
                engine.container.specialistService.getByIdStar(afterStarSpec);
            starHireActions.push({
                type: "HireStarSpecialist",
                starId: sid,
                starName: s.name,
                specialistId: afterStarSpec,
                specialistName: specObj?.name,
            });
        }
        for (const infType of infraOrder) {
            const afterVal = Number(s.infrastructure?.[infType] ?? 0);
            const delta = afterVal - before[infType];
            for (let k = 0; k < delta; k++) {
                infraActions.push({
                    type: "UpgradeStar",
                    starId: sid,
                    starName: s.name,
                    infrastructure: infType,
                });
            }
        }
        if (!before.warpGate && Boolean(s.warpGate)) {
            infraActions.push({
                type: "BuildWarpGate",
                starId: sid,
                starName: s.name,
            });
        }
    }

    // Stage 3 & 4: Coalesce per-star ship unloads, `BuildCarrier(starId, finalShips)`,
    // and carrier ship loads so every intermediate HTTP step preserves exact ship sums!
    const unloadTransfers: LiveAction[] = [];
    const buildCarrierActions: LiveAction[] = [];
    const loadTransfers: LiveAction[] = [];
    const carrierHireActions: LiveAction[] = [];
    const saveWaypointActions: LiveAction[] = [];

    const afterCarriersByStar = new Map<string, any[]>();
    for (const c of shadowGame.galaxy.carriers) {
        if (c.ownedByPlayerId?.toString() !== myId) continue;
        const cid = c._id.toString();
        if (pinnedCarrierIds.has(cid)) continue;

        const before = beforeCarriers.get(cid);
        const orbitStarId =
            before?.orbiting ??
            (c.orbiting ? c.orbiting.toString() : null) ??
            (c.waypoints?.[0]?.source
                ? c.waypoints[0].source.toString()
                : null);

        if (orbitStarId && beforeStars.has(orbitStarId)) {
            let list = afterCarriersByStar.get(orbitStarId);
            if (!list) {
                list = [];
                afterCarriersByStar.set(orbitStarId, list);
            }
            list.push(c);
        }
    }

    for (const [starId, starBefore] of beforeStars.entries()) {
        const list = afterCarriersByStar.get(starId) ?? [];
        if (!list.length) continue;

        let runningStarShips = starBefore.ships;
        const existingUnload: any[] = [];
        const newlyBuilt: any[] = [];
        const existingLoad: any[] = [];

        for (const c of list) {
            const cid = c._id.toString();
            const before = beforeCarriers.get(cid);
            if (!before) {
                newlyBuilt.push(c);
            } else if (before.orbiting === starId) {
                const afterShips = Number(c.ships ?? 0);
                if (afterShips < before.ships) {
                    existingUnload.push(c);
                } else if (afterShips > before.ships) {
                    existingLoad.push(c);
                }
            }
        }

        // Step A: Unload surplus ships from existing carriers onto the star first.
        for (const c of existingUnload) {
            const cid = c._id.toString();
            const before = beforeCarriers.get(cid)!;
            const afterShips = Number(c.ships ?? 1);
            const deltaToStar = before.ships - afterShips;
            runningStarShips += deltaToStar;
            unloadTransfers.push({
                type: "TransferShips",
                carrierId: cid,
                carrierName: c.name,
                starId,
                starName: starBefore.name,
                carrierShips: afterShips,
                starShips: runningStarShips,
            });
        }

        // Step B: Build new carriers directly with their final ship count!
        for (const c of newlyBuilt) {
            const tempId = c._id.toString();
            const ships = Math.max(1, Number(c.ships ?? 1));
            runningStarShips = Math.max(0, runningStarShips - ships);
            buildCarrierActions.push({
                type: "BuildCarrier",
                tempCarrierId: tempId,
                starId,
                starName: starBefore.name,
                ships,
            });
        }

        // Step C: Load ships from the star onto existing carriers whose ship count grew.
        for (const c of existingLoad) {
            const cid = c._id.toString();
            const before = beforeCarriers.get(cid)!;
            const afterShips = Number(c.ships ?? 1);
            const deltaFromStar = afterShips - before.ships;
            runningStarShips = Math.max(0, runningStarShips - deltaFromStar);
            loadTransfers.push({
                type: "TransferShips",
                carrierId: cid,
                carrierName: c.name,
                starId,
                starName: starBefore.name,
                carrierShips: afterShips,
                starShips: runningStarShips,
            });
        }
    }

    // Stage 5 (`HireCarrierSpecialist`) & Stage 6 (`SaveWaypoints`):
    for (const c of shadowGame.galaxy.carriers) {
        if (c.ownedByPlayerId?.toString() !== myId) continue;
        const cid = c._id.toString();
        if (pinnedCarrierIds.has(cid) || c.isGift) continue;

        const before = beforeCarriers.get(cid);
        const afterSpec =
            c.specialistId != null ? Number(c.specialistId) : null;
        if (afterSpec != null && afterSpec !== (before?.specialistId ?? null)) {
            const specObj =
                engine.container.specialistService.getByIdCarrier(afterSpec);
            carrierHireActions.push({
                type: "HireCarrierSpecialist",
                carrierId: cid,
                carrierName: c.name,
                specialistId: afterSpec,
                specialistName: specObj?.name,
            });
        }

        const wps = normalizeWaypoints(c.waypoints);
        const destNames = wps.map(
            (w) => starNameById.get(w.destination) ?? w.destination,
        );
        const computeDestEtas = (): number[] => {
            const rawWps = c.waypoints ?? [];
            const etas: number[] = [];
            let cum = 0;
            for (const rawWp of rawWps) {
                try {
                    cum +=
                        engine.container.waypointService.calculateWaypointTicks(
                            shadowGame,
                            c,
                            rawWp,
                        ) || 0;
                } catch {
                    if (
                        rawWp.ticksEta != null &&
                        Number.isFinite(rawWp.ticksEta)
                    ) {
                        cum = Number(rawWp.ticksEta);
                    }
                }
                etas.push(cum);
            }
            return etas;
        };
        const afterHash = hashWaypoints(wps);
        if (!before) {
            if (wps.length > 0) {
                saveWaypointActions.push({
                    type: "SaveWaypoints",
                    carrierId: cid,
                    carrierName: c.name,
                    waypoints: wps,
                    destinationNames: destNames,
                    destinationEtaTicks: computeDestEtas(),
                    looped: Boolean(c.waypointsLooped),
                    isDefense: wps[0]?.action === "dropAll",
                });
            }
        } else if (
            afterHash !== before.waypointsHash ||
            Boolean(c.waypointsLooped) !== before.looped
        ) {
            saveWaypointActions.push({
                type: "SaveWaypoints",
                carrierId: cid,
                carrierName: c.name,
                waypoints: wps,
                destinationNames: destNames,
                destinationEtaTicks: computeDestEtas(),
                looped: Boolean(c.waypointsLooped),
                isDefense: wps[0]?.action === "dropAll",
            });
        }
    }

    const actions: LiveAction[] = [
        ...params.researchActions,
        ...peaceActions,
        ...starHireActions,
        ...infraActions,
        ...unloadTransfers,
        ...buildCarrierActions,
        ...loadTransfers,
        ...carrierHireActions,
        ...saveWaypointActions,
    ];

    return {
        actions,
        postShadowGame: shadowGame,
        alerts,
        offenseTrace,
        cycleEcoHoldCredits: updatedCycleEcoHold,
    };
}

export function buildIdempotencyKey(
    gameId: string,
    tick: number,
    seq: number,
    action: LiveAction,
    batchScope = "tick",
): string {
    const digest = crypto
        .createHash("sha1")
        .update(JSON.stringify(action))
        .digest("hex")
        .slice(0, 10);
    return `${gameId}-t${tick}-${batchScope}-${seq}-${digest}`;
}

/**
 * Sequentially dispatches `LiveAction[]` through `SolarisLiveClient` (concurrency = 1)
 * with:
 * - Tick-deadline guard (`nextTickDate - now > estimatedBatchMs + deadlineSafetyMs`),
 * - Deterministic `Idempotency-Key` headers (skipping keys already dispatched before a crash),
 * - `tempCarrierId -> serverCarrierId` remapping on `BuildCarrier`, and
 * - Stale-state `400 ValidationError` conflict recovery (aborting remaining batch cleanly).
 */
export async function dispatchLiveActions(params: {
    client: SolarisLiveClient;
    gameId: string;
    tick: number;
    actions: LiveAction[];
    batchScope?: string;
    nextTickDate?: string | Date | null;
    maxRequestsPerSecond: number;
    deadlineSafetyMs: number;
    dispatchedKeys: Set<string>;
    onKeyDispatched?: (key: string) => void;
    onAlert?: (alert: LiveAlert) => void;
}): Promise<DispatchBatchResult> {
    const { client, gameId, tick, dispatchedKeys } = params;
    const batchScope = params.batchScope ?? "tick";
    const remappedCarrierIds = new Map<string, string>();
    let actionsToRun = params.actions;
    let deferredByDeadline = false;

    if (!actionsToRun.length) {
        return {
            dispatchedCount: 0,
            skippedDuplicateCount: 0,
            deferredByDeadline: false,
            abortedOnConflict: false,
            remappedCarrierIds,
        };
    }

    // Tick-Deadline Guard (Section 2.4):
    if (params.nextTickDate) {
        const nextMs = new Date(params.nextTickDate).getTime();
        if (Number.isFinite(nextMs)) {
            const remMs = nextMs - Date.now();
            const estMs =
                (actionsToRun.length /
                    Math.max(0.5, params.maxRequestsPerSecond)) *
                1000;
            if (remMs > 0 && remMs < estMs + params.deadlineSafetyMs) {
                // Too close to tick lock: emit ONLY urgent research + peace/defense actions!
                deferredByDeadline = true;
                actionsToRun = actionsToRun.filter(
                    (a) =>
                        a.type === "SetResearchNow" ||
                        a.type === "SetResearchQueue" ||
                        (a.type === "SaveWaypoints" && a.isDefense),
                );
                params.onAlert?.({
                    timestamp: new Date().toISOString(),
                    tick,
                    severity: "warn",
                    code: "TICK_DEADLINE_GUARD",
                    message: `Tick deadline approaching (${Math.round(remMs / 1000)}s left); deferred ${params.actions.length - actionsToRun.length} non-urgent action(s) to next tick.`,
                });
            }
        }
    }

    let dispatchedCount = 0;
    let skippedDuplicateCount = 0;

    const resolveCarrierId = (id: string): string =>
        remappedCarrierIds.get(id) ?? id;

    for (let seq = 0; seq < actionsToRun.length; seq++) {
        const rawAction = actionsToRun[seq];
        const action: LiveAction =
            rawAction.type === "TransferShips"
                ? {
                      ...rawAction,
                      carrierId: resolveCarrierId(rawAction.carrierId),
                  }
                : rawAction.type === "HireCarrierSpecialist"
                  ? {
                        ...rawAction,
                        carrierId: resolveCarrierId(rawAction.carrierId),
                    }
                  : rawAction.type === "SaveWaypoints"
                    ? {
                          ...rawAction,
                          carrierId: resolveCarrierId(rawAction.carrierId),
                      }
                    : rawAction;

        const idemKey = buildIdempotencyKey(
            gameId,
            tick,
            seq,
            action,
            batchScope,
        );
        if (dispatchedKeys.has(idemKey) && action.type !== "BuildCarrier") {
            skippedDuplicateCount++;
            continue;
        }

        try {
            switch (action.type) {
                case "SetResearchNow":
                    await client.updateResearchNow(
                        gameId,
                        action.preference,
                        idemKey,
                    );
                    break;
                case "SetResearchQueue":
                    await client.updateResearchQueue(
                        gameId,
                        action.queue,
                        idemKey,
                    );
                    break;
                case "HireStarSpecialist":
                    await client.hireStarSpecialist(
                        gameId,
                        action.starId,
                        action.specialistId,
                        idemKey,
                    );
                    break;
                case "UpgradeStar":
                    await client.upgradeStar(
                        gameId,
                        action.starId,
                        action.infrastructure,
                        idemKey,
                    );
                    break;
                case "BuildWarpGate":
                    await client.buildWarpGate(gameId, action.starId, idemKey);
                    break;
                case "BuildCarrier": {
                    const report = await client.buildCarrier(
                        gameId,
                        action.starId,
                        action.ships,
                        idemKey,
                    );
                    const realId = report?.carrier?._id?.toString();
                    if (!realId) {
                        throw new Error(
                            "BuildCarrier response did not include carrier._id",
                        );
                    }
                    remappedCarrierIds.set(action.tempCarrierId, realId);
                    break;
                }
                case "TransferShips":
                    await client.transferShips(
                        gameId,
                        action.carrierId,
                        action.starId,
                        action.carrierShips,
                        action.starShips,
                        idemKey,
                    );
                    break;
                case "HireCarrierSpecialist":
                    await client.hireCarrierSpecialist(
                        gameId,
                        action.carrierId,
                        action.specialistId,
                        idemKey,
                    );
                    break;
                case "SaveWaypoints":
                    await client.saveWaypoints(
                        gameId,
                        action.carrierId,
                        action.waypoints,
                        action.looped,
                        idemKey,
                    );
                    break;
            }

            dispatchedKeys.add(idemKey);
            params.onKeyDispatched?.(idemKey);
            dispatchedCount++;
        } catch (err: any) {
            if (err instanceof SolarisHttpError && err.status === 409) {
                // Duplicate Idempotency-Key accepted earlier before a network hiccup.
                dispatchedKeys.add(idemKey);
                skippedDuplicateCount++;
                continue;
            }
            if (err instanceof SolarisHttpError && err.status === 400) {
                const msg = `Stale-state 400 conflict on ${action.type} (${err.bodyText}); aborting remaining ${actionsToRun.length - seq - 1} dependent action(s) and re-syncing galaxy.`;
                params.onAlert?.({
                    timestamp: new Date().toISOString(),
                    tick,
                    severity: "warn",
                    code: "STALE_STATE_CONFLICT",
                    message: msg,
                    details: {
                        action,
                        status: err.status,
                        error: err.bodyText,
                    },
                });
                return {
                    dispatchedCount,
                    skippedDuplicateCount,
                    deferredByDeadline,
                    abortedOnConflict: true,
                    conflictError: err.bodyText,
                    remappedCarrierIds,
                };
            }
            throw err;
        }
    }

    return {
        dispatchedCount,
        skippedDuplicateCount,
        deferredByDeadline,
        abortedOnConflict: false,
        remappedCarrierIds,
    };
}

export function formatLiveAction(a: LiveAction, currentTick?: number): string {
    switch (a.type) {
        case "SetResearchNow":
            return `SetResearchNow ${a.preference}${a.reason ? ` (${a.reason})` : ""}`;
        case "SetResearchQueue":
            return `SetResearchQueue [${a.queue.join(", ")}]`;
        case "HireStarSpecialist":
            return `HireStarSpecialist ${a.specialistName ? `'${a.specialistName}'` : `id=${a.specialistId}`} @ ${a.starName ?? a.starId}`;
        case "UpgradeStar":
            return `UpgradeStar ${a.starName ?? a.starId} (${a.infrastructure}${a.expectedCost != null ? `, ${a.expectedCost}cr` : ""})`;
        case "BuildWarpGate":
            return `BuildWarpGate ${a.starName ?? a.starId}${a.expectedCost != null ? ` (${a.expectedCost}cr)` : ""}`;
        case "BuildCarrier":
            return `BuildCarrier @ ${a.starName ?? a.starId} (${a.ships} ships)`;
        case "TransferShips":
            return `TransferShips ${a.carrierName ? `'${a.carrierName}'` : `carrier=${a.carrierId}`} @ ${a.starName ?? a.starId} (carrier=${a.carrierShips}, star=${a.starShips})`;
        case "HireCarrierSpecialist":
            return `HireCarrierSpecialist ${a.specialistName ? `'${a.specialistName}'` : `id=${a.specialistId}`} on ${a.carrierName ? `'${a.carrierName}'` : `carrier=${a.carrierId}`}`;
        case "SaveWaypoints": {
            const names =
                a.destinationNames &&
                a.destinationNames.length === a.waypoints.length
                    ? a.destinationNames
                    : a.waypoints.map((w) => w.destination);
            const etas =
                a.destinationEtaTicks &&
                a.destinationEtaTicks.length === a.waypoints.length
                    ? a.destinationEtaTicks
                    : null;
            const hops = names
                .map((name, i) => {
                    const eta = etas?.[i];
                    if (eta == null || !Number.isFinite(eta)) return name;
                    if (currentTick != null && Number.isFinite(currentTick)) {
                        return `${name} (${eta}t, t${currentTick + eta})`;
                    }
                    return `${name} (${eta}t)`;
                })
                .join(" -> ");
            return `SaveWaypoints ${a.carrierName ? `'${a.carrierName}'` : `carrier=${a.carrierId}`} [${hops || "CLEAR"}]${a.reason ? ` (${a.reason})` : ""}`;
        }
    }
}
