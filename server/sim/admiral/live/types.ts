import { InfrastructureType } from "../../../services/types/Star";
import { TacticalExecutorConfig } from "../tacticalExecutor";

export type OperatingMode =
    "paused" | "advisor" | "approval" | "autonomous" | "override";

export type DiplomaticTier = "ALLIED" | "PROTECTED" | "HOSTILE";

export type NeutralBorderPosture = "defend" | "open";

export interface NotesDirectives {
    mode?: OperatingMode;
    cashReserve?: number;
    cashFloor?: number;
    specialistReserve?: number;
    attack: string[];
    truce?: string[];
    expectTech: string[];
    neutralBorder?: NeutralBorderPosture;
    autoReady?: boolean;
}

export interface NotesParseResult {
    ok: boolean;
    hasBlock: boolean;
    directives: NotesDirectives;
    warnings: string[];
    fallbackUsed: boolean;
}

export interface WaypointSpec {
    source: string;
    destination: string;
    action:
        | "nothing"
        | "collectAll"
        | "dropAll"
        | "collect"
        | "drop"
        | "collectAllBut"
        | "dropAllBut"
        | "garrison";
    actionShips: number;
    delayTicks: number;
}

export type LiveAction =
    | {
          type: "SetResearchNow";
          preference: string;
          reason?: string;
      }
    | {
          type: "SetResearchQueue";
          queue: string[];
          reason?: string;
      }
    | {
          type: "HireStarSpecialist";
          starId: string;
          starName?: string;
          specialistId: number;
          specialistName?: string;
      }
    | {
          type: "UpgradeStar";
          starId: string;
          starName?: string;
          infrastructure: InfrastructureType;
          expectedCost?: number;
      }
    | {
          type: "BuildWarpGate";
          starId: string;
          starName?: string;
          expectedCost?: number;
      }
    | {
          type: "BuildCarrier";
          tempCarrierId: string;
          starId: string;
          starName?: string;
          ships: number;
      }
    | {
          type: "TransferShips";
          carrierId: string;
          carrierName?: string;
          starId: string;
          starName?: string;
          carrierShips: number;
          starShips: number;
      }
    | {
          type: "HireCarrierSpecialist";
          carrierId: string;
          carrierName?: string;
          specialistId: number;
          specialistName?: string;
      }
    | {
          type: "SaveWaypoints";
          carrierId: string;
          carrierName?: string;
          waypoints: WaypointSpec[];
          destinationNames?: string[];
          destinationEtaTicks?: number[];
          looped: boolean;
          reason?: string;
          isDefense?: boolean;
      };

export type LiveAlertCode =
    | "SURPRISE_ATTACK"
    | "UNRECALLABLE_FLEET"
    | "PEACE_WAYPOINTS_CANCELLED"
    | "TECH_RECEIVED"
    | "TRADE_OPPORTUNITY"
    | "HUMAN_RESEARCH_PIN"
    | "NOTES_PARSE_WARNING"
    | "ALLY_IN_ATTACK_IGNORED"
    | "STALE_STATE_CONFLICT"
    | "TICK_DEADLINE_GUARD"
    | "AUTH_EXPIRED"
    | "EMERGENCY_RESERVE_DIP"
    | "EMERGENCY_SPECIALIST_DIP"
    | "CREDITS_RECEIVED"
    | "CHAT_MESSAGE_NOTIFICATION"
    | "WAITING_FOR_PLAYERS"
    | "AUTH_RENEWED"
    | "AUTO_READY_SKIPPED"
    | "EXECUTOR_CONFIG_RELOADED"
    | "EXECUTOR_CONFIG_WARNING"
    | "NOTES_SEEDED"
    | "NEIGHBOR_AFK_DETECTED"
    | "NEIGHBOR_AI_TAKEOVER";

export interface LiveAlert {
    timestamp: string;
    tick: number;
    severity: "info" | "warn" | "urgent";
    code: LiveAlertCode;
    message: string;
    details?: Record<string, any>;
}

export interface AuditEntry {
    timestamp: string;
    tick: number;
    mode: OperatingMode;
    trigger: string;
    plannedActions: LiveAction[];
    dispatchedCount: number;
    remappedCarriers?: Record<string, string>;
    conflictError?: string;
}

export interface CarrierCommitSnapshot {
    carrierId: string;
    ships: number;
    orbiting: string | null;
    waypoints: WaypointSpec[];
    waypointsHash: string;
    isGift: boolean;
    looped: boolean;
    specialistId: number | null;
    tick: number;
}

export interface PinnedCarrierState {
    carrierId: string;
    reason:
        "gift" | "looped" | "manual_prefix" | "gui_created" | "gui_modified";
    pinnedAtTick: number;
    idleGraceRemaining: number;
}

export interface PersistedSeatMemory {
    starsCount: number;
    seenTick: number[];
    ships: number[];
    infrastructure: number[];
    warpGate: number[];
    specialist: number[];
}

export interface PersistedBeliefTrackerState {
    seat: number;
    lastTick: number;
    history: [number, number[][], number[][]][];
    ghosts: [number, number, number, number][];
}

export interface HumanResearchPin {
    tech: string;
    targetLevel: number;
    pinnedAtTick: number;
}

export interface HumanState {
    lastKnownTechLevels: Record<string, number>;
    lastAiResearch: {
        now: string | null;
        next: string | null;
        queue?: string[] | null;
        tick: number;
    };
    humanResearchPin: HumanResearchPin | null;
    aiCommittedCarriers: Record<string, CarrierCommitSnapshot>;
    humanPinnedCarriers: Record<string, PinnedCarrierState>;
    lastValidDirectives: NotesDirectives | null;
    lastNotesRaw: string | null;
    /** True once empty Notes seeding has been evaluated/completed for this game so clearing Notes later is respected. */
    notesSeeded?: boolean;
    /** Player IDs already surfaced via NEIGHBOR_AFK_DETECTED alerts. */
    reportedAfkPlayerIds?: string[];
    /** Player IDs already surfaced via NEIGHBOR_AI_TAKEOVER alerts. */
    reportedAiPlayerIds?: string[];
    lastDiplomaticTiers: Record<string, DiplomaticTier>;
    processedEventIds: string[];
    dispatchedIdempotencyKeys: string[];
    auditLog: AuditEntry[];
    alerts: LiveAlert[];
}

export interface CycleReserveState {
    cycleIndex: number;
    /** Configured `cash_reserve` target as of the last tick in this cycle. */
    configuredReserve: number;
    /** Remaining `cash_reserve` floor still protected for the rest of THIS cycle (refills on next cycle's Tick 1). */
    effectiveFloor: number;
    /** Expected post-execution credits at the end of Admiral's previous tick in this cycle. */
    lastPostExecCredits: number | null;
    /** Tick at which `lastPostExecCredits` was recorded. */
    lastTick: number;
}

export interface PersistedGameState {
    version: 1;
    gameId: string;
    playerId: string;
    lastProcessedTick: number;
    backfilledUpToTick: number;
    seatMemory: PersistedSeatMemory | null;
    beliefTracker: PersistedBeliefTrackerState | null;
    /** Persisted Economy cash hold set on cycle start so live ticks 2..N-1 don't leak Economy cash. */
    cycleEcoHold?: { cycleIndex: number; credits: number } | null;
    /** Cycle-anchored reserve tracker so spending `cash_reserve` mid-cycle doesn't starve Tick-19 Economy. */
    cycleReserveState?: CycleReserveState | null;
    /** Unpaid Economy shortfall carried from the prior cycle's Tick-19 spend to rebalance next cycle's E/I/S. */
    cycleEcoDeficit?: { credits: number; updatedTick: number } | null;
    human: HumanState;
}

export interface CycleSummary {
    tick: number;
    mode: OperatingMode;
    trigger: string;
    plannedActions: LiveAction[];
    dispatchedCount: number;
    abortedOnConflict: boolean;
    autoReadied?: boolean;
}

export interface LiveDaemonConfig {
    apiUrl: string;
    gameId: string;
    email?: string;
    password?: string;
    cookie?: string;
    mode: OperatingMode;
    autoReady?: boolean;
    cashReserveCredits: number;
    cashFloorCredits?: number;
    specialistReserveTokens?: number;
    allowEmergencySpecialistDip?: boolean;
    neutralBorderPosture: NeutralBorderPosture;
    attackOverrides?: string[];
    expectTech?: string[];
    maxRequestsPerSecond: number;
    carrierGraceTicks: number;
    allowEmergencyDefenseReserveDip: boolean;
    tickOffsetMs: number;
    pollIntervalMs: number;
    lobbyPollIntervalMs?: number;
    waitForGameStart?: boolean;
    deadlineSafetyMs: number;
    statePath: string;
    checkpointPath?: string;
    checkpointPathB?: string;
    headMix?: string;
    executorConfig?: Partial<TacticalExecutorConfig>;
    executorConfigPath?: string;
    debugTracePath?: string;
    useSearchPlanner?: boolean;
    searchPlans?: number;
    searchWorlds?: number;
    searchTemperature?: number;
    backfillMaxTicks?: number;
    enableSockets?: boolean;
    /** Auto-populate Solaris In-Game Notes once with CLI defaults & grammar when Notes is empty (default: true). */
    seedEmptyNotes?: boolean;
    approvalHandler?: (actions: LiveAction[], tick: number) => Promise<boolean>;
    onAlert?: (alert: LiveAlert) => void;
    onCycleReport?: (summary: CycleSummary) => void;
}

export interface LiveDebugTracePlayer {
    seatIndex: number;
    playerId: string;
    alias: string;
    colour: string;
    isMe: boolean;
    tier: DiplomaticTier | "SELF";
    defeated: boolean;
    publicStars: number;
    publicShips: number;
    publicCarriers: number;
    publicEconomy: number;
    publicIndustry: number;
    publicScience: number;
    visibleShips: number;
    unseenShips: number;
    hiddenStarCount: number;
    nebulaStarCount: number;
    weapons: number;
    hyperspace: number;
    scanning: number;
    manufacturing: number;
}

export interface LiveDebugTraceStar {
    index: number;
    id: string;
    name: string;
    x: number;
    y: number;
    ownerIndex: number;
    ownerId: string | null;
    isNebula: boolean;
    isAsteroidField: boolean;
    isBinaryStar: boolean;
    homeStar: boolean;
    warpGate: boolean;
    specialistId: number | null;
    visibility: number; // 0=HIDDEN, 1=VISIBLE_NO_SHIPS, 2=VISIBLE
    rawShips: number | null;
    believedShips: number | null;
    memShips: number;
    seenTick: number;
    economy: number;
    industry: number;
    science: number;
    believedIndustry: number | null;
    attackDesire: number | null;
    garrisonTarget: number | null;
    lockedShips?: number | null;
    hostileBorder?: boolean;
    isDoomed?: boolean;
}

export interface LiveDebugTraceCarrier {
    id: string;
    name: string;
    ownerIndex: number;
    ownerId: string | null;
    x: number;
    y: number;
    ships: number | null;
    orbitingIndex: number;
    destIndex: number;
    eta: number | null;
    specialistId: number | null;
}

export interface LiveDebugTraceRecord {
    version: 1;
    timestamp: string;
    gameId: string;
    tick: number;
    mode: OperatingMode;
    trigger: string;
    mySeatIndex: number;
    myPlayerId: string;
    carrierSpeed: number;
    hyperspaceDistance: number;
    scanningDistance: number;
    attackMargin: number | null;
    players: LiveDebugTracePlayer[];
    stars: LiveDebugTraceStar[];
    carriers: LiveDebugTraceCarrier[];
    offenseTrace: import("../tacticalExecutor").TacticalOffenseTraceEntry[];
    plannedActions: LiveAction[];
    lookaheadWorlds?: {
        worldIndex: number;
        starShips: Record<number, number>;
    }[];
}
