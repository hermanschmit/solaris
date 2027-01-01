import "../../env";
import fs from "fs";
import path from "path";
import { SeatMemory, seatFrame } from "../../fog";
import { VISIBLE, VISIBLE_NO_SHIPS, HIDDEN } from "../../beliefData";
import { BeliefWorld } from "../admiralEnv";
import {
    AdmiralDecision,
    DEFAULT_TACTICAL_EXECUTOR_CONFIG,
    TacticalExecutorConfig,
    isAIControlledPlayer,
    isSuspectedAfkPlayer,
} from "../tacticalExecutor";
import {
    DiplomaticPolicy,
    buildDiplomaticPolicy,
    buildPeaceCancellationActions,
} from "./diplomaticPolicy";
import {
    formatDefaultNotesTemplate,
    parseNotesDirectives,
} from "./notesParser";
import {
    computeResearchMasks,
    coordinateResearch,
    detectReceivedTechnologies,
} from "./researchCoordinator";
import {
    estimateScheduledActionsReserve,
    recordAiCommittedCarriers,
    updateCarrierPins,
} from "./sharedSeat";
import { computeLiveOwnFacts, hydrateShadowFromGalaxy } from "./shadowHydrator";
import {
    advanceCycleReserveState,
    computeEffectiveCycleReserve,
    createShadowEngine,
    dispatchLiveActions,
    recordShadowTickActions,
} from "./commandRecorder";
import {
    LiveStateStore,
    deserializeSeatMemory,
    serializeSeatMemory,
} from "./stateStore";
import { SolarisLiveClient } from "./solarisClient";
import { PythonAdmiralBridge } from "./pythonRpc";
import {
    LiveAction,
    LiveAlert,
    LiveDaemonConfig,
    LiveDebugTraceCarrier,
    LiveDebugTracePlayer,
    LiveDebugTraceRecord,
    LiveDebugTraceStar,
    OperatingMode,
    PersistedGameState,
} from "./types";

export interface CycleExecutionReport {
    tick: number;
    mode: OperatingMode;
    trigger: string;
    plannedActions: LiveAction[];
    dispatchedCount: number;
    abortedOnConflict: boolean;
    autoReadied?: boolean;
    replanTriggered: boolean;
    alerts: LiveAlert[];
    diplomacy: DiplomaticPolicy;
}

/**
 * Orchestrates the Live Human-in-the-Loop Diplomatic `Admiral` Daemon:
 * - Dedicated multi-client login + Socket.IO real-time listeners
 * - Per-game SQLite/JSON persistence + Time-Machine mid-game attach backfill
 * - 3-Tier GUI diplomacy + private `attack:` covert override + 5 safety invariants
 * - Instant mid-tick tech reception handling + human GUI research pins + cash reserve
 * - Human-pinned carrier protection + coalesced sequential REST dispatch
 */
/**
 * Computes the next expected tick timestamp from Solaris's `state` (`startDate`,
 * `lastTickDate`, or explicit `nextTickDate`) and `settings.gameTime` (`speed` in seconds).
 *
 * - During any pre-game `startDelay` countdown (`Date.parse(state.startDate) > nowMs`),
 *   no tick can occur before `startDate` (`gameTick.ts:469`), so returns `startDate`.
 * - During active real-time play (`gameType === "realTime"`), returns
 *   `lastTickDate + speed * 1000` (falling back to `startDate + speed * 1000`).
 * - Returns `null` for active turn-based games (since turns can advance immediately
 *   whenever all players mark ready).
 */
export function computeNextTickDate(
    state: any,
    gameTime?: { gameType?: string; speed?: number } | null,
    nowMs = Date.now(),
): Date | null {
    if (state?.nextTickDate) {
        const explicitMs = new Date(state.nextTickDate).getTime();
        if (Number.isFinite(explicitMs)) {
            return new Date(explicitMs);
        }
    }

    const startMs = state?.startDate
        ? new Date(state.startDate).getTime()
        : NaN;
    if (Number.isFinite(startMs) && startMs > nowMs) {
        return new Date(startMs);
    }

    if (gameTime?.gameType === "realTime" && Number(gameTime.speed) > 0) {
        const lastMs = state?.lastTickDate
            ? new Date(state.lastTickDate).getTime()
            : NaN;
        const baseMs = Number.isFinite(lastMs) ? lastMs : startMs;
        if (Number.isFinite(baseMs)) {
            return new Date(baseMs + Number(gameTime.speed) * 1000);
        }
    }

    return null;
}

const KNOWN_EXECUTOR_CONFIG_KEYS = new Set<string>(
    Object.keys(DEFAULT_TACTICAL_EXECUTOR_CONFIG),
);

/**
 * Parses a JSON string representing a `Partial<TacticalExecutorConfig>` (either
 * a flat object like `best_config.json` from `tune_tactical_executor.py`, or a
 * wrapper `{ config: { ... } }`) and returns the validated object plus any
 * unrecognized key names.
 */
export function parseExecutorConfigJson(raw: string): {
    config: Partial<TacticalExecutorConfig>;
    unknownKeys: string[];
} {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error(
            "TacticalExecutorConfig JSON must be a plain JSON object.",
        );
    }
    const candidate =
        parsed.config &&
        typeof parsed.config === "object" &&
        !Array.isArray(parsed.config) &&
        Object.keys(parsed).every(
            (k) =>
                k === "config" ||
                !KNOWN_EXECUTOR_CONFIG_KEYS.has(k),
        )
            ? parsed.config
            : parsed;

    const unknownKeys: string[] = [];
    const out: Record<string, any> = {};
    for (const [k, v] of Object.entries(candidate)) {
        if (!KNOWN_EXECUTOR_CONFIG_KEYS.has(k)) {
            unknownKeys.push(k);
        }
        out[k] = v;
    }
    return {
        config: out as Partial<TacticalExecutorConfig>,
        unknownKeys,
    };
}

export class LiveAdmiralDaemon {
    readonly config: LiveDaemonConfig;
    readonly client: SolarisLiveClient;
    readonly store: LiveStateStore;
    readonly python: PythonAdmiralBridge;
    private readonly shadow = createShadowEngine();

    private persisted!: PersistedGameState;
    private seatMemory: SeatMemory | null = null;
    private myPlayerId: string | null = null;
    private mySeatIndex = -1;
    private pythonInitialized = false;
    private running = false;
    private stopped = false;
    private sleepWake: (() => void) | null = null;
    private cachedGameTime: { gameType?: string; speed?: number } | null = null;
    private activeCycleLock: Promise<any> = Promise.resolve();
    private pendingSocketTechs: {
        technology: string;
        level: number;
        fromPlayerId?: string;
    }[] = [];
    private monthlyBannedStarSpecs: number[] = [];
    private monthlyBannedCarrierSpecs: number[] = [];
    private playerAliasById = new Map<string, string>();
    private cachedFileExecutorConfig: Partial<TacticalExecutorConfig> | null =
        null;
    private cachedFileExecutorConfigMtimeMs = -1;
    private preLobbyNotesState: {
        seeded: boolean;
        lastNotesRaw?: string;
    } | null = null;

    constructor(config: LiveDaemonConfig) {
        this.config = config;
        this.client = new SolarisLiveClient({
            apiUrl: config.apiUrl,
            email: config.email,
            password: config.password,
            cookie: config.cookie,
            maxRequestsPerSecond: config.maxRequestsPerSecond,
        });
        this.store = new LiveStateStore(config.statePath);
        this.python = new PythonAdmiralBridge();
    }

    getPersistedState(): PersistedGameState {
        return this.persisted;
    }

    getPlayerId(): string | null {
        return this.myPlayerId;
    }

    /**
     * Resolves the active `Partial<TacticalExecutorConfig>` for this tick.
     * When `config.executorConfigPath` is set, checks file `mtimeMs` and
     * hot-reloads on change (falling back to the last valid config with a
     * warning alert if a mid-edit reload fails; throwing on initial startup
     * when `strict === true`). Inline `config.executorConfig` keys take
     * precedence over file keys.
     */
    resolveExecutorConfig(
        tick = 0,
        options?: { strict?: boolean },
    ): Partial<TacticalExecutorConfig> | undefined {
        const cfgPath = this.config.executorConfigPath;
        if (cfgPath) {
            try {
                const st = fs.statSync(cfgPath);
                if (st.mtimeMs !== this.cachedFileExecutorConfigMtimeMs) {
                    const raw = fs.readFileSync(cfgPath, "utf8");
                    const { config: parsed, unknownKeys } =
                        parseExecutorConfigJson(raw);
                    const wasLoaded =
                        this.cachedFileExecutorConfigMtimeMs >= 0;
                    this.cachedFileExecutorConfig = parsed;
                    this.cachedFileExecutorConfigMtimeMs = st.mtimeMs;

                    if (unknownKeys.length > 0) {
                        this.emitAlert({
                            timestamp: new Date().toISOString(),
                            tick,
                            severity: "warn",
                            code: "EXECUTOR_CONFIG_WARNING",
                            message: `Ignoring/passing unrecognized TacticalExecutorConfig key(s) from '${cfgPath}': ${unknownKeys.join(", ")}`,
                            details: { path: cfgPath, unknownKeys },
                        });
                    }
                    if (wasLoaded) {
                        this.emitAlert({
                            timestamp: new Date().toISOString(),
                            tick,
                            severity: "info",
                            code: "EXECUTOR_CONFIG_RELOADED",
                            message: `Hot-reloaded TacticalExecutorConfig from '${cfgPath}' (${Object.keys(parsed).length} key(s)).`,
                            details: {
                                path: cfgPath,
                                keys: Object.keys(parsed),
                            },
                        });
                    }
                }
            } catch (err: any) {
                if (options?.strict) {
                    throw new Error(
                        `Failed to load TacticalExecutorConfig from '${cfgPath}': ${err?.message ?? err}`,
                    );
                }
                this.emitAlert({
                    timestamp: new Date().toISOString(),
                    tick,
                    severity: "warn",
                    code: "EXECUTOR_CONFIG_WARNING",
                    message: `Failed to reload TacticalExecutorConfig from '${cfgPath}' (${err?.message ?? err}); keeping previous valid config.`,
                    details: { path: cfgPath },
                });
            }
        }

        const fileCfg = this.cachedFileExecutorConfig;
        const inlineCfg = this.config.executorConfig;
        if (!fileCfg && !inlineCfg) return undefined;
        return {
            ...(fileCfg ?? {}),
            ...(inlineCfg ?? {}),
        };
    }

    private sleepInterruptible(ms: number): Promise<void> {
        const clamped = Math.max(0, ms);
        if (clamped === 0 || this.stopped) return Promise.resolve();
        return new Promise((resolve) => {
            const timer = setTimeout(() => {
                if (this.sleepWake === wake) this.sleepWake = null;
                resolve();
            }, clamped);
            const wake = () => {
                clearTimeout(timer);
                this.sleepWake = null;
                resolve();
            };
            this.sleepWake = wake;
        });
    }

    private updatePlayerAliases(galaxy: any) {
        for (const p of galaxy?.galaxy?.players ?? []) {
            if (p?._id != null && p?.alias) {
                this.playerAliasById.set(String(p._id), String(p.alias));
            }
        }
    }

    private formatPlayerLabel(playerId?: string | null): string {
        if (!playerId) return "unknown player";
        const idStr = String(playerId);
        const alias = this.playerAliasById.get(idStr);
        return alias ? `'${alias}'` : `player ${idStr}`;
    }

    private emitAlert(alert: LiveAlert) {
        if (this.persisted) {
            this.persisted.human.alerts.push(alert);
        }
        this.config.onAlert?.(alert);
    }

    private serializeCycle<T>(fn: () => Promise<T>): Promise<T> {
        const next = this.activeCycleLock.then(fn, fn);
        this.activeCycleLock = next.catch(() => {});
        return next;
    }

    /**
     * Waits politely while a game lobby is still filling (`!state.startDate`).
     * Official Solaris Standard games use `"darkGalaxy": "start"`, which hides
     * non-scanned stars from `/galaxy` until `startDate` is assigned; waiting
     * here ensures `SeatMemory` and `AdmiralNet` always initialize with the
     * full galaxy star count `S`.
     */
    private async waitForStartDateIfNeeded(): Promise<void> {
        const lobbyPollMs = Math.max(
            250,
            this.config.lobbyPollIntervalMs ?? 30_000,
        );
        let announcedWait = false;

        while (!this.stopped) {
            let stateResp: any;
            try {
                stateResp = await this.client.getState(this.config.gameId);
            } catch (err) {
                if (this.config.waitForGameStart === false) throw err;
                await this.sleepInterruptible(Math.min(lobbyPollMs, 5_000));
                continue;
            }

            const state = stateResp?.state;
            // If a mock/stub does not return a `state` object or already has `startDate`/`endDate`, proceed.
            if (!state || state.startDate || state.endDate || state.tick > 0) {
                return;
            }

            if (this.config.waitForGameStart === false) {
                throw new Error(
                    `Game ${this.config.gameId} has not started yet (waiting for players to fill lobby; state.startDate is null). Run without --once so the daemon waits for game start.`,
                );
            }

            if (!announcedWait) {
                announcedWait = true;
                const joined = Number(state.players ?? 0);
                this.emitAlert({
                    timestamp: new Date().toISOString(),
                    tick: 0,
                    severity: "info",
                    code: "WAITING_FOR_PLAYERS",
                    message: `Game lobby is waiting for players (${joined} joined; startDate not yet assigned) — polling every ${Math.round(lobbyPollMs / 1000)}s until lobby fills.`,
                });
            }

            await this.sleepInterruptible(lobbyPollMs);
        }
    }

    /**
     * Authenticates, discovers our player seat in `gameId`, loads persisted state,
     * optionally warms up `SeatMemory` & `BeliefTracker` via Time Machine, and
     * subscribes to real-time Socket.IO events.
     */
    async initialize(): Promise<{
        playerId: string;
        alias: string;
        gameName?: string;
        startDate?: string | null;
        tick: number;
    }> {
        this.resolveExecutorConfig(0, { strict: true });
        await this.client.login();

        // Wire callbacks early so auth-renewal / expiry alerts work during lobby wait too:
        this.client.setCallbacks({
            onAuthRenewed: () => {
                this.emitAlert({
                    timestamp: new Date().toISOString(),
                    tick: this.persisted?.lastProcessedTick ?? 0,
                    severity: "info",
                    code: "AUTH_RENEWED",
                    message:
                        "Solaris session expired (401) and was automatically renewed.",
                });
            },
            onAuthExpired: () => {
                this.emitAlert({
                    timestamp: new Date().toISOString(),
                    tick: this.persisted?.lastProcessedTick ?? 0,
                    severity: "urgent",
                    code: "AUTH_EXPIRED",
                    message:
                        "Solaris session returned 401 Unauthorized — re-authenticate daemon.",
                });
            },
            onDiplomaticStatusChanged: () => {
                void this.handleRealtimeDiplomacyChange();
            },
            onTechnologyReceived: (payload) => {
                const tech = payload?.data?.technology;
                if (tech?.name) {
                    this.pendingSocketTechs.push({
                        technology: tech.name,
                        level: Number(tech.level ?? 0),
                        fromPlayerId: payload?.data?.fromPlayerId,
                    });
                }
                void this.handleRealtimeTechReceived();
            },
            onCreditsReceived: (payload) => {
                this.emitAlert({
                    timestamp: new Date().toISOString(),
                    tick: this.persisted?.lastProcessedTick ?? 0,
                    severity: "info",
                    code: "CREDITS_RECEIVED",
                    message: `Received ${payload?.data?.credits ?? 0} credits from ${this.formatPlayerLabel(payload?.data?.fromPlayerId)}.`,
                    details: payload?.data,
                });
            },
            onCreditsSpecialistsReceived: (payload) => {
                this.emitAlert({
                    timestamp: new Date().toISOString(),
                    tick: this.persisted?.lastProcessedTick ?? 0,
                    severity: "info",
                    code: "CREDITS_RECEIVED",
                    message: `Received ${payload?.data?.creditsSpecialists ?? 0} specialist token(s) from ${this.formatPlayerLabel(payload?.data?.fromPlayerId)}.`,
                    details: payload?.data,
                });
            },
            onGameMessageSent: (payload) => {
                this.emitAlert({
                    timestamp: new Date().toISOString(),
                    tick: this.persisted?.lastProcessedTick ?? 0,
                    severity: "info",
                    code: "CHAT_MESSAGE_NOTIFICATION",
                    message:
                        "Unread in-game chat activity received (handled strictly by human in GUI).",
                    details: {
                        conversationId: payload?.conversationId,
                    },
                });
            },
        });

        try {
            const bans = await this.client.getMonthlySpecialistBans();
            this.monthlyBannedStarSpecs = (bans?.star ?? []).map((s) => s.id);
            this.monthlyBannedCarrierSpecs = (bans?.carrier ?? []).map(
                (s) => s.id,
            );
        } catch {
            this.monthlyBannedStarSpecs = [];
            this.monthlyBannedCarrierSpecs = [];
        }

        // Seed Solaris In-Game Notes immediately after login (even while waiting in
        // a lobby before `startDate` is assigned — Solaris's GET/PUT /notes routes
        // only require auth + seated player, not game start).
        if (
            this.config.seedEmptyNotes !== false &&
            !this.store.hasNotesSeededForGame(this.config.gameId) &&
            typeof this.client.getNotes === "function"
        ) {
            const notesResp = await this.client
                .getNotes(this.config.gameId)
                .catch(() => ({ notes: undefined }));
            await this.seedEmptyNotesIfNeeded(notesResp?.notes, 0);
        }

        await this.waitForStartDateIfNeeded();
        if (this.stopped) {
            throw new Error(
                "LiveAdmiralDaemon stopped before initialization completed.",
            );
        }

        const galaxy = await this.client.getGalaxy(this.config.gameId);
        this.cachedGameTime = galaxy?.settings?.gameTime ?? null;
        this.updatePlayerAliases(galaxy);
        const players: any[] = galaxy?.galaxy?.players ?? [];
        const meIdx = players.findIndex(
            (p) => p.hasPerspective === true || p.userId != null,
        );
        if (meIdx < 0) {
            throw new Error(
                `Authenticated user is not seated as a player in game ${this.config.gameId}.`,
            );
        }
        const me = players[meIdx];
        const playerId = String(me._id);
        this.myPlayerId = playerId;
        this.mySeatIndex = meIdx;

        const S = galaxy.galaxy.stars.length;
        this.persisted = this.store.load(this.config.gameId, playerId);
        this.seatMemory = deserializeSeatMemory(this.persisted.seatMemory, S);

        const hydrated = hydrateShadowFromGalaxy({
            engine: this.shadow.engine,
            galaxyPayload: galaxy,
            seatMemory: this.seatMemory,
            monthlyBannedStarSpecs: this.monthlyBannedStarSpecs,
            monthlyBannedCarrierSpecs: this.monthlyBannedCarrierSpecs,
        });

        await this.python.init({
            header: hydrated.staticHeader,
            seat: this.mySeatIndex,
            checkpoint: this.config.checkpointPath,
            checkpointB: this.config.checkpointPathB,
            headMix: this.config.headMix,
            trackerState: this.persisted.beliefTracker,
        });
        this.pythonInitialized = true;

        // Mid-game attach Time-Machine backfill (`GET /api/game/:gameId/galaxy?tick=T`):
        await this.backfillFromTimeMachineIfNeeded(galaxy);

        // Carry over pre-lobby Notes seeding state into persisted storage, and
        // fall back to seeding now if pre-lobby Notes fetch failed transiently.
        let notesStateChanged = false;
        if (
            this.preLobbyNotesState?.seeded &&
            !this.persisted.human.notesSeeded
        ) {
            this.persisted.human.notesSeeded = true;
            if (this.preLobbyNotesState.lastNotesRaw !== undefined) {
                this.persisted.human.lastNotesRaw =
                    this.preLobbyNotesState.lastNotesRaw;
            }
            notesStateChanged = true;
        }
        const initTick = Number(galaxy.state.tick ?? 0);
        const wasNotesSeeded = Boolean(this.persisted.human.notesSeeded);
        if (
            this.config.seedEmptyNotes !== false &&
            !wasNotesSeeded &&
            typeof this.client.getNotes === "function"
        ) {
            const notesResp = await this.client
                .getNotes(this.config.gameId)
                .catch(() => ({ notes: undefined }));
            await this.seedEmptyNotesIfNeeded(notesResp?.notes, initTick);
            if (this.persisted.human.notesSeeded && !wasNotesSeeded) {
                notesStateChanged = true;
            }
        }
        if (notesStateChanged) {
            this.store.save(this.persisted);
        }

        if (this.config.enableSockets !== false) {
            await this.client.connectSocket(this.config.gameId, playerId);
        }

        return {
            playerId,
            alias: me.alias,
            gameName: galaxy?.settings?.general?.name
                ? String(galaxy.settings.general.name)
                : undefined,
            startDate: galaxy?.state?.startDate
                ? new Date(galaxy.state.startDate).toISOString()
                : null,
            tick: initTick,
        };
    }

    /**
     * Populates Solaris private In-Game Notes once with a self-documenting
     * `# === AI ===` block derived from CLI instantiation defaults when Notes
     * is genuinely empty (`null` — Solaris's default for untouched seats — or a
     * blank string).
     *
     * Guardrails:
     * - Respects `config.seedEmptyNotes === false` (`--no-seed-notes`).
     * - Never treats a failed/missing `getNotes` response (`undefined`) as
     *   empty, preventing transient network errors from overwriting Notes.
     * - Never overwrites existing non-empty Notes; marks `notesSeeded = true`
     *   so clearing Notes manually later is also respected.
     * - Safe to invoke before `this.persisted` is loaded (during lobby wait)
     *   and gracefully ignores `saveNotes` errors or stub clients lacking it.
     */
    private async seedEmptyNotesIfNeeded(
        existingNotesRaw: string | null | undefined,
        tick: number,
        onAlert?: (alert: LiveAlert) => void,
    ): Promise<string | null> {
        const emit = onAlert ?? ((a: LiveAlert) => this.emitAlert(a));

        const alreadySeeded = this.persisted
            ? Boolean(this.persisted.human.notesSeeded)
            : Boolean(
                  this.preLobbyNotesState?.seeded ||
                      this.store.hasNotesSeededForGame(this.config.gameId),
              );

        if (this.config.seedEmptyNotes === false || alreadySeeded) {
            return typeof existingNotesRaw === "string"
                ? existingNotesRaw
                : null;
        }

        // `undefined` indicates a failed `getNotes` request — never overwrite.
        // `null` (brand-new Solaris player) or blank string is genuinely empty.
        if (existingNotesRaw === undefined) {
            return null;
        }

        if (
            typeof existingNotesRaw === "string" &&
            existingNotesRaw.trim().length > 0
        ) {
            if (this.persisted) {
                this.persisted.human.notesSeeded = true;
            } else {
                this.preLobbyNotesState = { seeded: true };
            }
            return existingNotesRaw;
        }

        if (typeof this.client.saveNotes !== "function") {
            return typeof existingNotesRaw === "string"
                ? existingNotesRaw
                : null;
        }

        const template = formatDefaultNotesTemplate({
            mode: this.config.mode,
            neutralBorderPosture: this.config.neutralBorderPosture,
            cashReserveCredits: this.config.cashReserveCredits,
            cashFloorCredits: this.config.cashFloorCredits,
            specialistReserveTokens: this.config.specialistReserveTokens,
            autoReady: this.config.autoReady,
            attackOverrides: this.config.attackOverrides,
            expectTech: this.config.expectTech,
        });

        try {
            await this.client.saveNotes(this.config.gameId, template);
            if (this.persisted) {
                this.persisted.human.notesSeeded = true;
                this.persisted.human.lastNotesRaw = template;
            } else {
                this.preLobbyNotesState = {
                    seeded: true,
                    lastNotesRaw: template,
                };
            }
            emit({
                timestamp: new Date().toISOString(),
                tick,
                severity: "info",
                code: "NOTES_SEEDED",
                message:
                    "Seeded empty Solaris In-Game Notes with Admiral CLI defaults.",
            });
            return template;
        } catch (err: any) {
            emit({
                timestamp: new Date().toISOString(),
                tick,
                severity: "warn",
                code: "NOTES_PARSE_WARNING",
                message: `Failed to seed empty Solaris In-Game Notes: ${err?.message ?? String(err)}`,
            });
            return typeof existingNotesRaw === "string"
                ? existingNotesRaw
                : null;
        }
    }

    private async backfillFromTimeMachineIfNeeded(currentGalaxy: any) {
        const curTick = Number(currentGalaxy?.state?.tick ?? 0);
        const timeMachineEnabled =
            currentGalaxy?.settings?.general?.timeMachine === "enabled";
        const maxBackfill = Math.max(0, this.config.backfillMaxTicks ?? 24);

        if (
            !timeMachineEnabled ||
            maxBackfill <= 0 ||
            curTick <= 1 ||
            this.persisted.lastProcessedTick >= 0 ||
            this.persisted.backfilledUpToTick >= curTick - 1
        ) {
            return;
        }

        const startTick = Math.max(1, curTick - maxBackfill);
        const frames: any[] = [];
        const tempMem = deserializeSeatMemory(
            this.persisted.seatMemory,
            currentGalaxy.galaxy.stars.length,
        );

        for (let t = startTick; t < curTick; t++) {
            try {
                const snap = await this.client.getGalaxy(this.config.gameId, t);
                if (!snap?.galaxy?.stars?.length) continue;
                const hyd = hydrateShadowFromGalaxy({
                    engine: this.shadow.engine,
                    galaxyPayload: snap,
                    seatMemory: tempMem,
                    monthlyBannedStarSpecs: this.monthlyBannedStarSpecs,
                    monthlyBannedCarrierSpecs: this.monthlyBannedCarrierSpecs,
                });
                frames.push(hyd.observation.frame);
            } catch {
                // Skip unavailable historical tick snapshots gracefully.
            }
        }

        if (frames.length > 0) {
            this.seatMemory = tempMem;
            await this.python.ingestFrames(frames);
        }
        this.persisted.backfilledUpToTick = curTick - 1;
        this.persisted.seatMemory = serializeSeatMemory(this.seatMemory!);
        this.store.save(this.persisted);
    }

    /**
     * Immediate mid-tick reaction to `playerDiplomaticStatusChanged`:
     * cancels delayed orbital attacks & truncates/alerts on in-flight carriers
     * headed toward newly `ALLIED` or `PROTECTED` players without waiting for
     * the next tick.
     */
    async handleRealtimeDiplomacyChange(): Promise<LiveAction[]> {
        return this.serializeCycle(async () => {
            if (!this.myPlayerId || !this.seatMemory) return [];
            const [galaxy, dipStatuses, notesResp] = await Promise.all([
                this.client.getGalaxy(this.config.gameId),
                this.client.getDiplomacy(this.config.gameId).catch(() => []),
                this.client
                    .getNotes(this.config.gameId)
                    .catch(() => ({ notes: undefined })),
            ]);
            const tick = Number(galaxy.state.tick ?? 0);
            const notesRes = parseNotesDirectives(
                notesResp?.notes,
                this.persisted.human.lastValidDirectives,
            );
            if (notesRes.ok && notesRes.hasBlock) {
                this.persisted.human.lastValidDirectives = notesRes.directives;
            }
            const attackList = notesRes.hasBlock
                ? notesRes.directives.attack
                : (this.config.attackOverrides ?? []);
            const truceList = notesRes.hasBlock
                ? (notesRes.directives.truce ?? [])
                : [];
            const neutralBorder =
                notesRes.directives.neutralBorder ??
                this.config.neutralBorderPosture;
            const effectiveMode = notesRes.directives.mode ?? this.config.mode;

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: this.myPlayerId,
                players: galaxy.galaxy.players,
                diplomaticStatuses: dipStatuses,
                attackList,
                truceList,
                neutralBorderPosture: neutralBorder,
                tick,
                onAlert: (a) => this.emitAlert(a),
            });

            const hyd = hydrateShadowFromGalaxy({
                engine: this.shadow.engine,
                galaxyPayload: galaxy,
                diplomaticStatuses: dipStatuses,
                seatMemory: this.seatMemory.copy(),
                diplomacy,
            });
            const ownCarriers = hyd.shadowGame.galaxy.carriers.filter(
                (c) => c.ownedByPlayerId?.toString() === this.myPlayerId,
            );
            const pinnedIds = updateCarrierPins({
                ownCarriers,
                human: this.persisted.human,
                tick,
                lastProcessedTick: tick,
                graceTicks: this.config.carrierGraceTicks,
                overrideManual: effectiveMode === "override",
            });

            const cancelActions = buildPeaceCancellationActions({
                game: hyd.shadowGame,
                policy: diplomacy,
                pinnedCarrierIds: pinnedIds,
                tick,
                calculateEta: (car, wp) =>
                    this.shadow.engine.container.waypointService.calculateWaypointTicksEta(
                        hyd.shadowGame,
                        car,
                        wp,
                    ) || 1,
                onAlert: (a) => this.emitAlert(a),
                mutateShadow: true,
            });

            if (
                cancelActions.length > 0 &&
                (effectiveMode === "autonomous" ||
                    effectiveMode === "override") &&
                !galaxy.state.locked
            ) {
                const dispatchedSet = new Set(
                    this.persisted.human.dispatchedIdempotencyKeys,
                );
                const res = await dispatchLiveActions({
                    client: this.client,
                    gameId: this.config.gameId,
                    tick,
                    actions: cancelActions,
                    batchScope: `dip-${Date.now()}`,
                    nextTickDate: computeNextTickDate(
                        galaxy.state,
                        galaxy.settings?.gameTime ?? this.cachedGameTime,
                    ),
                    maxRequestsPerSecond: this.config.maxRequestsPerSecond,
                    deadlineSafetyMs: 0,
                    dispatchedKeys: dispatchedSet,
                    onKeyDispatched: (k) =>
                        this.persisted.human.dispatchedIdempotencyKeys.push(k),
                    onAlert: (a) => this.emitAlert(a),
                });
                if (!res.abortedOnConflict) {
                    recordAiCommittedCarriers({
                        postShadowCarriers: hyd.shadowGame.galaxy.carriers,
                        myPlayerId: this.myPlayerId,
                        pinnedCarrierIds: pinnedIds,
                        remappedCarrierIds: res.remappedCarrierIds,
                        human: this.persisted.human,
                        tick,
                    });
                }
            }

            this.store.save(this.persisted);
            return cancelActions;
        });
    }

    /**
     * Immediate mid-tick reaction to `playerTechnologyReceived`:
     * re-evaluates `researchingNow` / `researchQueue` within seconds of an
     * ally sending us a technology so science is never wasted on a wiped tech.
     */
    async handleRealtimeTechReceived(): Promise<LiveAction[]> {
        return this.serializeCycle(async () => {
            if (!this.myPlayerId || !this.seatMemory) return [];
            const [galaxy, dipStatuses, tradeEvents, notesResp] =
                await Promise.all([
                    this.client.getGalaxy(this.config.gameId),
                    this.client
                        .getDiplomacy(this.config.gameId)
                        .catch(() => []),
                    this.client
                        .getEvents(this.config.gameId, 0, 30, "trade")
                        .catch(() => ({ count: 0, events: [] })),
                    this.client
                        .getNotes(this.config.gameId)
                        .catch(() => ({ notes: undefined })),
                ]);

            const tick = Number(galaxy.state.tick ?? 0);
            const notesRes = parseNotesDirectives(
                notesResp?.notes,
                this.persisted.human.lastValidDirectives,
            );
            if (notesRes.ok && notesRes.hasBlock) {
                this.persisted.human.lastValidDirectives = notesRes.directives;
            }
            const effectiveMode = notesRes.directives.mode ?? this.config.mode;
            const expectTech = notesRes.hasBlock
                ? notesRes.directives.expectTech
                : (this.config.expectTech ?? []);
            const attackList = notesRes.hasBlock
                ? notesRes.directives.attack
                : (this.config.attackOverrides ?? []);
            const truceList = notesRes.hasBlock
                ? (notesRes.directives.truce ?? [])
                : [];

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: this.myPlayerId,
                players: galaxy.galaxy.players,
                diplomaticStatuses: dipStatuses,
                attackList,
                truceList,
                neutralBorderPosture:
                    notesRes.directives.neutralBorder ??
                    this.config.neutralBorderPosture,
                tick,
                onAlert: (a) => this.emitAlert(a),
            });

            const hyd = hydrateShadowFromGalaxy({
                engine: this.shadow.engine,
                galaxyPayload: galaxy,
                diplomaticStatuses: dipStatuses,
                seatMemory: this.seatMemory.copy(),
                diplomacy,
                monthlyBannedStarSpecs: this.monthlyBannedStarSpecs,
                monthlyBannedCarrierSpecs: this.monthlyBannedCarrierSpecs,
            });

            const socketTechs = this.pendingSocketTechs.splice(0);
            const received = detectReceivedTechnologies({
                me: hyd.myPlayer,
                technologies: hyd.technologies,
                human: this.persisted.human,
                socketTechEvents: socketTechs,
                tradeEvents: tradeEvents.events,
            });
            if (received.length === 0) return [];

            const maskPlan = computeResearchMasks({
                engine: this.shadow.engine,
                game: hyd.shadowGame,
                me: hyd.myPlayer,
                technologies: hyd.technologies,
                diplomacy,
                expectTech,
            });

            const pyRes = await this.python.decide({
                obs: hyd.observation,
                diplomaticTiers: diplomacy.tiersBySeatIndex,
                neutralBorderPosture: diplomacy.neutralBorderPosture,
                researchAllowedMask: maskPlan.allowedMask,
                bannedStarSpecialists: this.monthlyBannedStarSpecs,
            });

            const resCoord = coordinateResearch({
                engine: this.shadow.engine,
                game: hyd.shadowGame,
                me: hyd.myPlayer,
                technologies: hyd.technologies,
                human: this.persisted.human,
                maskPlan,
                receivedTechs: received,
                resLogits: pyRes.resLogits,
                policyChoice: pyRes.decision.research ?? null,
                expectTech,
                isCycleStart: false,
                forceReevaluate: true,
                overrideManual: effectiveMode === "override",
                onAlert: (a) => this.emitAlert(a),
            });

            if (
                resCoord.actions.length > 0 &&
                (effectiveMode === "autonomous" ||
                    effectiveMode === "override") &&
                !galaxy.state.locked
            ) {
                const dispatchedSet = new Set(
                    this.persisted.human.dispatchedIdempotencyKeys,
                );
                await dispatchLiveActions({
                    client: this.client,
                    gameId: this.config.gameId,
                    tick,
                    actions: resCoord.actions,
                    batchScope: `tech-${Date.now()}`,
                    nextTickDate: computeNextTickDate(
                        galaxy.state,
                        galaxy.settings?.gameTime ?? this.cachedGameTime,
                    ),
                    maxRequestsPerSecond: this.config.maxRequestsPerSecond,
                    deadlineSafetyMs: 0,
                    dispatchedKeys: dispatchedSet,
                    onKeyDispatched: (k) =>
                        this.persisted.human.dispatchedIdempotencyKeys.push(k),
                    onAlert: (a) => this.emitAlert(a),
                });
                this.persisted.human.lastAiResearch = {
                    now: resCoord.desiredNow,
                    next: resCoord.desiredNext,
                    queue: resCoord.desiredQueue,
                    tick,
                };
            }

            this.store.save(this.persisted);
            return resCoord.actions;
        });
    }

    /**
     * Executes one full synchronization + planning (+ optional live dispatch)
     * pass for the current tick.
     */
    async runOnce(trigger = "tick"): Promise<CycleExecutionReport> {
        if (!this.pythonInitialized || !this.myPlayerId || !this.seatMemory) {
            await this.initialize();
        }
        return this.serializeCycle(() =>
            this._executeCycleInternal(trigger, false),
        );
    }

    private async _executeCycleInternal(
        trigger: string,
        isConflictRetry: boolean,
    ): Promise<CycleExecutionReport> {
        const [galaxy, dipStatuses, tradeEvents, allEvents, notesResp] =
            await Promise.all([
                this.client.getGalaxy(this.config.gameId),
                this.client.getDiplomacy(this.config.gameId).catch(() => []),
                this.client
                    .getEvents(this.config.gameId, 0, 30, "trade")
                    .catch(() => ({ count: 0, events: [] })),
                this.client
                    .getEvents(this.config.gameId, 0, 30, "all")
                    .catch(() => ({ count: 0, events: [] })),
                this.client
                    .getNotes(this.config.gameId)
                    .catch(() => ({ notes: undefined })),
            ]);

        this.cachedGameTime = galaxy?.settings?.gameTime ?? this.cachedGameTime;
        this.updatePlayerAliases(galaxy);
        const tick = Number(galaxy.state.tick ?? 0);
        const cycleAlerts: LiveAlert[] = [];
        const recordAlert = (a: LiveAlert) => {
            cycleAlerts.push(a);
            this.emitAlert(a);
        };

        // 1. Seed empty Solaris In-Game Notes once with CLI defaults, then parse `# === AI ===` directives.
        const notesRaw = await this.seedEmptyNotesIfNeeded(
            notesResp?.notes,
            tick,
            recordAlert,
        );
        const notesRes = parseNotesDirectives(
            notesRaw,
            this.persisted.human.lastValidDirectives,
        );
        for (const w of notesRes.warnings) {
            recordAlert({
                timestamp: new Date().toISOString(),
                tick,
                severity: "warn",
                code: "NOTES_PARSE_WARNING",
                message: w,
            });
        }
        if (notesRes.ok) {
            this.persisted.human.lastValidDirectives = notesRes.hasBlock
                ? notesRes.directives
                : null;
        }
        this.persisted.human.lastNotesRaw = notesRaw;

        const directives = notesRes.directives;
        const effectiveMode: OperatingMode =
            directives.mode ?? this.config.mode;
        const cashReserve =
            directives.cashReserve ?? this.config.cashReserveCredits;
        const cashFloor =
            directives.cashFloor ?? this.config.cashFloorCredits ?? 0;
        const specialistReserve =
            directives.specialistReserve ??
            this.config.specialistReserveTokens ??
            0;
        const neutralBorder =
            directives.neutralBorder ?? this.config.neutralBorderPosture;
        const attackList = notesRes.hasBlock
            ? directives.attack
            : (this.config.attackOverrides ?? []);
        const truceList = notesRes.hasBlock ? (directives.truce ?? []) : [];
        const expectTech = notesRes.hasBlock
            ? directives.expectTech
            : (this.config.expectTech ?? []);

        // 2. Build 3-tier Diplomatic Policy.
        const diplomacy = buildDiplomaticPolicy({
            myPlayerId: this.myPlayerId!,
            players: galaxy.galaxy.players,
            diplomaticStatuses: dipStatuses,
            attackList,
            truceList,
            neutralBorderPosture: neutralBorder,
            tick,
            onAlert: recordAlert,
        });
        for (const [pid, entry] of diplomacy.entriesByPlayerId.entries()) {
            this.persisted.human.lastDiplomaticTiers[pid] = entry.tier;
        }

        // 3. Hydrate Shadow Game + SeatMemory + Fog Observation.
        const hyd = hydrateShadowFromGalaxy({
            engine: this.shadow.engine,
            galaxyPayload: galaxy,
            diplomaticStatuses: dipStatuses,
            seatMemory: this.seatMemory!,
            diplomacy,
            monthlyBannedStarSpecs: this.monthlyBannedStarSpecs,
            monthlyBannedCarrierSpecs: this.monthlyBannedCarrierSpecs,
        });

        // 3b. Surface one-time live alerts when non-allied seats appear AFK
        //     (pre-takeover) or transition to built-in AI (BACKLOG #8 / New Kenor).
        const reportedAfk = new Set<string>(
            this.persisted.human.reportedAfkPlayerIds ?? [],
        );
        const reportedAi = new Set<string>(
            this.persisted.human.reportedAiPlayerIds ?? [],
        );
        for (const opp of hyd.shadowGame.galaxy.players) {
            const oPid = opp._id.toString();
            if (oPid === this.myPlayerId || opp.defeated) continue;
            if (diplomacy.getTier(oPid) === "ALLIED") continue;
            if (isAIControlledPlayer(opp)) {
                if (!reportedAi.has(oPid)) {
                    reportedAi.add(oPid);
                    recordAlert({
                        timestamp: new Date().toISOString(),
                        tick,
                        severity: "info",
                        code: "NEIGHBOR_AI_TAKEOVER",
                        message: `Player '${opp.alias}' is AI-controlled (built-in AI blitz heuristics active if hostile).`,
                        details: { playerId: oPid, alias: opp.alias },
                    });
                }
            } else if (isSuspectedAfkPlayer(hyd.shadowGame, opp)) {
                if (!reportedAfk.has(oPid)) {
                    reportedAfk.add(oPid);
                    recordAlert({
                        timestamp: new Date().toISOString(),
                        tick,
                        severity: "info",
                        code: "NEIGHBOR_AFK_DETECTED",
                        message: `Player '${opp.alias}' appears AFK (initial E/I/S/stars unchanged at tick ${tick}; zero defense until AI takeover).`,
                        details: { playerId: oPid, alias: opp.alias },
                    });
                }
            }
        }
        this.persisted.human.reportedAfkPlayerIds = [...reportedAfk];
        this.persisted.human.reportedAiPlayerIds = [...reportedAi];

        // 4. Shared-seat carrier pin detection (`humanPinnedCarriers`).
        const overrideManual = effectiveMode === "override";
        const ownCarriers = hyd.shadowGame.galaxy.carriers.filter(
            (c) => c.ownedByPlayerId?.toString() === this.myPlayerId,
        );
        const overrideCarrierIds = new Set<string>();
        const pinnedCarrierIds = updateCarrierPins({
            ownCarriers,
            human: this.persisted.human,
            tick,
            lastProcessedTick: this.persisted.lastProcessedTick,
            graceTicks: this.config.carrierGraceTicks,
            overrideManual,
            outOverrideCarrierIds: overrideCarrierIds,
        });

        // If `mode: paused`, persist updated SeatMemory/tech levels and stop cleanly!
        if (effectiveMode === "paused" || hyd.myPlayer.defeated) {
            for (const t of hyd.technologies) {
                this.persisted.human.lastKnownTechLevels[t] = Number(
                    hyd.myPlayer.research?.[t]?.level ?? 1,
                );
            }
            this.persisted.lastProcessedTick = tick;
            this.persisted.seatMemory = serializeSeatMemory(this.seatMemory!);
            this.store.save(this.persisted);
            const pausedReport: CycleExecutionReport = {
                tick,
                mode: effectiveMode,
                trigger,
                plannedActions: [],
                dispatchedCount: 0,
                abortedOnConflict: false,
                replanTriggered: false,
                alerts: cycleAlerts,
                diplomacy,
            };
            this.config.onCycleReport?.(pausedReport);
            return pausedReport;
        }

        // 5. Detect received technologies & compute ResearchCoordinator masks.
        const socketTechs = this.pendingSocketTechs.splice(0);
        const receivedTechs = detectReceivedTechnologies({
            me: hyd.myPlayer,
            technologies: hyd.technologies,
            human: this.persisted.human,
            socketTechEvents: socketTechs,
            tradeEvents: tradeEvents.events,
            allRecentEvents: allEvents.events,
        });
        const maskPlan = computeResearchMasks({
            engine: this.shadow.engine,
            game: hyd.shadowGame,
            me: hyd.myPlayer,
            technologies: hyd.technologies,
            diplomacy,
            expectTech,
        });

        // Identify contested unclaimed stars for Invariant 1 & Invariant 5 masking.
        const starIndexById = new Map<string, number>();
        hyd.shadowGame.galaxy.stars.forEach((s, idx) =>
            starIndexById.set(s._id.toString(), idx),
        );
        const contestedUnownedStars: number[] = [];
        for (const c of hyd.shadowGame.galaxy.carriers) {
            if (
                c.orbiting != null ||
                !c.waypoints?.length ||
                !c.ownedByPlayerId
            )
                continue;
            const ownerStr = c.ownedByPlayerId.toString();
            if (ownerStr === this.myPlayerId) continue;
            if (
                diplomacy.isAllied(ownerStr) ||
                diplomacy.isProtected(ownerStr)
            ) {
                const dIdx = starIndexById.get(
                    c.waypoints[0].destination.toString(),
                );
                if (
                    dIdx !== undefined &&
                    !hyd.shadowGame.galaxy.stars[dIdx].ownedByPlayerId
                ) {
                    contestedUnownedStars.push(dIdx);
                }
            }
        }

        const prodTicks = hyd.shadowGame.settings.galaxy.productionTicks || 20;
        const isTurnBased =
            hyd.shadowGame.settings.gameTime?.gameType === "turnBased";
        const turnJumps = isTurnBased
            ? Math.max(
                  1,
                  Number(hyd.shadowGame.settings.gameTime?.turnJumps ?? 1),
              )
            : 1;
        const currentCycleIndex = Math.floor(tick / Math.max(1, prodTicks));
        const hasSavedCycleEcoHold =
            this.persisted.cycleEcoHold != null &&
            this.persisted.cycleEcoHold.cycleIndex === currentCycleIndex;
        const alreadySpentCycle0AtTick0 =
            turnJumps === 1 && tick === 1 && hasSavedCycleEcoHold;
        const isCycleStart =
            turnJumps > 1
                ? tick % prodTicks < turnJumps
                : (tick === 0 || tick % prodTicks === 1) &&
                  !alreadySpentCycle0AtTick0;
        const allBannedStarSpecs = [
            ...(hyd.shadowGame.settings.specialGalaxy.specialistBans?.star ??
                []),
            ...this.monthlyBannedStarSpecs,
        ];

        const executorConfig = this.resolveExecutorConfig(tick);
        const liveCreditsBeforeExec = Math.max(
            0,
            Math.floor(hyd.myPlayer.credits ?? 0),
        );
        const reserveCalc = computeEffectiveCycleReserve({
            prev: this.persisted.cycleReserveState,
            cycleIndex: currentCycleIndex,
            configuredReserve: cashReserve,
            configuredFloor: cashFloor,
            liveCreditsBeforeExec,
        });
        const effectiveCashReserve = reserveCalc.effectiveReserve;
        const savedCycleEcoDeficit =
            this.persisted.cycleEcoDeficit?.credits !== undefined
                ? Math.max(0, Math.floor(this.persisted.cycleEcoDeficit.credits))
                : undefined;

        // 6. Query Python `AdmiralNet` + `BeliefTracker` (with optional 1-cycle lookahead).
        let chosenDecision: AdmiralDecision;
        let resLogits: number[];
        let sampledWorlds: BeliefWorld[] | undefined;

        if (this.config.useSearchPlanner && isCycleStart) {
            const prop = await this.python.proposeSearch({
                obs: hyd.observation,
                diplomaticTiers: diplomacy.tiersBySeatIndex,
                neutralBorderPosture: neutralBorder,
                researchAllowedMask: maskPlan.allowedMask,
                bannedStarSpecialists: allBannedStarSpecs,
                contestedUnownedStars,
                nPlans: this.config.searchPlans ?? 8,
                nWorlds: this.config.searchWorlds ?? 3,
                seed: tick + 1,
                temperature: this.config.searchTemperature ?? 0.85,
            });
            resLogits = prop.resLogits;
            sampledWorlds = prop.worlds;
            this.persisted.beliefTracker = prop.trackerState;
            chosenDecision = await this._selectBestPlanViaLookahead({
                hyd,
                plans: prop.plans,
                worlds: prop.worlds,
                diplomacy,
                pinnedCarrierIds,
                cashReserve: effectiveCashReserve,
                executorConfig,
            });
        } else {
            const pyOut = await this.python.decide({
                obs: hyd.observation,
                diplomaticTiers: diplomacy.tiersBySeatIndex,
                neutralBorderPosture: neutralBorder,
                researchAllowedMask: maskPlan.allowedMask,
                bannedStarSpecialists: allBannedStarSpecs,
                contestedUnownedStars,
            });
            chosenDecision = pyOut.decision;
            resLogits = pyOut.resLogits;
            this.persisted.beliefTracker = pyOut.trackerState;
        }

        // 7. Coordinate Research (`SetResearchNow` / `SetResearchQueue`).
        const resCoord = coordinateResearch({
            engine: this.shadow.engine,
            game: hyd.shadowGame,
            me: hyd.myPlayer,
            technologies: hyd.technologies,
            human: this.persisted.human,
            maskPlan,
            receivedTechs,
            resLogits,
            policyChoice: chosenDecision.research ?? null,
            expectTech,
            isCycleStart,
            overrideManual,
            onAlert: recordAlert,
        });

        // 8. Compute scheduled bulk upgrade reserve & run Shadow-Sim CommandRecorder!
        const scheduledReserve = estimateScheduledActionsReserve(
            this.shadow.engine,
            hyd.shadowGame,
            hyd.myPlayer,
        );

        const wantDebugTrace = Boolean(this.config.debugTracePath);
        const rawStarShipsBeforeShadow = wantDebugTrace
            ? galaxy.galaxy.stars.map((s: any) =>
                  s.ships != null ? Number(s.ships) : null,
              )
            : null;
        const preShadowCarriers = wantDebugTrace
            ? hyd.shadowGame.galaxy.carriers.map((c) => ({
                  id: c._id.toString(),
                  name: c.name,
                  ownerId: c.ownedByPlayerId?.toString() ?? null,
                  x: c.location.x,
                  y: c.location.y,
                  ships: hyd.view.carrierShips.has(c) ? (c.ships ?? 0) : null,
                  orbitingId: c.orbiting?.toString() ?? null,
                  destId: c.waypoints?.[0]?.destination?.toString() ?? null,
                  eta:
                      c.orbiting == null && c.waypoints?.length
                          ? this.shadow.engine.container.waypointService.calculateWaypointTicksEta(
                                hyd.shadowGame,
                                c,
                                c.waypoints[0],
                            ) || 1
                          : null,
                  specialistId: c.specialistId ?? null,
              }))
            : null;

        const savedCycleEcoHold =
            this.persisted.cycleEcoHold &&
            this.persisted.cycleEcoHold.cycleIndex === currentCycleIndex
                ? this.persisted.cycleEcoHold.credits
                : undefined;

        const recorded = await recordShadowTickActions({
            engine: this.shadow.engine,
            executor: this.shadow.executor,
            shadowGame: hyd.shadowGame,
            mySeatIndex: hyd.mySeatIndex,
            seatMemory: this.seatMemory!,
            view: hyd.view,
            decision: chosenDecision,
            researchActions: resCoord.actions,
            diplomacy,
            pinnedCarrierIds,
            overrideCarrierIds: overrideManual ? overrideCarrierIds : undefined,
            cashReserveCredits: effectiveCashReserve,
            scheduledActionCredits: scheduledReserve,
            allowEmergencyDefenseReserveDip:
                this.config.allowEmergencyDefenseReserveDip,
            specialistReserveTokens: specialistReserve,
            allowEmergencySpecialistDip:
                this.config.allowEmergencySpecialistDip ?? true,
            bannedStarSpecialists: new Set(allBannedStarSpecs),
            executorConfig,
            cycleEcoHoldCredits: savedCycleEcoHold,
            cycleEcoDeficitCredits: savedCycleEcoDeficit,
            collectOffenseTrace: wantDebugTrace,
        });
        for (const a of recorded.alerts) {
            recordAlert(a);
        }

        if (this.config.debugTracePath) {
            this._appendDebugTrace({
                tracePath: this.config.debugTracePath,
                rawGalaxy: galaxy,
                hyd,
                diplomacy,
                effectiveMode,
                trigger,
                decision: chosenDecision,
                rawStarShipsBeforeShadow: rawStarShipsBeforeShadow!,
                preShadowCarriers: preShadowCarriers!,
                offenseTrace: recorded.offenseTrace,
                defenseTrace: recorded.defenseTrace,
                plannedActions: recorded.actions,
                sampledWorlds,
            });
        }

        // 9. Handle Operating Mode (`advisor` | `approval` | `autonomous` | `override`).
        let shouldDispatch = false;
        if (effectiveMode === "autonomous" || effectiveMode === "override") {
            shouldDispatch = true;
        } else if (
            effectiveMode === "approval" &&
            recorded.actions.length > 0
        ) {
            shouldDispatch = this.config.approvalHandler
                ? await this.config.approvalHandler(recorded.actions, tick)
                : false;
        }

        let dispatchedCount = 0;
        let abortedOnConflict = false;
        let deferredByDeadline = false;
        let autoReadied = false;
        let remapped = new Map<string, string>();
        let conflictError: string | undefined;

        if (
            shouldDispatch &&
            recorded.actions.length > 0 &&
            !galaxy.state.locked
        ) {
            const dispatchedSet = new Set(
                this.persisted.human.dispatchedIdempotencyKeys,
            );
            const batchRes = await dispatchLiveActions({
                client: this.client,
                gameId: this.config.gameId,
                tick,
                actions: recorded.actions,
                batchScope: trigger,
                nextTickDate: computeNextTickDate(
                    galaxy.state,
                    galaxy.settings?.gameTime ?? this.cachedGameTime,
                ),
                maxRequestsPerSecond: this.config.maxRequestsPerSecond,
                deadlineSafetyMs: this.config.deadlineSafetyMs,
                dispatchedKeys: dispatchedSet,
                onKeyDispatched: (k) =>
                    this.persisted.human.dispatchedIdempotencyKeys.push(k),
                onAlert: recordAlert,
            });
            dispatchedCount = batchRes.dispatchedCount;
            abortedOnConflict = batchRes.abortedOnConflict;
            deferredByDeadline = batchRes.deferredByDeadline;
            conflictError = batchRes.conflictError;
            remapped = batchRes.remappedCarrierIds;

            if (!abortedOnConflict) {
                this.persisted.human.lastAiResearch = {
                    now: resCoord.desiredNow,
                    next: resCoord.desiredNext,
                    queue: resCoord.desiredQueue,
                    tick,
                };
                const builtTempIds = new Set(
                    recorded.actions
                        .filter((a) => a.type === "BuildCarrier")
                        .map((a) => (a as any).tempCarrierId as string),
                );
                recordAiCommittedCarriers({
                    postShadowCarriers: recorded.postShadowGame.galaxy.carriers,
                    myPlayerId: this.myPlayerId!,
                    pinnedCarrierIds,
                    remappedCarrierIds: remapped,
                    unmappedTempCarrierIds: builtTempIds,
                    human: this.persisted.human,
                    tick,
                });
            }
        }

        const committedThisTick =
            !abortedOnConflict &&
            !galaxy.state.locked &&
            (shouldDispatch ||
                effectiveMode === "autonomous" ||
                effectiveMode === "override");

        if (recorded.cycleEcoHoldCredits !== undefined && committedThisTick) {
            this.persisted.cycleEcoHold = {
                cycleIndex: currentCycleIndex,
                credits: recorded.cycleEcoHoldCredits,
            };
        }
        if (
            recorded.cycleEcoDeficitCredits !== undefined &&
            committedThisTick
        ) {
            this.persisted.cycleEcoDeficit = {
                credits: recorded.cycleEcoDeficitCredits,
                updatedTick: tick,
            };
        }
        if (committedThisTick) {
            this.persisted.cycleReserveState = advanceCycleReserveState({
                cycleIndex: currentCycleIndex,
                tick,
                configuredReserve: cashReserve,
                configuredFloor: cashFloor,
                effectiveReserveBeforeExec: effectiveCashReserve,
                preExecCredits: liveCreditsBeforeExec,
                postExecCredits: recorded.postExecCredits,
            });
        }

        // Optional Turn-Based Auto-Ready (`auto_ready: true` / `--auto-ready`):
        // - Only fires in `autonomous` or `override` mode on active turn-based games
        //   after clean dispatch (no conflict / deadline deferral).
        // - In `autonomous` (hybrid) mode, skips auto-readying if an `urgent` alert
        //   was emitted this tick so the human can react/negotiate first.
        // - In `override` (fire-and-forget) mode, clicks Ready even on urgent alerts.
        const autoReady =
            directives.autoReady ?? this.config.autoReady ?? false;
        if (
            autoReady &&
            isTurnBased &&
            (effectiveMode === "autonomous" || effectiveMode === "override") &&
            !abortedOnConflict &&
            !deferredByDeadline &&
            !galaxy.state.locked &&
            !galaxy.state.paused &&
            Boolean(galaxy.state.startDate) &&
            !galaxy.state.endDate &&
            !hyd.myPlayer.ready
        ) {
            const hasUrgentAlert = cycleAlerts.some(
                (a) => a.severity === "urgent",
            );
            if (effectiveMode === "autonomous" && hasUrgentAlert) {
                recordAlert({
                    timestamp: new Date().toISOString(),
                    tick,
                    severity: "info",
                    code: "AUTO_READY_SKIPPED",
                    message:
                        "Skipped auto-ready in autonomous mode due to an urgent alert this tick (switch to mode: override for fire-and-forget).",
                });
            } else {
                const readyKey = `${this.config.gameId}-t${tick}-ready`;
                if (
                    !this.persisted.human.dispatchedIdempotencyKeys.includes(
                        readyKey,
                    )
                ) {
                    await this.client.readyTurn(this.config.gameId, readyKey);
                    this.persisted.human.dispatchedIdempotencyKeys.push(
                        readyKey,
                    );
                    autoReadied = true;
                }
            }
        }

        this.persisted.lastProcessedTick = tick;
        this.persisted.seatMemory = serializeSeatMemory(this.seatMemory!);
        this.persisted.human.auditLog.push({
            timestamp: new Date().toISOString(),
            tick,
            mode: effectiveMode,
            trigger,
            plannedActions: recorded.actions,
            dispatchedCount,
            remappedCarriers: Object.fromEntries(remapped.entries()),
            conflictError,
        });
        this.store.save(this.persisted);

        // Stale-State Conflict Recovery (Section 2.4): re-fetch & re-plan at most once!
        if (abortedOnConflict && !isConflictRetry) {
            const retryReport = await this._executeCycleInternal(
                `${trigger}:conflict_replan`,
                true,
            );
            return {
                ...retryReport,
                replanTriggered: true,
                alerts: [...cycleAlerts, ...retryReport.alerts],
            };
        }

        const finalReport: CycleExecutionReport = {
            tick,
            mode: effectiveMode,
            trigger,
            plannedActions: recorded.actions,
            dispatchedCount,
            abortedOnConflict,
            autoReadied,
            replanTriggered: false,
            alerts: cycleAlerts,
            diplomacy,
        };
        this.config.onCycleReport?.(finalReport);
        return finalReport;
    }

    private async _selectBestPlanViaLookahead(params: {
        hyd: ReturnType<typeof hydrateShadowFromGalaxy>;
        plans: AdmiralDecision[];
        worlds: BeliefWorld[];
        diplomacy: DiplomaticPolicy;
        pinnedCarrierIds: ReadonlySet<string>;
        cashReserve: number;
        executorConfig?: Partial<TacticalExecutorConfig>;
    }): Promise<AdmiralDecision> {
        const {
            hyd,
            plans,
            worlds,
            diplomacy,
            pinnedCarrierIds,
            cashReserve,
            executorConfig,
        } = params;
        if (plans.length <= 1) return plans[0] ?? {};

        const engine = this.shadow.engine;
        const executor = this.shadow.executor;
        const baseGame = hyd.shadowGame;
        const mySeat = hyd.mySeatIndex;
        const myId = baseGame.galaxy.players[mySeat]._id.toString();
        const horizon = baseGame.settings.galaxy.productionTicks || 20;
        const baseCycleIndex = Math.floor(
            baseGame.state.tick / Math.max(1, horizon),
        );
        const initialCycleEcoHold =
            this.persisted.cycleEcoHold &&
            this.persisted.cycleEcoHold.cycleIndex === baseCycleIndex
                ? this.persisted.cycleEcoHold.credits
                : undefined;

        // Build determinized fog-legal world templates preserving diplomatic statuses!
        const worldJsonTemplates = worlds.map((w) => {
            const copy = engine.clone(baseGame);
            copy.galaxy.stars.forEach((s, i) => {
                if (s.ownedByPlayerId?.toString() === myId) return;
                if (hyd.view.stars[i] !== VISIBLE) {
                    const sh = Math.max(0, Math.round(w.ships[i] ?? 0));
                    s.ships = sh;
                    s.shipsActual = sh;
                }
                if (hyd.view.stars[i] === HIDDEN) {
                    s.infrastructure = {
                        economy: Math.max(0, Math.round(w.economy?.[i] ?? 0)),
                        industry: Math.max(0, Math.round(w.industry?.[i] ?? 0)),
                        science: Math.max(0, Math.round(w.science?.[i] ?? 0)),
                    };
                }
            });
            for (const p of copy.galaxy.players) {
                const pid = p._id.toString();
                if (pid === myId) continue;
                p.credits = p.defeated ? 0 : 100;
                p.creditsSpecialists = 0;
                // Keep ALLIED / PROTECTED opponents passive toward non-enemies in rollout
                // while HOSTILE opponents use built-in AI (`userId = null`).
                p.userId = diplomacy.isHostile(pid) ? null : p._id;
            }
            return engine.toJSON(copy);
        });

        const leaves: {
            frame: any;
            ownFacts: any;
            players: { stars: number; ships: number; defeated: boolean }[];
            ticksToEnd: number | null;
        }[] = [];

        const origRandom = Math.random;
        try {
            for (const plan of plans) {
                for (let wi = 0; wi < worldJsonTemplates.length; wi++) {
                    const simGame = engine.fromJSON(
                        JSON.parse(JSON.stringify(worldJsonTemplates[wi])),
                    );
                    const simPlayer = simGame.galaxy.players[mySeat];
                    const simMem = this.seatMemory!.copy();
                    simMem.update(engine, simGame, simPlayer);

                    engine.seed(101 + wi * 997 + baseGame.state.tick);
                    for (
                        let step = 0;
                        step < horizon && !simGame.state.endDate;
                        step++
                    ) {
                        await executor.executeTick(
                            simGame,
                            simPlayer,
                            plan,
                            undefined,
                            simMem.view?.stars ?? null,
                            {
                                diplomacy: diplomacy.toExecutorHooks(),
                                pinnedCarrierIds,
                                respectIgnoreBulkUpgrade: true,
                                cashReserveCredits: cashReserve,
                                executorConfig,
                                cycleEcoHoldCredits:
                                    step === 0
                                        ? initialCycleEcoHold
                                        : undefined,
                                cycleEcoDeficitCredits:
                                    step === 0
                                        ? this.persisted.cycleEcoDeficit
                                              ?.credits
                                        : undefined,
                            },
                        );
                        await engine.tick(simGame, 1);
                        simMem.update(engine, simGame, simPlayer);
                    }

                    const lfFrame = seatFrame(
                        simGame,
                        simMem,
                        hyd.technologies,
                    );
                    const lfOwn = computeLiveOwnFacts({
                        engine,
                        game: simGame,
                        player: simPlayer,
                        technologies: hyd.technologies,
                        view: simMem.view!,
                        diplomacy,
                    });
                    const standings = simGame.galaxy.players.map((p, idx) => ({
                        stars: lfFrame.stats[idx][0],
                        ships: lfFrame.stats[idx][1],
                        defeated: Boolean(p.defeated),
                    }));
                    leaves.push({
                        frame: lfFrame,
                        ownFacts: lfOwn,
                        players: standings,
                        ticksToEnd:
                            simGame.state.ticksToEnd != null
                                ? Math.max(0, simGame.state.ticksToEnd)
                                : null,
                    });
                }
            }
        } finally {
            Math.random = origRandom;
        }

        const { scores } = await this.python.scoreLeaves({
            leaves,
            diplomaticTiers: diplomacy.tiersBySeatIndex,
            neutralBorderPosture: diplomacy.neutralBorderPosture,
        });

        const K = worldJsonTemplates.length;
        let bestPlanIdx = 0;
        let bestAvg = -Infinity;
        for (let m = 0; m < plans.length; m++) {
            let sum = 0;
            for (let wi = 0; wi < K; wi++) {
                sum += scores[m * K + wi] ?? 0;
            }
            const avg = sum / Math.max(1, K);
            if (avg > bestAvg) {
                bestAvg = avg;
                bestPlanIdx = m;
            }
        }

        return plans[bestPlanIdx];
    }

    /**
     * Starts the continuous real-time tick polling loop (sleeping in <= 60s
     * interruptible chunks until `computeNextTickDate(...) + tickOffsetMs`,
     * then polling `/state` every `pollIntervalMs` around the tick boundary).
     */
    async start(): Promise<void> {
        if (!this.pythonInitialized) {
            await this.initialize();
        }
        this.running = true;

        while (this.running && !this.stopped) {
            try {
                const stateResp = await this.client.getState(
                    this.config.gameId,
                );
                const state = stateResp?.state ?? {};
                if (state.endDate || state.winner) {
                    break;
                }

                const curTick = Number(state.tick ?? 0);
                if (
                    !state.paused &&
                    !state.locked &&
                    state.startDate &&
                    curTick > this.persisted.lastProcessedTick
                ) {
                    await this.runOnce("tick");
                }

                // Compute polite sleep duration until next expected tick + `tickOffsetMs`
                // (respecting any DB `startDate` countdown as well as `lastTickDate + speed`).
                let waitMs = this.config.pollIntervalMs;
                const nextTick = computeNextTickDate(
                    state,
                    this.cachedGameTime,
                );
                if (nextTick) {
                    const targetMs =
                        nextTick.getTime() + this.config.tickOffsetMs;
                    const delta = targetMs - Date.now();
                    if (delta > this.config.pollIntervalMs) {
                        waitMs = Math.min(delta, 60_000);
                    }
                }
                await this.sleepInterruptible(Math.max(250, waitMs));
            } catch {
                await this.sleepInterruptible(
                    Math.max(1000, this.config.pollIntervalMs),
                );
            }
        }
    }

    private _appendDebugTrace(params: {
        tracePath: string;
        rawGalaxy: any;
        hyd: ReturnType<typeof hydrateShadowFromGalaxy>;
        diplomacy: DiplomaticPolicy;
        effectiveMode: OperatingMode;
        trigger: string;
        decision: AdmiralDecision;
        rawStarShipsBeforeShadow: (number | null)[];
        preShadowCarriers: {
            id: string;
            name: string;
            ownerId: string | null;
            x: number;
            y: number;
            ships: number | null;
            orbitingId: string | null;
            destId: string | null;
            eta: number | null;
            specialistId: number | null;
        }[];
        offenseTrace: import("../tacticalExecutor").TacticalOffenseTraceEntry[];
        defenseTrace?: import("../tacticalExecutor").TacticalDefenseTraceEntry[];
        plannedActions: LiveAction[];
        sampledWorlds?: BeliefWorld[];
    }): void {
        const {
            tracePath,
            rawGalaxy,
            hyd,
            diplomacy,
            effectiveMode,
            trigger,
            decision,
            rawStarShipsBeforeShadow,
            preShadowCarriers,
            offenseTrace,
            defenseTrace,
            plannedActions,
            sampledWorlds,
        } = params;
        const defenseByStar = new Map(
            (defenseTrace ?? []).map((d) => [d.starIndex, d]),
        );
        const game = hyd.shadowGame;
        const myId = hyd.myPlayer._id.toString();
        const starIdxById = new Map<string, number>();
        game.galaxy.stars.forEach((s, i) => starIdxById.set(s._id.toString(), i));
        const playerIdxById = new Map<string, number>();
        game.galaxy.players.forEach((p, i) =>
            playerIdxById.set(p._id.toString(), i),
        );

        const obsStats: number[][] = (hyd.observation as any).stats ?? [];
        const rawPlayers: any[] = rawGalaxy?.galaxy?.players ?? [];
        const visibleShipsBySeat = new Array<number>(
            game.galaxy.players.length,
        ).fill(0);
        const hiddenStarsBySeat = new Array<number>(
            game.galaxy.players.length,
        ).fill(0);
        const nebulaStarsBySeat = new Array<number>(
            game.galaxy.players.length,
        ).fill(0);

        const stars: LiveDebugTraceStar[] = game.galaxy.stars.map((s, i) => {
            const ownerId = s.ownedByPlayerId?.toString() ?? null;
            const ownerIndex =
                ownerId != null ? (playerIdxById.get(ownerId) ?? -1) : -1;
            const vis = hyd.view.stars[i];
            const rawSh = rawStarShipsBeforeShadow[i] ?? null;
            if (ownerIndex >= 0) {
                if (vis === VISIBLE && rawSh != null) {
                    visibleShipsBySeat[ownerIndex] += Math.floor(rawSh);
                } else if (vis !== VISIBLE) {
                    hiddenStarsBySeat[ownerIndex]++;
                }
                if (s.isNebula) {
                    nebulaStarsBySeat[ownerIndex]++;
                }
            }
            const def = defenseByStar.get(i);
            return {
                index: i,
                id: s._id.toString(),
                name: s.name,
                x: s.location.x,
                y: s.location.y,
                ownerIndex,
                ownerId,
                isNebula: Boolean(s.isNebula),
                isAsteroidField: Boolean(s.isAsteroidField),
                isBinaryStar: Boolean(s.isBinaryStar),
                homeStar: Boolean(s.homeStar),
                warpGate: Boolean(s.warpGate),
                specialistId: s.specialistId ?? null,
                visibility: vis,
                rawShips: rawSh,
                believedShips: decision.beliefs?.ships?.[i] ?? null,
                memShips: Math.round(this.seatMemory?.ships[i] ?? 0),
                seenTick: this.seatMemory?.seenTick[i] ?? -1,
                economy: Number(s.infrastructure?.economy ?? 0),
                industry: Number(s.infrastructure?.industry ?? 0),
                science: Number(s.infrastructure?.science ?? 0),
                believedIndustry: decision.beliefs?.industry?.[i] ?? null,
                attackDesire:
                    decision.attackDesire?.[i] != null
                        ? Number(decision.attackDesire[i])
                        : null,
                garrisonTarget:
                    def != null
                        ? def.garrisonTarget
                        : decision.garrisonTarget?.[i] != null
                          ? Number(decision.garrisonTarget[i])
                          : null,
                lockedShips: def != null ? def.lockedShips : null,
                hostileBorder: def != null ? def.hostileBorder : undefined,
                isDoomed: def != null ? def.isDoomed : undefined,
            };
        });

        const carriers: LiveDebugTraceCarrier[] = preShadowCarriers.map((c) => {
            const ownerIndex =
                c.ownerId != null ? (playerIdxById.get(c.ownerId) ?? -1) : -1;
            if (ownerIndex >= 0 && c.ships != null) {
                visibleShipsBySeat[ownerIndex] += c.ships;
            }
            return {
                id: c.id,
                name: c.name,
                ownerIndex,
                ownerId: c.ownerId,
                x: c.x,
                y: c.y,
                ships: c.ships,
                orbitingIndex:
                    c.orbitingId != null
                        ? (starIdxById.get(c.orbitingId) ?? -1)
                        : -1,
                destIndex:
                    c.destId != null ? (starIdxById.get(c.destId) ?? -1) : -1,
                eta: c.eta,
                specialistId: c.specialistId,
            };
        });

        const players: LiveDebugTracePlayer[] = game.galaxy.players.map(
            (p, i) => {
                const pid = p._id.toString();
                const row = obsStats[i] ?? [0, 0, 0, 0, 0, 0];
                const rawP = rawPlayers[i];
                const colour =
                    rawP?.colour?.value ??
                    (p as any)?.colour?.value ??
                    "#94a3b8";
                const pubShips = Math.round(Number(row[1] ?? 0));
                const visShips = visibleShipsBySeat[i] ?? 0;
                return {
                    seatIndex: i,
                    playerId: pid,
                    alias: p.alias || `Seat ${i}`,
                    colour: String(colour),
                    isMe: pid === myId,
                    tier:
                        pid === myId
                            ? "SELF"
                            : (diplomacy.tiersBySeatIndex[i] ?? "HOSTILE"),
                    defeated: Boolean(p.defeated),
                    publicStars: Math.round(Number(row[0] ?? 0)),
                    publicShips: pubShips,
                    publicCarriers: Math.round(Number(row[2] ?? 0)),
                    publicEconomy: Math.round(Number(row[3] ?? 0)),
                    publicIndustry: Math.round(Number(row[4] ?? 0)),
                    publicScience: Math.round(Number(row[5] ?? 0)),
                    visibleShips: visShips,
                    unseenShips: Math.max(0, pubShips - visShips),
                    hiddenStarCount: hiddenStarsBySeat[i] ?? 0,
                    nebulaStarCount: nebulaStarsBySeat[i] ?? 0,
                    weapons: Number(p.research?.weapons?.level ?? 1),
                    hyperspace: Number(p.research?.hyperspace?.level ?? 1),
                    scanning: Number(p.research?.scanning?.level ?? 1),
                    manufacturing: Number(
                        p.research?.manufacturing?.level ?? 1,
                    ),
                };
            },
        );

        const hsDist =
            this.shadow.engine.container.distanceService.getHyperspaceDistance(
                game,
                Number(hyd.myPlayer.research?.hyperspace?.level ?? 1),
            );
        const scanDist =
            this.shadow.engine.container.distanceService.getScanningDistance(
                game,
                Number(hyd.myPlayer.research?.scanning?.level ?? 1),
            );

        let lookaheadWorlds: LiveDebugTraceRecord["lookaheadWorlds"];
        if (sampledWorlds && sampledWorlds.length > 0) {
            lookaheadWorlds = sampledWorlds.map((w, wi) => {
                const starShips: Record<number, number> = {};
                for (let i = 0; i < stars.length; i++) {
                    if (
                        stars[i].ownerIndex >= 0 &&
                        stars[i].ownerIndex !== hyd.mySeatIndex &&
                        stars[i].visibility !== VISIBLE &&
                        w.ships?.[i] != null
                    ) {
                        starShips[i] = Math.round(Number(w.ships[i]) * 10) / 10;
                    }
                }
                return { worldIndex: wi, starShips };
            });
        }

        const rec: LiveDebugTraceRecord = {
            version: 1,
            timestamp: new Date().toISOString(),
            gameId: this.config.gameId,
            tick: game.state.tick,
            mode: effectiveMode,
            trigger,
            mySeatIndex: hyd.mySeatIndex,
            myPlayerId: myId,
            carrierSpeed: Number(
                game.settings.specialGalaxy.carrierSpeed ?? 0.025,
            ),
            hyperspaceDistance: hsDist,
            scanningDistance: scanDist,
            attackMargin:
                decision.attackMargin != null
                    ? Number(decision.attackMargin)
                    : null,
            players,
            stars,
            carriers,
            offenseTrace,
            plannedActions,
            lookaheadWorlds,
        };

        try {
            fs.mkdirSync(path.dirname(tracePath), { recursive: true });
            fs.appendFileSync(tracePath, JSON.stringify(rec) + "\n", "utf8");
        } catch {
            // Never fail live execution because of optional debug trace I/O.
        }
    }

    stop() {
        this.running = false;
        this.stopped = true;
        this.sleepWake?.();
        this.client.disconnectSocket();
        this.python.close();
        this.store.close();
    }
}
