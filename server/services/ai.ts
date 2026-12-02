import { Game } from "./types/Game";
import { Player } from "./types/Player";
import { AiConfig, DEFAULT_AI_CONFIG, KnownAttack } from "./types/Ai";
import CarrierService from "./carrier";
import {
    CombatService,
    DistanceService,
    InfrastructureCostService,
    PathfindingService,
} from "@solaris/common";
import PlayerService from "./player";
import ShipTransferService from "./shipTransfer";
import StarService from "./star";
import StarUpgradeService from "./starUpgrade";
import { WaypointService } from "@solaris/common";
import { Star } from "./types/Star";
import { Carrier } from "./types/Carrier";
import { getOrInsert, maxBy, notNull, reverseSort } from "@solaris/common";
import { CarrierWaypoint, CarrierWaypointActionType } from "@solaris/common";
import ReputationService from "./reputation";
import DiplomacyService from "./diplomacy";
import PlayerStatisticsService from "./playerStatistics";
import { DBObjectId } from "./types/DBObjectId";
import BasicAIService from "./basicAi";
import PlayerAfkService from "./playerAfk";
import ShipService from "./ship";
import { logger } from "../utils/logging";
import mongoose from "mongoose";
import SaveWaypointsService from "./saveWaypoints";
import { TechnologyService } from "@solaris/common";
import { StarDataService } from "@solaris/common";
import { IEventService } from "./types/IEventService";
import { IStatisticsService } from "./types/IStatisticsService";

const Heap = require("qheap");

enum AiAction {
    DefendStar,
    ClaimStar,
    InvadeStar,
}

interface DefendStarOrder {
    type: AiAction.DefendStar;
    score: number;
    star: string;
    ticksUntil: number;
    incomingCarriers: Carrier[];
}

interface ClaimStarOrder {
    type: AiAction.ClaimStar;
    star: string;
    score: number;
}

interface InvadeStarOrder {
    type: AiAction.InvadeStar;
    star: string;
    score: number;
}

interface TracePoint {
    starId: string;
    action?: CarrierWaypointActionType;
}

enum BorderStarType {
    EmptySpace,
    FreeStars,
    HostileBorder,
}

interface BorderStarData {
    otherPlayersBordering: Set<string>;
    starsInRange: Set<string>;
    type: BorderStarType;
}

type Order = DefendStarOrder | ClaimStarOrder | InvadeStarOrder;

// An order the advanced AI is considering, as shown to an outside agent.
// Keys name an order across ticks: defend orders for the same star share a
// key whatever their arrival tick.
export interface AiOrderCandidate {
    key: string;
    kind: "defend" | "invade" | "claim";
    star: string;
    score: number;
    ticksUntil?: number;
    // Ships the order takes: for an invasion, the ships needed to win
    // against what the player sees at the star (before the attack
    // margin); for a defense, the attackers seen coming; 1 for a claim.
    shipsNeeded: number;
    // The player's ships, at its stars and on carriers orbiting them, one
    // hyperspace jump from the star (including the star itself).
    shipsNearby: number;
}

type StarGraph = Map<string, Set<string>>;

interface Context {
    playerStars: Star[];
    playerCarriers: Carrier[];
    starsById: Map<string, Star>;
    allReachableFromPlayerStars: StarGraph;
    freelyReachableFromPlayerStars: StarGraph;
    reachablePlayerStars: StarGraph;
    freelyReachableStars: StarGraph;
    allCanReachPlayerStars: StarGraph;
    starsInGlobalRange: StarGraph;
    borderStars: Map<string, BorderStarData>;
    carriersOrbiting: Map<string, Carrier[]>;
    carriersById: Map<string, Carrier>;
    attacksByStarId: Map<string, Map<number, Carrier[]>>;
    attackedStarIds: Set<string>;
    playerEconomy: number;
    playerIndustry: number;
    playerScience: number;
    playerShips: number;
    transitFromCarriers: Map<string, Carrier[]>;
    arrivingAtCarriers: Map<string, Carrier[]>;
}

interface Assignment {
    carriers: Carrier[];
    star: Star;
    totalShips: number;
}

interface FoundAssignment {
    assignment: Assignment;
    trace: TracePoint[];
}

interface Movement {
    from: Star;
    to: Star;
    score: number;
}

const log = logger("AI Service");

// IMPORTANT IMPLEMENTATION NOTES
// During AI tick, care must be taken to NEVER write any changes to the database.
// This is performed automatically by mongoose (when calling game.save()).
// Use the writeToDB parameters to skip (or introduce them where needed).
// Otherwise, changes will get duplicated.
// A fixed number in [0, 1) for a string (FNV-1a), for choices that must not
// draw on Math.random and so change nothing else in the game.
const _hashUnit = (text: string): number => {
    let h = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) {
        h ^= text.charCodeAt(i);
        h = Math.imul(h, 0x01000193);
    }
    return (h >>> 0) / 4294967296;
};

export default class AIService {
    // The cycle of each player's last check-in, for AiConfig.actEveryTicks.
    // Keyed by Game object so cloned rollout copies never share or leak state.
    _checkInCycle = new WeakMap<Game, Map<string, number>>();

    /**
     * Copy per-player check-in cycle history from `src` to a cloned lookahead
     * copy `dst` (isolated by value so writes in `dst` never mutate `src`).
     */
    cloneCheckIns(src: Game, dst: Game): void {
        const perGame = this._checkInCycle.get(src);
        if (perGame) {
            this._checkInCycle.set(dst, new Map(perGame));
        }
    }

    starUpgradeService: StarUpgradeService;
    carrierService: CarrierService;
    starService: StarService;
    distanceService: DistanceService;
    waypointService: WaypointService<DBObjectId>;
    combatService: CombatService<DBObjectId>;
    shipTransferService: ShipTransferService;
    technologyService: TechnologyService;
    playerService: PlayerService;
    playerAfkService: PlayerAfkService;
    reputationService: ReputationService;
    diplomacyService: DiplomacyService;
    playerStatisticsService: PlayerStatisticsService;
    shipService: ShipService;
    basicAIService: BasicAIService;
    pathfindingService: PathfindingService<DBObjectId>;
    saveWaypointService: SaveWaypointsService;
    starDataService: StarDataService;
    statisticsService: IStatisticsService;
    infrastructureCostService: InfrastructureCostService<DBObjectId>;
    config: AiConfig = DEFAULT_AI_CONFIG;

    constructor(
        starUpgradeService: StarUpgradeService,
        carrierService: CarrierService,
        starService: StarService,
        distanceService: DistanceService,
        waypointService: WaypointService<DBObjectId>,
        combatService: CombatService<DBObjectId>,
        shipTransferService: ShipTransferService,
        technologyService: TechnologyService,
        playerService: PlayerService,
        playerAfkService: PlayerAfkService,
        reputationService: ReputationService,
        diplomacyService: DiplomacyService,
        shipService: ShipService,
        playerStatisticsService: PlayerStatisticsService,
        basicAIService: BasicAIService,
        pathfindingService: PathfindingService<DBObjectId>,
        saveWaypointService: SaveWaypointsService,
        starDataService: StarDataService,
        statisticsService: IStatisticsService,
        infrastructureCostService: InfrastructureCostService<DBObjectId>,
    ) {
        this.starUpgradeService = starUpgradeService;
        this.carrierService = carrierService;
        this.starService = starService;
        this.distanceService = distanceService;
        this.waypointService = waypointService;
        this.combatService = combatService;
        this.shipTransferService = shipTransferService;
        this.technologyService = technologyService;
        this.playerService = playerService;
        this.playerAfkService = playerAfkService;
        this.reputationService = reputationService;
        this.diplomacyService = diplomacyService;
        this.playerStatisticsService = playerStatisticsService;
        this.shipService = shipService;
        this.basicAIService = basicAIService;
        this.pathfindingService = pathfindingService;
        this.saveWaypointService = saveWaypointService;
        this.starDataService = starDataService;
        this.statisticsService = statisticsService;
        this.infrastructureCostService = infrastructureCostService;
    }

    // The tuning used for a player. Every player shares the same config here;
    // the simulator overrides this to give players different configs.
    getConfig(game: Game, player: Player): AiConfig {
        return this.config;
    }

    // Lets the simulator replace the advanced AI's order scores for a player.
    // Returns a score per order key; orders left out are dropped. Null keeps
    // the built-in scores.
    getOrderScores(game: Game, player: Player): Map<string, number> | null {
        return null;
    }

    // Lets the simulator scale the advanced AI's own order scores for a
    // player, by order key; orders left out keep their score. Null changes
    // nothing.
    getOrderWeights(game: Game, player: Player): Map<string, number> | null {
        return null;
    }

    isAIControlled(player: Player) {
        return player.defeated || !player.userId; // Note: Null user IDs is considered AI as there is not a user controlling it.
    }

    async play(eventService: IEventService, game: Game, player: Player) {
        if (!this.playerAfkService.isAIControlled(game, player)) {
            throw new Error("The player is not under AI control.");
        }

        await this._play(eventService, game, player);
    }

    // Plays the advanced AI for a player that an outside agent controls, so
    // it acts on the agent's order scores and config. Used by the simulator.
    async playForAgent(
        eventService: IEventService,
        game: Game,
        player: Player,
    ) {
        await this._play(eventService, game, player);
    }

    // The orders the advanced AI would consider for a player right now, with
    // their built-in scores.
    proposeOrders(game: Game, player: Player): AiOrderCandidate[] {
        const context = this._createContext(game, player);

        if (context == null) {
            return [];
        }

        if (!player.aiState) {
            this._setInitialState(game, player);
        }

        const playerId = player._id.toString();
        const shipsAt = (starId: string) => {
            const star = context.starsById.get(starId);
            if (star?.ownedByPlayerId?.toString() !== playerId) return 0;
            const carriers = context.carriersOrbiting.get(starId) ?? [];
            return (
                (star.shipsActual ?? star.ships ?? 0) +
                carriers
                    .filter((c) => c.ownedByPlayerId?.toString() === playerId)
                    .reduce((a, c) => a + (c.ships ?? 0), 0)
            );
        };

        return this._gatherOrders(game, player, context).map((order) => {
            let shipsNeeded = 1;
            if (order.type === AiAction.InvadeStar) {
                shipsNeeded =
                    this._calculateRequiredShipsForAttack(
                        game,
                        player,
                        context,
                        context.starsById.get(order.star)!,
                        0,
                    ) || 1;
            } else if (order.type === AiAction.DefendStar) {
                shipsNeeded = order.incomingCarriers.reduce(
                    (a, c) => a + (c.ships ?? 0),
                    0,
                );
            }

            let shipsNearby = shipsAt(order.star);
            for (const id of context.allCanReachPlayerStars.get(order.star) ??
                []) {
                if (id !== order.star) shipsNearby += shipsAt(id);
            }

            return {
                key: this._orderKey(order),
                kind: this._orderKind(order),
                star: order.star,
                score: order.score,
                ...(order.type === AiAction.DefendStar
                    ? { ticksUntil: order.ticksUntil }
                    : {}),
                shipsNeeded,
                shipsNearby,
            };
        });
    }

    _orderKind(order: Order): AiOrderCandidate["kind"] {
        switch (order.type) {
            case AiAction.DefendStar:
                return "defend";
            case AiAction.InvadeStar:
                return "invade";
            case AiAction.ClaimStar:
                return "claim";
        }
    }

    _orderKey(order: Order): string {
        return `${this._orderKind(order)}:${order.star}`;
    }

    async _play(eventService: IEventService, game: Game, player: Player) {
        let isFirstTickOfCycle =
            game.state.tick % game.settings.galaxy.productionTicks === 1;
        let isLastTickOfCycle =
            game.state.tick % game.settings.galaxy.productionTicks ===
            game.settings.galaxy.productionTicks - 1;

        // A player who only checks in now and then (AiConfig.actEveryTicks)
        // does nothing in between, and catches up on the cycle's spending
        // at its first check-in after production.
        const every = this.getConfig(game, player).actEveryTicks;
        if (every > 1) {
            const id = player._id.toString();
            const phase = Math.floor(_hashUnit(id) * every);
            if ((game.state.tick + phase) % every !== 0) return;
            let perGame = this._checkInCycle.get(game);
            if (!perGame) {
                perGame = new Map<string, number>();
                this._checkInCycle.set(game, perGame);
            }
            const cycle = Math.floor(
                game.state.tick / game.settings.galaxy.productionTicks,
            );
            const last = perGame.get(id);
            if (last !== undefined && last < cycle) {
                isFirstTickOfCycle = true;
                isLastTickOfCycle = true;
            }
            perGame.set(id, cycle);
        }

        // Considering the growing complexity of AI logic,
        // it's better to catch any possible errors and have the game continue with dysfunctional AI than to break the game tick logic.
        try {
            if (game.settings.general.advancedAI === "enabled") {
                await this._doAdvancedLogic(
                    eventService,
                    game,
                    player,
                    isFirstTickOfCycle,
                    isLastTickOfCycle,
                );
            } else {
                await this.basicAIService._doBasicLogic(
                    eventService,
                    game,
                    player,
                    isFirstTickOfCycle,
                    isLastTickOfCycle,
                );
            }
        } catch (e) {
            log.error(
                e,
                `Error in game ${game.settings.general.name} (${game._id.toString()})`,
            );
        }
    }

    async _doAdvancedLogic(
        eventService: IEventService,
        game: Game,
        player: Player,
        isFirstTickOfCycle: boolean,
        isLastTickOfCycle: boolean,
    ) {
        const context = this._createContext(game, player);

        if (context == null) {
            this._clearState(player);
            return;
        }

        if (!player.aiState) {
            this._setInitialState(game, player);
        }

        this._sanitizeState(game, player, context);

        if (this.getConfig(game, player).researchClaimRangeWhenStranded) {
            this._researchClaimRangeIfStranded(game, player, context);
        }

        if (isFirstTickOfCycle) {
            this._handleBulkUpgradeStates(game, player, context);
            await this._playFirstTick(eventService, game, player);
        }

        if (isLastTickOfCycle) {
            this._handleBulkUpgradeStates(game, player, context);
            await this._playLastTick(eventService, game, player);
        }

        let orders = this._gatherOrders(game, player, context);
        const scores = this.getOrderScores(game, player);

        if (scores) {
            orders = orders.filter((order) =>
                scores.has(this._orderKey(order)),
            );

            for (const order of orders) {
                order.score = scores.get(this._orderKey(order))!;
            }
        }

        const weights = this.getOrderWeights(game, player);

        if (weights) {
            for (const order of orders) {
                order.score *= weights.get(this._orderKey(order)) ?? 1;
            }
        }

        // A sloppy player (AiConfig.orderDropout, orderNoise) overlooks some
        // orders and misjudges the rest, differently each cycle.
        const { orderDropout, orderNoise } = this.getConfig(game, player);
        if (orderDropout > 0 || orderNoise > 0) {
            const salt = `${player._id.toString()}:${Math.floor(
                game.state.tick / game.settings.galaxy.productionTicks,
            )}:`;
            orders = orders.filter(
                (order) =>
                    _hashUnit(salt + "drop:" + this._orderKey(order)) >=
                    orderDropout,
            );
            if (orderNoise > 0) {
                for (const order of orders) {
                    const k = salt + this._orderKey(order);
                    const u1 = Math.max(_hashUnit(k + ":a"), 1e-12);
                    const u2 = _hashUnit(k + ":b");
                    const normal =
                        Math.sqrt(-2 * Math.log(u1)) *
                        Math.cos(2 * Math.PI * u2);
                    order.score *= Math.exp(orderNoise * normal);
                }
            }
        }

        const assignments = await this._gatherAssignments(
            game,
            player,
            context,
        );

        await this._evaluateOrders(game, player, context, orders, assignments);

        await this._performLogistics(context, game, player);

        // Mongoose method that cannot be typechecked
        // @ts-ignore
        player.markModified("aiState");
    }

    _handleBulkUpgradeStates(game: Game, player: Player, context: Context) {
        const { protectAttackedStars } = this.getConfig(game, player);

        for (const star of context.playerStars) {
            if (context.attackedStarIds.has(star._id.toString())) {
                star.ignoreBulkUpgrade = {
                    economy: true,
                    industry: true,
                    science: true,
                };

                if (protectAttackedStars) {
                    continue;
                }
            }

            const borderStarData = context.borderStars.get(star._id.toString());

            if (
                borderStarData &&
                borderStarData.type === BorderStarType.HostileBorder
            ) {
                star.ignoreBulkUpgrade = {
                    economy: true,
                    industry: false,
                    science: false,
                };
            } else {
                star.ignoreBulkUpgrade = {
                    economy: false,
                    industry: false,
                    science: false,
                };
            }
        }
    }

    async _playLastTick(
        eventService: IEventService,
        game: Game,
        player: Player,
    ) {
        if (!player.credits || player.credits <= 0) {
            return;
        }

        // On the last tick of the cycle:
        // 1. Spend remaining credits upgrading economy.
        let creditsToSpendEco = Math.floor(
            (player.credits / 100) *
                this.getConfig(game, player).lastTickEconomyPercentage,
        );

        if (
            creditsToSpendEco &&
            game.settings.player.developmentCost.economy !== "none"
        ) {
            await this.starUpgradeService.upgradeBulk(
                game,
                player,
                "totalCredits",
                "economy",
                creditsToSpendEco,
                false,
                eventService,
                this.statisticsService,
            );
        }
    }

    async _playFirstTick(
        eventService: IEventService,
        game: Game,
        player: Player,
    ) {
        if (!player.credits || player.credits < 0) {
            return;
        }

        // On the first tick after production:
        // 1. Bulk upgrade X% of credits to ind and sci.
        let creditsToSpendSci = Math.floor(
            (player.credits / 100) *
                this.getConfig(game, player).firstTickSciencePercentage,
        );
        let creditsToSpendInd = Math.floor(
            (player.credits / 100) *
                this.getConfig(game, player).firstTickIndustryPercentage,
        );

        if (
            creditsToSpendSci &&
            game.settings.player.developmentCost.science !== "none"
        ) {
            await this.starUpgradeService.upgradeBulk(
                game,
                player,
                "totalCredits",
                "science",
                creditsToSpendSci,
                false,
                eventService,
                this.statisticsService,
            );
        }

        if (
            creditsToSpendInd &&
            game.settings.player.developmentCost.industry !== "none"
        ) {
            await this.starUpgradeService.upgradeBulk(
                game,
                player,
                "totalCredits",
                "industry",
                creditsToSpendInd,
                false,
                eventService,
                this.statisticsService,
            );
        }
    }

    _setInitialState(game: Game, player: Player): void {
        player.aiState = {
            knownAttacks: [],
            startedClaims: [],
            invasionsInProgress: [],
        };

        this.reputationService.initializeReputationForAlliedPlayers(
            game,
            player,
        );
    }

    _sanitizeState(game: Game, player: Player, context: Context) {
        if (!player.aiState) {
            return;
        }

        if (player.aiState.knownAttacks) {
            player.aiState.knownAttacks = player.aiState.knownAttacks.filter(
                (attack) => attack.arrivalTick > game.state.tick,
            );
        }

        if (player.aiState.invasionsInProgress) {
            player.aiState.invasionsInProgress =
                player.aiState.invasionsInProgress.filter(
                    (invasion) => invasion.arrivalTick > game.state.tick,
                );
        }
    }

    _clearState(player: Player) {
        if (player.aiState) {
            player.aiState = null;
            // @ts-ignore
            player.markModified("aiState");
        }
    }

    _createContext(game: Game, player: Player): Context | null {
        const playerStars = this.starService.listStarsOwnedByPlayer(
            game.galaxy.stars,
            player._id,
        );

        // The AI can't do shit if they don't have any stars.
        if (!playerStars.length) {
            return null;
        }

        const playerId = player._id.toString();

        const starsById = new Map<string, Star>();

        for (const star of game.galaxy.stars) {
            starsById.set(star._id.toString(), star);
        }

        const traversableStars = game.galaxy.stars.filter(
            (star) =>
                !star.ownedByPlayerId ||
                star.ownedByPlayerId.toString() === playerId,
        );
        // All stars (belonging to anyone) that can be reached directly from a player star
        const allReachableFromPlayerStars = this._computeStarGraph(
            starsById,
            game,
            player,
            playerStars,
            game.galaxy.stars,
            this._getHyperspaceRangeExternal(game, player),
        );
        // All stars (belonging to anyone) that can reach a player star (with our players range)
        const allCanReachPlayerStars = this._computeStarGraph(
            starsById,
            game,
            player,
            game.galaxy.stars,
            playerStars,
            this._getHyperspaceRangeExternal(game, player),
        );
        // Unowned stars are claimed within this range.
        const claimRange = this.getConfig(game, player).claimToHyperspaceRange
            ? this._getHyperspaceRangeInternal(game, player)
            : this._getHyperspaceRangeExternal(game, player);
        // All stars (unowned or owned by this player) that can be reached from player stars
        const freelyReachableFromPlayerStars = this._computeStarGraph(
            starsById,
            game,
            player,
            playerStars,
            traversableStars,
            claimRange,
        );
        // Player stars reachable from player stars
        const reachablePlayerStars = this._computeStarGraph(
            starsById,
            game,
            player,
            playerStars,
            playerStars,
            this._getHyperspaceRangeInternal(game, player),
        );
        // All free stars that can be reached from other free stars
        const freelyReachableStars = this._computeStarGraph(
            starsById,
            game,
            player,
            traversableStars,
            traversableStars,
            claimRange,
        );
        // All stars that can be reached from player stars with globally highest range tech
        const starsInGlobalRange = this._computeStarGraph(
            starsById,
            game,
            player,
            playerStars,
            game.galaxy.stars,
            this._getGlobalHighestHyperspaceRange(game),
        );

        const playerStarsInLogicalRange = this._computeStarGraph(
            starsById,
            game,
            player,
            playerStars,
            playerStars,
            this._getHyperspaceRangeLogical(game, player),
        );

        const borderStars = this._findBorderStars(
            game,
            player,
            starsById,
            playerStarsInLogicalRange,
            starsInGlobalRange,
        );

        const playerCarriers = this.carrierService.listCarriersOwnedByPlayer(
            game.galaxy.carriers,
            player._id,
        );

        const carriersOrbiting = new Map<string, Carrier[]>();

        for (const carrier of game.galaxy.carriers) {
            if (
                (!carrier.waypoints || carrier.waypoints.length === 0) &&
                carrier.orbiting
            ) {
                const carriersInOrbit = getOrInsert(
                    carriersOrbiting,
                    carrier.orbiting.toString(),
                    () => [],
                );
                carriersInOrbit.push(carrier);
            }
        }

        const carriersById = new Map<string, Carrier>();

        for (const carrier of game.galaxy.carriers) {
            carriersById.set(carrier._id.toString(), carrier);
        }

        // Enemy carriers that are in transition to one of our stars
        const incomingCarriers = game.galaxy.carriers
            .filter(
                (carrier) =>
                    this._isEnemyPlayer(
                        game,
                        player,
                        carrier.ownedByPlayerId!,
                    ) && carrier.orbiting == null,
            )
            .map((carrier) => {
                const waypoint = carrier.waypoints[0];
                const destinationId = waypoint.destination;
                const destinationStar = starsById.get(
                    destinationId.toString(),
                )!;

                if (
                    destinationStar.ownedByPlayerId &&
                    destinationStar.ownedByPlayerId.toString() === playerId
                ) {
                    return {
                        carrier,
                        waypoint,
                    };
                }

                return null;
            })
            .filter(notNull);

        const attacksByStarId = new Map<string, Map<number, Carrier[]>>();
        const attackedStarIds = new Set<string>();

        for (const {
            carrier: incomingCarrier,
            waypoint: incomingWaypoint,
        } of incomingCarriers) {
            const targetStar = incomingWaypoint.destination.toString();
            const attacks = getOrInsert(
                attacksByStarId,
                targetStar,
                () => new Map<number, Carrier[]>(),
            );

            attackedStarIds.add(targetStar);

            const attackInTicks =
                this.waypointService.calculateWaypointTicksEta(
                    game,
                    incomingCarrier,
                    incomingWaypoint,
                );
            const simultaneousAttacks = getOrInsert(
                attacks,
                attackInTicks,
                () => [],
            );

            simultaneousAttacks.push(incomingCarrier);
        }

        const transitFromCarriers = new Map<string, Carrier[]>();
        const arrivingAtCarriers = new Map<string, Carrier[]>();

        for (const carrier of playerCarriers) {
            if (carrier.waypoints.length !== 0) {
                const fromId = carrier.waypoints[0].source.toString();

                const fromCarriers = getOrInsert(
                    transitFromCarriers,
                    fromId,
                    () => [],
                );
                fromCarriers.push(carrier);

                if (carrier.waypoints.length === 1) {
                    const toId = carrier.waypoints[0].destination.toString();
                    const toCarriers = getOrInsert(
                        arrivingAtCarriers,
                        toId,
                        () => [],
                    );
                    toCarriers.push(carrier);
                }
            }
        }

        return {
            playerStars,
            playerCarriers,
            starsById,
            allReachableFromPlayerStars,
            freelyReachableFromPlayerStars,
            allCanReachPlayerStars,
            freelyReachableStars,
            reachablePlayerStars,
            starsInGlobalRange,
            borderStars,
            carriersOrbiting,
            carriersById,
            attacksByStarId,
            attackedStarIds,
            playerEconomy:
                this.playerStatisticsService.calculateTotalEconomy(playerStars),
            playerIndustry:
                this.playerStatisticsService.calculateTotalIndustry(
                    playerStars,
                ),
            playerScience: this.playerStatisticsService.calculateTotalScience(
                game,
                playerStars,
            ),
            playerShips: this.shipService.calculateTotalShips(
                playerStars,
                playerCarriers,
            ),
            transitFromCarriers,
            arrivingAtCarriers,
        };
    }

    _constructBorderStarData(
        game: Game,
        player: Player,
        starsById: Map<string, Star>,
        sourceStar: string,
        starsInGlobalRange: StarGraph,
    ): BorderStarData {
        const allStarsInRange = starsInGlobalRange.get(sourceStar)!;
        const otherPlayersBordering = new Set<string>();
        const playerId = player._id.toString();

        if (allStarsInRange.size === 0) {
            return {
                otherPlayersBordering,
                starsInRange: new Set(),
                type: BorderStarType.EmptySpace,
            };
        }

        let type = BorderStarType.EmptySpace;

        for (const otherStarId of allStarsInRange) {
            const otherStar = starsById.get(otherStarId)!;

            const otherPlayerId = otherStar.ownedByPlayerId?.toString();

            if (otherPlayerId) {
                if (otherPlayerId !== playerId) {
                    otherPlayersBordering.add(otherPlayerId);

                    if (
                        this._isEnemyPlayer(
                            game,
                            player,
                            otherStar.ownedByPlayerId!,
                        )
                    ) {
                        type = BorderStarType.HostileBorder;
                    }
                }
            } else {
                type = BorderStarType.FreeStars;
            }
        }

        return {
            otherPlayersBordering,
            starsInRange: allStarsInRange,
            type,
        };
    }

    _findBorderStars(
        game: Game,
        player: Player,
        starsById: Map<string, Star>,
        reachablePlayerStars: StarGraph,
        starsInGlobalRange: StarGraph,
    ): Map<string, BorderStarData> {
        const borderStars = new Map<string, BorderStarData>();

        for (const [starId, reachables] of reachablePlayerStars) {
            if (reachables.size === 0 || reachables.size === 1) {
                borderStars.set(
                    starId,
                    this._constructBorderStarData(
                        game,
                        player,
                        starsById,
                        starId,
                        starsInGlobalRange,
                    ),
                );
                continue;
            }

            const star = starsById.get(starId)!;
            const anglesToOtherStars = new Array<number>();

            for (const otherStarId of reachables) {
                const otherStar = starsById.get(otherStarId)!;

                const dx = otherStar.location.x - star.location.x;
                const dy = otherStar.location.y - star.location.y;
                const angleRad = Math.atan2(dy, dx);
                const angle = angleRad * (180 / Math.PI) + 180;
                anglesToOtherStars.push(angle);
            }

            anglesToOtherStars.sort((a, b) => a - b);
            const smallest = anglesToOtherStars[0];
            anglesToOtherStars.push(360 + smallest); //Push first angle to the back again to compute angles between all stars

            let largestGap = 0;

            for (let i = 0; i < anglesToOtherStars.length - 1; i++) {
                const angle = anglesToOtherStars[i];
                let nextAngle = anglesToOtherStars[i + 1];

                const delta = nextAngle - angle;
                if (delta > largestGap) {
                    largestGap = delta;
                }
            }

            if (
                largestGap >
                this.getConfig(game, player).borderStarAngleThresholdDegrees
            ) {
                borderStars.set(
                    starId,
                    this._constructBorderStarData(
                        game,
                        player,
                        starsById,
                        starId,
                        starsInGlobalRange,
                    ),
                );
            }
        }

        return borderStars;
    }

    async _evaluateOrders(
        game: Game,
        player: Player,
        context: Context,
        orders: Order[],
        assignments: Map<string, Assignment>,
    ) {
        const config = this.getConfig(game, player);
        const sorter = (o1, o2) => {
            const categoryPriority =
                this.priorityFromOrderCategory(o1.type, config) -
                this.priorityFromOrderCategory(o2.type, config);
            if (categoryPriority !== 0) {
                return categoryPriority;
            } else {
                return o1.score - o2.score;
            }
        };

        orders.sort(reverseSort(sorter));

        // This is a hack to ensure that ships are never assigned from a star where they are needed for defense.
        // Later, with an improved scoring system, this should not be necessary
        for (const order of orders) {
            if (order.type === AiAction.DefendStar) {
                assignments.delete(order.star);
            }
        }

        const newKnownAttacks: KnownAttack[] = [];
        const newClaimedStars = new Set(player.aiState!.startedClaims);

        // For now, process orders in order of importance and try to find the best assignment possible for each order.
        // Later, a different scoring process could be used to maximize overall scores.

        for (const order of orders) {
            if (order.type === AiAction.DefendStar) {
                // Later, take weapons level and specialists into account
                const attackData =
                    this._getAttackData(
                        game,
                        player,
                        order.star,
                        order.ticksUntil,
                    ) ||
                    this._createDefaultAttackData(
                        game,
                        order.star,
                        order.ticksUntil,
                    );
                const defendingStar = context.starsById.get(order.star)!;
                const requiredAdditionallyForDefense =
                    this._calculateRequiredShipsForDefense(
                        game,
                        player,
                        context,
                        attackData,
                        order.incomingCarriers,
                        defendingStar,
                    );

                newKnownAttacks.push(attackData);

                const allPossibleAssignments: FoundAssignment[] =
                    this._findAssignmentsWithTickLimit(
                        game,
                        player,
                        context,
                        context.reachablePlayerStars,
                        assignments,
                        order.star,
                        order.ticksUntil,
                        this._canAffordCarrier(context, game, player, true),
                    );

                let shipsNeeded = requiredAdditionallyForDefense;

                if (
                    config.abandonHopelessDefence &&
                    shipsNeeded > 0 &&
                    allPossibleAssignments.reduce(
                        (total, { assignment }) =>
                            total + assignment.totalShips,
                        0,
                    ) < shipsNeeded
                ) {
                    continue;
                }

                for (const { assignment, trace } of allPossibleAssignments) {
                    if (shipsNeeded <= 0 || assignment.totalShips === 1) {
                        break;
                    }

                    // Skip assignments that we cannot afford to fulfill
                    if (
                        (!assignment.carriers ||
                            assignment.carriers.length === 0) &&
                        !this._canAffordCarrier(context, game, player, true)
                    ) {
                        continue;
                    }

                    let shipsUsed;

                    if (shipsNeeded <= assignment.totalShips) {
                        shipsUsed = shipsNeeded;
                        shipsNeeded = 0;
                    } else {
                        shipsUsed = assignment.totalShips;
                        shipsNeeded -= assignment.totalShips;
                    }

                    // We'll wait until the last possible moment to launch the defense to avoid wasting carriers
                    const timeLeftUntilSchedule =
                        order.ticksUntil -
                        this._calculateTraceDuration(context, game, trace);
                    if (timeLeftUntilSchedule > 0) {
                        assignments.delete(assignment.star._id.toString());
                    } else {
                        await this._useAssignment(
                            context,
                            game,
                            player,
                            assignments,
                            assignment,
                            this._createWaypointsDropAndReturn(trace),
                            shipsUsed,
                            (carrier) =>
                                attackData.carriersOnTheWay.push(
                                    carrier._id.toString(),
                                ),
                        );
                    }
                }
            } else if (order.type === AiAction.InvadeStar) {
                if (
                    player.aiState &&
                    player.aiState.invasionsInProgress &&
                    player.aiState.invasionsInProgress.find(
                        (iv) => order.star === iv.star,
                    )
                ) {
                    continue;
                }

                const starToInvade = context.starsById.get(order.star)!;
                const ticksLimit =
                    game.settings.galaxy.productionTicks *
                    config.orderReachCycles;
                const fittingAssignments = this._findAssignmentsWithTickLimit(
                    game,
                    player,
                    context,
                    context.allCanReachPlayerStars,
                    assignments,
                    order.star,
                    ticksLimit,
                    this._canAffordCarrier(context, game, player, false),
                    false,
                );

                if (!fittingAssignments || !fittingAssignments.length) {
                    continue;
                }

                for (const { assignment, trace } of fittingAssignments) {
                    const ticksUntilArrival = this._calculateTraceDuration(
                        context,
                        game,
                        trace,
                    );
                    const requiredShips = Math.floor(
                        (this._calculateRequiredShipsForAttack(
                            game,
                            player,
                            context,
                            starToInvade,
                            ticksUntilArrival,
                        ) || 1) * config.invasionAttackFactor,
                    );

                    if (assignment.totalShips >= requiredShips) {
                        const carrierResult = await this._useAssignment(
                            context,
                            game,
                            player,
                            assignments,
                            assignment,
                            this._createWaypointsFromTrace(trace),
                            requiredShips,
                        );

                        if (!carrierResult || !assignment.carriers[0]) {
                            continue;
                        }

                        const ticksEtaTotal =
                            this.waypointService.calculateWaypointTicksEta(
                                game,
                                assignment.carriers[0],
                                carrierResult.waypoints[
                                    carrierResult.waypoints.length - 1
                                ],
                            );

                        player.aiState!.invasionsInProgress.push({
                            star: order.star,
                            arrivalTick: game.state.tick + (ticksEtaTotal || 0),
                        });

                        break;
                    }
                }
            } else if (order.type === AiAction.ClaimStar) {
                // Skip double claiming stars that might have been claimed by an earlier action
                if (newClaimedStars.has(order.star)) {
                    continue;
                }

                // If star is not reachable in that time, try again next cycle
                const ticksLimit =
                    game.settings.galaxy.productionTicks *
                    config.orderReachCycles;
                const fittingAssignments = this._findAssignmentsWithTickLimit(
                    game,
                    player,
                    context,
                    context.freelyReachableStars,
                    assignments,
                    order.star,
                    ticksLimit,
                    this._canAffordCarrier(context, game, player, false),
                    true,
                );
                const found: FoundAssignment =
                    fittingAssignments && fittingAssignments[0];

                if (!found) {
                    continue;
                }

                const waypoints = this._createWaypointsFromTrace(found.trace);

                await this._useAssignment(
                    context,
                    game,
                    player,
                    assignments,
                    found.assignment,
                    waypoints,
                    found.assignment.totalShips,
                );

                for (const visitedStar of found.trace) {
                    newClaimedStars.add(visitedStar.starId);
                }
            }
        }

        player.aiState!.knownAttacks = newKnownAttacks;

        const claimsInProgress: string[] = [];

        for (const claim of newClaimedStars) {
            const star = context.starsById.get(claim)!;

            if (!star) {
                continue;
            }

            if (!star.ownedByPlayerId) {
                claimsInProgress.push(claim);
            }
        }

        player.aiState!.startedClaims = claimsInProgress;
    }

    async _useAssignment(
        context: Context,
        game: Game,
        player: Player,
        assignments: Map<string, Assignment>,
        assignment: Assignment,
        waypoints: CarrierWaypoint<DBObjectId>[],
        ships: number,
        onCarrierUsed: ((Carrier) => void) | null = null,
    ) {
        let shipsToTransfer = ships;
        const starId = assignment.star._id;
        let carrier: Carrier = assignment.carriers && assignment.carriers[0];

        if (carrier) {
            assignment.carriers.shift();
        } else if (this.starDataService.isDeadStar(assignment.star)) {
            return;
        } else {
            const buildResult = await this.starUpgradeService.buildCarrier(
                game,
                player,
                starId,
                1,
                false,
                this.statisticsService,
            );
            carrier = this.carrierService.getById(
                game,
                buildResult.carrier._id,
            );
            shipsToTransfer -= 1;
            assignment.totalShips -= 1;
        }

        if (shipsToTransfer > 0) {
            const remaining = Math.max(
                assignment.star.ships! - shipsToTransfer,
                0,
            );
            await this.shipTransferService.transfer(
                game,
                player,
                carrier._id,
                shipsToTransfer + 1,
                starId,
                remaining,
                false,
            );
            assignment.totalShips = assignment.star.ships!;
        }

        const carrierResult =
            await this.saveWaypointService.saveWaypointsForCarrier(
                game,
                player,
                carrier,
                waypoints,
                false,
                false,
            );
        const carrierRemaining =
            assignment.carriers && assignment.carriers.length > 0;

        if (!carrierRemaining && assignment.totalShips === 0) {
            assignments.delete(starId.toString());
        }

        if (onCarrierUsed) {
            onCarrierUsed(carrier);
        }

        return carrierResult;
    }

    _createWaypointsDropAndReturn(
        trace: TracePoint[],
        baseAction: CarrierWaypointActionType = "nothing",
    ): CarrierWaypoint<DBObjectId>[] {
        const newTrace: TracePoint[] = trace.slice(0, trace.length - 1);

        newTrace.push({
            starId: trace[trace.length - 1].starId,
            action: "dropAll",
        });

        const backTrace = trace
            .slice(0, trace.length - 1)
            .reverse()
            .map((t) => {
                return {
                    ...t,
                    action: baseAction,
                };
            });

        return this._createWaypointsFromTrace(newTrace.concat(backTrace));
    }

    _createWaypointsFromTrace(
        trace: TracePoint[],
    ): CarrierWaypoint<DBObjectId>[] {
        const waypoints: CarrierWaypoint<DBObjectId>[] = [];
        let last = trace[0].starId;

        for (let i = 1; i < trace.length; i++) {
            const id = trace[i].starId;

            waypoints.push({
                _id: new mongoose.Types.ObjectId(),
                source: new mongoose.Types.ObjectId(last),
                destination: new mongoose.Types.ObjectId(id),
                action: trace[i].action || "nothing",
                actionShips: 0,
                delayTicks: 0,
            });

            last = id;
        }

        return waypoints;
    }

    _logisticRouteExists(
        context: Context,
        fromStarId: string,
        toStarId: string,
    ): Carrier | undefined {
        const movingFrom = context.transitFromCarriers.get(fromStarId) ?? [];
        const hasCarrierOutbound = movingFrom.find(
            (c) => c.waypoints[0].destination.toString() === toStarId,
        );
        if (hasCarrierOutbound) {
            return hasCarrierOutbound;
        }

        const movingTo = context.arrivingAtCarriers.get(fromStarId) ?? [];
        return movingTo.find(
            (c) => c.waypoints[0].source.toString() === toStarId,
        );
    }

    _canAffordCarrier(
        context: Context,
        game: Game,
        player: Player,
        highPriority: boolean,
    ): boolean {
        // Keep 50% of budget for upgrades
        const leaveOver = highPriority
            ? 0
            : context.playerEconomy *
              this.getConfig(game, player).carrierReserveEconomyMultiplier;
        const availableFunds = player.credits - leaveOver;
        const carrierExpenseConfig =
            game.constants.star.infrastructureExpenseMultipliers[
                game.settings.specialGalaxy.carrierCost
            ];

        return (
            availableFunds >=
            this.infrastructureCostService.calculateCarrierCost(
                game,
                carrierExpenseConfig,
            )
        );
    }

    _searchAssignments(
        context: Context,
        starGraph: StarGraph,
        assignments: Map<string, Assignment>,
        nextFilter: (trace: TracePoint[], nextStarId: string) => boolean,
        onAssignment: (assignment: Assignment, trace: TracePoint[]) => boolean,
        startStarId: string,
    ) {
        const queue = new Heap({
            comparBefore: (b1, b2) => b1.totalDistance > b2.totalDistance,
            compar: (b1, b2) => b2.totalDistance - b1.totalDistance,
        });

        const init = {
            trace: [{ starId: startStarId }],
            starId: startStarId,
            totalDistance: 0,
        };

        queue.push(init);

        const visited = new Set();

        while (queue.length > 0) {
            const { starId, trace, totalDistance } = queue.shift();

            visited.add(starId);

            const currentStarAssignment = assignments.get(starId);

            if (currentStarAssignment) {
                if (!onAssignment(currentStarAssignment, trace)) {
                    return;
                }
            }

            const nextCandidates = starGraph.get(starId);

            if (nextCandidates) {
                const star = context.starsById.get(starId)!;
                const fittingCandidates = Array.from(nextCandidates).filter(
                    (candidate) => nextFilter(trace, candidate),
                );

                for (const fittingCandidate of fittingCandidates) {
                    if (!visited.has(fittingCandidate)) {
                        visited.add(fittingCandidate);

                        const distToNext = this._calculateTravelDistance(
                            star,
                            context.starsById.get(fittingCandidate)!,
                        );
                        const newTotalDist = totalDistance + distToNext;

                        queue.push({
                            starId: fittingCandidate,
                            trace: [{ starId: fittingCandidate }].concat(trace),
                            totalDistance: newTotalDist,
                        });
                    }
                }
            }
        }
    }

    _filterAssignmentByCarrierPurchase(
        assignment: Assignment,
        allowCarrierPurchase: boolean,
    ) {
        const hasCarriers =
            assignment.carriers && assignment.carriers.length > 0;

        return allowCarrierPurchase || hasCarriers;
    }

    _calculateTravelDistance(star1: Star, star2: Star): number {
        if (this.starDataService.isStarPairWormHole(star1, star2)) {
            return 0;
        } else {
            return this.distanceService.getDistanceBetweenLocations(
                star1.location,
                star2.location,
            );
        }
    }

    _calculateTraceDistance(
        context: Context,
        game: Game,
        trace: TracePoint[],
    ): number {
        if (trace.length < 2) {
            return 0;
        }

        let last = trace[0];
        let distance = 0;

        for (let i = 1; i < trace.length; i++) {
            const lastStar = context.starsById.get(last.starId)!;
            const thisStar = context.starsById.get(trace[i].starId)!;

            distance += this._calculateTravelDistance(lastStar, thisStar);

            last = trace[i];
        }

        return distance;
    }

    _calculateTraceDuration(
        context: Context,
        game: Game,
        trace: TracePoint[],
    ): number {
        const distancePerTick = game.settings.specialGalaxy.carrierSpeed;
        const entireDistance = this._calculateTraceDistance(
            context,
            game,
            trace,
        );
        return Math.ceil(entireDistance / distancePerTick);
    }

    _findAssignmentsWithTickLimit(
        game: Game,
        player: Player,
        context: Context,
        starGraph: StarGraph,
        assignments: Map<string, Assignment>,
        destinationId: string,
        ticksLimit: number,
        allowCarrierPurchase: boolean,
        onlyOne = false,
        filterNext:
            | ((trace: TracePoint[], nextStarId: string) => boolean)
            | null = null,
    ): FoundAssignment[] {
        const nextFilter = (trace: TracePoint[], nextStarId: string) => {
            const entireTrace = trace.concat([{ starId: nextStarId }]);
            const ticksRequired = this._calculateTraceDuration(
                context,
                game,
                entireTrace,
            );
            const withinLimit = ticksRequired <= ticksLimit;

            if (filterNext) {
                return withinLimit && filterNext(trace, nextStarId);
            }

            return withinLimit;
        };

        const fittingAssignments: FoundAssignment[] = [];

        const onAssignment = (assignment: Assignment, trace: TracePoint[]) => {
            if (
                this._filterAssignmentByCarrierPurchase(
                    assignment,
                    allowCarrierPurchase,
                )
            ) {
                fittingAssignments.push({
                    assignment,
                    trace,
                });
            }

            return !onlyOne;
        };

        this._searchAssignments(
            context,
            starGraph,
            assignments,
            nextFilter,
            onAssignment,
            destinationId,
        );

        return fittingAssignments;
    }

    _createDefaultAttackData(
        game: Game,
        starId: string,
        ticksUntil: number,
    ): KnownAttack {
        const arrivalTick = game.state.tick + ticksUntil;

        return {
            starId,
            arrivalTick,
            carriersOnTheWay: [],
        };
    }

    _calculateRequiredShipsForAttack(
        game: Game,
        player: Player,
        context: Context,
        starToInvade: Star,
        ticksToArrival: number,
    ): number | undefined {
        const starId = starToInvade._id.toString();
        const defendingCarriers = context.carriersOrbiting.get(starId) || [];

        const techLevel =
            this.technologyService.getStarEffectiveTechnologyLevels(
                game,
                starToInvade,
                true,
            );
        const shipsOnCarriers = defendingCarriers.reduce(
            (sum, c) => sum + (c.ships || 0),
            0,
        );
        const shipsProduced = this.shipService.calculateStarShipsByTicks(
            techLevel.manufacturing,
            starToInvade.infrastructure.industry || 0,
            ticksToArrival,
            game.settings.galaxy.productionTicks,
        );
        const shipsAtArrival =
            (starToInvade.shipsActual || 0) + shipsOnCarriers + shipsProduced;

        // A careless player (AiConfig.ignoreDefenderWeapons) sizes attacks
        // on ship counts alone.
        const careless = this.getConfig(game, player).ignoreDefenderWeapons;
        return this.combatService.calculateBasic(
            {
                ships: shipsAtArrival,
                weaponsLevel: careless
                    ? player.research.weapons.level
                    : techLevel.weapons,
            },
            {
                ships: 1,
                weaponsLevel: player.research.weapons.level,
            },
            true,
            !careless &&
                game.settings.specialGalaxy.defenderBonus === "enabled",
        ).attacker.shipsNeeded;
    }

    _calculateRequiredShipsForDefense(
        game: Game,
        player: Player,
        context: Context,
        attackData: KnownAttack,
        attackingCarriers: Carrier[],
        defendingStar: Star,
    ) {
        const defenseCarriersAtStar =
            context.carriersOrbiting.get(defendingStar._id.toString()) || [];

        let defenseCarriersOnTheWay: Carrier[] = [];
        if (attackData) {
            defenseCarriersOnTheWay = attackData.carriersOnTheWay.map(
                (carrierId) => context.carriersById.get(carrierId.toString())!,
            );
        }

        const defenseCarriers = defenseCarriersAtStar.concat(
            defenseCarriersOnTheWay,
        );

        const result = this.combatService.computeStar(
            game,
            defendingStar,
            attackingCarriers.concat(defenseCarriers),
        );
        if (!result) {
            return 0;
        }

        const defenderResult = this.combatService.getDefenderDetailed(result);

        if (defenderResult && defenderResult.shipsAfter <= 0) {
            return this.combatService.estimateNeeded(result, defenderResult);
        }

        return 0;
    }

    priorityFromOrderCategory(
        category: AiAction,
        config: AiConfig = this.config,
    ) {
        switch (category) {
            case AiAction.DefendStar:
                return config.orderPriorities.defend;
            case AiAction.InvadeStar:
                return config.orderPriorities.invade;
            case AiAction.ClaimStar:
                return config.orderPriorities.claim;
            default:
                return 0;
        }
    }

    async _gatherAssignments(
        game: Game,
        player: Player,
        context: Context,
    ): Promise<Map<string, Assignment>> {
        const assignments = new Map<string, Assignment>();

        for (const playerStar of context.playerStars) {
            const carriersHere =
                context.carriersOrbiting.get(playerStar._id.toString()) || [];
            const carriersOwned = carriersHere.filter(
                (c) => c.ownedByPlayerId!.toString() === player._id.toString(),
            );

            for (const carrier of carriersOwned) {
                if (carrier.ships! > 1) {
                    const newStarShips = playerStar.ships! + carrier.ships! - 1;
                    await this.shipTransferService.transfer(
                        game,
                        player,
                        carrier._id,
                        1,
                        playerStar._id,
                        newStarShips,
                        false,
                    );
                }
            }

            if (playerStar.ships! < 1 && carriersOwned.length === 0) {
                continue;
            }

            assignments.set(playerStar._id.toString(), {
                carriers: carriersOwned,
                star: playerStar,
                totalShips: playerStar.ships!,
            });
        }

        return assignments;
    }

    _gatherOrders(game: Game, player: Player, context: Context): Order[] {
        const defenseOrders = this._gatherDefenseOrders(game, player, context);
        const invasionOrders = this._gatherInvasionOrders(
            game,
            player,
            context,
        );
        const expansionOrders = this._gatherExpansionOrders(
            game,
            player,
            context,
        );

        return defenseOrders.concat(invasionOrders, expansionOrders);
    }

    _isEnemyPlayer(
        game: Game,
        player: Player,
        otherPlayerId: DBObjectId,
    ): boolean {
        if (this.diplomacyService.isFormalAlliancesEnabled(game)) {
            return (
                player._id.toString() !== otherPlayerId.toString() &&
                this.diplomacyService.getDiplomaticStatusToPlayer(
                    game,
                    player._id,
                    otherPlayerId,
                ).actualStatus !== "allies"
            );
        }

        return true;
    }

    _isEnemyStar(
        game: Game,
        player: Player,
        context: Context,
        star: Star,
    ): boolean {
        if (star.ownedByPlayerId) {
            return this._isEnemyPlayer(game, player, star.ownedByPlayerId);
        }

        return false;
    }

    _getStarScore(star: Star, config: AiConfig = this.config): number {
        const weights = config.starValueWeights;
        const resources = star.naturalResources;

        return (
            weights.economy * (star.infrastructure.economy || 0) +
            weights.industry * (star.infrastructure.industry || 0) +
            weights.science * (star.infrastructure.science || 0) +
            (config.starResourceWeight && resources
                ? config.starResourceWeight *
                  (resources.economy + resources.industry + resources.science)
                : 0)
        );
    }

    _gatherInvasionOrders(
        game: Game,
        player: Player,
        context: Context,
    ): Order[] {
        const orders = new Map<string, Order>();
        const hyperspaceRange = this._getHyperspaceRangeInternal(game, player);

        for (const [
            fromId,
            reachables,
        ] of context.allReachableFromPlayerStars) {
            const fromStar = context.starsById.get(fromId)!;

            for (const reachable of reachables) {
                const star = context.starsById.get(reachable)!;

                if (this._isEnemyStar(game, player, context, star)) {
                    // We adjust the stores by distance, so closer stars end up with a higher score.
                    // This stops the AI from jumping behind the enemies frontlines too often and leaving closer stars uninvaded and open for counter attacks.
                    const starScore = this._getStarScore(
                        star,
                        this.getConfig(game, player),
                    );
                    const distance =
                        this.distanceService.getDistanceBetweenLocations(
                            fromStar.location,
                            star.location,
                        );
                    const relativeDistance = hyperspaceRange / distance;
                    const score = starScore * relativeDistance;

                    let order = orders.get(reachable);
                    if (order) {
                        order.score = Math.max(score, order.score);
                    } else {
                        order = {
                            type: AiAction.InvadeStar,
                            star: reachable,
                            score,
                        };
                    }

                    orders.set(reachable, order);
                }
            }
        }

        return Array.from(orders.values());
    }

    _claimInProgress(player: Player, starId: string): boolean {
        return Boolean(
            player.aiState!.startedClaims &&
            player.aiState!.startedClaims.find((claim) => claim === starId),
        );
    }

    _gatherExpansionOrders(
        game: Game,
        player: Player,
        context: Context,
    ): Order[] {
        const orders: Order[] = [];
        const used = new Set<string>();

        for (const [
            fromId,
            reachables,
        ] of context.freelyReachableFromPlayerStars) {
            const claimCandidates = Array.from(reachables)
                .map((starId) => context.starsById.get(starId)!)
                .filter((star) => !star.ownedByPlayerId);
            for (const candidate of claimCandidates) {
                const candidateId = candidate._id.toString();
                if (
                    !this._claimInProgress(player, candidateId) &&
                    !used.has(candidateId)
                ) {
                    used.add(candidateId);

                    let score = 1;
                    if (candidate.naturalResources) {
                        score =
                            candidate.naturalResources.economy +
                            candidate.naturalResources.industry +
                            candidate.naturalResources.science;
                    }

                    orders.push({
                        type: AiAction.ClaimStar,
                        star: candidateId,
                        score,
                    });
                }
            }
        }

        return orders;
    }

    _getAttackData(
        game: Game,
        player: Player,
        attackedStarId: string,
        attackInTicks: number,
    ): KnownAttack | undefined {
        const attackAbsoluteTick = game.state.tick + attackInTicks;

        return player.aiState!.knownAttacks.find(
            (attack) =>
                attack.starId === attackedStarId.toString() &&
                attack.arrivalTick === attackAbsoluteTick,
        );
    }

    _gatherDefenseOrders(
        game: Game,
        player: Player,
        context: Context,
    ): Order[] {
        const orders: Order[] = [];

        for (const [attackedStarId, attacks] of context.attacksByStarId) {
            for (const [attackInTicks, incomingCarriers] of attacks) {
                const attackedStar = context.starsById.get(attackedStarId)!;
                const starScore = this._getStarScore(
                    attackedStar,
                    this.getConfig(game, player),
                );

                orders.push({
                    type: AiAction.DefendStar,
                    score: starScore,
                    star: attackedStarId,
                    ticksUntil: attackInTicks,
                    incomingCarriers,
                });
            }
        }

        return orders;
    }

    _computeStarPriorities(
        context: Context,
        game: Game,
        player: Player,
    ): Map<string, number> {
        const starsForExpansion = new Array<[string, BorderStarData]>();
        const starsWithHostileBorder = new Array<[string, BorderStarData]>();

        for (const [borderStarId, borderStarData] of context.borderStars) {
            if (borderStarData.type === BorderStarType.FreeStars) {
                starsForExpansion.push([borderStarId, borderStarData]);
            } else if (borderStarData.type === BorderStarType.HostileBorder) {
                starsWithHostileBorder.push([borderStarId, borderStarData]);
            }
        }

        const starPriorities = new Map<string, number>();

        for (const [starId, borderStarData] of starsForExpansion) {
            starPriorities.set(starId, 1);
        }

        const playerId = player._id.toString();

        for (const [starId, borderStarData] of starsWithHostileBorder) {
            const reachedByHostiles = new Array(...borderStarData.starsInRange)
                .map((starId) => context.starsById.get(starId)!)
                .filter((star) => {
                    const otherPlayerId = star.ownedByPlayerId;
                    return (
                        otherPlayerId && otherPlayerId.toString() !== playerId
                    );
                });

            let priority = 0;

            for (const star of reachedByHostiles) {
                priority += star.ships || 0;
            }

            starPriorities.set(starId, priority);
        }

        return starPriorities;
    }

    _computeLogisticsMovements(
        context: Context,
        game: Game,
        player: Player,
    ): Movement[] {
        const starPriorities = this._computeStarPriorities(
            context,
            game,
            player,
        );

        const movements: { from: Star; to: Star; score: number }[] = [];

        const nonImportantBorderStars = context.playerStars.filter((star) => {
            const borderStarData = context.borderStars.get(star._id.toString());

            return (
                !borderStarData ||
                borderStarData.type === BorderStarType.EmptySpace
            );
        });

        const willBeCollectedSoon = (star: Star, target: Star): Boolean => {
            return Boolean(
                context.playerCarriers.find((carrier) => {
                    return (
                        carrier.waypoints &&
                        carrier.waypoints.length > 1 &&
                        carrier.waypoints[0].destination.toString() ===
                            star._id.toString() &&
                        carrier.waypoints[0].action === "collectAll" &&
                        carrier.waypoints.find(
                            (wp) =>
                                wp.destination.toString() ===
                                    target._id.toString() &&
                                wp.action === "dropAll",
                        )
                    );
                }),
            );
        };

        for (const star of nonImportantBorderStars) {
            if (!star.shipsActual || Math.floor(star.shipsActual) === 0) {
                continue;
            }

            let highestTarget: Star | null = null;
            let highestScore = 0;

            for (const [possibleTargetId, priority] of starPriorities) {
                const possibleTargetStar =
                    context.starsById.get(possibleTargetId)!;
                const distanceSq =
                    this.distanceService.getDistanceSquaredBetweenLocations(
                        star.location,
                        possibleTargetStar.location,
                    );

                const score = (priority * 10000) / distanceSq;

                if (score > highestScore) {
                    highestScore = score;
                    highestTarget = possibleTargetStar;
                }
            }

            if (highestTarget) {
                const movementScore = highestScore * (highestTarget.ships || 0);

                if (willBeCollectedSoon(star, highestTarget)) {
                    continue;
                }

                movements.push({
                    from: star,
                    to: highestTarget,
                    score: movementScore,
                });
            }
        }

        movements.sort((a, b) => b.score - a.score);

        return movements;
    }

    async _performLogistics(context: Context, game: Game, player: Player) {
        let movements = this._computeLogisticsMovements(context, game, player);

        if (!movements.length) {
            return;
        }

        const ticksStockpileAllowed =
            game.settings.galaxy.productionTicks *
            this.getConfig(game, player).logisticStockpileCycles;
        const productionCap = this.shipService.calculatePopulationCap(
            game,
            player._id,
        );

        const discardedMovements: Movement[] = [];

        while (!(movements.length === 0)) {
            const movement = movements.shift()!;

            let carrier: Carrier | null = null;
            const carriersAtSource = this.carrierService
                .getCarriersAtStar(game, movement.from._id)
                .filter(
                    (carrier) =>
                        carrier.ownedByPlayerId?.toString() ===
                            player._id.toString() &&
                        carrier.waypoints.length === 0,
                );

            if (!carriersAtSource.length) {
                const productionPerTick =
                    this.shipService.calculateStarShipProduction(
                        game,
                        movement.from,
                        productionCap,
                    );
                const ticksStockpile =
                    (movement.from.ships || 0) / productionPerTick;
                const isUnimportantLogistics =
                    ticksStockpile < ticksStockpileAllowed;

                if (
                    !isUnimportantLogistics &&
                    this._canAffordCarrier(context, game, player, false)
                ) {
                    const buildResult =
                        await this.starUpgradeService.buildCarrier(
                            game,
                            player,
                            movement.from._id,
                            1,
                            false,
                            this.statisticsService,
                        );
                    // Get the carrier again since the above-returned is not tracked by the db
                    carrier = this.carrierService.getById(
                        game,
                        buildResult.carrier._id,
                    );
                }
            } else {
                carrier = carriersAtSource[0];
            }

            if (!carrier) {
                discardedMovements.push(movement);
                continue;
            }

            const path = this.pathfindingService.calculateShortestRoute(
                game,
                player,
                carrier,
                movement.from._id.toString(),
                movement.to._id.toString(),
            );

            if (path.length === 0) {
                continue;
            }

            const waypointsReached = path.filter((node) => true); //node.costFromStart <= ticksStockpileAllowed);
            const starsVisitedDuringMovement = waypointsReached.map((node) =>
                node.star._id.toString(),
            );

            const checkForVisit = (mov2: Movement) => {
                return (
                    starsVisitedDuringMovement.find(
                        (starId) => mov2.from._id.toString() === starId,
                    ) && mov2.to._id.toString() === movement.to._id.toString()
                );
            };

            const movementsForRemoval = movements.filter(checkForVisit);

            const revisitedMovements = discardedMovements.filter(checkForVisit);

            movements = movements.filter((otherMovement) => {
                return movementsForRemoval.indexOf(otherMovement) === -1;
            });

            const waypoints = this._createWaypointsDropAndReturn(
                path.map((node) => {
                    const pickupHere =
                        movementsForRemoval.find(
                            (mv) =>
                                mv.from._id.toString() ===
                                node.star._id.toString(),
                        ) ||
                        revisitedMovements.find(
                            (mv) =>
                                mv.from._id.toString() ===
                                node.star._id.toString(),
                        );
                    const action = pickupHere ? "collectAll" : "nothing";

                    return {
                        starId: node.star._id.toString(),
                        action,
                    };
                }),
            );

            const carrierInitialShips = carrier.ships || 0;
            const transferShips = movement.from.ships || 0;

            await this.shipTransferService.transfer(
                game,
                player,
                carrier._id,
                carrierInitialShips + transferShips,
                movement.from._id,
                0,
                false,
            );

            await this.saveWaypointService.saveWaypointsForCarrier(
                game,
                player,
                carrier,
                waypoints,
                false,
                false,
            );
        }
    }

    _getGlobalHighestHyperspaceRange(game: Game): number {
        const highestLevel = maxBy(
            (p: Player) => p.research.hyperspace.level,
            game.galaxy.players,
        );

        return this.distanceService.getHyperspaceDistance(game, highestLevel);
    }

    _researchClaimRangeIfStranded(
        game: Game,
        player: Player,
        context: Context,
    ) {
        if (!game.galaxy.stars.some((star) => !star.ownedByPlayerId)) {
            return;
        }

        for (const reachables of context.freelyReachableFromPlayerStars.values()) {
            for (const starId of reachables) {
                if (!context.starsById.get(starId)!.ownedByPlayerId) {
                    return;
                }
            }
        }

        // The claim range is the hyperspace range, or the smaller of it and
        // the scanning range (see _createContext).
        const hyperspace = this.distanceService.getHyperspaceDistance(
            game,
            player.research.hyperspace.level,
        );
        const scanning = this.distanceService.getScanningDistance(
            game,
            player.research.scanning.level,
        );
        const tech =
            this.getConfig(game, player).claimToHyperspaceRange ||
            hyperspace <= scanning
                ? "hyperspace"
                : "scanning";

        if (
            player.researchingNow !== tech &&
            this.technologyService.isTechnologyResearchable(game, tech)
        ) {
            player.researchingNow = tech;
        }
    }

    _getHyperspaceRangeLogical(game: Game, player: Player): number {
        const scanningRange = this.distanceService.getScanningDistance(
            game,
            player.research.scanning.level,
        );
        const hyperspaceRange = this.distanceService.getHyperspaceDistance(
            game,
            player.research.hyperspace.level,
        );
        return Math.max(scanningRange, hyperspaceRange);
    }

    _getHyperspaceRangeExternal(game: Game, player: Player): number {
        const scanningRange = this.distanceService.getScanningDistance(
            game,
            player.research.scanning.level,
        );
        const hyperspaceRange = this.distanceService.getHyperspaceDistance(
            game,
            player.research.hyperspace.level,
        );
        return Math.min(scanningRange, hyperspaceRange);
    }

    _getHyperspaceRangeInternal(game: Game, player: Player): number {
        return this.distanceService.getHyperspaceDistance(
            game,
            player.research.hyperspace.level,
        );
    }

    _computeStarGraph(
        starsById: Map<string, Star>,
        game: Game,
        player: Player,
        traverseStars: Star[],
        reachStars: Star[],
        hyperspaceRange: number,
    ): StarGraph {
        const starGraph = new Map<string, Set<string>>();

        traverseStars.forEach((star) => {
            const reachableFromPlayerStars = new Set<string>();

            reachStars.forEach((otherStar) => {
                if (
                    star._id.toString() !== otherStar._id.toString() &&
                    this._calculateTravelDistance(star, otherStar) <=
                        hyperspaceRange
                ) {
                    reachableFromPlayerStars.add(otherStar._id.toString());
                }
            });

            starGraph.set(star._id.toString(), reachableFromPlayerStars);
        });

        return starGraph;
    }

    getStarName(context: Context, starId: string) {
        return context.starsById.get(starId)!.name;
    }

    cleanupState(player: Player) {
        player.aiState = null;
    }
}
