import "../../env";
import fs from "fs";
import os from "os";
import path from "path";
import { execFileSync } from "child_process";
import mongoose from "mongoose";
import { SeatMemory } from "../../fog";
import { HIDDEN, VISIBLE, VISIBLE_NO_SHIPS } from "../../beliefData";
import {
    LiveAdmiralDaemon,
    LiveAlert,
    LiveStateStore,
    PythonAdmiralBridge,
    SolarisLiveClient,
    advanceCycleReserveState,
    buildDiplomaticPolicy,
    buildPeaceCancellationActions,
    computeEffectiveCycleReserve,
    computeNextTickDate,
    computeResearchMasks,
    coordinateResearch,
    createEmptyHumanState,
    createShadowEngine,
    deserializeSeatMemory,
    detectReceivedTechnologies,
    estimateScheduledActionsReserve,
    formatDefaultNotesTemplate,
    formatLiveAction,
    hydrateShadowFromGalaxy,
    parseDebugTraceJsonl,
    parseExecutorConfigJson,
    parseNotesDirectives,
    recordAiCommittedCarriers,
    recordShadowTickActions,
    renderBeliefMapHtml,
    serializeSeatMemory,
    updateCarrierPins,
} from "./index";

describe("Live Diplomatic Admiral stack", () => {
    describe("Notes # === AI === parser", () => {
        it("parses valid directives, ignores surrounding personal notes, and falls back safely on typos", () => {
            const raw = [
                "Personal reminder: Beta promised Weapons 3 next cycle!",
                "",
                "# === AI ===",
                "mode: autonomous        # active",
                "cash_reserve: 175",
                "attack: [RogueNine, 'Player Two']",
                "expect_tech: [weapons, scanning]",
                "neutral_border: defend",
                "# === END AI ===",
                "",
                "Other private notes below...",
            ].join("\n");

            const parsed = parseNotesDirectives(raw, null);
            expect(parsed.ok).toBeTrue();
            expect(parsed.hasBlock).toBeTrue();
            expect(parsed.directives.mode).toBe("autonomous");
            expect(parsed.directives.cashReserve).toBe(175);
            expect(parsed.directives.attack).toEqual([
                "RogueNine",
                "Player Two",
            ]);
            expect(parsed.directives.expectTech).toEqual([
                "weapons",
                "scanning",
            ]);
            expect(parsed.directives.neutralBorder).toBe("defend");

            // Typo inside block preserves `parsed.directives` and surfaces warning.
            const broken = [
                "# === AI ===",
                "mode: super_aggressive_invalid",
                "cash_reserve: -50",
                "# === END AI ===",
            ].join("\n");
            const fallback = parseNotesDirectives(broken, parsed.directives);
            expect(fallback.ok).toBeFalse();
            expect(fallback.fallbackUsed).toBeTrue();
            expect(fallback.warnings.length).toBeGreaterThanOrEqual(2);
            expect(fallback.directives.cashReserve).toBe(175);
            expect(fallback.directives.attack).toEqual([
                "RogueNine",
                "Player Two",
            ]);

            // Optional `# === END AI ===`: omitting the closing marker parses cleanly through EOF,
            // and `specialist_reserve` is supported.
            const noEnd = [
                "Personal reminder above",
                "# === AI ===",
                "mode: autonomous",
                "cash_reserve: 120",
                "specialist_reserve: 4",
            ].join("\n");
            const parsedNoEnd = parseNotesDirectives(noEnd);
            expect(parsedNoEnd.ok).toBeTrue();
            expect(parsedNoEnd.hasBlock).toBeTrue();
            expect(parsedNoEnd.warnings.length).toBe(0);
            expect(parsedNoEnd.directives.mode).toBe("autonomous");
            expect(parsedNoEnd.directives.cashReserve).toBe(120);
            expect(parsedNoEnd.directives.specialistReserve).toBe(4);
        });
    });

    describe("3-Tier Diplomatic Policy & Safety Invariants", () => {
        it("resolves ALLIED / PROTECTED / HOSTILE, protects pending offers, allows covert neutral attack, and hard-blocks allies in attack:", () => {
            const alerts: LiveAlert[] = [];
            const players = [
                { _id: "p0", alias: "Alpha" },
                { _id: "p1", alias: "AllyOne" },
                { _id: "p2", alias: "PendingBuddy" },
                { _id: "p3", alias: "QuietNeutral" },
                { _id: "p4", alias: "CovertTarget" },
                { _id: "p5", alias: "DeclaredFoe" },
            ];
            const statuses: any[] = [
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p1",
                    playerFromAlias: "Alpha",
                    playerToAlias: "AllyOne",
                    statusFrom: "allies",
                    statusTo: "allies",
                    actualStatus: "allies",
                },
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p2",
                    playerFromAlias: "Alpha",
                    playerToAlias: "PendingBuddy",
                    statusFrom: "neutral",
                    statusTo: "allies",
                    actualStatus: "neutral",
                },
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p3",
                    playerFromAlias: "Alpha",
                    playerToAlias: "QuietNeutral",
                    statusFrom: "neutral",
                    statusTo: "neutral",
                    actualStatus: "neutral",
                },
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p4",
                    playerFromAlias: "Alpha",
                    playerToAlias: "CovertTarget",
                    statusFrom: "neutral",
                    statusTo: "neutral",
                    actualStatus: "neutral",
                },
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p5",
                    playerFromAlias: "Alpha",
                    playerToAlias: "DeclaredFoe",
                    statusFrom: "enemies",
                    statusTo: "neutral",
                    actualStatus: "enemies",
                },
            ];

            const policy = buildDiplomaticPolicy({
                myPlayerId: "p0",
                players,
                diplomaticStatuses: statuses,
                // Deliberately include formal ally `AllyOne` and covert neutral `CovertTarget`!
                attackList: ["AllyOne", "CovertTarget"],
                tick: 12,
                onAlert: (a) => alerts.push(a),
            });

            expect(policy.getTier("p1")).toBe("ALLIED");
            expect(policy.isHostile("p1")).toBeFalse();
            const allyAlert = alerts.find(
                (a) => a.code === "ALLY_IN_ATTACK_IGNORED",
            );
            expect(allyAlert).toBeDefined();
            expect(allyAlert!.message).toContain("'AllyOne'");
            expect(allyAlert!.message).not.toContain("(p1)");

            // Pending alliance offer (`statusTo === "allies"`, `actualStatus === "neutral"`)
            expect(policy.getTier("p2")).toBe("PROTECTED");
            expect(policy.isHostile("p2")).toBeFalse();

            // Default neutral -> PROTECTED
            expect(policy.getTier("p3")).toBe("PROTECTED");
            expect(policy.isHostile("p3")).toBeFalse();

            // Covert neutral override -> HOSTILE without calling declareEnemy
            expect(policy.getTier("p4")).toBe("HOSTILE");
            expect(policy.isHostile("p4")).toBeTrue();
            expect(policy.entriesByPlayerId.get("p4")?.covertAttack).toBeTrue();

            // Declared enemy -> HOSTILE
            expect(policy.getTier("p5")).toBe("HOSTILE");
            expect(policy.isHostile("p5")).toBeTrue();
        });

        it("cancels orbiting delayed attacks and truncates/alerts on unrecallable mid-flight carriers upon peace (Invariant 2)", () => {
            const alerts: LiveAlert[] = [];
            const players = [
                { _id: "p0", alias: "Alpha" },
                { _id: "p1", alias: "Beta" },
            ];
            const policy = buildDiplomaticPolicy({
                myPlayerId: "p0",
                players,
                diplomaticStatuses: [
                    {
                        playerIdFrom: "p0",
                        playerIdTo: "p1",
                        playerFromAlias: "Alpha",
                        playerToAlias: "Beta",
                        statusFrom: "neutral",
                        statusTo: "neutral",
                        actualStatus: "neutral",
                    },
                ],
                attackList: [],
                tick: 15,
            });

            const game = {
                galaxy: {
                    stars: [
                        { _id: "s0", name: "Home", ownedByPlayerId: "p0" },
                        { _id: "s1", name: "BetaCap", ownedByPlayerId: "p1" },
                        { _id: "s2", name: "BetaCore", ownedByPlayerId: "p1" },
                    ],
                    carriers: [
                        // 1. Orbiting ToT carrier with `delayTicks: 4` -> must cancel waypoints `[]`!
                        {
                            _id: "c_orbit",
                            name: "Alpha I",
                            ownedByPlayerId: "p0",
                            orbiting: "s0",
                            ships: 45,
                            isGift: false,
                            waypointsLooped: false,
                            waypoints: [
                                {
                                    source: "s0",
                                    destination: "s1",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 4,
                                },
                            ],
                        },
                        // 2. Mid-flight carrier heading `s0 -> s1 -> s2` -> must truncate `s2` and fire URGENT alert!
                        {
                            _id: "c_flight",
                            name: "Alpha II",
                            ownedByPlayerId: "p0",
                            orbiting: null,
                            ships: 60,
                            isGift: false,
                            waypointsLooped: false,
                            waypoints: [
                                {
                                    source: "s0",
                                    destination: "s1",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 0,
                                    ticksEta: 3,
                                },
                                {
                                    source: "s1",
                                    destination: "s2",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 0,
                                },
                            ],
                        },
                    ],
                },
            };

            const actions = buildPeaceCancellationActions({
                game,
                policy,
                tick: 15,
                onAlert: (a) => alerts.push(a),
                mutateShadow: true,
            });

            expect(actions.length).toBe(2);
            const orbitAct = actions.find(
                (a) => a.type === "SaveWaypoints" && a.carrierId === "c_orbit",
            ) as any;
            expect(orbitAct).toBeDefined();
            expect(orbitAct.carrierName).toBe("Alpha I");
            expect(orbitAct.waypoints).toEqual([]);
            expect(orbitAct.destinationNames).toEqual([]);

            const flightAct = actions.find(
                (a) => a.type === "SaveWaypoints" && a.carrierId === "c_flight",
            ) as any;
            expect(flightAct).toBeDefined();
            expect(flightAct.carrierName).toBe("Alpha II");
            expect(flightAct.waypoints.length).toBe(1);
            expect(flightAct.waypoints[0].destination).toBe("s1");
            expect(flightAct.destinationNames).toEqual(["BetaCap"]);

            const urgent = alerts.find((a) => a.code === "UNRECALLABLE_FLEET");
            expect(urgent).toBeDefined();
            expect(urgent!.severity).toBe("urgent");
        });

        it("enforces Invariants 1, 3 & 4 in TacticalExecutor (no neutral attacks/warp/transit, C2C reverse-lane block, gift/ally ignore, surprise-attack defense)", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(88);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const p0 = game.galaxy.players[0]; // Us
            const p1 = game.galaxy.players[1]; // PROTECTED neutral
            const p2 = game.galaxy.players[2]; // ALLIED
            const p3 = game.galaxy.players[3]; // HOSTILE enemy

            p0.credits = 2000;
            p0.research.hyperspace.level = 8;
            p0.research.weapons.level = 3;
            game.galaxy.carriers = [];

            const stars = game.galaxy.stars;
            for (let idx = 0; idx < stars.length; idx++) {
                const s = stars[idx];
                s.ownedByPlayerId = null;
                s.ships = 0;
                s.shipsActual = 0;
                s.warpGate = false;
                s.wormHoleToStarId = null;
                s.isAsteroidField = false;
                // Isolate stars[8..] far out of jump range so only stars[0..7] participate!
                if (idx >= 8) {
                    s.location = { x: 50_000 + idx * 500, y: 50_000 };
                }
            }

            const speed = game.settings.specialGalaxy.carrierSpeed;
            // s0: our border star at (0, 0) with warpGate = true and 40 ships (defending against SneakNeutral)
            stars[0].ownedByPlayerId = p0._id;
            stars[0].location = { x: 0, y: 0 };
            stars[0].ships = 40;
            stars[0].shipsActual = 40;
            stars[0].warpGate = true;

            // s1: PROTECTED neutral star right next door at (speed * 2, 0) with 5 ships & warpGate!
            stars[1].ownedByPlayerId = p1._id;
            stars[1].location = { x: speed * 2, y: 0 };
            stars[1].ships = 5;
            stars[1].shipsActual = 5;
            stars[1].warpGate = true;

            // s2: Unclaimed star at (0, speed * 3), contested by p1's visible carrier!
            stars[2].ownedByPlayerId = null;
            stars[2].location = { x: 0, y: speed * 3 };

            // s3: Unclaimed star at (-speed * 3, 0), where p1 has an in-flight carrier flying `s3 -> s0`
            // (surprise attack on s0 AND active C2C lane `s3 -> s0`, blocking our `s0 -> s3` claim!).
            stars[3].ownedByPlayerId = null;
            stars[3].location = { x: -speed * 3, y: 0 };

            // s4: HOSTILE enemy star at (20_000, 0) with 10 ships -> ONLY valid invasion target!
            stars[4].ownedByPlayerId = p3._id;
            stars[4].location = { x: 20_000, y: 0 };
            stars[4].ships = 10;
            stars[4].shipsActual = 10;

            // s5: Isolated own enclave at (10_000, 10_000) (+ safe neighbor s6) receiving a 500-ship
            // ALLIED carrier & a 500-ship GIFT carrier 2 ticks away -> must NOT evacuate!
            stars[5].ownedByPlayerId = p0._id;
            stars[5].location = { x: 10_000, y: 10_000 };
            stars[5].ships = 12;
            stars[5].shipsActual = 12;
            stars[6].ownedByPlayerId = p0._id;
            stars[6].location = { x: 10_000 - speed * 2, y: 10_000 };
            stars[6].ships = 5;
            stars[6].shipsActual = 5;

            // s7: Un-attacked own shipyard at (20_000, speed * 2) with 120 ships in range of hostile s4
            // (plus PROTECTED neutral neighbor stars[8] right next to s7 to verify s7 also skips neutrals)!
            stars[7].ownedByPlayerId = p0._id;
            stars[7].location = { x: 20_000, y: speed * 2 };
            stars[7].ships = 120;
            stars[7].shipsActual = 120;

            // Visible neutral carrier contesting unclaimed s2:
            game.galaxy.carriers.push({
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: p1._id,
                name: "NeutralClaimer",
                orbiting: null,
                isGift: false,
                ships: 5,
                specialistId: null,
                location: { x: 0, y: speed * 2 },
                locationNext: { x: 0, y: speed * 2.5 },
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: stars[1]._id,
                        destination: stars[2]._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
                waypointsLooped: false,
            } as any);

            // Visible neutral carrier flying `s3 -> s0` (surprise attack on s0 + reverse lane block on `s0 -> s3`):
            game.galaxy.carriers.push({
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: p1._id,
                name: "SneakNeutral",
                orbiting: null,
                isGift: false,
                ships: 8,
                specialistId: null,
                location: { x: -speed * 1.5, y: 0 },
                locationNext: { x: -speed * 0.5, y: 0 },
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: stars[3]._id,
                        destination: stars[0]._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
                waypointsLooped: false,
            } as any);

            // Massive 500-ship GIFT carrier heading to s5 (must NEVER evacuate s5!):
            game.galaxy.carriers.push({
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: p1._id,
                name: "FriendlyGift",
                orbiting: null,
                isGift: true,
                ships: 500,
                specialistId: null,
                location: { x: 10_000 - speed * 1.5, y: 10_000 },
                locationNext: { x: 10_000 - speed * 0.5, y: 10_000 },
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: stars[1]._id,
                        destination: stars[5]._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
                waypointsLooped: false,
            } as any);

            // Massive 500-ship ALLIED carrier heading to s5 (must NEVER evacuate s5!):
            game.galaxy.carriers.push({
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: p2._id,
                name: "AlliedTransit",
                orbiting: null,
                isGift: false,
                ships: 500,
                specialistId: null,
                location: { x: 10_000 - speed * 1.5, y: 10_000 },
                locationNext: { x: 10_000 - speed * 0.5, y: 10_000 },
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: stars[1]._id,
                        destination: stars[5]._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
                waypointsLooped: false,
            } as any);

            const policy = buildDiplomaticPolicy({
                myPlayerId: p0._id.toString(),
                players: game.galaxy.players,
                diplomaticStatuses: [
                    {
                        playerIdFrom: p0._id.toString(),
                        playerIdTo: p1._id.toString(),
                        playerFromAlias: p0.alias,
                        playerToAlias: p1.alias,
                        statusFrom: "neutral",
                        statusTo: "neutral",
                        actualStatus: "neutral",
                    },
                    {
                        playerIdFrom: p0._id.toString(),
                        playerIdTo: p2._id.toString(),
                        playerFromAlias: p0.alias,
                        playerToAlias: p2.alias,
                        statusFrom: "allies",
                        statusTo: "allies",
                        actualStatus: "allies",
                    },
                    {
                        playerIdFrom: p0._id.toString(),
                        playerIdTo: p3._id.toString(),
                        playerFromAlias: p0.alias,
                        playerToAlias: p3.alias,
                        statusFrom: "enemies",
                        statusTo: "enemies",
                        actualStatus: "enemies",
                    },
                ],
                tick: 2,
            });

            const execAlerts: any[] = [];
            await executor.executeTick(
                game,
                p0,
                {
                    attackDesire: new Array(stars.length).fill(5.0),
                    attackMargin: 1.4,
                    autoCarrierSpecialist: false,
                },
                undefined,
                null,
                {
                    diplomacy: policy.toExecutorHooks(),
                    onAlert: (a) => execAlerts.push(a),
                },
            );

            // 1. Surprise attack alert fired for `SneakNeutral` with alias (not raw ObjectId), yet ZERO counter-attacks on p1 (`stars[1]`)!
            const surpriseAlert = execAlerts.find(
                (a) => a.kind === "surprise_attack",
            );
            expect(surpriseAlert).toBeDefined();
            expect(surpriseAlert?.attackerAlias).toBe(p1.alias);
            expect(surpriseAlert?.message).toContain(`'${p1.alias}'`);
            expect(surpriseAlert?.message).not.toContain(p1._id.toString());

            const myCarriers = game.galaxy.carriers.filter(
                (c) => c.ownedByPlayerId?.toString() === p0._id.toString(),
            );
            const allDestinations = myCarriers.flatMap((c) =>
                c.waypoints.map((w) => w.destination.toString()),
            );

            // Never attacked PROTECTED neutral star s1:
            expect(allDestinations).not.toContain(stars[1]._id.toString());
            // Never contested neutral claim s2:
            expect(allDestinations).not.toContain(stars[2]._id.toString());
            // Never launched head-on into neutral C2C lane `s0 -> s3`:
            expect(allDestinations).not.toContain(stars[3]._id.toString());
            // DID launch invasion against HOSTILE enemy star s4:
            expect(allDestinations).toContain(stars[4]._id.toString());
            // Never evacuated s5 despite 500-ship gift + 500-ship ally inbound 2 ticks out:
            const evacFromS5 = myCarriers.find(
                (c) =>
                    c.waypoints?.[0]?.source.toString() ===
                        stars[5]._id.toString() &&
                    c.waypoints[0].action === "dropAll",
            );
            expect(evacFromS5).toBeUndefined();
            expect(stars[5].ships).toBe(12);
        });
    });

    describe("ResearchCoordinator, Cash Reserve, Shared-Seat Pins & CommandRecorder Coalescing", () => {
        it("coordinates received tech, manual GUI pins, ally tech gaps, and >=50% sunk-cost guard", async () => {
            const { engine } = createShadowEngine();
            engine.seed(41);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const me = game.galaxy.players[0];
            const ally = game.galaxy.players[1];
            (ally as any).isInScanningRange = true;
            ally.research.manufacturing.level = 4; // Ally already ahead on manufacturing!

            const techs = Object.keys(
                game.settings.technology.startingTechnologyLevel,
            ).filter((k) => /^[^_$]/.test(k));
            const human = createEmptyHumanState();
            for (const t of techs) {
                human.lastKnownTechLevels[t] = 1;
            }

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                players: game.galaxy.players,
                diplomaticStatuses: [
                    {
                        playerIdFrom: me._id.toString(),
                        playerIdTo: ally._id.toString(),
                        playerFromAlias: me.alias,
                        playerToAlias: ally.alias,
                        statusFrom: "allies",
                        statusTo: "allies",
                        actualStatus: "allies",
                    },
                ],
                tick: 5,
            });

            // Case A: Mid-cycle received technology (`weapons` jumped 1 -> 2, progress wiped to 0)!
            me.researchingNow = "weapons";
            me.researchQueue = ["random"];
            me.research.weapons.level = 2;
            me.research.weapons.progress = 0;

            const received = detectReceivedTechnologies({
                me,
                technologies: techs,
                human,
            });
            expect(received.length).toBe(1);
            expect(received[0].technology).toBe("weapons");

            const maskPlan = computeResearchMasks({
                engine,
                game,
                me,
                technologies: techs,
                diplomacy,
                expectTech: ["scanning"],
            });
            // Ally-held `manufacturing` and expected `scanning` are masked out!
            expect(
                maskPlan.allowedMask[1 + techs.indexOf("manufacturing")],
            ).toBeFalse();
            expect(
                maskPlan.allowedMask[1 + techs.indexOf("scanning")],
            ).toBeFalse();

            const alerts: LiveAlert[] = [];
            // Give highest logits to `manufacturing` (should be penalized as ally-held) and `hyperspace` (#1 eligible!)
            const logits = new Array(1 + techs.length).fill(1.0);
            logits[1 + techs.indexOf("manufacturing")] = 8.0;
            logits[1 + techs.indexOf("hyperspace")] = 6.0;
            logits[1 + techs.indexOf("terraforming")] = 5.0;

            const coord1 = coordinateResearch({
                engine,
                game,
                me,
                technologies: techs,
                human,
                maskPlan,
                receivedTechs: received,
                resLogits: logits,
                expectTech: ["scanning"],
                isCycleStart: false,
                onAlert: (a) => alerts.push(a),
            });

            expect(coord1.desiredNow).toBe("hyperspace");
            expect(coord1.desiredNext).toBe("terraforming");
            expect(coord1.desiredQueue[0]).toBe("terraforming");
            expect(coord1.desiredQueue.includes("random")).toBeFalse();
            expect(
                coord1.actions.some((a) => a.type === "SetResearchQueue"),
            ).toBeTrue();
            expect(
                alerts.some((a) => a.code === "TRADE_OPPORTUNITY"),
            ).toBeTrue();

            human.lastAiResearch = {
                now: coord1.desiredNow,
                next: coord1.desiredNext,
                queue: coord1.desiredQueue,
                tick: 5,
            };

            // Case A2: `hyperspace` levels up naturally (or via Experimentation) and Solaris
            // shifts `researchQueue[0]` (`terraforming`) into `researchingNow` -> must NOT
            // trigger a false-positive `HUMAN_RESEARCH_PIN` (even across consecutive ticks)!
            me.research.hyperspace.level += 1;
            me.researchingNow = "terraforming";
            me.researchQueue = coord1.desiredQueue.slice(1) as any;
            const pinAlertsBefore = alerts.filter(
                (a) => a.code === "HUMAN_RESEARCH_PIN",
            ).length;
            const coordNat = coordinateResearch({
                engine,
                game,
                me,
                technologies: techs,
                human,
                maskPlan,
                receivedTechs: [],
                resLogits: logits,
                isCycleStart: false,
                onAlert: (a) => alerts.push(a),
            });
            expect(coordNat.humanPinned).toBeFalse();
            expect(
                alerts.filter((a) => a.code === "HUMAN_RESEARCH_PIN").length,
            ).toBe(pinAlertsBefore);
            // Follow-up tick without dispatching (e.g., advisor mode) must also stay unpinned:
            const coordNatNext = coordinateResearch({
                engine,
                game,
                me,
                technologies: techs,
                human,
                maskPlan,
                receivedTechs: [],
                resLogits: logits,
                isCycleStart: false,
                onAlert: (a) => alerts.push(a),
            });
            expect(coordNatNext.humanPinned).toBeFalse();
            expect(
                alerts.filter((a) => a.code === "HUMAN_RESEARCH_PIN").length,
            ).toBe(pinAlertsBefore);

            // Case B: Human manually changes `researchingNow` to `banking` in GUI!
            me.researchingNow = "banking";
            me.researchQueue = ["terraforming"];
            const coord2 = coordinateResearch({
                engine,
                game,
                me,
                technologies: techs,
                human,
                maskPlan,
                receivedTechs: [],
                resLogits: logits,
                isCycleStart: true,
                onAlert: (a) => alerts.push(a),
            });
            expect(coord2.humanPinned).toBeTrue();
            expect(coord2.desiredNow).toBe("banking");
            expect(
                alerts.filter((a) => a.code === "HUMAN_RESEARCH_PIN").length,
            ).toBe(pinAlertsBefore + 1);
            expect(
                coord2.actions.some((a) => a.type === "SetResearchNow"),
            ).toBeFalse();
        });

        it("protects human-created carriers across grace ticks, respects ignoreBulkUpgrade & cashReserve, and coalesces CommandRecorder actions", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(52);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            game.state.tick = 1; // Cycle start spending tick!
            const me = game.galaxy.players[0];
            const foe = game.galaxy.players[1];
            me.credits = 600;
            me.research.hyperspace.level = 6;
            game.galaxy.carriers = [];

            const ownStars = game.galaxy.stars.filter(
                (s) => s.ownedByPlayerId?.toString() === me._id.toString(),
            );
            const starA = ownStars[0];
            const starB = ownStars[1];
            for (const s of ownStars) {
                s.ships = 5;
                s.shipsActual = 5;
            }
            starA.ships = 40;
            starA.shipsActual = 40;
            // Mark starA as Ignore Bulk Upgrade for science & industry in GUI!
            starA.ignoreBulkUpgrade = {
                economy: true,
                industry: true,
                science: true,
            };

            // Place a hostile target star in range of starA so Admiral launches an attack from starA:
            const foeStar = game.galaxy.stars.find(
                (s) => s.ownedByPlayerId?.toString() === foe._id.toString(),
            )!;
            const speed = game.settings.specialGalaxy.carrierSpeed;
            starA.location = { x: 0, y: 0 };
            foeStar.location = { x: speed * 2, y: 0 };
            foeStar.ships = 5;
            foeStar.shipsActual = 5;
            foeStar.infrastructure = { economy: 1, industry: 0, science: 0 };

            // Human built a carrier at starB with 30 ships in the GUI (`gui_created`)!
            const humanCarrierId = new mongoose.Types.ObjectId();
            game.galaxy.carriers.push({
                _id: humanCarrierId,
                ownedByPlayerId: me._id,
                name: "Gift Staging",
                orbiting: starB._id,
                isGift: false,
                ships: 30,
                specialistId: null,
                location: { ...starB.location },
                locationNext: { ...starB.location },
                waypoints: [],
                waypointsLooped: false,
            } as any);

            // Also an existing AI idle carrier at starA with 20 ships (will be reused/reloaded):
            const aiIdleId = new mongoose.Types.ObjectId();
            game.galaxy.carriers.push({
                _id: aiIdleId,
                ownedByPlayerId: me._id,
                name: "AI Ferry",
                orbiting: starA._id,
                isGift: false,
                ships: 20,
                specialistId: null,
                location: { ...starA.location },
                locationNext: { ...starA.location },
                waypoints: [],
                waypointsLooped: false,
            } as any);

            const human = createEmptyHumanState();
            // Record only `aiIdleId` as previously AI-committed at tick 0 -> `humanCarrierId` is detected as GUI-created!
            recordAiCommittedCarriers({
                postShadowCarriers: [game.galaxy.carriers[1]],
                myPlayerId: me._id.toString(),
                pinnedCarrierIds: new Set(),
                remappedCarrierIds: new Map(),
                human,
                tick: 0,
            });

            const pinned = updateCarrierPins({
                ownCarriers: game.galaxy.carriers,
                human,
                tick: 1,
                lastProcessedTick: 0,
                graceTicks: 2,
            });
            expect(pinned.has(humanCarrierId.toString())).toBeTrue();
            expect(pinned.has(aiIdleId.toString())).toBeFalse();

            // Add a scheduled bulk action costing 50cr + cashReserve 150cr = 200cr protected!
            (me as any).scheduledActions = [
                {
                    _id: new mongoose.Types.ObjectId(),
                    infrastructureType: "economy",
                    buyType: "totalCredits",
                    amount: 50,
                    repeat: false,
                    tick: 19,
                    active: true,
                },
            ];
            const schedReserve = estimateScheduledActionsReserve(
                engine,
                game,
                me,
            );
            expect(schedReserve).toBe(50);

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                players: game.galaxy.players,
                diplomaticStatuses: [
                    {
                        playerIdFrom: me._id.toString(),
                        playerIdTo: foe._id.toString(),
                        playerFromAlias: me.alias,
                        playerToAlias: foe.alias,
                        statusFrom: "enemies",
                        statusTo: "enemies",
                        actualStatus: "enemies",
                    },
                ],
                tick: 1,
            });

            const mem = new SeatMemory(game.galaxy.stars.length);
            mem.update(engine, game, me);
            const starAPreSci = starA.infrastructure.science;
            const starAPreInd = starA.infrastructure.industry;

            const foeIdx = game.galaxy.stars.indexOf(foeStar);
            const desire = new Array(game.galaxy.stars.length).fill(0);
            desire[foeIdx] = 10.0;

            const plan = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem,
                view: mem.view!,
                decision: {
                    budgetSplit: [0.4, 0.4, 0.1, 0.05, 0.05],
                    attackDesire: desire,
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                },
                researchActions: [
                    { type: "SetResearchNow", preference: "weapons" },
                ],
                diplomacy,
                pinnedCarrierIds: pinned,
                cashReserveCredits: 150,
                scheduledActionCredits: schedReserve,
            });

            // 1. Protected cash reserve (150 + 50 = 200cr) strictly preserved!
            expect(me.credits).toBeGreaterThanOrEqual(200);

            // 2. `starA` had `ignoreBulkUpgrade = true` -> zero upgrades on starA!
            expect(starA.infrastructure.science).toBe(starAPreSci);
            expect(starA.infrastructure.industry).toBe(starAPreInd);
            expect(
                plan.actions.some(
                    (a) =>
                        a.type === "UpgradeStar" &&
                        a.starId === starA._id.toString(),
                ),
            ).toBeFalse();

            // 3. Human-created carrier at starB STILL has all 30 ships untouched!
            const humanCarAfter = game.galaxy.carriers.find(
                (c) => c._id.toString() === humanCarrierId.toString(),
            )!;
            expect(humanCarAfter.ships).toBe(30);
            expect(
                plan.actions.some(
                    (a) =>
                        (a.type === "TransferShips" ||
                            a.type === "SaveWaypoints") &&
                        a.carrierId === humanCarrierId.toString(),
                ),
            ).toBeFalse();

            // 4. Verify dependency ordering: SetResearchNow comes before UpgradeStar, which comes before SaveWaypoints!
            const firstResIdx = plan.actions.findIndex(
                (a) => a.type === "SetResearchNow",
            );
            const firstUpgIdx = plan.actions.findIndex(
                (a) => a.type === "UpgradeStar",
            );
            const firstWpIdx = plan.actions.findIndex(
                (a) => a.type === "SaveWaypoints",
            );
            expect(firstResIdx).toBe(0);
            if (firstUpgIdx >= 0 && firstWpIdx >= 0) {
                expect(firstUpgIdx).toBeLessThan(firstWpIdx);
            }
            for (const wpAct of plan.actions.filter(
                (a) => a.type === "SaveWaypoints",
            )) {
                if (
                    wpAct.type === "SaveWaypoints" &&
                    wpAct.waypoints.length > 0
                ) {
                    expect(wpAct.destinationEtaTicks).toBeDefined();
                    expect(wpAct.destinationEtaTicks!.length).toBe(
                        wpAct.waypoints.length,
                    );
                    let prevEta = 0;
                    for (const eta of wpAct.destinationEtaTicks!) {
                        expect(eta).toBeGreaterThanOrEqual(prevEta);
                        expect(eta).toBeGreaterThan(0);
                        prevEta = eta;
                    }
                }
            }
        });

        it("guards scanning specialists (#8), enforces specialist_reserve with battle-swing dips (#7), and attaches human-readable action names (#1, #5)", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(58);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            game.state.tick = 10;
            const me = game.galaxy.players[0];
            const foe = game.galaxy.players[1];
            const ly = game.constants?.distances?.lightYear || 50;
            me.credits = 500;
            me.creditsSpecialists = 3;
            me.research.scanning.level = 1;
            me.research.weapons.level = 1;
            foe.research.weapons.level = 1;
            game.galaxy.carriers = [];

            const ownStars = game.galaxy.stars.filter(
                (s) => s.ownedByPlayerId?.toString() === me._id.toString(),
            );
            const interiorStar = ownStars[0];
            const frontStar = ownStars[1];
            const foeStar = game.galaxy.stars.find(
                (s) => s.ownedByPlayerId?.toString() === foe._id.toString(),
            )!;
            const interiorIdx = game.galaxy.stars.indexOf(interiorStar);
            const foeIdx = game.galaxy.stars.indexOf(foeStar);

            for (const s of game.galaxy.stars) {
                s.specialistId = null;
                s.ships = 1;
                s.shipsActual = 1;
                if (s !== interiorStar && s !== frontStar && s !== foeStar) {
                    s.location = { x: -8000, y: -8000 };
                }
            }
            interiorStar.location = { x: 0, y: 0 };
            frontStar.location = { x: 10 * ly, y: 0 };
            foeStar.location = { x: 12.2 * ly, y: 0 };

            const viewAllVisible = {
                stars: new Uint8Array(game.galaxy.stars.length).fill(1),
                carriers: new Set<any>(),
                carrierShips: new Set<any>(),
            } as any;
            const dipPolicy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                players: game.galaxy.players,
                diplomaticStatuses: [
                    {
                        playerIdFrom: me._id.toString(),
                        playerIdTo: foe._id.toString(),
                        statusFrom: "enemies",
                        statusTo: "enemies",
                        actualStatus: "enemies",
                    } as any,
                ],
                attackList: [],
                neutralBorderPosture: "defend",
                tick: 10,
            });
            const mem = new SeatMemory(game.galaxy.stars.length);
            mem.update(engine, game, me);

            // Case 1 (#8): Orbital Array (id=1, pure +scanning) on interiorStar reveals 0 hidden stars -> skipped!
            const planScanSkip = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem,
                view: viewAllVisible,
                decision: {
                    hire: [{ star: interiorIdx, specialist: 1 }],
                    attackDesire: new Array(game.galaxy.stars.length).fill(0),
                },
                researchActions: [],
                diplomacy: dipPolicy,
                pinnedCarrierIds: new Set(),
                cashReserveCredits: 100,
                scheduledActionCredits: 0,
                specialistReserveTokens: 0,
            });
            expect(
                planScanSkip.actions.some(
                    (a) => a.type === "HireStarSpecialist",
                ),
            ).toBeFalse();

            // Case 2 (#7): specialistReserveTokens=3 blocks routine Space Dock (id=2, cost 2),
            // YET allows emergency defensive Orbital Cannon (id=4, +1 defenderBonus, cost 2)
            // when an inbound foe carrier (28 ships vs 12 defending ships, weapons 1 vs 1:
            // loses at w2 vs w1 since 12*2=24 < 28, wins with Orbital Cannon at w3 vs w1 since 12*3=36 >= 28!).
            frontStar.ships = 12;
            frontStar.shipsActual = 12;
            const speed = game.settings.specialGalaxy.carrierSpeed;
            game.galaxy.carriers = [
                {
                    _id: new mongoose.Types.ObjectId(),
                    ownedByPlayerId: foe._id,
                    name: "FoeRaider",
                    orbiting: null,
                    isGift: false,
                    ships: 28,
                    specialistId: null,
                    specialistExpireTick: null,
                    specialist: null,
                    location: { x: 10 * ly + speed * 1.5, y: 0 },
                    locationNext: { x: 10 * ly + speed * 0.5, y: 0 },
                    waypoints: [
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: foeStar._id,
                            destination: frontStar._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                    ],
                    waypointsLooped: false,
                } as any,
            ];
            viewAllVisible.stars[foeIdx] = 1;
            viewAllVisible.carriers.add(game.galaxy.carriers[0]);
            viewAllVisible.carrierShips.add(game.galaxy.carriers[0]);
            mem.update(engine, game, me);

            const planReserve = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem,
                view: viewAllVisible,
                decision: {
                    hire: [{ star: interiorIdx, specialist: 2 }],
                    attackDesire: new Array(game.galaxy.stars.length).fill(0),
                },
                researchActions: [],
                diplomacy: dipPolicy,
                pinnedCarrierIds: new Set(),
                cashReserveCredits: 100,
                scheduledActionCredits: 0,
                specialistReserveTokens: 3,
                allowEmergencySpecialistDip: true,
            });

            expect(
                planReserve.actions.some(
                    (a) =>
                        a.type === "HireStarSpecialist" &&
                        a.starId === interiorStar._id.toString(),
                ),
            ).toBeFalse();

            const defHire = planReserve.actions.find(
                (a) =>
                    a.type === "HireStarSpecialist" &&
                    a.starId === frontStar._id.toString(),
            ) as any;
            expect(defHire).toBeDefined();
            expect(defHire.specialistName).toBeTruthy();
            expect(defHire.starName).toBe(frontStar.name);
            expect(
                planReserve.alerts.some(
                    (a) => a.code === "EMERGENCY_SPECIALIST_DIP",
                ),
            ).toBeTrue();
        });
    });

    describe("SQLite/JSON Persistence, Nebula/Stealth Hydration & Python AdmiralNet RPC", () => {
        it("round-trips SQLite (.db) and JSON (.json) state stores, maps nebula ships:null to VISIBLE_NO_SHIPS, and runs Python diplomatic inference + checkpoint loading + lookahead", async () => {
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "admiral_live_spec_"),
            );
            const bridge = new PythonAdmiralBridge();

            try {
                const { engine } = createShadowEngine();
                engine.seed(64);
                const game = await engine.createGame(
                    engine.loadSettings("standard"),
                );
                const p0 = game.galaxy.players[0];
                // Ensure p0 has a valid userId for `engine.viewAs`
                const uid = new mongoose.Types.ObjectId();
                engine.setExternallyControlled(game, p0._id, uid);

                // Force an opponent star inside scanning range to be a Nebula (`ships: null` in `/galaxy`)!
                const p0Home = game.galaxy.stars.find(
                    (s) => s._id.toString() === p0.homeStarId?.toString(),
                )!;
                const oppStar = game.galaxy.stars.find(
                    (s) =>
                        s.ownedByPlayerId &&
                        s.ownedByPlayerId.toString() !== p0._id.toString(),
                )!;
                oppStar.location = {
                    x: p0Home.location.x + 5,
                    y: p0Home.location.y + 5,
                };
                oppStar.isNebula = true;
                oppStar.ships = 42;
                oppStar.shipsActual = 42;

                const liveGalaxyJson = await engine.viewAs(game, uid);
                const oppIdx = liveGalaxyJson.galaxy.stars.findIndex(
                    (s: any) => s._id.toString() === oppStar._id.toString(),
                );
                expect(liveGalaxyJson.galaxy.stars[oppIdx].ships).toBeNull();

                const mem = new SeatMemory(liveGalaxyJson.galaxy.stars.length);
                const hyd = hydrateShadowFromGalaxy({
                    engine,
                    galaxyPayload: liveGalaxyJson,
                    seatMemory: mem,
                });

                // Nebula star in scan range MUST be `VISIBLE_NO_SHIPS` (not `VISIBLE` with 0 ships!),
                // and must NOT be misclassified as a dead star!
                expect(hyd.view.stars[oppIdx]).toBe(VISIBLE_NO_SHIPS);
                expect(
                    engine.container.starDataService.isDeadStar(
                        hyd.shadowGame.galaxy.stars[oppIdx],
                    ),
                ).toBeFalse();
                // And hidden stars outside scan range remain `HIDDEN`:
                expect(
                    Array.from(hyd.view.stars).some((v) => v === HIDDEN),
                ).toBeTrue();
                expect(
                    Array.from(hyd.view.stars).some((v) => v === VISIBLE),
                ).toBeTrue();

                // Save a real `AdmiralNet` checkpoint `.pt` file and load it via `PythonAdmiralBridge`!
                const ckptPath = path.join(tmpDir, "test_ema.pt");
                execFileSync("python3", [
                    "-c",
                    [
                        "import sys, torch",
                        `sys.path.insert(0, ${JSON.stringify(path.join(__dirname, "..", "python"))})`,
                        `sys.path.insert(0, ${JSON.stringify(path.join(__dirname, "..", "..", "python"))})`,
                        "from admiral_net import AdmiralNet",
                        "m = AdmiralNet(8, d=64, n_layers=2)",
                        `torch.save({'config': {'n_techs': 8, 'd': 64, 'n_layers': 2, 'n_heads': 4}, 'model': m.state_dict()}, ${JSON.stringify(ckptPath)})`,
                    ].join("; "),
                ]);

                const initInfo = await bridge.init({
                    header: hyd.staticHeader,
                    seat: hyd.mySeatIndex,
                    checkpoint: ckptPath,
                });
                expect(initInfo.stars).toBe(200);
                expect(initInfo.players).toBe(10);

                // All 9 opponents PROTECTED except player 3 (`HOSTILE`):
                const tiers = new Array(10).fill("PROTECTED") as any[];
                tiers[hyd.mySeatIndex] = "ALLIED";
                tiers[3] = "HOSTILE";

                const decOut = await bridge.decide({
                    obs: hyd.observation,
                    diplomaticTiers: tiers,
                    neutralBorderPosture: "defend",
                    bannedStarSpecialists: [16, 17],
                });

                expect(decOut.decision.court).toBeFalse();
                expect(decOut.decision.betray).toBeFalse();
                expect(decOut.resLogits.length).toBe(9);
                expect(decOut.trackerState.history.length).toBe(1);

                // Invariant 5: Every star owned by a PROTECTED player has `attackDesire === 0`!
                hyd.observation.frame.owner.forEach(
                    (ownerIdx: number, starIdx: number) => {
                        if (
                            ownerIdx >= 0 &&
                            ownerIdx !== hyd.mySeatIndex &&
                            ownerIdx !== 3
                        ) {
                            expect(
                                decOut.decision.attackDesire?.[starIdx],
                            ).toBe(0);
                        }
                    },
                );

                // Verify 1-cycle lookahead proposal + leaf scoring works with the checkpoint:
                const searchProp = await bridge.proposeSearch({
                    obs: hyd.observation,
                    diplomaticTiers: tiers,
                    neutralBorderPosture: "defend",
                    nPlans: 3,
                    nWorlds: 2,
                    seed: 7,
                });
                expect(searchProp.plans.length).toBe(3);
                expect(searchProp.worlds.length).toBe(2);

                const leafScores = await bridge.scoreLeaves({
                    leaves: [
                        {
                            frame: hyd.observation.frame,
                            ownFacts: hyd.observation.ownFacts,
                            players: hyd.observation.frame.stats.map(
                                (st: number[], idx: number) => ({
                                    stars: st[0],
                                    ships: st[1],
                                    defeated: Boolean(
                                        hyd.observation.frame.defeated[idx],
                                    ),
                                }),
                            ),
                            ticksToEnd: null,
                        },
                    ],
                    diplomaticTiers: tiers,
                    neutralBorderPosture: "defend",
                });
                expect(leafScores.scores.length).toBe(1);
                expect(Number.isFinite(leafScores.scores[0])).toBeTrue();

                // Verify decision-space head-mixing (`checkpointB` + `headMix: "A-B-B-B-AB"`) across
                // `init`, `decide`, `proposeSearch`, and `scoreLeaves`:
                const ckptPathB = path.join(tmpDir, "test_ema_b.pt");
                execFileSync("python3", [
                    "-c",
                    [
                        "import sys, torch",
                        `sys.path.insert(0, ${JSON.stringify(path.join(__dirname, "..", "python"))})`,
                        `sys.path.insert(0, ${JSON.stringify(path.join(__dirname, "..", "..", "python"))})`,
                        "from admiral_net import AdmiralNet",
                        "torch.manual_seed(999)",
                        "m = AdmiralNet(8, d=64, n_layers=2)",
                        "for p in m.parameters(): p.data.normal_(0.0, 0.25)",
                        `torch.save({'config': {'n_techs': 8, 'd': 64, 'n_layers': 2, 'n_heads': 4}, 'model': m.state_dict()}, ${JSON.stringify(ckptPathB)})`,
                    ].join("\n"),
                ]);

                const mixInit = await bridge.init({
                    header: hyd.staticHeader,
                    seat: hyd.mySeatIndex,
                    checkpoint: ckptPath,
                    checkpointB: ckptPathB,
                    headMix: "A-B-B-B-AB",
                });
                expect(mixInit.headMix).toBe("A-B-B-B-AB");

                const mixDec = await bridge.decide({
                    obs: hyd.observation,
                    diplomaticTiers: tiers,
                    neutralBorderPosture: "defend",
                });
                expect(mixDec.resLogits.length).toBe(9);
                // Since `macro=B`, `resLogits` must differ from zero-init Model A's `decOut.resLogits`:
                expect(mixDec.resLogits).not.toEqual(decOut.resLogits);

                const mixSearch = await bridge.proposeSearch({
                    obs: hyd.observation,
                    diplomaticTiers: tiers,
                    neutralBorderPosture: "defend",
                    nPlans: 3,
                    nWorlds: 2,
                    seed: 7,
                });
                expect(mixSearch.plans.length).toBe(3);
                expect(mixSearch.worlds.length).toBe(2);

                const mixLeafScores = await bridge.scoreLeaves({
                    leaves: [
                        {
                            frame: hyd.observation.frame,
                            ownFacts: hyd.observation.ownFacts,
                            players: hyd.observation.frame.stats.map(
                                (st: number[], idx: number) => ({
                                    stars: st[0],
                                    ships: st[1],
                                    defeated: Boolean(
                                        hyd.observation.frame.defeated[idx],
                                    ),
                                }),
                            ),
                            ticksToEnd: null,
                        },
                    ],
                    diplomaticTiers: tiers,
                    neutralBorderPosture: "defend",
                });
                expect(mixLeafScores.scores.length).toBe(1);
                expect(Number.isFinite(mixLeafScores.scores[0])).toBeTrue();

                // Verify BOTH SQLite (`.db`) and JSON (`.json`) persistence round-trip!
                for (const ext of ["db", "json"]) {
                    const storePath = path.join(tmpDir, `state_test.${ext}`);
                    const store = new LiveStateStore(storePath);
                    const loaded0 = store.load("g1", "p0");
                    loaded0.lastProcessedTick = 14;
                    loaded0.seatMemory = serializeSeatMemory(mem);
                    loaded0.beliefTracker = decOut.trackerState;
                    loaded0.human.lastAiResearch = {
                        now: "weapons",
                        next: "hyperspace",
                        tick: 14,
                    };
                    store.save(loaded0);
                    store.close();

                    const store2 = new LiveStateStore(storePath);
                    const restored = store2.load("g1", "p0");
                    expect(restored.lastProcessedTick).toBe(14);
                    expect(restored.beliefTracker?.history.length).toBe(1);
                    expect(restored.human.lastAiResearch.now).toBe("weapons");
                    const memRestored = deserializeSeatMemory(
                        restored.seatMemory,
                        200,
                    );
                    expect(Array.from(memRestored.seenTick)).toEqual(
                        Array.from(mem.seenTick),
                    );
                    store2.close();
                }
            } finally {
                bridge.close();
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        }, 30_000);
    });

    describe("Scheduled Assaults (attack: [Target@tick])", () => {
        it("parses Target@tick in Notes, rejects invalid @tick syntax, and enforces Invariant 1 for allies", () => {
            const good = parseNotesDirectives(
                "# === AI ===\nattack: [EnemyNow, Beta@120]\n# === END AI ===",
            );
            expect(good.ok).toBeTrue();
            expect(good.directives.attack).toEqual(["EnemyNow", "Beta@120"]);

            const bad = parseNotesDirectives(
                "# === AI ===\nattack: [Beta@abc]\n# === END AI ===",
                good.directives,
            );
            expect(bad.ok).toBeFalse();
            expect(bad.fallbackUsed).toBeTrue();
            expect(bad.directives.attack).toEqual(["EnemyNow", "Beta@120"]);
            expect(
                bad.warnings.some((w) => w.includes("Invalid attack target")),
            ).toBeTrue();

            const alerts: LiveAlert[] = [];
            const policy = buildDiplomaticPolicy({
                myPlayerId: "p0",
                players: [
                    { _id: "p0", alias: "Alpha" },
                    { _id: "p1", alias: "AllyOne" },
                    { _id: "p2", alias: "Beta" },
                ],
                diplomaticStatuses: [
                    {
                        playerIdFrom: "p0",
                        playerIdTo: "p1",
                        playerFromAlias: "Alpha",
                        playerToAlias: "AllyOne",
                        statusFrom: "allies",
                        statusTo: "allies",
                        actualStatus: "allies",
                    },
                    {
                        playerIdFrom: "p0",
                        playerIdTo: "p2",
                        playerFromAlias: "Alpha",
                        playerToAlias: "Beta",
                        statusFrom: "neutral",
                        statusTo: "neutral",
                        actualStatus: "neutral",
                    },
                ],
                attackList: ["AllyOne@120", "Beta@120"],
                tick: 100,
                onAlert: (a) => alerts.push(a),
            });

            expect(policy.getTier("p1")).toBe("ALLIED");
            expect(policy.getAttackStartTick("p1")).toBeNull();
            expect(
                alerts.some((a) => a.code === "ALLY_IN_ATTACK_IGNORED"),
            ).toBeTrue();

            expect(policy.getTier("p2")).toBe("HOSTILE");
            expect(policy.getAttackStartTick("p2")).toBe(120);
        });

        it("parses (PlayerAlias, tick) tuples and Solaris player mentions safely without @", () => {
            const good = parseNotesDirectives(
                "# === AI ===\nattack: [EnemyNow, (Beta, 120), ('Player, Two', 200), ({{p/p3/Gamma}}, 240)]\n# === END AI ===",
            );
            expect(good.ok).toBeTrue();
            expect(good.directives.attack).toEqual([
                "EnemyNow",
                "Beta@120",
                "Player, Two@200",
                "p3@240",
            ]);

            // Single standalone tuple without outer brackets
            const single = parseNotesDirectives(
                "# === AI ===\nattack: (Beta, 144)\n# === END AI ===",
            );
            expect(single.ok).toBeTrue();
            expect(single.directives.attack).toEqual(["Beta@144"]);

            // Malformed tuples trigger warning and fall back safely
            for (const badLine of [
                "attack: [(Beta)]",
                "attack: [(Beta, abc)]",
                "attack: [(Beta, -5)]",
                "attack: [(Beta, 120]",
            ]) {
                const res = parseNotesDirectives(
                    `# === AI ===\n${badLine}\n# === END AI ===`,
                    good.directives,
                );
                expect(res.ok).toBeFalse();
                expect(res.fallbackUsed).toBeTrue();
                expect(res.directives.attack).toEqual(good.directives.attack);
            }

            // Direct tuple input to buildDiplomaticPolicy (e.g. from CLI --attack)
            const policy = buildDiplomaticPolicy({
                myPlayerId: "p0",
                players: [
                    { _id: "p0", alias: "Alpha" },
                    { _id: "p2", alias: "Beta" },
                    { _id: "p3", alias: "Gamma" },
                ],
                diplomaticStatuses: [],
                attackList: ["(Beta, 120)", "({{p/p3/Gamma}}, 240)"],
                tick: 100,
            });
            expect(policy.getTier("p2")).toBe("HOSTILE");
            expect(policy.getAttackStartTick("p2")).toBe(120);
            expect(policy.getTier("p3")).toBe("HOSTILE");
            expect(policy.getAttackStartTick("p3")).toBe(240);
        });

        it("stages interior ships to the border before attackStartTick without launching, then launches on time for landing >= attackStartTick", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(77);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const p0 = game.galaxy.players[0];
            const p1 = game.galaxy.players[1];

            p0.credits = 500;
            p0.research.hyperspace.level = 1; // hsDist = 2.5 LY
            p0.research.weapons.level = 3;
            game.galaxy.carriers = [];

            const ly = game.constants.distances.lightYear;
            const stars = game.galaxy.stars;
            for (const s of stars) {
                s.ownedByPlayerId = null;
                s.ships = 0;
                s.shipsActual = 0;
                s.location = { x: 9000, y: 9000 };
                s.infrastructure = { economy: 0, industry: 0, science: 0 };
            }

            // Interior (0 LY) -> Border (2.0 LY) -> Beta (3.0 LY):
            // - Interior is 3.0 LY > hsDist (2.5 LY) from Beta, so it is a true interior source.
            // - Border -> Beta is 1.0 LY (10 ticks at standard speed).
            const interior = stars[0];
            const border = stars[1];
            const betaStar = stars[2];

            interior.ownedByPlayerId = p0._id;
            interior.ships = 80;
            interior.shipsActual = 80;
            interior.location = { x: 0, y: 0 };

            border.ownedByPlayerId = p0._id;
            border.ships = 20;
            border.shipsActual = 20;
            border.location = { x: 2.0 * ly, y: 0 };

            betaStar.ownedByPlayerId = p1._id;
            betaStar.ships = 10;
            betaStar.shipsActual = 10;
            betaStar.location = { x: 3.0 * ly, y: 0 };

            const policy = buildDiplomaticPolicy({
                myPlayerId: p0._id.toString(),
                players: game.galaxy.players.map((p) => ({
                    _id: p._id.toString(),
                    alias: p.alias,
                })),
                diplomaticStatuses: [
                    {
                        playerIdFrom: p0._id.toString(),
                        playerIdTo: p1._id.toString(),
                        playerFromAlias: p0.alias,
                        playerToAlias: p1.alias,
                        statusFrom: "neutral",
                        statusTo: "neutral",
                        actualStatus: "neutral",
                    },
                ],
                attackList: [`${p1.alias}@120`],
                tick: 100,
            });

            // Phase 1a (tick 100): Interior stages ships to Border; zero premature attacks.
            game.state.tick = 100;
            await executor.executeTick(
                game,
                p0,
                {
                    attackDesire: stars.map(() => 1.0),
                    attackMargin: 1.5,
                    budgetSplit: [0, 0, 0, 0, 1],
                },
                undefined,
                undefined,
                { diplomacy: policy.toExecutorHooks() },
            );

            const betaId = betaStar._id.toString();
            const borderId = border._id.toString();
            const prematureAttacks1 = game.galaxy.carriers.filter((c) =>
                (c.waypoints ?? []).some(
                    (w) => w.destination.toString() === betaId,
                ),
            );
            expect(prematureAttacks1.length).toBe(0);

            const stagingCarriers = game.galaxy.carriers.filter((c) =>
                (c.waypoints ?? []).some(
                    (w) => w.destination.toString() === borderId,
                ),
            );
            expect(stagingCarriers.length).toBeGreaterThanOrEqual(1);

            const borderDist =
                engine.container.distanceService.getDistanceBetweenLocations(
                    border.location,
                    betaStar.location,
                );
            const borderEta = Math.max(
                1,
                Math.ceil(
                    borderDist / game.settings.specialGalaxy.carrierSpeed,
                ),
            );

            // Phase 1b: 1 tick BEFORE launch window — even with 80 ships on Border,
            // launching now would arrive at tick 119 < 120, so it must stay deferred!
            border.ships = 80;
            border.shipsActual = 80;
            p0.credits = 500;
            game.state.tick = 120 - borderEta - 1;
            await executor.executeTick(
                game,
                p0,
                {
                    attackDesire: stars.map(() => 1.0),
                    attackMargin: 1.5,
                    budgetSplit: [0, 0, 0, 0, 1],
                },
                undefined,
                undefined,
                { diplomacy: policy.toExecutorHooks() },
            );

            const prematureAttacks2 = game.galaxy.carriers.filter((c) =>
                (c.waypoints ?? []).some(
                    (w) => w.destination.toString() === betaId,
                ),
            );
            expect(prematureAttacks2.length).toBe(0);

            // Phase 2: exact launch tick (120 - borderEta) -> arrives at tick 120!
            p0.credits = 500;
            game.state.tick = 120 - borderEta;
            await executor.executeTick(
                game,
                p0,
                {
                    attackDesire: stars.map(() => 1.0),
                    attackMargin: 1.5,
                    budgetSplit: [0, 0, 0, 0, 1],
                },
                undefined,
                undefined,
                { diplomacy: policy.toExecutorHooks() },
            );

            const launchedAttacks = game.galaxy.carriers.filter((c) =>
                (c.waypoints ?? []).some(
                    (w) => w.destination.toString() === betaId,
                ),
            );
            expect(launchedAttacks.length).toBeGreaterThanOrEqual(1);
        });
    });

    describe("Pre-start lobby wait, tick sleep schedule & 401 auto-relogin", () => {
        it("computes next tick timestamp from DB startDate countdown and real-time lastTickDate + speed", () => {
            const now = Date.parse("2026-11-29T00:00:00.000Z");

            // 1. Pre-start countdown (e.g. 4h or arbitrary DB startDate in future)
            const futureStart = "2026-11-29T04:00:00.000Z";
            const preStartNext = computeNextTickDate(
                {
                    tick: 0,
                    startDate: futureStart,
                    lastTickDate: futureStart,
                },
                { gameType: "realTime", speed: 3600 },
                now,
            );
            expect(preStartNext?.toISOString()).toBe(futureStart);

            // 2. Active real-time game: lastTickDate + speed * 1000
            const started = "2026-11-28T20:00:00.000Z";
            const lastTick = "2026-11-28T23:15:00.000Z";
            const activeNext = computeNextTickDate(
                {
                    tick: 4,
                    startDate: started,
                    lastTickDate: lastTick,
                },
                { gameType: "realTime", speed: 3600 },
                now,
            );
            expect(activeNext?.toISOString()).toBe("2026-11-29T00:15:00.000Z");

            // 3. Active turn-based game: returns null so turn-ready advances aren't overslept
            const tbNext = computeNextTickDate(
                {
                    tick: 4,
                    startDate: started,
                    lastTickDate: lastTick,
                },
                { gameType: "turnBased", speed: 3600 },
                now,
            );
            expect(tbNext).toBeNull();
        });

        it("automatically re-authenticates on 401 without deadlocking the request queue", async () => {
            const http = require("http");
            let loginCalls = 0;
            let stateCalls = 0;

            const server = http.createServer((req: any, res: any) => {
                if (req.url === "/api/auth/login" && req.method === "POST") {
                    loginCalls++;
                    res.setHeader(
                        "Set-Cookie",
                        `connect.sid=session_${loginCalls}; Path=/; HttpOnly`,
                    );
                    res.writeHead(200, { "Content-Type": "application/json" });
                    res.end(JSON.stringify({ _id: "u1", username: "Alpha" }));
                    return;
                }
                if (req.url === "/api/game/g1/state" && req.method === "GET") {
                    stateCalls++;
                    const cookie = String(req.headers.cookie ?? "");
                    if (cookie !== "connect.sid=session_2") {
                        res.writeHead(401, {
                            "Content-Type": "application/json",
                        });
                        res.end(JSON.stringify({ errors: ["Unauthorized"] }));
                        return;
                    }
                    res.writeHead(200, { "Content-Type": "application/json" });
                    res.end(JSON.stringify({ state: { tick: 7 } }));
                    return;
                }
                res.writeHead(404);
                res.end();
            });

            await new Promise<void>((resolve) =>
                server.listen(0, "127.0.0.1", resolve),
            );
            const port = (server.address() as any).port;
            let renewed = 0;
            let expired = 0;

            try {
                const client = new SolarisLiveClient({
                    apiUrl: `http://127.0.0.1:${port}`,
                    email: "alpha@test.local",
                    password: "secret",
                    maxRequestsPerSecond: 20,
                });
                client.setCallbacks({
                    onAuthRenewed: () => renewed++,
                    onAuthExpired: () => expired++,
                });

                await client.login(); // gets session_1
                const resp = await client.getState("g1"); // 401 -> re-logins for session_2 -> retries!
                expect(resp.state.tick).toBe(7);
                expect(loginCalls).toBe(2);
                expect(stateCalls).toBe(2);
                expect(renewed).toBe(1);
                expect(expired).toBe(0);
            } finally {
                await new Promise<void>((resolve) => server.close(resolve));
            }
        });

        it("waits politely for lobby fill (state.startDate != null) before calling getGalaxy", async () => {
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "admiral_lobby_wait_"),
            );
            const alerts: LiveAlert[] = [];
            const daemon = new LiveAdmiralDaemon({
                apiUrl: "http://127.0.0.1:9",
                gameId: "g_lobby",
                cookie: "connect.sid=fake",
                mode: "advisor",
                cashReserveCredits: 100,
                neutralBorderPosture: "defend",
                maxRequestsPerSecond: 20,
                carrierGraceTicks: 2,
                allowEmergencyDefenseReserveDip: true,
                tickOffsetMs: 100,
                pollIntervalMs: 250,
                lobbyPollIntervalMs: 250,
                waitForGameStart: true,
                deadlineSafetyMs: 1000,
                statePath: path.join(tmpDir, "state.json"),
                enableSockets: false,
                onAlert: (a) => alerts.push(a),
            });

            try {
                let statePolls = 0;
                let galaxyCalledBeforeStart = false;
                let lobbyFilled = false;

                const { engine } = createShadowEngine();
                engine.seed(5);
                const fullGame = await engine.createGame(
                    engine.loadSettings("standard"),
                );
                const rawGalaxy = JSON.parse(JSON.stringify(fullGame));
                rawGalaxy.galaxy.players[0].hasPerspective = true;
                rawGalaxy.state.tick = 0;
                rawGalaxy.state.startDate = new Date(
                    Date.now() + 4 * 3600_000,
                ).toISOString();

                (daemon.client as any).login = async () => ({
                    _id: "u1",
                    username: "Alpha",
                });
                (daemon.client as any).getMonthlySpecialistBans = async () => ({
                    star: [],
                    carrier: [],
                });
                (daemon.client as any).getState = async () => {
                    statePolls++;
                    if (statePolls < 3) {
                        return {
                            state: {
                                tick: 0,
                                players: 4,
                                startDate: null,
                                paused: true,
                            },
                        };
                    }
                    lobbyFilled = true;
                    return {
                        state: {
                            tick: 0,
                            players: 10,
                            startDate: rawGalaxy.state.startDate,
                            paused: false,
                        },
                    };
                };
                (daemon.client as any).getGalaxy = async () => {
                    if (!lobbyFilled) {
                        galaxyCalledBeforeStart = true;
                    }
                    return rawGalaxy;
                };
                (daemon.python as any).init = async () => {};

                const info = await daemon.initialize();
                expect(statePolls).toBe(3);
                expect(galaxyCalledBeforeStart).toBeFalse();
                expect(
                    alerts.filter((a) => a.code === "WAITING_FOR_PLAYERS")
                        .length,
                ).toBe(1);
                expect(info.tick).toBe(0);
                expect(info.startDate).toBe(rawGalaxy.state.startDate);
            } finally {
                daemon.stop();
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        });

        it("propagates non-auth errors on retried requests after 401 re-login without firing onAuthExpired (#80)", async () => {
            const {
                SolarisLiveClient,
                SolarisHttpError,
            } = require("./solarisClient");
            const origFetch = globalThis.fetch;
            const events: string[] = [];
            let putCalls = 0;

            (globalThis as any).fetch = async (url: string) => {
                if (url.endsWith("/api/auth/login")) {
                    return {
                        ok: true,
                        status: 200,
                        headers: new Headers({
                            "set-cookie": "connect.sid=fresh_cookie; Path=/",
                        }),
                        text: async () => JSON.stringify({ _id: "u1" }),
                    };
                }
                putCalls++;
                if (putCalls === 1) {
                    return {
                        ok: false,
                        status: 401,
                        headers: new Headers(),
                        text: async () => "expired",
                    };
                }
                return {
                    ok: false,
                    status: 400,
                    headers: new Headers(),
                    text: async () => "not enough credits",
                };
            };

            try {
                const client = new SolarisLiveClient({
                    apiUrl: "http://example.test",
                    email: "bot@example.test",
                    password: "secret",
                    maxRequestsPerSecond: 100,
                });
                client.setCallbacks({
                    onAuthRenewed: () => events.push("renewed"),
                    onAuthExpired: () => events.push("expired"),
                });

                let caught: any = null;
                try {
                    await client.getNotes("g1");
                } catch (e) {
                    caught = e;
                }
                expect(caught).toBeInstanceOf(SolarisHttpError);
                expect(caught.status).toBe(400);
                expect(caught.message).toContain("not enough credits");
                expect(events).toEqual(["renewed"]);
            } finally {
                globalThis.fetch = origFetch;
            }
        });

        it("formats SaveWaypoints with per-star tick ETAs in parentheses", () => {
            const multiHop = {
                type: "SaveWaypoints" as const,
                carrierId: "c1",
                carrierName: "Alpha",
                waypoints: [
                    {
                        source: "s0",
                        destination: "s1",
                        action: "nothing" as const,
                        actionShips: 0,
                        delayTicks: 0,
                    },
                    {
                        source: "s1",
                        destination: "s2",
                        action: "drop" as const,
                        actionShips: 1,
                        delayTicks: 0,
                    },
                ],
                destinationNames: ["Vega", "Rigel"],
                destinationEtaTicks: [5, 11],
                looped: false,
            };
            expect(formatLiveAction(multiHop, 42)).toBe(
                "SaveWaypoints 'Alpha' [Vega (5t, t47) -> Rigel (11t, t53)]",
            );
            expect(formatLiveAction(multiHop)).toBe(
                "SaveWaypoints 'Alpha' [Vega (5t) -> Rigel (11t)]",
            );

            const cleared = {
                type: "SaveWaypoints" as const,
                carrierId: "c2",
                carrierName: "Beta",
                waypoints: [],
                destinationNames: [],
                destinationEtaTicks: [],
                looped: false,
                reason: "peace_cancel_orbiting",
            };
            expect(formatLiveAction(cleared, 42)).toBe(
                "SaveWaypoints 'Beta' [CLEAR] (peace_cancel_orbiting)",
            );
        });

        it("supports mode: override (wipes manual & looped carriers and research pins, preserves gift and [H]/MANUAL carriers)", async () => {
            // 1. Notes parser accepts mode: override
            const notes = parseNotesDirectives(
                "# === AI ===\nmode: override\n# === END AI ===",
            );
            expect(notes.ok).toBeTrue();
            expect(notes.directives.mode).toBe("override");

            // 2. Carrier pin override behavior
            const { engine, executor } = createShadowEngine();
            engine.seed(81);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            game.state.tick = 12;
            const me = game.galaxy.players[0];
            const myId = me._id.toString();
            const myStars = game.galaxy.stars.filter(
                (s) => s.ownedByPlayerId?.toString() === myId,
            );
            const s0 = myStars[0];
            const otherStar = game.galaxy.stars.find(
                (s) => s._id.toString() !== s0._id.toString(),
            )!;
            const thirdStar = game.galaxy.stars.find(
                (s) =>
                    s._id.toString() !== s0._id.toString() &&
                    s._id.toString() !== otherStar._id.toString(),
            )!;

            const cManualOrbit = {
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: me._id,
                name: "ManualOrbit",
                orbiting: s0._id,
                ships: 10,
                location: { ...s0.location },
                locationNext: { ...s0.location },
                waypointsLooped: true,
                isGift: false,
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: s0._id,
                        destination: otherStar._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 4,
                    },
                ],
            } as any;
            const cLoopedInFlight = {
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: me._id,
                name: "LoopedInFlight",
                orbiting: null,
                ships: 8,
                location: {
                    x: (s0.location.x + otherStar.location.x) / 2,
                    y: (s0.location.y + otherStar.location.y) / 2,
                },
                locationNext: { ...otherStar.location },
                waypointsLooped: true,
                isGift: false,
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: s0._id,
                        destination: otherStar._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: otherStar._id,
                        destination: thirdStar._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 0,
                    },
                ],
            } as any;
            const cHumanPrefix = {
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: me._id,
                name: "[H] Scout",
                orbiting: s0._id,
                ships: 5,
                location: { ...s0.location },
                locationNext: { ...s0.location },
                waypointsLooped: true,
                isGift: false,
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: s0._id,
                        destination: otherStar._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 2,
                    },
                ],
            } as any;
            const cManualPrefix = {
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: me._id,
                name: "MANUAL Ferry",
                orbiting: s0._id,
                ships: 5,
                location: { ...s0.location },
                locationNext: { ...s0.location },
                waypointsLooped: true,
                isGift: false,
                waypoints: [
                    {
                        _id: new mongoose.Types.ObjectId(),
                        source: s0._id,
                        destination: otherStar._id,
                        action: "nothing",
                        actionShips: 0,
                        delayTicks: 2,
                    },
                ],
            } as any;
            const cGift = {
                _id: new mongoose.Types.ObjectId(),
                ownedByPlayerId: me._id,
                name: "GiftShip",
                orbiting: s0._id,
                ships: 5,
                location: { ...s0.location },
                locationNext: { ...s0.location },
                waypointsLooped: false,
                isGift: true,
                waypoints: [],
            } as any;

            game.galaxy.carriers = [
                cManualOrbit,
                cLoopedInFlight,
                cHumanPrefix,
                cManualPrefix,
                cGift,
            ];

            const human = createEmptyHumanState();
            human.humanPinnedCarriers[cManualOrbit._id.toString()] = {
                carrierId: cManualOrbit._id.toString(),
                reason: "gui_modified",
                pinnedAtTick: 10,
                idleGraceRemaining: 2,
            };
            human.humanResearchPin = {
                tech: "scanning",
                targetLevel: 3,
                pinnedAtTick: 10,
            };

            const overrideIds = new Set<string>();
            const pinned = updateCarrierPins({
                ownCarriers: game.galaxy.carriers,
                human,
                tick: 12,
                lastProcessedTick: 11,
                overrideManual: true,
                outOverrideCarrierIds: overrideIds,
            });

            expect(pinned.has(cHumanPrefix._id.toString())).toBeTrue();
            expect(pinned.has(cManualPrefix._id.toString())).toBeTrue();
            expect(pinned.has(cGift._id.toString())).toBeTrue();
            expect(pinned.has(cManualOrbit._id.toString())).toBeFalse();
            expect(pinned.has(cLoopedInFlight._id.toString())).toBeFalse();

            expect(overrideIds.has(cManualOrbit._id.toString())).toBeTrue();
            expect(overrideIds.has(cLoopedInFlight._id.toString())).toBeTrue();
            expect(overrideIds.has(cHumanPrefix._id.toString())).toBeFalse();
            expect(overrideIds.has(cManualPrefix._id.toString())).toBeFalse();
            expect(overrideIds.has(cGift._id.toString())).toBeFalse();

            // 3. Research pin is cleared in override mode
            const technologies = Object.keys(me.research);
            me.researchingNow = "scanning";
            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: myId,
                players: game.galaxy.players,
                diplomaticStatuses: [],
                tick: 12,
            });
            const maskPlan = computeResearchMasks({
                engine,
                game,
                me,
                technologies,
                diplomacy,
            });
            const resCoord = coordinateResearch({
                engine,
                game,
                me,
                technologies,
                human,
                maskPlan,
                receivedTechs: [],
                policyChoice: "weapons",
                isCycleStart: true,
                overrideManual: true,
            });
            expect(human.humanResearchPin).toBeNull();
            expect(resCoord.humanPinned).toBeFalse();
            expect(resCoord.desiredNow).toBe("weapons");

            // 4. Shadow command recorder wipes manual/looped carriers & keeps [H]/MANUAL intact
            const mem = new SeatMemory(game.galaxy.stars.length);
            mem.update(engine, game, me);
            const view = {
                stars: new Uint8Array(game.galaxy.stars.length).fill(1),
                carriers: new Set(game.galaxy.carriers),
                carrierShips: new Set(game.galaxy.carriers),
            } as any;
            const plan = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem,
                view,
                decision: {
                    attackDesire: new Array(game.galaxy.stars.length).fill(0),
                },
                researchActions: resCoord.actions,
                diplomacy,
                pinnedCarrierIds: pinned,
                overrideCarrierIds: overrideIds,
                cashReserveCredits: 1000,
                scheduledActionCredits: 0,
            });

            // Looped in-flight carrier must emit SaveWaypoints with looped: false and truncated to 1 hop
            const inflightAct = plan.actions.find(
                (a) =>
                    a.type === "SaveWaypoints" &&
                    a.carrierId === cLoopedInFlight._id.toString(),
            ) as any;
            expect(inflightAct).toBeDefined();
            expect(inflightAct.looped).toBeFalse();
            expect(inflightAct.waypoints.length).toBe(1);

            // Orbiting manual looped carrier must emit SaveWaypoints with looped: false
            const orbitAct = plan.actions.find(
                (a) =>
                    a.type === "SaveWaypoints" &&
                    a.carrierId === cManualOrbit._id.toString(),
            ) as any;
            expect(orbitAct).toBeDefined();
            expect(orbitAct.looped).toBeFalse();

            // [H], MANUAL, and Gift carriers must never be touched
            for (const protectedId of [
                cHumanPrefix._id.toString(),
                cManualPrefix._id.toString(),
                cGift._id.toString(),
            ]) {
                expect(
                    plan.actions.some(
                        (a) =>
                            (a.type === "SaveWaypoints" ||
                                a.type === "TransferShips") &&
                            a.carrierId === protectedId,
                    ),
                ).toBeFalse();
            }
        });

        it("supports turn-based turnJumps cycle timing and auto_ready (urgent-guarded in autonomous, fire-and-forget in override)", async () => {
            // 1. Notes parsing for auto_ready
            const parsedTrue = parseNotesDirectives(
                "# === AI ===\nmode: override\nauto_ready: true\n# === END AI ===",
            );
            expect(parsedTrue.ok).toBeTrue();
            expect(parsedTrue.directives.autoReady).toBeTrue();

            const parsedFalse = parseNotesDirectives(
                "# === AI ===\nauto_ready: false\n# === END AI ===",
            );
            expect(parsedFalse.ok).toBeTrue();
            expect(parsedFalse.directives.autoReady).toBeFalse();

            const parsedBad = parseNotesDirectives(
                "# === AI ===\nauto_ready: maybe\n# === END AI ===",
                parsedTrue.directives,
            );
            expect(parsedBad.ok).toBeFalse();
            expect(parsedBad.fallbackUsed).toBeTrue();
            expect(parsedBad.directives.autoReady).toBeTrue();

            // 2. Turn-based turnJumps=6 pre-payout Economy on tick 18 (prodTicks=20)
            const { engine, executor } = createShadowEngine();
            engine.seed(82);
            const settings = engine.loadSettings("standard");
            settings.gameTime.gameType = "turnBased";
            settings.gameTime.turnJumps = 6;
            const game = await engine.createGame(settings);
            const me = game.galaxy.players[0];
            const myId = me._id.toString();
            me.credits = 600;
            game.state.tick = 18; // prodTicks=20 -> ticksToPayout=2 <= turnJumps=6!
            const mem = new SeatMemory(game.galaxy.stars.length);
            mem.update(engine, game, me);
            const view = {
                stars: new Uint8Array(game.galaxy.stars.length).fill(1),
                carriers: new Set(game.galaxy.carriers),
                carrierShips: new Set(game.galaxy.carriers),
            } as any;
            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: myId,
                players: game.galaxy.players,
                diplomaticStatuses: [],
                tick: 18,
            });
            const planPrePayout = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem,
                view,
                decision: {
                    budgetSplit: [0.3, 0.2, 0.5, 0.0, 0.0],
                    attackDesire: new Array(game.galaxy.stars.length).fill(0),
                },
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });
            expect(
                planPrePayout.actions.some(
                    (a) =>
                        a.type === "UpgradeStar" &&
                        a.infrastructure === "economy",
                ),
            ).toBeTrue();

            // 3. Daemon auto_ready: skipped on urgent alert in autonomous, fired in override
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "admiral_autoready_"),
            );
            try {
                const game2 = await engine.createGame(settings);
                game2.state.tick = 18;
                game2.state.startDate = new Date(Date.now() - 60_000);
                const p0 = game2.galaxy.players[0];
                const p1 = game2.galaxy.players[1];
                p0.ready = false;
                const uid = new mongoose.Types.ObjectId();
                engine.setExternallyControlled(game2, p0._id, uid);
                // Put an in-flight carrier heading toward neutral/protected p1 to trigger UNRECALLABLE_FLEET (urgent)
                const p0Star = game2.galaxy.stars.find(
                    (s) => s.ownedByPlayerId?.toString() === p0._id.toString(),
                )!;
                const p1Star = game2.galaxy.stars.find(
                    (s) => s.ownedByPlayerId?.toString() === p1._id.toString(),
                )!;
                game2.galaxy.carriers.push({
                    _id: new mongoose.Types.ObjectId(),
                    ownedByPlayerId: p0._id,
                    name: "UrgentInflight",
                    orbiting: null,
                    ships: 10,
                    location: {
                        x: (p0Star.location.x + p1Star.location.x) / 2,
                        y: (p0Star.location.y + p1Star.location.y) / 2,
                    },
                    locationNext: { ...p1Star.location },
                    waypointsLooped: false,
                    isGift: false,
                    waypoints: [
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: p0Star._id,
                            destination: p1Star._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                    ],
                } as any);
                const liveGalaxy = await engine.viewAs(game2, uid);

                const makeDaemonWithMocks = (
                    mode: "autonomous" | "override" | "advisor",
                    stateFile: string,
                ) => {
                    const readyCalls: string[] = [];
                    const daemon = new LiveAdmiralDaemon({
                        apiUrl: "http://example.test",
                        gameId: "g_tb",
                        mode,
                        autoReady: true,
                        cashReserveCredits: 100,
                        neutralBorderPosture: "defend",
                        maxRequestsPerSecond: 100,
                        carrierGraceTicks: 2,
                        allowEmergencyDefenseReserveDip: true,
                        tickOffsetMs: 0,
                        pollIntervalMs: 1000,
                        deadlineSafetyMs: 0,
                        statePath: stateFile,
                        enableSockets: false,
                    });
                    const d = daemon as any;
                    d.myPlayerId = p0._id.toString();
                    d.seatMemory = new SeatMemory(
                        liveGalaxy.galaxy.stars.length,
                    );
                    d.pythonInitialized = true;
                    d.persisted = d.store.load("g_tb", p0._id.toString());
                    d.client = {
                        getGalaxy: async () => structuredClone(liveGalaxy),
                        getDiplomacy: async () => [],
                        getEvents: async () => ({ count: 0, events: [] }),
                        getNotes: async () => ({ notes: "" }),
                        updateResearchNow: async () => ({}),
                        updateResearchQueue: async () => ({}),
                        upgradeStar: async () => ({}),
                        buildWarpGate: async () => ({}),
                        buildCarrier: async () => ({
                            carrier: {
                                _id: new mongoose.Types.ObjectId().toString(),
                            },
                            starShips: 0,
                        }),
                        transferShips: async () => ({}),
                        hireStarSpecialist: async () => ({}),
                        hireCarrierSpecialist: async () => ({}),
                        saveWaypoints: async () => ({}),
                        readyTurn: async (gid: string) => {
                            readyCalls.push(gid);
                            return {};
                        },
                    };
                    d.python = {
                        decide: async () => ({
                            decision: {
                                attackDesire: new Array(
                                    liveGalaxy.galaxy.stars.length,
                                ).fill(0),
                            },
                            resLogits: new Array(9).fill(0),
                            trackerState: null,
                        }),
                    };
                    return { daemon, readyCalls };
                };

                // Autonomous + urgent alert -> skips readyTurn and emits AUTO_READY_SKIPPED
                const autoRun = makeDaemonWithMocks(
                    "autonomous",
                    path.join(tmpDir, "auto.json"),
                );
                const autoRep = await autoRun.daemon.runOnce("tick");
                expect(autoRep.autoReadied).toBeFalse();
                expect(autoRun.readyCalls.length).toBe(0);
                expect(
                    autoRep.alerts.some((a) => a.code === "AUTO_READY_SKIPPED"),
                ).toBeTrue();

                // Override + urgent alert -> fires readyTurn anyway (fire-and-forget)
                const ovRun = makeDaemonWithMocks(
                    "override",
                    path.join(tmpDir, "override.json"),
                );
                const ovRep = await ovRun.daemon.runOnce("tick");
                expect(ovRep.autoReadied).toBeTrue();
                expect(ovRun.readyCalls).toEqual(["g_tb"]);

                // Advisor -> never fires readyTurn
                const advRun = makeDaemonWithMocks(
                    "advisor",
                    path.join(tmpDir, "advisor.json"),
                );
                const advRep = await advRun.daemon.runOnce("tick");
                expect(advRep.autoReadied).toBeFalse();
                expect(advRun.readyCalls.length).toBe(0);
            } finally {
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        });
    });

    describe("Issue #93: Hopeful ally ceasefire and truce Notes directive", () => {
        it("treats hopeful ally (statusTo='allies', actualStatus='enemies') as PROTECTED and cancels staged attacks", () => {
            const alerts: LiveAlert[] = [];
            const players = [
                { _id: "p0", alias: "Alpha" },
                { _id: "p1", alias: "HopefulBuddy" },
            ];
            const statuses: any[] = [
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p1",
                    playerFromAlias: "Alpha",
                    playerToAlias: "HopefulBuddy",
                    statusFrom: "enemies",
                    statusTo: "allies",
                    actualStatus: "enemies",
                },
            ];

            const policy = buildDiplomaticPolicy({
                myPlayerId: "p0",
                players,
                diplomaticStatuses: statuses,
                attackList: ["HopefulBuddy"],
                tick: 40,
                onAlert: (a) => alerts.push(a),
            });

            expect(policy.getTier("p1")).toBe("PROTECTED");
            expect(policy.isProtected("p1")).toBeTrue();
            expect(policy.isHostile("p1")).toBeFalse();
            expect(
                alerts.some((a) => a.code === "ALLY_IN_ATTACK_IGNORED"),
            ).toBeTrue();

            const game = {
                galaxy: {
                    stars: [
                        { _id: "s0", name: "Home", ownedByPlayerId: "p0" },
                        { _id: "s1", name: "BuddyStar", ownedByPlayerId: "p1" },
                    ],
                    carriers: [
                        {
                            _id: "c1",
                            name: "Staged",
                            ownedByPlayerId: "p0",
                            orbiting: "s0",
                            ships: 40,
                            isGift: false,
                            waypointsLooped: false,
                            waypoints: [
                                {
                                    source: "s0",
                                    destination: "s1",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 2,
                                },
                            ],
                        },
                    ],
                },
            };
            const cancelActions = buildPeaceCancellationActions({
                game,
                policy,
                tick: 40,
                mutateShadow: true,
            });
            expect(cancelActions.length).toBe(1);
            expect(cancelActions[0].type).toBe("SaveWaypoints");
            if (cancelActions[0].type === "SaveWaypoints") {
                expect(cancelActions[0].waypoints.length).toBe(0);
            }
        });

        it("parses Notes truce: directive (indefinite and timed) and suspends war attacks until expiry", () => {
            const parsed = parseNotesDirectives(
                [
                    "# === AI ===",
                    "mode: autonomous",
                    "truce: [IndefFoe, (TimedFoe, 120), LegacyFoe@80]",
                    "# === END AI ===",
                ].join("\n"),
            );
            expect(parsed.ok).toBeTrue();
            expect(parsed.directives.truce).toEqual([
                "IndefFoe",
                "TimedFoe@120",
                "LegacyFoe@80",
            ]);

            const players = [
                { _id: "p0", alias: "Alpha" },
                { _id: "p1", alias: "IndefFoe" },
                { _id: "p2", alias: "TimedFoe" },
            ];
            const warStatuses: any[] = [
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p1",
                    statusFrom: "enemies",
                    statusTo: "enemies",
                    actualStatus: "enemies",
                },
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p2",
                    statusFrom: "enemies",
                    statusTo: "enemies",
                    actualStatus: "enemies",
                },
            ];

            // Tick 100: both truces active -> PROTECTED
            const policyBefore = buildDiplomaticPolicy({
                myPlayerId: "p0",
                players,
                diplomaticStatuses: warStatuses,
                truceList: parsed.directives.truce,
                tick: 100,
            });
            expect(policyBefore.getTier("p1")).toBe("PROTECTED");
            expect(policyBefore.getTier("p2")).toBe("PROTECTED");
            expect(
                policyBefore.entriesByPlayerId.get("p2")?.truceUntilTick,
            ).toBe(120);

            // Tick 120: TimedFoe truce expired -> HOSTILE; IndefFoe still PROTECTED
            const policyAtExpiry = buildDiplomaticPolicy({
                myPlayerId: "p0",
                players,
                diplomaticStatuses: warStatuses,
                truceList: parsed.directives.truce,
                tick: 120,
            });
            expect(policyAtExpiry.getTier("p1")).toBe("PROTECTED");
            expect(policyAtExpiry.getTier("p2")).toBe("HOSTILE");

            // Invalid truce syntax surfaces warning and triggers fallback
            const bad = parseNotesDirectives(
                [
                    "# === AI ===",
                    "truce: [(BadFoe, notanumber)]",
                    "# === END AI ===",
                ].join("\n"),
                parsed.directives,
            );
            expect(bad.ok).toBeFalse();
            expect(bad.fallbackUsed).toBeTrue();
            expect(bad.directives.truce).toEqual(parsed.directives.truce);
        });
    });

    describe("Issue #96: Reclaiming idle carriers parked at allied stars", () => {
        const makeAlliedParkedSetup = async (opts?: {
            allyUnderAttack?: boolean;
            isGift?: boolean;
        }) => {
            const { engine, executor } = createShadowEngine();
            engine.seed(9601);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const p0 = game.galaxy.players[0];
            const p1 = game.galaxy.players[1];
            const p2 = game.galaxy.players[2];
            p0.research.hyperspace.level = 10;
            p0.research.scanning.level = 10;
            p0.credits = 500;
            p0.diplomacy = [{ playerId: p1._id, status: "allies" } as any];
            p1.diplomacy = [{ playerId: p0._id, status: "allies" } as any];

            const speed = game.settings.specialGalaxy.carrierSpeed as number;
            const s0 = game.galaxy.stars[0];
            const s1 = game.galaxy.stars[1];
            const s2 = game.galaxy.stars[2];
            s0.ownedByPlayerId = p0._id;
            s0.location = { x: 0, y: 0 };
            s0.ships = 10;
            s0.shipsActual = 10;
            s1.ownedByPlayerId = p1._id;
            s1.location = { x: speed * 2, y: 0 };
            s1.ships = 20;
            s1.shipsActual = 20;
            s2.ownedByPlayerId = p2._id;
            s2.location = { x: speed * 5, y: 0 };
            s2.ships = 10;
            s2.shipsActual = 10;

            for (let i = 3; i < game.galaxy.stars.length; i++) {
                game.galaxy.stars[i].ownedByPlayerId = null;
                game.galaxy.stars[i].ships = 0;
                game.galaxy.stars[i].shipsActual = 0;
                game.galaxy.stars[i].location = {
                    x: 10000 + i * 50,
                    y: 10000,
                };
            }

            const strandedId = new mongoose.Types.ObjectId();
            game.galaxy.carriers = [
                {
                    _id: strandedId,
                    ownedByPlayerId: p0._id,
                    orbiting: s1._id,
                    location: { ...s1.location },
                    name: "Stranded I",
                    ships: 30,
                    waypoints: [],
                    waypointsLooped: false,
                    isGift: Boolean(opts?.isGift),
                    isScuttled: false,
                    specialistId: null,
                    specialistExpireTick: null,
                    specialist: null,
                } as any,
            ];

            if (opts?.allyUnderAttack) {
                game.galaxy.carriers.push({
                    _id: new mongoose.Types.ObjectId(),
                    ownedByPlayerId: p2._id,
                    orbiting: null,
                    location: { x: speed * 3.5, y: 0 },
                    name: "Enemy Raider",
                    ships: 40,
                    waypoints: [
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: s2._id,
                            destination: s1._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                    ],
                    waypointsLooped: false,
                    isGift: false,
                    isScuttled: false,
                    specialistId: null,
                    specialistExpireTick: null,
                    specialist: null,
                } as any);
            }

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: p0._id.toString(),
                players: game.galaxy.players,
                tick: game.state.tick,
            });
            const seatMemory = new SeatMemory(game.galaxy.stars.length);
            seatMemory.update(engine, game, p0);
            const view = seatMemory.view!;
            const garrison = new Array(game.galaxy.stars.length).fill(0);
            garrison[0] = 40;
            const decision = {
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                garrisonTarget: garrison,
                autoCarrierSpecialist: false,
            };
            return {
                engine,
                executor,
                game,
                p0,
                s0,
                s1,
                strandedId: strandedId.toString(),
                diplomacy,
                seatMemory,
                view,
                decision,
            };
        };

        it("emits SaveWaypoints to reclaim an unpinned idle carrier parked at a peaceful allied star", async () => {
            const setup = await makeAlliedParkedSetup();
            const out = await recordShadowTickActions({
                engine: setup.engine,
                executor: setup.executor,
                shadowGame: setup.game,
                mySeatIndex: 0,
                seatMemory: setup.seatMemory,
                view: setup.view,
                decision: setup.decision,
                researchActions: [],
                diplomacy: setup.diplomacy,
                pinnedCarrierIds: new Set(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });

            const wpAct = out.actions.find(
                (a) =>
                    a.type === "SaveWaypoints" &&
                    a.carrierId === setup.strandedId,
            );
            expect(wpAct).toBeDefined();
            if (wpAct && wpAct.type === "SaveWaypoints") {
                expect(wpAct.waypoints.length).toBe(1);
                expect(wpAct.waypoints[0].source).toBe(setup.s1._id.toString());
                expect(wpAct.waypoints[0].destination).toBe(
                    setup.s0._id.toString(),
                );
                expect(wpAct.waypoints[0].action).toBe("dropAll");
            }
        });

        it("does NOT reclaim a carrier parked at an allied star while human-pinned, gifted, or defending against an incoming attack", async () => {
            // 1. Pinned by human -> untouched
            const pinnedSetup = await makeAlliedParkedSetup();
            const pinnedOut = await recordShadowTickActions({
                engine: pinnedSetup.engine,
                executor: pinnedSetup.executor,
                shadowGame: pinnedSetup.game,
                mySeatIndex: 0,
                seatMemory: pinnedSetup.seatMemory,
                view: pinnedSetup.view,
                decision: pinnedSetup.decision,
                researchActions: [],
                diplomacy: pinnedSetup.diplomacy,
                pinnedCarrierIds: new Set([pinnedSetup.strandedId]),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });
            expect(
                pinnedOut.actions.some(
                    (a) =>
                        a.type === "SaveWaypoints" &&
                        a.carrierId === pinnedSetup.strandedId,
                ),
            ).toBeFalse();

            // 2. Allied star actively under enemy attack -> stay and defend
            const defendSetup = await makeAlliedParkedSetup({
                allyUnderAttack: true,
            });
            const defendOut = await recordShadowTickActions({
                engine: defendSetup.engine,
                executor: defendSetup.executor,
                shadowGame: defendSetup.game,
                mySeatIndex: 0,
                seatMemory: defendSetup.seatMemory,
                view: defendSetup.view,
                decision: defendSetup.decision,
                researchActions: [],
                diplomacy: defendSetup.diplomacy,
                pinnedCarrierIds: new Set(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });
            expect(
                defendOut.actions.some(
                    (a) =>
                        a.type === "SaveWaypoints" &&
                        a.carrierId === defendSetup.strandedId,
                ),
            ).toBeFalse();

            // 3. Gift carrier -> untouched
            const giftSetup = await makeAlliedParkedSetup({ isGift: true });
            const giftOut = await recordShadowTickActions({
                engine: giftSetup.engine,
                executor: giftSetup.executor,
                shadowGame: giftSetup.game,
                mySeatIndex: 0,
                seatMemory: giftSetup.seatMemory,
                view: giftSetup.view,
                decision: giftSetup.decision,
                researchActions: [],
                diplomacy: giftSetup.diplomacy,
                pinnedCarrierIds: new Set(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });
            expect(
                giftOut.actions.some(
                    (a) =>
                        a.type === "SaveWaypoints" &&
                        a.carrierId === giftSetup.strandedId,
                ),
            ).toBeFalse();
        });
    });

    describe("Allied-star transit routing in live diplomacy", () => {
        it("enables allowAlliedStarTransit and preserves multi-hop allied transit while still cancelling terminal allied attacks and protected hops", () => {
            const alerts: LiveAlert[] = [];
            const players = [
                { _id: "p0", alias: "Alpha" },
                { _id: "p1", alias: "FormalAlly" },
                { _id: "p2", alias: "NeutralFoe" },
            ];
            const statuses: any[] = [
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p1",
                    statusFrom: "allies",
                    statusTo: "allies",
                    actualStatus: "allies",
                },
                {
                    playerIdFrom: "p0",
                    playerIdTo: "p2",
                    statusFrom: "neutral",
                    statusTo: "neutral",
                    actualStatus: "neutral",
                },
            ];
            const policy = buildDiplomaticPolicy({
                myPlayerId: "p0",
                players,
                diplomaticStatuses: statuses,
                tick: 25,
            });
            expect(policy.toExecutorHooks().allowAlliedStarTransit).toBeTrue();

            const game = {
                galaxy: {
                    stars: [
                        { _id: "s0", name: "OwnOrigin", ownedByPlayerId: "p0" },
                        { _id: "s1", name: "Ally1", ownedByPlayerId: "p1" },
                        { _id: "s2", name: "Ally2", ownedByPlayerId: "p1" },
                        { _id: "s3", name: "OwnDest", ownedByPlayerId: "p0" },
                        { _id: "s4", name: "NeutStar", ownedByPlayerId: "p2" },
                    ],
                    carriers: [
                        // 1. Orbiting allied transit to own star -> ALLOWED
                        {
                            _id: "c_transit_orbit",
                            name: "TransitOrbit",
                            ownedByPlayerId: "p0",
                            orbiting: "s0",
                            ships: 40,
                            isGift: false,
                            waypointsLooped: false,
                            waypoints: [
                                {
                                    source: "s0",
                                    destination: "s1",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 0,
                                },
                                {
                                    source: "s1",
                                    destination: "s2",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 0,
                                },
                                {
                                    source: "s2",
                                    destination: "s3",
                                    action: "dropAll",
                                    actionShips: 0,
                                    delayTicks: 0,
                                },
                            ],
                        },
                        // 2. Mid-flight allied transit to own star -> ALLOWED (no UNRECALLABLE_FLEET)
                        {
                            _id: "c_transit_flight",
                            name: "TransitFlight",
                            ownedByPlayerId: "p0",
                            orbiting: null,
                            ships: 40,
                            isGift: false,
                            waypointsLooped: false,
                            waypoints: [
                                {
                                    source: "s0",
                                    destination: "s1",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 0,
                                },
                                {
                                    source: "s1",
                                    destination: "s3",
                                    action: "dropAll",
                                    actionShips: 0,
                                    delayTicks: 0,
                                },
                            ],
                        },
                        // 3. Orbiting attack terminating at allied star -> STILL CANCELLED
                        {
                            _id: "c_ally_terminal",
                            name: "AllyAttack",
                            ownedByPlayerId: "p0",
                            orbiting: "s0",
                            ships: 40,
                            isGift: false,
                            waypointsLooped: false,
                            waypoints: [
                                {
                                    source: "s0",
                                    destination: "s1",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 1,
                                },
                            ],
                        },
                        // 4. Orbiting route through ally into PROTECTED star -> STILL CANCELLED
                        {
                            _id: "c_prot_terminal",
                            name: "ProtAttack",
                            ownedByPlayerId: "p0",
                            orbiting: "s0",
                            ships: 40,
                            isGift: false,
                            waypointsLooped: false,
                            waypoints: [
                                {
                                    source: "s0",
                                    destination: "s1",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 0,
                                },
                                {
                                    source: "s1",
                                    destination: "s4",
                                    action: "nothing",
                                    actionShips: 0,
                                    delayTicks: 0,
                                },
                            ],
                        },
                    ],
                },
            };

            const actions = buildPeaceCancellationActions({
                game,
                policy,
                tick: 25,
                onAlert: (a) => alerts.push(a),
                mutateShadow: true,
            });

            const cancelledIds = actions
                .filter((a) => a.type === "SaveWaypoints")
                .map((a) => (a as any).carrierId)
                .sort();
            expect(cancelledIds).toEqual([
                "c_ally_terminal",
                "c_prot_terminal",
            ]);
            expect(
                alerts.some((a) => a.code === "UNRECALLABLE_FLEET"),
            ).toBeFalse();
        });
    });

    describe("TacticalExecutorConfig (--executor-config) loading & hot-reload", () => {
        it("parses flat JSON, wrapped { config } JSON, reports unknown keys, and rejects invalid shapes", () => {
            const flat = parseExecutorConfigJson(
                JSON.stringify({
                    frontierNearMult: 2.15,
                    borderGuardCap: 18,
                }),
            );
            expect(flat.config).toEqual({
                frontierNearMult: 2.15,
                borderGuardCap: 18,
            });
            expect(flat.unknownKeys).toEqual([]);

            const wrapped = parseExecutorConfigJson(
                JSON.stringify({
                    meta: { trial: 42 },
                    config: {
                        frontierNearMult: 2.6,
                        bogusParam: 99,
                    },
                }),
            );
            expect(wrapped.config).toEqual({
                frontierNearMult: 2.6,
                bogusParam: 99,
            } as any);
            expect(wrapped.unknownKeys).toEqual(["bogusParam"]);

            expect(() => parseExecutorConfigJson("[1, 2, 3]")).toThrowError(
                /plain JSON object/,
            );
            expect(() => parseExecutorConfigJson('"hello"')).toThrowError(
                /plain JSON object/,
            );
            expect(() => parseExecutorConfigJson("{not-json")).toThrow();
        });

        it("hot-reloads file changes on mtimeMs, falls back safely on malformed edits, and merges inline overrides", () => {
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "solaris-live-exec-cfg-"),
            );
            const cfgFile = path.join(tmpDir, "best_config.json");
            const stateFile = path.join(tmpDir, "state.sqlite");
            const alerts: LiveAlert[] = [];

            try {
                // Missing file throws in strict mode (startup)
                const missingDaemon = new LiveAdmiralDaemon({
                    apiUrl: "http://example.test",
                    gameId: "g_exec_missing",
                    mode: "advisor",
                    autoReady: false,
                    cashReserveCredits: 100,
                    neutralBorderPosture: "defend",
                    maxRequestsPerSecond: 100,
                    carrierGraceTicks: 2,
                    allowEmergencyDefenseReserveDip: true,
                    tickOffsetMs: 0,
                    pollIntervalMs: 1000,
                    deadlineSafetyMs: 0,
                    statePath: stateFile,
                    enableSockets: false,
                    executorConfigPath: cfgFile,
                });
                expect(() =>
                    missingDaemon.resolveExecutorConfig(0, { strict: true }),
                ).toThrow();

                // Initial valid file + inline override
                fs.writeFileSync(
                    cfgFile,
                    JSON.stringify({
                        frontierNearMult: 2.1,
                        borderGuardCap: 15,
                    }),
                    "utf8",
                );
                const t1 = new Date(Date.now() - 10_000);
                fs.utimesSync(cfgFile, t1, t1);

                const daemon = new LiveAdmiralDaemon({
                    apiUrl: "http://example.test",
                    gameId: "g_exec_hot",
                    mode: "advisor",
                    autoReady: false,
                    cashReserveCredits: 100,
                    neutralBorderPosture: "defend",
                    maxRequestsPerSecond: 100,
                    carrierGraceTicks: 2,
                    allowEmergencyDefenseReserveDip: true,
                    tickOffsetMs: 0,
                    pollIntervalMs: 1000,
                    deadlineSafetyMs: 0,
                    statePath: stateFile,
                    enableSockets: false,
                    executorConfigPath: cfgFile,
                    executorConfig: {
                        borderGuardCap: 30,
                    },
                    onAlert: (a) => alerts.push(a),
                });

                const initial = daemon.resolveExecutorConfig(1, {
                    strict: true,
                });
                expect(initial).toEqual({
                    frontierNearMult: 2.1,
                    borderGuardCap: 30,
                });
                expect(
                    alerts.some((a) => a.code === "EXECUTOR_CONFIG_RELOADED"),
                ).toBeFalse();

                // Update file with a newer mtime -> hot-reloads and emits EXECUTOR_CONFIG_RELOADED
                fs.writeFileSync(
                    cfgFile,
                    JSON.stringify({
                        frontierNearMult: 2.75,
                        borderGuardCap: 12,
                    }),
                    "utf8",
                );
                const t2 = new Date(Date.now() - 5_000);
                fs.utimesSync(cfgFile, t2, t2);

                const reloaded = daemon.resolveExecutorConfig(2);
                expect(reloaded).toEqual({
                    frontierNearMult: 2.75,
                    borderGuardCap: 30,
                });
                expect(
                    alerts.some((a) => a.code === "EXECUTOR_CONFIG_RELOADED"),
                ).toBeTrue();

                // Corrupt mid-edit file -> keeps previous valid config & emits EXECUTOR_CONFIG_WARNING
                fs.writeFileSync(cfgFile, "{ invalid json", "utf8");
                const t3 = new Date(Date.now());
                fs.utimesSync(cfgFile, t3, t3);

                const fallback = daemon.resolveExecutorConfig(3);
                expect(fallback).toEqual({
                    frontierNearMult: 2.75,
                    borderGuardCap: 30,
                });
                expect(
                    alerts.some((a) => a.code === "EXECUTOR_CONFIG_WARNING"),
                ).toBeTrue();
            } finally {
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        });

        it("forwards executorConfig through recordShadowTickActions into TacticalExecutor.executeTick", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(77);
            const shadowGame = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const me = shadowGame.galaxy.players[0];
            const mem = new SeatMemory(shadowGame.galaxy.stars.length);
            mem.update(engine, shadowGame, me);

            const capturedOptions: any[] = [];
            const origExecuteTick = executor.executeTick.bind(executor);
            spyOn(executor, "executeTick").and.callFake(
                (
                    g: any,
                    p: any,
                    dec: any,
                    believedInd: any,
                    viewStars: any,
                    opts?: any,
                ) => {
                    capturedOptions.push(opts);
                    return origExecuteTick(
                        g,
                        p,
                        dec,
                        believedInd,
                        viewStars,
                        opts,
                    );
                },
            );

            const customExecCfg = {
                frontierNearMult: 2.85,
                borderGuardCap: 14,
            };

            await recordShadowTickActions({
                engine,
                executor,
                shadowGame,
                mySeatIndex: 0,
                seatMemory: mem,
                view: mem.view!,
                decision: {
                    budgetSplit: [0.4, 0.3, 0.15, 0.1, 0.05],
                    attackDesire: new Array(shadowGame.galaxy.stars.length).fill(
                        0,
                    ),
                    attackMargin: 1.3,
                    autoCarrierSpecialist: false,
                },
                researchActions: [],
                diplomacy: buildDiplomaticPolicy({
                    myPlayerId: me._id.toString(),
                    players: shadowGame.galaxy.players.map((p: any) => ({
                        _id: p._id.toString(),
                        alias: p.alias,
                    })),
                    diplomaticStatuses: [],
                    neutralBorderPosture: "defend",
                    tick: 1,
                }),
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 100,
                scheduledActionCredits: 0,
                executorConfig: customExecCfg,
            });

            expect(capturedOptions.length).toBe(1);
            expect(capturedOptions[0]?.executorConfig).toEqual(customExecCfg);
        });
    });

    describe("Debug Trace Logging, Nebula Cluster Reserves & Belief Map Renderer", () => {
        it("records VISIBLE_NO_SHIPS Nebula cluster neighbors in offenseTrace and renders standalone belief map HTML", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(889);
            const shadowGame = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const me = shadowGame.galaxy.players[0];
            const enemy = shadowGame.galaxy.players[1];
            me.research.hyperspace.level = 12;
            me.research.scanning.level = 12;
            me.research.weapons.level = 4;
            enemy.research.hyperspace.level = 12;
            enemy.research.weapons.level = 4;
            const speed = Number(
                shadowGame.settings.specialGalaxy.carrierSpeed ?? 0.025,
            );

            // Set up a tight 3-Nebula enemy cluster 12 ticks from our staging star.
            const ownStar = shadowGame.galaxy.stars.find(
                (s) => s.ownedByPlayerId?.toString() === me._id.toString(),
            )!;
            const enemyStars = shadowGame.galaxy.stars
                .filter(
                    (s) =>
                        s.ownedByPlayerId?.toString() === enemy._id.toString(),
                )
                .slice(0, 3);
            expect(enemyStars.length).toBe(3);

            ownStar.location = { x: 0, y: 0 };
            ownStar.ships = 55;
            ownStar.shipsActual = 55;
            enemyStars[0].name = "NebClusterAlpha";
            enemyStars[0].location = { x: speed * 12, y: 0 };
            enemyStars[1].name = "NebClusterBeta";
            enemyStars[1].location = { x: speed * 15, y: speed * 1.2 };
            enemyStars[2].name = "NebClusterGamma";
            enemyStars[2].location = { x: speed * 15, y: -speed * 1.2 };
            for (const ns of enemyStars) {
                ns.isNebula = true;
                ns.ships = null;
                ns.shipsActual = null as any;
                ns.infrastructure = { economy: 5, industry: 2, science: 0 };
            }

            const S = shadowGame.galaxy.stars.length;
            const idxOf = (st: any) => shadowGame.galaxy.stars.indexOf(st);
            const i0 = idxOf(enemyStars[0]);
            const i1 = idxOf(enemyStars[1]);
            const i2 = idxOf(enemyStars[2]);

            const mem = new SeatMemory(S);
            const viewStars = new Uint8Array(S).fill(HIDDEN);
            for (let i = 0; i < S; i++) {
                if (
                    shadowGame.galaxy.stars[i].ownedByPlayerId?.toString() ===
                    me._id.toString()
                ) {
                    viewStars[i] = VISIBLE;
                }
            }
            viewStars[i0] = VISIBLE_NO_SHIPS;
            viewStars[i1] = VISIBLE_NO_SHIPS;
            viewStars[i2] = VISIBLE_NO_SHIPS;
            mem.view = {
                stars: viewStars,
                carriers: new Set(),
                carrierShips: new Set(),
            };

            const desire = new Array(S).fill(0);
            desire[i0] = 10.0;
            const belShips: (number | null)[] = new Array(S).fill(null);
            belShips[i0] = 30;
            belShips[i1] = 30;
            belShips[i2] = 30;

            const recorded = await recordShadowTickActions({
                engine,
                executor,
                shadowGame,
                mySeatIndex: 0,
                seatMemory: mem,
                view: mem.view,
                decision: {
                    budgetSplit: [0.4, 0.3, 0.15, 0.1, 0.05],
                    attackDesire: desire,
                    garrisonTarget: new Array(S).fill(0),
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                    beliefs: { ships: belShips },
                },
                researchActions: [],
                diplomacy: buildDiplomaticPolicy({
                    myPlayerId: me._id.toString(),
                    players: shadowGame.galaxy.players.map((p: any) => ({
                        _id: p._id.toString(),
                        alias: p.alias,
                    })),
                    diplomaticStatuses: [
                        {
                            playerIdFrom: me._id.toString(),
                            playerIdTo: enemy._id.toString(),
                            playerFromAlias: me.alias,
                            playerToAlias: enemy.alias,
                            statusFrom: "enemies",
                            statusTo: "enemies",
                            actualStatus: "enemies",
                        },
                    ],
                    neutralBorderPosture: "defend",
                    tick: 1,
                }),
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 100,
                scheduledActionCredits: 0,
                collectOffenseTrace: true,
            });

            const nebEntry = recorded.offenseTrace.find(
                (e) => e.starIndex === i0,
            );
            expect(nebEntry).toBeDefined();
            expect(nebEntry!.isNebula).toBeTrue();
            expect(nebEntry!.extraEnemyReserves).toBeGreaterThan(0);
            const nebReserveNames = nebEntry!.reserveBreakdown
                .filter((r) => r.isNebula)
                .map((r) => r.starName);
            expect(nebReserveNames).toContain("NebClusterBeta");
            expect(nebReserveNames).toContain("NebClusterGamma");

            // Round-trip through JSONL parser and HTML renderer
            const traceRecord = {
                version: 1 as const,
                timestamp: new Date().toISOString(),
                gameId: "test-game",
                tick: shadowGame.state.tick,
                mode: "advisor" as const,
                trigger: "test",
                mySeatIndex: 0,
                myPlayerId: me._id.toString(),
                carrierSpeed: speed,
                hyperspaceDistance: speed * 12,
                scanningDistance: speed * 12,
                attackMargin: 1.35,
                players: shadowGame.galaxy.players.map((p: any, idx: number) => ({
                    seatIndex: idx,
                    playerId: p._id.toString(),
                    alias: p.alias || `Seat ${idx}`,
                    colour: "#38bdf8",
                    isMe: idx === 0,
                    tier: idx === 0 ? ("SELF" as const) : ("HOSTILE" as const),
                    defeated: false,
                    publicStars: 3,
                    publicShips: 90,
                    publicCarriers: 2,
                    publicEconomy: 15,
                    publicIndustry: 6,
                    publicScience: 0,
                    visibleShips: 0,
                    unseenShips: 90,
                    hiddenStarCount: 3,
                    nebulaStarCount: 3,
                    weapons: 4,
                    hyperspace: 12,
                    scanning: 12,
                    manufacturing: 1,
                })),
                stars: shadowGame.galaxy.stars.map((s, idx) => ({
                    index: idx,
                    id: s._id.toString(),
                    name: s.name,
                    x: s.location.x,
                    y: s.location.y,
                    ownerIndex:
                        s.ownedByPlayerId?.toString() === me._id.toString()
                            ? 0
                            : s.ownedByPlayerId?.toString() ===
                                enemy._id.toString()
                              ? 1
                              : -1,
                    ownerId: s.ownedByPlayerId?.toString() ?? null,
                    isNebula: Boolean(s.isNebula),
                    isAsteroidField: Boolean(s.isAsteroidField),
                    isBinaryStar: Boolean(s.isBinaryStar),
                    homeStar: Boolean(s.homeStar),
                    warpGate: Boolean(s.warpGate),
                    specialistId: s.specialistId ?? null,
                    visibility: viewStars[idx],
                    rawShips: s.ships ?? null,
                    believedShips: belShips[idx],
                    memShips: 0,
                    seenTick: -1,
                    economy: s.infrastructure?.economy ?? 0,
                    industry: s.infrastructure?.industry ?? 0,
                    science: s.infrastructure?.science ?? 0,
                    believedIndustry: null,
                    attackDesire: desire[idx],
                    garrisonTarget: 0,
                })),
                carriers: [],
                offenseTrace: recorded.offenseTrace,
                plannedActions: recorded.actions,
            };

            const parsed = parseDebugTraceJsonl(
                `${JSON.stringify(traceRecord)}\n`,
            );
            expect(parsed.length).toBe(1);
            expect(parsed[0].offenseTrace.length).toBe(
                recorded.offenseTrace.length,
            );

            expect(recorded.defenseTrace.length).toBeGreaterThan(0);

            const html = renderBeliefMapHtml(parsed);
            expect(html).toContain("<!DOCTYPE html>");
            expect(html).toContain("NebClusterAlpha");
            expect(html).toContain("NebClusterBeta");
            expect(html).toContain("Enemy Unseen-Ship Conservation");
            expect(html).toContain(
                'const VIS_LABEL = ["HIDDEN", "VISIBLE", "VISIBLE_NO_SHIPS"];',
            );
            expect(html).toContain("orbitingShipsByStar");
            expect(html).toContain("Orbiting Carriers");
            expect(html).toContain('data-mode="garrison"');
            expect(html).toContain("Garrison / Lock");
        });
    });

    describe("Stale multi-hop waypoint pruning on ownership & diplomacy changes", () => {
        it("emits SaveWaypoints truncating downstream legs when a friendly stop flips to enemy or diplomacy forbids it", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(88);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            game.state.tick = 10;
            const me = game.galaxy.players[0];
            const foe = game.galaxy.players[1];
            const ally = game.galaxy.players[2];
            me.credits = 0;
            game.galaxy.carriers = [];

            const ownStars = game.galaxy.stars.filter(
                (s) => s.ownedByPlayerId?.toString() === me._id.toString(),
            );
            const foeStar = game.galaxy.stars.find(
                (s) => s.ownedByPlayerId?.toString() === foe._id.toString(),
            )!;
            const allyStar = game.galaxy.stars.find(
                (s) => s.ownedByPlayerId?.toString() === ally._id.toString(),
            )!;
            const rear = ownStars[0];
            const alkonost = ownStars[1];
            foeStar.ships = 120;
            foeStar.shipsActual = 120;
            allyStar.ships = 5;
            allyStar.shipsActual = 5;

            const loraId = new mongoose.Types.ObjectId();
            const dipCarrierId = new mongoose.Types.ObjectId();
            game.galaxy.carriers.push(
                {
                    _id: loraId,
                    name: "Lora 1",
                    ownedByPlayerId: me._id,
                    orbiting: null,
                    isGift: false,
                    isScuttled: false,
                    ships: 13,
                    specialistId: null,
                    location: { ...rear.location },
                    locationNext: { ...alkonost.location },
                    waypointsLooped: true,
                    waypoints: [
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: rear._id,
                            destination: alkonost._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: alkonost._id,
                            destination: foeStar._id,
                            action: "dropAll",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: foeStar._id,
                            destination: rear._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                    ],
                } as any,
                {
                    _id: dipCarrierId,
                    name: "AllyTransit 1",
                    ownedByPlayerId: me._id,
                    orbiting: null,
                    isGift: false,
                    isScuttled: false,
                    ships: 25,
                    specialistId: null,
                    location: { ...rear.location },
                    locationNext: { ...alkonost.location },
                    waypointsLooped: false,
                    waypoints: [
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: rear._id,
                            destination: alkonost._id,
                            action: "nothing",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                        {
                            _id: new mongoose.Types.ObjectId(),
                            source: alkonost._id,
                            destination: allyStar._id,
                            action: "dropAll",
                            actionShips: 0,
                            delayTicks: 0,
                        },
                    ],
                } as any,
            );

            const mem = new SeatMemory(game.galaxy.stars.length);
            mem.update(engine, game, me);

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                players: game.galaxy.players.map((p: any) => ({
                    _id: p._id.toString(),
                    alias: p.alias,
                })),
                diplomaticStatuses: [
                    {
                        playerIdFrom: me._id.toString(),
                        playerIdTo: ally._id.toString(),
                        playerFromAlias: me.alias,
                        playerToAlias: ally.alias,
                        statusFrom: "allies",
                        statusTo: "allies",
                        actualStatus: "allies",
                    },
                ],
                neutralBorderPosture: "defend",
                tick: 10,
            });

            const plan = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem,
                view: mem.view!,
                decision: {
                    budgetSplit: [0.4, 0.3, 0.15, 0.1, 0.05],
                    attackDesire: new Array(game.galaxy.stars.length).fill(0),
                    attackMargin: 1.35,
                    autoCarrierSpecialist: false,
                },
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 100,
                scheduledActionCredits: 0,
            });

            const loraSave = plan.actions.find(
                (a) =>
                    a.type === "SaveWaypoints" &&
                    a.carrierId === loraId.toString(),
            ) as any;
            expect(loraSave).toBeDefined();
            expect(loraSave.waypoints.length).toBe(1);
            expect(loraSave.waypoints[0].destination).toBe(
                alkonost._id.toString(),
            );
            expect(loraSave.looped).toBeFalse();

            const dipSave = plan.actions.find(
                (a) =>
                    a.type === "SaveWaypoints" &&
                    a.carrierId === dipCarrierId.toString(),
            ) as any;
            expect(dipSave).toBeDefined();
            expect(dipSave.waypoints.length).toBe(1);
            expect(dipSave.waypoints[0].destination).toBe(
                alkonost._id.toString(),
            );
            expect(dipSave.looped).toBeFalse();
        });
    });

    describe("Live cycleEcoHold persistence & mid-cycle fallback", () => {
        it("persists cycleEcoHold across fresh shadow ticks and LiveStateStore so Economy cash is not leaked mid-cycle", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(901);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const prodTicks = game.settings.galaxy.productionTicks || 20;
            const me = game.galaxy.players[0];
            me.credits = 200;
            me.creditsSpecialists = 0;
            game.galaxy.carriers = [];

            const ownStar = game.galaxy.stars.find(
                (s) => s.ownedByPlayerId?.toString() === me._id.toString(),
            )!;
            ownStar.ships = 20;
            ownStar.shipsActual = 20;
            ownStar.naturalResources = {
                economy: 50,
                industry: 50,
                science: 50,
            };
            // Place a reachable unclaimed neutral star next to ownStar so expansion
            // would immediately buy a $25 carrier if Economy cash were leaked.
            const neutralStar = game.galaxy.stars.find(
                (s) =>
                    !s.ownedByPlayerId &&
                    !engine.container.starDataService.isDeadStar(s),
            )!;
            neutralStar.location = {
                x: ownStar.location.x + 1,
                y: ownStar.location.y,
            };

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                diplomaticStatuses: [],
                players: game.galaxy.players.map((p) => ({
                    _id: p._id.toString(),
                    alias: p.alias,
                })),
                neutralBorderPosture: "defend",
                tick: prodTicks + 1,
            });
            const decision = {
                budgetSplit: [0.25, 0.25, 0.5, 0, 0],
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
            };

            // Cycle 1, Tick 1 (`isFirstTick`): holds floor(200 * 0.5) = 100 for Economy.
            game.state.tick = prodTicks + 1;
            const mem1 = new SeatMemory(game.galaxy.stars.length);
            mem1.update(engine, game, me);
            const tick1Plan = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem1,
                view: mem1.view!,
                decision,
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });
            expect(tick1Plan.cycleEcoHoldCredits).toBe(100);

            // Round-trip persisted cycleEcoHold through LiveStateStore.
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "admiral_ecohold_"),
            );
            const storePath = path.join(tmpDir, "state.json");
            try {
                const store = new LiveStateStore(storePath);
                const state = store.load("game-eco", me._id.toString());
                state.cycleEcoHold = {
                    cycleIndex: 1,
                    credits: tick1Plan.cycleEcoHoldCredits!,
                };
                store.save(state);
                const reloaded = store.load("game-eco", me._id.toString());
                expect(reloaded.cycleEcoHold).toEqual({
                    cycleIndex: 1,
                    credits: 100,
                });

                // Cycle 1, Tick 2 on a brand-new TacticalExecutor & hydrated game with $100 left:
                // must protect the full $100 Economy hold and NOT leak $25 to a claim carrier.
                const { engine: eng2, executor: exec2 } = createShadowEngine();
                const game2 = eng2.fromJSON(engine.toJSON(game));
                game2.state.tick = prodTicks + 2;
                const me2 = game2.galaxy.players[0];
                me2.credits = 100;
                me2.creditsSpecialists = 0;
                game2.galaxy.carriers = [];
                const mem2 = new SeatMemory(game2.galaxy.stars.length);
                mem2.update(eng2, game2, me2);

                const tick2Plan = await recordShadowTickActions({
                    engine: eng2,
                    executor: exec2,
                    shadowGame: game2,
                    mySeatIndex: 0,
                    seatMemory: mem2,
                    view: mem2.view!,
                    decision,
                    researchActions: [],
                    diplomacy,
                    pinnedCarrierIds: new Set<string>(),
                    cashReserveCredits: 0,
                    scheduledActionCredits: 0,
                    cycleEcoHoldCredits: reloaded.cycleEcoHold!.credits,
                });
                const builtCarriersTick2 = tick2Plan.actions.filter(
                    (a) => a.type === "BuildCarrier",
                );
                expect(builtCarriersTick2.length).toBe(0);
                expect(tick2Plan.cycleEcoHoldCredits).toBe(100);

                // Cycle 1, Last Tick (`isLastTick`): compounds the protected $100 into Economy
                // and resets `cycleEcoHoldCredits` to 0.
                const { engine: eng3, executor: exec3 } = createShadowEngine();
                const game3 = eng3.fromJSON(engine.toJSON(game));
                game3.state.tick = 2 * prodTicks - 1;
                const me3 = game3.galaxy.players[0];
                me3.credits = 100;
                me3.creditsSpecialists = 0;
                game3.galaxy.carriers = [];
                const mem3 = new SeatMemory(game3.galaxy.stars.length);
                mem3.update(eng3, game3, me3);

                const lastTickPlan = await recordShadowTickActions({
                    engine: eng3,
                    executor: exec3,
                    shadowGame: game3,
                    mySeatIndex: 0,
                    seatMemory: mem3,
                    view: mem3.view!,
                    decision,
                    researchActions: [],
                    diplomacy,
                    pinnedCarrierIds: new Set<string>(),
                    cashReserveCredits: 0,
                    scheduledActionCredits: 0,
                    cycleEcoHoldCredits: tick2Plan.cycleEcoHoldCredits,
                });
                const ecoUpgrades = lastTickPlan.actions.filter(
                    (a) =>
                        a.type === "UpgradeStar" &&
                        a.infrastructure === "economy",
                );
                expect(ecoUpgrades.length).toBeGreaterThan(0);
                expect(lastTickPlan.cycleEcoHoldCredits).toBe(0);
            } finally {
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        });

        it("uses eco/(eco+save) mid-cycle fallback when cycleEcoHold was not captured on Tick 1", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(902);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const prodTicks = game.settings.galaxy.productionTicks || 20;
            game.state.tick = prodTicks + 5; // Mid-cycle join, no prior Tick 1 hold
            const me = game.galaxy.players[0];
            me.credits = 100;
            me.creditsSpecialists = 0;
            game.galaxy.carriers = [];

            const ownStar = game.galaxy.stars.find(
                (s) => s.ownedByPlayerId?.toString() === me._id.toString(),
            )!;
            ownStar.ships = 20;
            ownStar.shipsActual = 20;
            const neutralStar = game.galaxy.stars.find(
                (s) =>
                    !s.ownedByPlayerId &&
                    !engine.container.starDataService.isDeadStar(s),
            )!;
            neutralStar.location = {
                x: ownStar.location.x + 1,
                y: ownStar.location.y,
            };

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                diplomaticStatuses: [],
                players: game.galaxy.players.map((p) => ({
                    _id: p._id.toString(),
                    alias: p.alias,
                })),
                neutralBorderPosture: "defend",
                tick: prodTicks + 5,
            });
            const mem = new SeatMemory(game.galaxy.stars.length);
            mem.update(engine, game, me);

            // Split 50/25/25 E/I/S with save=0 -> eco/(eco+save) = 1.0 -> full $100 protected.
            const plan = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem,
                view: mem.view!,
                decision: {
                    budgetSplit: [0.25, 0.25, 0.5, 0, 0],
                    attackDesire: new Array(game.galaxy.stars.length).fill(0),
                    garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
                },
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });
            expect(plan.cycleEcoHoldCredits).toBe(100);
            expect(
                plan.actions.filter((a) => a.type === "BuildCarrier").length,
            ).toBe(0);
        });
    });

    describe("Cycle-anchored cash_reserve, cash_floor & cross-cycle Economy deficit catch-up", () => {
        it("parses optional cash_floor in AI Notes and debits cycle-anchored reserve on mid-cycle trades without starving Tick 19", () => {
            const parsed = parseNotesDirectives(
                "# === AI ===\ncash_reserve: 120\ncash_floor: 25\n# === END AI ===",
                null,
            );
            expect(parsed.ok).toBeTrue();
            expect(parsed.directives.cashReserve).toBe(120);
            expect(parsed.directives.cashFloor).toBe(25);

            const invalid = parseNotesDirectives(
                "# === AI ===\ncash_floor: -10\n# === END AI ===",
                parsed.directives,
            );
            expect(invalid.ok).toBeFalse();
            expect(invalid.directives.cashFloor).toBe(25);

            // Cycle 1 Tick 21 (new cycle): full cash_reserve = 100 protected.
            const t21Calc = computeEffectiveCycleReserve({
                prev: null,
                cycleIndex: 1,
                configuredReserve: 100,
                configuredFloor: 20,
                liveCreditsBeforeExec: 300,
            });
            expect(t21Calc.isNewCycle).toBeTrue();
            expect(t21Calc.effectiveReserve).toBe(100);

            // After Admiral spends $100 on Ind+Sci on Tick 21, bank is $200 ($100 reserve + $100 EcoHold).
            const st21 = advanceCycleReserveState({
                cycleIndex: 1,
                tick: 21,
                configuredReserve: 100,
                configuredFloor: 20,
                effectiveReserveBeforeExec: t21Calc.effectiveReserve,
                postExecCredits: 200,
            });
            expect(st21.effectiveFloor).toBe(100);
            expect(st21.lastPostExecCredits).toBe(200);

            // Tick 28: human spends $100 on a tech trade -> bank drops 200 -> 100.
            // Effective reserve debits down to cash_floor=20 (or 0 when cash_floor=0).
            const t28WithFloor = computeEffectiveCycleReserve({
                prev: st21,
                cycleIndex: 1,
                configuredReserve: 100,
                configuredFloor: 20,
                liveCreditsBeforeExec: 100,
            });
            expect(t28WithFloor.externalSpendDetected).toBe(100);
            expect(t28WithFloor.effectiveReserve).toBe(20);

            const t28NoFloor = computeEffectiveCycleReserve({
                prev: st21,
                cycleIndex: 1,
                configuredReserve: 100,
                configuredFloor: 0,
                liveCreditsBeforeExec: 100,
            });
            expect(t28NoFloor.effectiveReserve).toBe(0);

            // Mid-cycle Admiral emergency dip below effectiveFloor also debits floor.
            const stEmergency = advanceCycleReserveState({
                cycleIndex: 1,
                tick: 30,
                configuredReserve: 100,
                configuredFloor: 0,
                effectiveReserveBeforeExec: 100,
                preExecCredits: 120,
                postExecCredits: 40,
            });
            expect(stEmergency.effectiveFloor).toBe(40);

            // Low starting cash with zero Admiral spend does NOT squash effectiveFloor.
            const stLowStartNoSpend = advanceCycleReserveState({
                cycleIndex: 2,
                tick: 40,
                configuredReserve: 100,
                configuredFloor: 0,
                effectiveReserveBeforeExec: 100,
                preExecCredits: 50,
                postExecCredits: 50,
            });
            expect(stLowStartNoSpend.effectiveFloor).toBe(100);

            // Mid-cycle user directive raise (+50) raises effectiveFloor by +50 (clamped).
            const raised = computeEffectiveCycleReserve({
                prev: stEmergency,
                cycleIndex: 1,
                configuredReserve: 150,
                configuredFloor: 0,
                liveCreditsBeforeExec: 40,
            });
            expect(raised.effectiveReserve).toBe(90);

            // Next cycle (cycleIndex=2): reserve resets back to full configuredReserve=100
            // so the refill is shared proportionally by E/I/S on Tick 1.
            const nextCycle = computeEffectiveCycleReserve({
                prev: stEmergency,
                cycleIndex: 2,
                configuredReserve: 100,
                configuredFloor: 0,
                liveCreditsBeforeExec: 320,
            });
            expect(nextCycle.isNewCycle).toBeTrue();
            expect(nextCycle.effectiveReserve).toBe(100);
        });

        it("preserves Tick-19 Economy when human spends cash_reserve mid-cycle", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(905);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const prodTicks = game.settings.galaxy.productionTicks || 20;
            const me = game.galaxy.players[0];
            me.credits = 300; // $100 cash_reserve + $200 spendable -> 50/50/100 Sci/Ind/Eco
            me.creditsSpecialists = 0;
            game.state.tick = prodTicks + 1; // Cycle 1, Tick 1
            game.galaxy.carriers = [];

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                diplomaticStatuses: [],
                players: game.galaxy.players.map((p) => ({
                    _id: p._id.toString(),
                    alias: p.alias,
                })),
                neutralBorderPosture: "defend",
                tick: game.state.tick,
            });
            const decision = {
                budgetSplit: [0.25, 0.25, 0.5, 0, 0],
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
            };
            const mem1 = new SeatMemory(game.galaxy.stars.length);
            mem1.update(engine, game, me);

            const c1r1 = computeEffectiveCycleReserve({
                prev: null,
                cycleIndex: 1,
                configuredReserve: 100,
                configuredFloor: 0,
                liveCreditsBeforeExec: me.credits,
            });
            const plan1 = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem1,
                view: mem1.view!,
                decision,
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: c1r1.effectiveReserve,
                scheduledActionCredits: 0,
            });
            expect(plan1.cycleEcoHoldCredits).toBe(100);
            const reserveState1 = advanceCycleReserveState({
                cycleIndex: 1,
                tick: game.state.tick,
                configuredReserve: 100,
                configuredFloor: 0,
                effectiveReserveBeforeExec: c1r1.effectiveReserve,
                postExecCredits: plan1.postExecCredits,
            });

            // Human spends $100 on a tech trade mid-cycle!
            const creditsAfterTrade = Math.max(0, plan1.postExecCredits - 100);
            const c1r19 = computeEffectiveCycleReserve({
                prev: reserveState1,
                cycleIndex: 1,
                configuredReserve: 100,
                configuredFloor: 0,
                liveCreditsBeforeExec: creditsAfterTrade,
            });
            expect(c1r19.externalSpendDetected).toBe(100);
            expect(c1r19.effectiveReserve).toBe(0);

            // Cycle 1, Tick 19: Economy MUST still receive its full ~$100 hold!
            const { engine: eng19, executor: exec19 } = createShadowEngine();
            const game19 = eng19.fromJSON(engine.toJSON(game));
            game19.state.tick = 2 * prodTicks - 1;
            const me19 = game19.galaxy.players[0];
            me19.credits = creditsAfterTrade;
            me19.creditsSpecialists = 0;
            const mem19 = new SeatMemory(game19.galaxy.stars.length);
            mem19.update(eng19, game19, me19);

            const plan19 = await recordShadowTickActions({
                engine: eng19,
                executor: exec19,
                shadowGame: game19,
                mySeatIndex: 0,
                seatMemory: mem19,
                view: mem19.view!,
                decision,
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: c1r19.effectiveReserve,
                scheduledActionCredits: 0,
                cycleEcoHoldCredits: plan1.cycleEcoHoldCredits,
            });
            const ecoSpent = creditsAfterTrade - plan19.postExecCredits;
            expect(ecoSpent).toBeGreaterThan(50);
            expect(plan19.cycleEcoDeficitCredits).toBe(0);
        });

        it("carries Tick-19 Economy shortfall across LiveStateStore and rebalances next cycle's Tick-1 E/I/S split", async () => {
            const { engine, executor } = createShadowEngine();
            engine.seed(906);
            const game = await engine.createGame(
                engine.loadSettings("standard"),
            );
            const prodTicks = game.settings.galaxy.productionTicks || 20;
            const me = game.galaxy.players[0];
            me.credits = 200;
            me.creditsSpecialists = 0;
            game.state.tick = prodTicks + 1;
            game.galaxy.carriers = [];

            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                diplomaticStatuses: [],
                players: game.galaxy.players.map((p) => ({
                    _id: p._id.toString(),
                    alias: p.alias,
                })),
                neutralBorderPosture: "defend",
                tick: game.state.tick,
            });
            const decision = {
                budgetSplit: [0.25, 0.25, 0.5, 0, 0],
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
                garrisonTarget: new Array(game.galaxy.stars.length).fill(0),
            };
            const mem1 = new SeatMemory(game.galaxy.stars.length);
            mem1.update(engine, game, me);

            // Cycle 1 Tick 1: $200 -> 50 Sci / 50 Ind / 100 EcoHold.
            const plan1 = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem1,
                view: mem1.view!,
                decision,
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });
            expect(plan1.cycleEcoHoldCredits).toBe(100);

            // Cycle 1 Tick 19: simulate mid-cycle emergency/overspend leaving only $40!
            const { engine: eng19, executor: exec19 } = createShadowEngine();
            const game19 = eng19.fromJSON(engine.toJSON(game));
            game19.state.tick = 2 * prodTicks - 1;
            const me19 = game19.galaxy.players[0];
            me19.credits = 40;
            me19.creditsSpecialists = 0;
            const mem19 = new SeatMemory(game19.galaxy.stars.length);
            mem19.update(eng19, game19, me19);

            const plan19 = await recordShadowTickActions({
                engine: eng19,
                executor: exec19,
                shadowGame: game19,
                mySeatIndex: 0,
                seatMemory: mem19,
                view: mem19.view!,
                decision,
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
                cycleEcoHoldCredits: plan1.cycleEcoHoldCredits,
            });
            // Planned $100 EcoHold minus $40 available = $60 Economy deficit!
            expect(plan19.cycleEcoDeficitCredits).toBe(60);

            // Round-trip `cycleEcoDeficit` and `cycleReserveState` through SQLite LiveStateStore.
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "admiral_eco_deficit_"),
            );
            try {
                const dbPath = path.join(tmpDir, "state.db");
                const store = new LiveStateStore(dbPath);
                const state = store.load("g_deficit", me._id.toString());
                state.cycleEcoDeficit = {
                    credits: plan19.cycleEcoDeficitCredits!,
                    updatedTick: game19.state.tick,
                };
                store.save(state);
                store.close();

                const store2 = new LiveStateStore(dbPath);
                const reloaded = store2.load("g_deficit", me._id.toString());
                store2.close();
                expect(reloaded.cycleEcoDeficit).toEqual({
                    credits: 60,
                    updatedTick: game19.state.tick,
                });

                // Cycle 2 Tick 1 ($200 payout, 50/25/25 E/I/S):
                // Catch-up shifts $60 from Tick-1 (Sci+Ind=$100) into Economy ->
                // cycleEcoHold rises from $100 to $160, Tick-1 spend <= $40, deficit clears to 0!
                const { engine: engNext, executor: execNext } =
                    createShadowEngine();
                const gameNext = engNext.fromJSON(engine.toJSON(game));
                gameNext.state.tick = 2 * prodTicks + 1;
                const meNext = gameNext.galaxy.players[0];
                meNext.credits = 200;
                meNext.creditsSpecialists = 0;
                const memNext = new SeatMemory(gameNext.galaxy.stars.length);
                memNext.update(engNext, gameNext, meNext);

                const planNext = await recordShadowTickActions({
                    engine: engNext,
                    executor: execNext,
                    shadowGame: gameNext,
                    mySeatIndex: 0,
                    seatMemory: memNext,
                    view: memNext.view!,
                    decision,
                    researchActions: [],
                    diplomacy,
                    pinnedCarrierIds: new Set<string>(),
                    cashReserveCredits: 0,
                    scheduledActionCredits: 0,
                    cycleEcoDeficitCredits: reloaded.cycleEcoDeficit!.credits,
                });
                expect(planNext.cycleEcoHoldCredits).toBe(160);
                expect(planNext.cycleEcoDeficitCredits).toBe(0);
                expect(planNext.postExecCredits).toBeGreaterThanOrEqual(160);

                // Verify switch off (`ecoDeficitCatchup: false`) preserves exact legacy $100 hold.
                const { engine: engOff, executor: execOff } =
                    createShadowEngine();
                const gameOff = engOff.fromJSON(engine.toJSON(game));
                gameOff.state.tick = 2 * prodTicks + 1;
                const meOff = gameOff.galaxy.players[0];
                meOff.credits = 200;
                meOff.creditsSpecialists = 0;
                const memOff = new SeatMemory(gameOff.galaxy.stars.length);
                memOff.update(engOff, gameOff, meOff);

                const planOff = await recordShadowTickActions({
                    engine: engOff,
                    executor: execOff,
                    shadowGame: gameOff,
                    mySeatIndex: 0,
                    seatMemory: memOff,
                    view: memOff.view!,
                    decision,
                    researchActions: [],
                    diplomacy,
                    pinnedCarrierIds: new Set<string>(),
                    cashReserveCredits: 0,
                    scheduledActionCredits: 0,
                    cycleEcoDeficitCredits: 60,
                    executorConfig: { ecoDeficitCatchup: false },
                });
                expect(planOff.cycleEcoHoldCredits).toBe(100);
            } finally {
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        });
    });

    describe("Empty In-Game Notes auto-seeding", () => {
        it("formats bare CLI defaults into a valid self-documenting AI block that round-trips cleanly", () => {
            const notes = formatDefaultNotesTemplate({
                mode: "advisor",
                neutralBorderPosture: "defend",
                cashReserveCredits: 100,
                cashFloorCredits: 0,
                specialistReserveTokens: 0,
                autoReady: false,
            });

            expect(notes.length).toBeLessThan(5000);
            expect(notes).toContain("# === AI ===");
            expect(notes).toContain("# === END AI ===");
            expect(notes).toContain("# paused | advisor | approval | autonomous | override");

            const parsed = parseNotesDirectives(notes, null);
            expect(parsed.ok).toBeTrue();
            expect(parsed.hasBlock).toBeTrue();
            expect(parsed.warnings).toEqual([]);
            expect(parsed.directives.mode).toBe("advisor");
            expect(parsed.directives.neutralBorder).toBe("defend");
            expect(parsed.directives.cashReserve).toBe(100);
            expect(parsed.directives.cashFloor).toBe(0);
            expect(parsed.directives.specialistReserve).toBe(0);
            expect(parsed.directives.autoReady).toBeFalse();
            expect(parsed.directives.attack).toEqual([]);
            expect(parsed.directives.truce).toEqual([]);
            expect(parsed.directives.expectTech).toEqual([]);
        });

        it("preserves populated CLI overrides (including timed tuples and '#' in player names) on round-trip", () => {
            const notes = formatDefaultNotesTemplate({
                mode: "autonomous",
                neutralBorderPosture: "open",
                cashReserveCredits: 250,
                cashFloorCredits: 40,
                specialistReserveTokens: 3,
                autoReady: true,
                attackOverrides: ["Bob", "Player Two@120", "Evil#1", "(Smith, Jr., 180)"],
                truceOverrides: ["(AllyOne, 240)"],
                expectTech: ["weapons", "terraforming"],
            });

            expect(notes.length).toBeLessThan(5000);
            const parsed = parseNotesDirectives(notes, null);
            expect(parsed.ok).toBeTrue();
            expect(parsed.hasBlock).toBeTrue();
            expect(parsed.warnings).toEqual([]);
            expect(parsed.directives.mode).toBe("autonomous");
            expect(parsed.directives.neutralBorder).toBe("open");
            expect(parsed.directives.cashReserve).toBe(250);
            expect(parsed.directives.cashFloor).toBe(40);
            expect(parsed.directives.specialistReserve).toBe(3);
            expect(parsed.directives.autoReady).toBeTrue();
            expect(notes).toContain("(Player Two, 120)");
            expect(notes).toContain('"Evil#1"');
            expect(notes).toContain('("Smith, Jr.", 180)');
            expect(notes).toContain("(AllyOne, 240)");
            expect(parsed.directives.attack).toEqual([
                "Bob",
                "Player Two@120",
                "Evil#1",
                "Smith, Jr.@180",
            ]);
            expect(parsed.directives.truce).toEqual(["AllyOne@240"]);
            expect(parsed.directives.expectTech).toEqual([
                "weapons",
                "terraforming",
            ]);
        });

        it("seeds empty Notes once, persists notesSeeded, never overwrites existing Notes or failed fetches, and respects seedEmptyNotes=false", async () => {
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "admiral-live-seed-notes-"),
            );
            try {
                const { engine } = createShadowEngine();
                const settings = engine.loadSettings("standard");
                settings.gameTime.gameType = "turnBased";
                const game = await engine.createGame(settings);
                game.state.tick = 1;
                game.state.startDate = new Date(Date.now() - 60_000);
                const p0 = game.galaxy.players[0];
                const uid = new mongoose.Types.ObjectId();
                engine.setExternallyControlled(game, p0._id, uid);
                const liveGalaxy = await engine.viewAs(game, uid);

                const makeMockDaemon = (opts: {
                    stateFile: string;
                    seedEmptyNotes?: boolean;
                    getNotesImpl: () => Promise<{ notes?: string | null }>;
                }) => {
                    const savedNotes: string[] = [];
                    const daemon = new LiveAdmiralDaemon({
                        apiUrl: "http://example.test",
                        gameId: "g_seed_notes",
                        mode: "advisor",
                        autoReady: false,
                        cashReserveCredits: 125,
                        cashFloorCredits: 25,
                        specialistReserveTokens: 2,
                        neutralBorderPosture: "defend",
                        attackOverrides: ["Rogue#1"],
                        expectTech: ["weapons"],
                        seedEmptyNotes: opts.seedEmptyNotes,
                        maxRequestsPerSecond: 100,
                        carrierGraceTicks: 2,
                        allowEmergencyDefenseReserveDip: true,
                        tickOffsetMs: 0,
                        pollIntervalMs: 1000,
                        deadlineSafetyMs: 0,
                        statePath: opts.stateFile,
                        enableSockets: false,
                    });
                    const d = daemon as any;
                    d.myPlayerId = p0._id.toString();
                    d.seatMemory = new SeatMemory(
                        liveGalaxy.galaxy.stars.length,
                    );
                    d.pythonInitialized = true;
                    d.persisted = d.store.load(
                        "g_seed_notes",
                        p0._id.toString(),
                    );
                    d.client = {
                        getGalaxy: async () => structuredClone(liveGalaxy),
                        getDiplomacy: async () => [],
                        getEvents: async () => ({ count: 0, events: [] }),
                        getNotes: opts.getNotesImpl,
                        saveNotes: async (_gid: string, notes: string) => {
                            savedNotes.push(notes);
                        },
                        updateResearchNow: async () => ({}),
                        updateResearchQueue: async () => ({}),
                        upgradeStar: async () => ({}),
                        buildWarpGate: async () => ({}),
                        buildCarrier: async () => ({
                            carrier: {
                                _id: new mongoose.Types.ObjectId().toString(),
                            },
                            starShips: 0,
                        }),
                        transferShips: async () => ({}),
                        hireStarSpecialist: async () => ({}),
                        hireCarrierSpecialist: async () => ({}),
                        saveWaypoints: async () => ({}),
                        readyTurn: async () => ({}),
                    };
                    d.python = {
                        decide: async () => ({
                            decision: {
                                attackDesire: new Array(
                                    liveGalaxy.galaxy.stars.length,
                                ).fill(0),
                            },
                            resLogits: new Array(9).fill(0),
                            trackerState: null,
                        }),
                    };
                    return { daemon, savedNotes };
                };

                // 1. Empty/whitespace Notes -> seeds once, emits NOTES_SEEDED, persists notesSeeded=true,
                //    and does NOT re-seed even if the user later clears Notes to "".
                const state1 = path.join(tmpDir, "seed_once.json");
                let serverNotes1 = "   \n";
                const run1 = makeMockDaemon({
                    stateFile: state1,
                    getNotesImpl: async () => ({ notes: serverNotes1 }),
                });
                const rep1 = await run1.daemon.runOnce("tick");
                expect(run1.savedNotes.length).toBe(1);
                expect(run1.savedNotes[0]).toContain("cash_reserve: 125");
                expect(run1.savedNotes[0]).toContain("cash_floor: 25");
                expect(run1.savedNotes[0]).toContain("specialist_reserve: 2");
                expect(run1.savedNotes[0]).toContain('attack: ["Rogue#1"]');
                expect(run1.savedNotes[0]).toContain("expect_tech: [weapons]");
                expect(
                    rep1.alerts.some((a) => a.code === "NOTES_SEEDED"),
                ).toBeTrue();
                expect(
                    run1.daemon.getPersistedState().human.notesSeeded,
                ).toBeTrue();

                // Simulate human clearing Notes and restarting daemon from persisted state:
                serverNotes1 = "";
                const run1Reload = makeMockDaemon({
                    stateFile: state1,
                    getNotesImpl: async () => ({ notes: serverNotes1 }),
                });
                const rep1Reload = await run1Reload.daemon.runOnce("tick");
                expect(run1Reload.savedNotes.length).toBe(0);
                expect(
                    rep1Reload.alerts.some((a) => a.code === "NOTES_SEEDED"),
                ).toBeFalse();

                // 2. Existing non-empty Notes -> never overwritten, and marks notesSeeded=true.
                const state2 = path.join(tmpDir, "non_empty.json");
                const run2 = makeMockDaemon({
                    stateFile: state2,
                    getNotesImpl: async () => ({
                        notes: "My personal diplomacy notes",
                    }),
                });
                await run2.daemon.runOnce("tick");
                expect(run2.savedNotes.length).toBe(0);
                expect(
                    run2.daemon.getPersistedState().human.notesSeeded,
                ).toBeTrue();

                // 3. Transient getNotes failure -> never seeds on undefined, then seeds once fetch recovers.
                const state3 = path.join(tmpDir, "transient_err.json");
                let failFetch = true;
                const run3 = makeMockDaemon({
                    stateFile: state3,
                    getNotesImpl: async () => {
                        if (failFetch) {
                            throw new Error("503 Service Unavailable");
                        }
                        return { notes: "" };
                    },
                });
                await run3.daemon.runOnce("tick");
                expect(run3.savedNotes.length).toBe(0);
                expect(
                    run3.daemon.getPersistedState().human.notesSeeded,
                ).toBeFalsy();

                failFetch = false;
                await run3.daemon.runOnce("tick");
                expect(run3.savedNotes.length).toBe(1);
                expect(
                    run3.daemon.getPersistedState().human.notesSeeded,
                ).toBeTrue();

                // 4. Explicit opt-out (`seedEmptyNotes: false`, i.e. `--no-seed-notes`) -> never seeds.
                const state4 = path.join(tmpDir, "opt_out.json");
                const run4 = makeMockDaemon({
                    stateFile: state4,
                    seedEmptyNotes: false,
                    getNotesImpl: async () => ({ notes: "" }),
                });
                await run4.daemon.runOnce("tick");
                expect(run4.savedNotes.length).toBe(0);
                expect(
                    run4.daemon.getPersistedState().human.notesSeeded,
                ).toBeFalsy();

                // 5. Solaris untouched player seat (`{ notes: null }`) -> treated as empty and seeded once.
                const state5 = path.join(tmpDir, "null_notes.json");
                const run5 = makeMockDaemon({
                    stateFile: state5,
                    getNotesImpl: async () => ({ notes: null }),
                });
                const rep5 = await run5.daemon.runOnce("tick");
                expect(run5.savedNotes.length).toBe(1);
                expect(
                    rep5.alerts.some((a) => a.code === "NOTES_SEEDED"),
                ).toBeTrue();
                expect(
                    run5.daemon.getPersistedState().human.notesSeeded,
                ).toBeTrue();
            } finally {
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        });

        it("seeds empty Notes immediately during initialize() before the lobby fills, and does not re-seed after restart if cleared", async () => {
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "admiral-live-lobby-notes-"),
            );
            const stateFile = path.join(tmpDir, "lobby_state.db");
            try {
                const { engine } = createShadowEngine();
                engine.seed(19);
                const fullGame = await engine.createGame(
                    engine.loadSettings("standard"),
                );
                const rawGalaxy = JSON.parse(JSON.stringify(fullGame));
                rawGalaxy.galaxy.players[0].hasPerspective = true;
                rawGalaxy.state.tick = 0;
                rawGalaxy.state.startDate = new Date(
                    Date.now() + 3600_000,
                ).toISOString();

                const alerts: LiveAlert[] = [];
                const savedNotes: string[] = [];
                let lobbyFilled = false;
                let seededBeforeLobbyFill = false;
                let statePolls = 0;

                const daemon = new LiveAdmiralDaemon({
                    apiUrl: "http://127.0.0.1:9",
                    gameId: "g_lobby_notes",
                    cookie: "connect.sid=fake",
                    mode: "autonomous",
                    cashReserveCredits: 150,
                    neutralBorderPosture: "defend",
                    maxRequestsPerSecond: 20,
                    carrierGraceTicks: 2,
                    allowEmergencyDefenseReserveDip: true,
                    tickOffsetMs: 100,
                    pollIntervalMs: 250,
                    lobbyPollIntervalMs: 250,
                    waitForGameStart: true,
                    deadlineSafetyMs: 1000,
                    statePath: stateFile,
                    enableSockets: false,
                    onAlert: (a) => alerts.push(a),
                });

                (daemon.client as any).login = async () => ({
                    _id: "u1",
                    username: "Alpha",
                });
                (daemon.client as any).getMonthlySpecialistBans = async () => ({
                    star: [],
                    carrier: [],
                });
                (daemon.client as any).getNotes = async () => ({
                    notes: null,
                });
                (daemon.client as any).saveNotes = async (
                    _gid: string,
                    notes: string,
                ) => {
                    if (!lobbyFilled && statePolls === 0) {
                        seededBeforeLobbyFill = true;
                    }
                    savedNotes.push(notes);
                };
                (daemon.client as any).getState = async () => {
                    statePolls++;
                    if (statePolls < 2) {
                        return {
                            state: {
                                tick: 0,
                                players: 3,
                                startDate: null,
                                paused: true,
                            },
                        };
                    }
                    lobbyFilled = true;
                    return {
                        state: {
                            tick: 0,
                            players: 8,
                            startDate: rawGalaxy.state.startDate,
                            paused: false,
                        },
                    };
                };
                (daemon.client as any).getGalaxy = async () => rawGalaxy;
                (daemon.python as any).init = async () => {};

                await daemon.initialize();
                daemon.stop();

                expect(seededBeforeLobbyFill).toBeTrue();
                expect(savedNotes.length).toBe(1);
                expect(savedNotes[0]).toContain("mode: autonomous");
                expect(savedNotes[0]).toContain("cash_reserve: 150");
                expect(
                    alerts.filter((a) => a.code === "NOTES_SEEDED").length,
                ).toBe(1);
                expect(
                    daemon.getPersistedState().human.notesSeeded,
                ).toBeTrue();

                // Restart against the same SQLite state file after human clears Notes to ""
                // -> pre-lobby check sees `hasNotesSeededForGame === true` and does NOT re-seed.
                const savedNotes2: string[] = [];
                const daemon2 = new LiveAdmiralDaemon({
                    apiUrl: "http://127.0.0.1:9",
                    gameId: "g_lobby_notes",
                    cookie: "connect.sid=fake",
                    mode: "autonomous",
                    cashReserveCredits: 150,
                    neutralBorderPosture: "defend",
                    maxRequestsPerSecond: 20,
                    carrierGraceTicks: 2,
                    allowEmergencyDefenseReserveDip: true,
                    tickOffsetMs: 100,
                    pollIntervalMs: 250,
                    lobbyPollIntervalMs: 250,
                    waitForGameStart: true,
                    deadlineSafetyMs: 1000,
                    statePath: stateFile,
                    enableSockets: false,
                });
                (daemon2.client as any).login = async () => ({
                    _id: "u1",
                    username: "Alpha",
                });
                (daemon2.client as any).getMonthlySpecialistBans = async () => ({
                    star: [],
                    carrier: [],
                });
                (daemon2.client as any).getNotes = async () => ({ notes: "" });
                (daemon2.client as any).saveNotes = async (
                    _gid: string,
                    notes: string,
                ) => {
                    savedNotes2.push(notes);
                };
                (daemon2.client as any).getState = async () => ({
                    state: {
                        tick: 0,
                        players: 8,
                        startDate: rawGalaxy.state.startDate,
                        paused: false,
                    },
                });
                (daemon2.client as any).getGalaxy = async () => rawGalaxy;
                (daemon2.python as any).init = async () => {};

                await daemon2.initialize();
                daemon2.stop();
                expect(savedNotes2.length).toBe(0);
            } finally {
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        });
    });

    describe("Live AFK detection and built-in AI takeover alerts (S19 / BACKLOG #8)", () => {
        it("preserves isAIControlled and public stats during shadow hydration and emits one-time AFK & AI takeover alerts", async () => {
            const tmpDir = fs.mkdtempSync(
                path.join(os.tmpdir(), "admiral-live-afk-ai-"),
            );
            const stateFile = path.join(tmpDir, "afk_state.json");
            try {
                const { engine } = createShadowEngine();
                const settings = engine.loadSettings("standard");
                settings.gameTime.gameType = "turnBased";
                const game = await engine.createGame(settings);
                game.state.tick = 26;
                game.state.startDate = new Date(Date.now() - 3600_000);
                const p0 = game.galaxy.players[0];
                const p1 = game.galaxy.players[1];
                const p2 = game.galaxy.players[2];
                const p3 = game.galaxy.players[3];
                const uid = new mongoose.Types.ObjectId();
                engine.setExternallyControlled(game, p0._id, uid);
                const liveGalaxy: any = await engine.viewAs(game, uid);

                // Seat 1: pre-takeover AFK human (initial 6 stars, 5/5/1 infra, 1 carrier, not AI-controlled)
                const rawP1 = liveGalaxy.galaxy.players[1];
                rawP1.isAIControlled = false;
                rawP1.afk = false;
                rawP1.stats = {
                    totalStars: 6,
                    totalEconomy: 5,
                    totalIndustry: 5,
                    totalScience: 1,
                    totalCarriers: 1,
                };
                // Seat 2: already kicked/replaced by built-in AI
                const rawP2 = liveGalaxy.galaxy.players[2];
                rawP2.isAIControlled = true;
                rawP2.afk = true;
                rawP2.stats = {
                    totalStars: 7,
                    totalEconomy: 6,
                    totalIndustry: 6,
                    totalScience: 1,
                    totalCarriers: 3,
                };
                // Seat 3: active human (expanded & upgraded — must NOT trigger AFK or AI alerts)
                const rawP3 = liveGalaxy.galaxy.players[3];
                rawP3.isAIControlled = false;
                rawP3.afk = false;
                rawP3.stats = {
                    totalStars: 11,
                    totalEconomy: 14,
                    totalIndustry: 10,
                    totalScience: 4,
                    totalCarriers: 5,
                };
                // Mark remaining seats defeated so only p1/p2/p3 are evaluated
                for (let i = 4; i < liveGalaxy.galaxy.players.length; i++) {
                    liveGalaxy.galaxy.players[i].defeated = true;
                }
                // Ensure no visible in-flight carriers for p1
                liveGalaxy.galaxy.carriers = liveGalaxy.galaxy.carriers.filter(
                    (c: any) =>
                        String(c.ownedByPlayerId) !== p1._id.toString() ||
                        c.orbiting != null,
                );

                // 1. Verify shadowHydrator preserves isAIControlled and stats
                const mem = new SeatMemory(liveGalaxy.galaxy.stars.length);
                const hyd = hydrateShadowFromGalaxy({
                    engine,
                    galaxyPayload: liveGalaxy,
                    seatMemory: mem,
                });
                expect((hyd.shadowGame.galaxy.players[1] as any).isAIControlled).toBeFalse();
                expect((hyd.shadowGame.galaxy.players[1] as any).stats.totalEconomy).toBe(5);
                expect((hyd.shadowGame.galaxy.players[2] as any).isAIControlled).toBeTrue();
                expect((hyd.shadowGame.galaxy.players[3] as any).stats.totalStars).toBe(11);

                // 2. Verify LiveAdmiralDaemon emits one-time NEIGHBOR_AFK_DETECTED for p1
                //    and NEIGHBOR_AI_TAKEOVER for p2, nothing for active p3, and does not
                //    re-emit on subsequent ticks or reloads.
                const makeDaemon = () => {
                    const daemon = new LiveAdmiralDaemon({
                        apiUrl: "http://example.test",
                        gameId: "g_afk_alerts",
                        mode: "advisor",
                        autoReady: false,
                        cashReserveCredits: 100,
                        neutralBorderPosture: "defend",
                        seedEmptyNotes: false,
                        maxRequestsPerSecond: 100,
                        carrierGraceTicks: 2,
                        allowEmergencyDefenseReserveDip: true,
                        tickOffsetMs: 0,
                        pollIntervalMs: 1000,
                        deadlineSafetyMs: 0,
                        statePath: stateFile,
                        enableSockets: false,
                    });
                    const d = daemon as any;
                    d.myPlayerId = p0._id.toString();
                    d.seatMemory = new SeatMemory(
                        liveGalaxy.galaxy.stars.length,
                    );
                    d.pythonInitialized = true;
                    d.persisted = d.store.load(
                        "g_afk_alerts",
                        p0._id.toString(),
                    );
                    d.client = {
                        getGalaxy: async () => structuredClone(liveGalaxy),
                        getDiplomacy: async () => [],
                        getEvents: async () => ({ count: 0, events: [] }),
                        getNotes: async () => ({ notes: "" }),
                        updateResearchNow: async () => ({}),
                        updateResearchQueue: async () => ({}),
                        upgradeStar: async () => ({}),
                        buildWarpGate: async () => ({}),
                        buildCarrier: async () => ({
                            carrier: {
                                _id: new mongoose.Types.ObjectId().toString(),
                            },
                            starShips: 0,
                        }),
                        transferShips: async () => ({}),
                        hireStarSpecialist: async () => ({}),
                        hireCarrierSpecialist: async () => ({}),
                        saveWaypoints: async () => ({}),
                        readyTurn: async () => ({}),
                    };
                    d.python = {
                        decide: async () => ({
                            decision: {
                                attackDesire: new Array(
                                    liveGalaxy.galaxy.stars.length,
                                ).fill(0),
                            },
                            resLogits: new Array(9).fill(0),
                            trackerState: null,
                        }),
                    };
                    return daemon;
                };

                const daemon1 = makeDaemon();
                const rep1 = await daemon1.runOnce("tick");
                const afkAlerts1 = rep1.alerts.filter(
                    (a) => a.code === "NEIGHBOR_AFK_DETECTED",
                );
                const aiAlerts1 = rep1.alerts.filter(
                    (a) => a.code === "NEIGHBOR_AI_TAKEOVER",
                );
                expect(afkAlerts1.length).toBe(1);
                expect(afkAlerts1[0].details?.playerId).toBe(p1._id.toString());
                expect(aiAlerts1.length).toBe(1);
                expect(aiAlerts1[0].details?.playerId).toBe(p2._id.toString());
                expect(
                    rep1.alerts.some(
                        (a) => a.details?.playerId === p3._id.toString(),
                    ),
                ).toBeFalse();

                // Second run after reload -> zero duplicate alerts
                const daemon2 = makeDaemon();
                const rep2 = await daemon2.runOnce("tick");
                expect(
                    rep2.alerts.some(
                        (a) =>
                            a.code === "NEIGHBOR_AFK_DETECTED" ||
                            a.code === "NEIGHBOR_AI_TAKEOVER",
                    ),
                ).toBeFalse();
            } finally {
                fs.rmSync(tmpDir, { recursive: true, force: true });
            }
        });
    });

    describe("Tick-0 pre-start spend order & Tick-1 deduplication (BACKLOG #7)", () => {
        it("spends Cycle-0 Science/Industry at Tick 0 before opening claims and skips duplicate Cycle-0 spend at Tick 1 when cycleEcoHold is persisted", async () => {
            const { engine, executor } = createShadowEngine();
            const game = await engine.createGame(engine.loadSettings("standard"));
            game.state.tick = 0;
            const me = game.galaxy.players[0];
            me.credits = 500;
            me.creditsSpecialists = 0;

            const mem = new SeatMemory(game.galaxy.stars.length);
            mem.update(engine, game, me);
            const diplomacy = buildDiplomaticPolicy({
                myPlayerId: me._id.toString(),
                players: game.galaxy.players,
                diplomaticStatuses: [],
                tick: 0,
            });
            const decision = {
                budgetSplit: [0.35, 0.35, 0.25, 0.0, 0.05] as [
                    number,
                    number,
                    number,
                    number,
                    number,
                ],
                attackDesire: new Array(game.galaxy.stars.length).fill(0),
            };

            const plan0 = await recordShadowTickActions({
                engine,
                executor,
                shadowGame: game,
                mySeatIndex: 0,
                seatMemory: mem,
                view: mem.view!,
                decision,
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
            });

            const sciIndUpgrades0 = plan0.actions.filter(
                (a) =>
                    a.type === "UpgradeStar" &&
                    (a.infrastructure === "science" ||
                        a.infrastructure === "industry"),
            );
            expect(sciIndUpgrades0.length).toBeGreaterThan(0);
            expect(plan0.cycleEcoHoldCredits).toBe(125); // floor(500 * 0.25)

            // Stateless Tick 1 (fresh executor, passing persisted cycleEcoHoldCredits=125):
            // must NOT double-spend Cycle-0 Science/Industry upgrades out of ecoHold!
            const { engine: eng1, executor: exec1 } = createShadowEngine();
            const game1 = eng1.fromJSON(engine.toJSON(game));
            game1.state.tick = 1;
            const me1 = game1.galaxy.players[0];
            me1.credits = 125;
            const mem1 = new SeatMemory(game1.galaxy.stars.length);
            mem1.update(eng1, game1, me1);

            const plan1 = await recordShadowTickActions({
                engine: eng1,
                executor: exec1,
                shadowGame: game1,
                mySeatIndex: 0,
                seatMemory: mem1,
                view: mem1.view!,
                decision,
                researchActions: [],
                diplomacy,
                pinnedCarrierIds: new Set<string>(),
                cashReserveCredits: 0,
                scheduledActionCredits: 0,
                cycleEcoHoldCredits: plan0.cycleEcoHoldCredits,
            });
            const sciIndUpgrades1 = plan1.actions.filter(
                (a) =>
                    a.type === "UpgradeStar" &&
                    (a.infrastructure === "science" ||
                        a.infrastructure === "industry"),
            );
            expect(sciIndUpgrades1.length).toBe(0);
            expect(plan1.cycleEcoHoldCredits).toBe(125);
        });
    });
});
