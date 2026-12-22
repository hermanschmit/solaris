// Pilot: does the choice of the next technology to research change a
// seat's final placement by more than the noise of the rest of the game?
//
// For one seed, play an all-AI standard game in which every seat follows a
// research style (see STYLES) and the AI tuning of a random persona, up to
// the start of each branch cycle. There, for one focal seat, copy the game
// once per (technology, replicate): the focal seat researches that
// technology until it gains one level, then goes back to its own style.
// Each copy is played to the end. Replicate r draws the same random numbers
// for every technology (common random numbers), so technologies within a
// replicate differ only by the pick, and replicates measure the noise.
//
// usage (from server/):
//   npx tsx sim/researchPilot.ts <seed> <out.jsonl> [cycles=3,7,11] [reps=3]
// One JSON line per rollout; see analyze_research_pilot.py.
import fs from "fs";
import { SimEngine } from "./engine";
import { Game } from "../services/types/Game";
import { Player } from "../services/types/Player";
import { AiConfig } from "../services/types/Ai";

const TECHS = [
    "scanning",
    "hyperspace",
    "terraforming",
    "experimentation",
    "weapons",
    "banking",
    "manufacturing",
    "specialists",
];
const MAX_TICKS = 1200;

// Research styles. "random" is the built-in AI's own (queue ["random"]);
// the others pick the next technology whenever the current one levels up.
type Style = "random" | "weapons" | "mixed" | "economy";
const STYLE_POOL: Style[] = ["random", "weapons", "mixed", "economy"];

// AiConfig personas, the same as sim/python/personas.py's TRAIN pool,
// plus the default AI.
function persona(rng: () => number): [string, Partial<AiConfig> | null] {
    const u = (a: number, b: number) => a + (b - a) * rng();
    const pick = Math.floor(rng() * 5);
    switch (pick) {
        case 0:
            return [
                "overextender",
                {
                    orderPriorities: { defend: 2, invade: 4, claim: 3 } as any,
                    invasionAttackFactor: u(1.0, 1.2),
                    orderReachCycles: 3 + Math.floor(rng() * 2),
                } as any,
            ];
        case 1:
            return ["hoarder", { logisticStockpileCycles: u(2.5, 5.0) } as any];
        case 2:
            return [
                "turtle",
                {
                    invasionAttackFactor: u(5.0, 8.0),
                    orderReachCycles: 1,
                } as any,
            ];
        case 3:
            return [
                "sloppy",
                { orderDropout: u(0.2, 0.45), orderNoise: u(0.3, 0.9) } as any,
            ];
        default:
            return ["default", null];
    }
}

function mulberry(seed: number) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

class Pilot {
    engine = new SimEngine();
    styles: Style[] = [];
    personas: string[] = [];
    // Draws for the research styles, separate from the game's Math.random
    // so that styles do not shift the game's random numbers.
    styleRng = mulberry(1);

    researchable(game: Game) {
        const t = this.engine.container.technologyService as any;
        return TECHS.filter((k) => t.isTechnologyResearchable(game, k));
    }

    nextTech(game: Game, p: Player, style: Style): string {
        const techs = this.researchable(game);
        const r = this.styleRng();
        const cycle = Math.floor(
            game.state.tick / game.settings.galaxy.productionTicks,
        );
        const any = () => techs[Math.floor(this.styleRng() * techs.length)];
        switch (style) {
            case "weapons":
                return "weapons";
            case "mixed":
                return r < 0.5 ? "weapons" : any();
            case "economy":
                if (cycle < 6) return r < 0.5 ? "banking" : "manufacturing";
                return r < 0.6 ? "weapons" : any();
            default:
                return any();
        }
    }

    setStyle(game: Game, i: number, style: Style) {
        const p = game.galaxy.players[i];
        if (style === "random") {
            p.researchQueue = ["random"] as any;
        } else {
            p.researchQueue = [] as any;
            p.researchingNow = this.nextTech(game, p, style) as any;
        }
    }

    // One tick, then let style seats whose research levelled up pick the
    // next technology. pending[i] (focal override) is the technology seat i
    // researches until it gains a level, after which its style resumes.
    async tick(game: Game) {
        const before = game.galaxy.players.map((p) => ({
            tech: p.researchingNow as string,
            level: (p.research as any)[p.researchingNow]?.level ?? 0,
        }));
        await this.engine.tick(game, 1);
        game.galaxy.players.forEach((p, i) => {
            const b = before[i];
            const now = (p.research as any)[b.tech]?.level ?? 0;
            if (now > b.level && this.styles[i] !== "random") {
                p.researchQueue = [] as any;
                p.researchingNow = this.nextTech(
                    game,
                    p,
                    this.styles[i],
                ) as any;
            }
        });
    }

    placement(game: Game, focal: number, defeatTick: number[]) {
        const winner = game.state.winner?.toString();
        const stars = game.galaxy.players.map(
            (p) =>
                game.galaxy.stars.filter(
                    (s) => s.ownedByPlayerId?.toString() === p._id.toString(),
                ).length,
        );
        const order = game.galaxy.players
            .map((p, i) => ({
                i,
                win: p._id.toString() === winner ? 1 : 0,
                dt: defeatTick[i] ?? Infinity,
                stars: stars[i],
            }))
            .sort((a, b) => b.win - a.win || b.dt - a.dt || b.stars - a.stars);
        return {
            place: order.findIndex((o) => o.i === focal),
            stars: stars[focal],
            starShare: stars[focal] / game.galaxy.stars.length,
            won: game.galaxy.players[focal]._id.toString() === winner,
        };
    }

    shares(game: Game, focal: number) {
        const id = game.galaxy.players[focal]._id.toString();
        const own = (o: any) => o.ownedByPlayerId?.toString() === id;
        const stars = game.galaxy.stars.filter(own).length;
        const allShips =
            game.galaxy.stars.reduce((a, s) => a + (s.ships ?? 0), 0) +
            game.galaxy.carriers.reduce((a, c) => a + (c.ships ?? 0), 0);
        const ships =
            game.galaxy.stars
                .filter(own)
                .reduce((a, s) => a + (s.ships ?? 0), 0) +
            game.galaxy.carriers
                .filter(own)
                .reduce((a, c) => a + (c.ships ?? 0), 0);
        return {
            stars: stars / game.galaxy.stars.length,
            ships: allShips ? ships / allShips : 0,
        };
    }

    async main(seed: number, out: string, cycles: number[], reps: number) {
        const rng = mulberry(seed * 7919 + 13);
        this.engine.seed(seed);
        const game = await this.engine.createGame(
            this.engine.loadSettings("standard"),
        );
        const n = game.galaxy.players.length;
        const pt = game.settings.galaxy.productionTicks;
        this.styleRng = mulberry(seed * 31 + 1);

        const focal = seed % n;
        for (let i = 0; i < n; i++) {
            // The focal seat plays "mixed", the hand rule closest to what
            // the earlier tests found works; the others vary.
            const style =
                i === focal
                    ? "mixed"
                    : STYLE_POOL[Math.floor(rng() * STYLE_POOL.length)];
            const [name, cfg] = persona(rng);
            this.styles.push(style);
            this.personas.push(i === focal ? "default" : name);
            if (cfg && i !== focal) {
                this.engine.setAiConfig(game, game.galaxy.players[i]._id, cfg);
            }
            this.setStyle(game, i, style);
        }

        const defeatTick: number[] = new Array(n).fill(undefined);
        const noteDefeats = (g: Game, dt: number[]) =>
            g.galaxy.players.forEach((p, i) => {
                if (p.defeated && dt[i] === undefined) dt[i] = g.state.tick;
            });

        for (const cycle of cycles) {
            while (!game.state.endDate && game.state.tick < cycle * pt + 1) {
                await this.tick(game);
                noteDefeats(game, defeatTick);
            }
            if (game.state.endDate) break;
            const fp = game.galaxy.players[focal];
            if (fp.defeated) break;

            const levels = Object.fromEntries(
                TECHS.map((t) => [t, (fp.research as any)[t]?.level ?? 0]),
            );
            const rivals = game.galaxy.players.map((p) => ({
                weapons: (p.research as any).weapons?.level ?? 0,
                defeated: p.defeated,
            }));
            const start = {
                tick: game.state.tick,
                ...this.shares(game, focal),
            };
            const styleState = this.styleRng;
            const saved = this.engine.saveSeedState();
            const techs = this.researchable(game);

            for (let rep = 0; rep < reps; rep++) {
                for (const tech of techs) {
                    const t0 = Date.now();
                    this.engine.seed(seed * 1000 + rep + 1, 0x61);
                    this.styleRng = mulberry(seed * 1000 + rep + 7);
                    const copy = this.engine.clone(game);
                    const dt = [...defeatTick];
                    const p = copy.galaxy.players[focal];
                    p.researchingNow = tech as any;
                    p.researchQueue = [] as any;
                    const marks: Record<string, any> = {};
                    let levelTick: number | null = null;
                    const startLevel = (p.research as any)[tech].level;
                    while (!copy.state.endDate && copy.state.tick < MAX_TICKS) {
                        await this.tick(copy);
                        noteDefeats(copy, dt);
                        if (
                            levelTick === null &&
                            (p.research as any)[tech].level > startLevel
                        ) {
                            levelTick = copy.state.tick;
                        }
                        const ahead = copy.state.tick - start.tick + 1;
                        for (const c of [2, 5, 10]) {
                            if (ahead === c * pt)
                                marks[`c${c}`] = this.shares(copy, focal);
                        }
                    }
                    const end = this.placement(copy, focal, dt);
                    fs.appendFileSync(
                        out,
                        JSON.stringify({
                            seed,
                            focal,
                            cycle,
                            rep,
                            tech,
                            ...end,
                            endTick: copy.state.tick,
                            finished: !!copy.state.endDate,
                            levelTick,
                            marks,
                            start,
                            levels,
                            rivals,
                            styles: this.styles,
                            personas: this.personas,
                            secs: (Date.now() - t0) / 1000,
                        }) + "\n",
                    );
                }
            }
            this.engine.restoreSeedState(saved);
            this.styleRng = styleState;
        }
    }
}

(async () => {
    const [seed, out, cyc, reps] = process.argv.slice(2);
    const cycles = (cyc ?? "3,7,11").split(",").map(Number);
    await new Pilot().main(Number(seed), out, cycles, Number(reps ?? 3));
    process.exit(0);
})().catch((e) => {
    console.error(e);
    process.exit(1);
});
