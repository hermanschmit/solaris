import "../env";
import { AdmiralEnv } from "./admiralEnv";
import { ExpansionTracker, ExpansionScore } from "./expansionMetrics";

// Opening-expansion properties for TacticalExecutor (see EXPANSION_SPEC.md),
// checked in priority order against the shortest-path bound T* and the
// fewest-carriers bound K*:
//   1. the farthest reachable stars are captured at T*
//   2. every reachable star is captured at T*
//   3. no more carriers than K*

const FAR = 6000;

// A standard game reduced to seat 0's home star plus unclaimed stars at
// `points` (in light years from home). Every other star, and every other
// player, is moved far away so nothing else can reach or contest them.
async function isolatedMap(
    points: [number, number][],
    preStartOrders = true,
): Promise<{ env: AdmiralEnv; targets: number[] }> {
    const env = new AdmiralEnv();
    await env.reset({
        admiralSeats: [0],
        seed: 39,
        fog: false,
        preStartOrders,
    });
    const game = env.game;
    const p0 = game.galaxy.players[0];
    const pid = p0._id.toString();
    const ly = game.constants?.distances?.lightYear || 50;
    const sds = env.engine.container.starDataService;

    p0.research.hyperspace.level = 1; // 2.5 ly range
    const stars = game.galaxy.stars;
    const home = stars.find((s) => s.ownedByPlayerId?.toString() === pid)!;
    const neutral = stars.filter(
        (s) => !s.ownedByPlayerId && !sds.isDeadStar(s),
    );
    const chosen = neutral.slice(0, points.length);

    for (const s of stars) {
        s.isBinaryStar = false;
        s.wormHoleToStarId = null;
        s.warpGate = false;
        s.naturalResources = { economy: 20, industry: 20, science: 20 };
        if (s === home || chosen.includes(s)) continue;
        s.location =
            s.ownedByPlayerId?.toString() === pid
                ? { x: -FAR, y: -FAR }
                : { x: FAR, y: FAR };
    }
    home.location = { x: 0, y: 0 };
    home.ships = 10;
    home.shipsActual = 10;
    chosen.forEach((s, i) => {
        s.location = { x: points[i][0] * ly, y: points[i][1] * ly };
        s.ships = 0;
        s.shipsActual = 0;
    });
    for (const c of game.galaxy.carriers) {
        const at = stars.find(
            (s) => s._id.toString() === c.orbiting?.toString(),
        );
        if (at) c.location = { ...at.location };
    }
    return { env, targets: chosen.map((s) => stars.indexOf(s)) };
}

async function runExpansion(
    env: AdmiralEnv,
    horizon?: number,
): Promise<{ score: ExpansionScore; tracker: ExpansionTracker }> {
    const game = env.game;
    const tracker = new ExpansionTracker(
        env.engine.container,
        game,
        game.galaxy.players[0],
    );
    const H = horizon ?? Math.max(0, ...tracker.bound.tStar.values());
    while (game.state.tick < H + 1) {
        await env.step();
        tracker.observe();
    }
    return { score: tracker.score(H), tracker };
}

describe("TacticalExecutor opening expansion", () => {
    it("sweeps a straight chain with one carrier, capturing every star at T*", async () => {
        const { env, targets } = await isolatedMap([
            [2, 0],
            [4, 0],
            [6, 0],
            [8, 0],
        ]);
        const { score, tracker } = await runExpansion(env);

        for (const t of targets) {
            expect(tracker.bound.tStar.has(t)).toBe(true);
        }
        expect(score.reachable).toBe(4);
        expect(score.captured).toBe(4);
        expect(score.farthestLateness).toBe(0);
        expect(score.maxLateness).toBe(0);
        expect(score.coverageLateness).toBe(0);
        expect(score.kStar).toBe(1);
        expect(score.claimCarriers).toBe(1);
    });

    it("uses one carrier per branch of a tree, each leaf at T*", async () => {
        // hub -> {upper, lower, mid -> tail}: three leaves, so K* = 3.
        const { env } = await isolatedMap([
            [2, 0], // hub
            [4, 1.3], // upper leaf
            [4, -1.3], // lower leaf
            [4.4, 0], // mid
            [6.4, 0], // tail (farthest)
        ]);
        const { score } = await runExpansion(env);

        expect(score.reachable).toBe(5);
        expect(score.captured).toBe(5);
        expect(score.farthestLateness).toBe(0);
        expect(score.maxLateness).toBe(0);
        expect(score.coverageLateness).toBe(0);
        expect(score.kStar).toBe(3);
        expect(score.claimCarriers).toBe(3);
    });

    it("gives orders before the first tick (preStartOrders), one tick sooner than without", async () => {
        const pts: [number, number][] = [
            [2, 0],
            [4, 0],
        ];
        const withOrders = await runExpansion((await isolatedMap(pts)).env);
        const without = await runExpansion((await isolatedMap(pts, false)).env);

        expect(withOrders.score.maxLateness).toBe(0);
        expect(without.score.maxLateness).toBe(1);
    });

    // Real standard galaxies with built-in AI neighbours. Contested stars can
    // be lost to them, so lateness is only checked on stars this seat took,
    // and carriers are only held to K* where nothing was lost.
    for (const seed of [1, 3, 5, 6, 7, 8]) {
        it(`captures every star it takes at T* on standard seed ${seed}`, async () => {
            const env = new AdmiralEnv();
            await env.reset({
                admiralSeats: [0],
                seed,
                fog: false,
                preStartOrders: true,
            });
            const { score } = await runExpansion(env, 40);

            expect(score.captured).toBeGreaterThan(0);
            expect(score.maxLateness).toBe(0);
            if (score.lostToOthers === 0) {
                expect(score.coverageLateness).toBe(0);
                expect(score.claimCarriers).toBe(score.kStar);
            }
        });
    }
});
