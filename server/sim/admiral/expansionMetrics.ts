// Expansion metrics for the opening land grab (see EXPANSION_SPEC.md).
//
// `expansionBound` computes, from a game state, the earliest tick T*(v) any
// carrier launched from the player's own stars on the next tick could reach
// each unclaimed star v, and K*, the fewest carriers that reach every star
// of a set at its T*. `ExpansionTracker` records what actually happened so a
// test can score the executor against those bounds, in priority order:
//   1. farthest stars reached at T*  (farthestLateness)
//   2. every reachable star at T*    (coverageLateness, totalLateness)
//   3. fewest carriers               (claimCarriers vs kStar)
//
// The bound is engine-independent of TacticalExecutor: it uses the game's own
// distance, hyperspace range and carrier speed, with a hop taking
// ceil(distance / speed) ticks because a carrier always stops at a star.

import { Game } from "../../services/types/Game";
import { Player } from "../../services/types/Player";
import { DependencyContainer } from "../../services/types/DependencyContainer";

export interface ExpansionBound {
    // Earliest arrival tick (relative to the current tick) per reachable,
    // unclaimed, non-dead star index.
    tStar: Map<number, number>;
    hop: (a: number, b: number) => number;
}

export function expansionBound(
    container: DependencyContainer,
    game: Game,
    player: Player,
): ExpansionBound {
    const stars = game.galaxy.stars;
    const S = stars.length;
    const pid = player._id.toString();
    const sds = container.starDataService;
    const ds = container.distanceService;
    const hs = ds.getHyperspaceDistance(game, player.research.hyperspace.level);
    const speed = container.carrierTravelService.getDistancePerTick(
        game,
        1,
        false,
    );

    const hop = (a: number, b: number) => {
        if (a === b) return Infinity;
        if (sds.isStarPairWormHole(stars[a], stars[b])) return 1;
        const d = ds.getDistanceBetweenLocations(
            stars[a].location,
            stars[b].location,
        );
        if (d > hs) return Infinity;
        return Math.max(1, Math.ceil(d / speed));
    };

    const own: number[] = [];
    const traversable = new Uint8Array(S);
    for (let i = 0; i < S; i++) {
        const owner = stars[i].ownedByPlayerId?.toString();
        if (owner === pid) {
            own.push(i);
            traversable[i] = 1;
        } else if (!owner && !sds.isDeadStar(stars[i])) {
            traversable[i] = 1;
        }
    }

    const ticks = new Float64Array(S).fill(Infinity);
    const done = new Uint8Array(S);
    for (const u of own) ticks[u] = 0;
    for (;;) {
        let u = -1;
        for (let v = 0; v < S; v++) {
            if (
                !done[v] &&
                ticks[v] < Infinity &&
                (u < 0 || ticks[v] < ticks[u])
            )
                u = v;
        }
        if (u < 0) break;
        done[u] = 1;
        for (let v = 0; v < S; v++) {
            if (done[v] || !traversable[v]) continue;
            const t = ticks[u] + hop(u, v);
            if (t < ticks[v]) ticks[v] = t;
        }
    }

    const tStar = new Map<number, number>();
    for (let i = 0; i < S; i++) {
        if (
            !stars[i].ownedByPlayerId &&
            traversable[i] &&
            ticks[i] < Infinity
        ) {
            tStar.set(i, ticks[i]);
        }
    }
    return { tStar, hop };
}

// Fewest carriers that reach every star in `targets` at its T*. A carrier can
// follow star a with star b when T*(a) + hop(a, b) == T*(b); carriers may share
// stars, so this is a minimum chain cover of the transitive closure of those
// "tight" edges: |targets| - maximum bipartite matching (Dilworth).
export function minCarriers(bound: ExpansionBound, targets: number[]): number {
    const n = targets.length;
    const T = (i: number) => bound.tStar.get(targets[i])!;
    const reach: boolean[][] = targets.map(() => new Array(n).fill(false));
    const order = targets.map((_, i) => i).sort((a, b) => T(a) - T(b));
    for (const i of order) {
        for (const j of order) {
            if (
                T(i) < T(j) &&
                T(i) + bound.hop(targets[i], targets[j]) === T(j)
            ) {
                reach[i][j] = true;
            }
        }
    }
    for (const k of order)
        for (const i of order)
            if (reach[i][k])
                for (const j of order) if (reach[k][j]) reach[i][j] = true;

    const matchR = new Array(n).fill(-1);
    const tryAugment = (u: number, seen: boolean[]): boolean => {
        for (let v = 0; v < n; v++) {
            if (!reach[u][v] || seen[v]) continue;
            seen[v] = true;
            if (matchR[v] < 0 || tryAugment(matchR[v], seen)) {
                matchR[v] = u;
                return true;
            }
        }
        return false;
    };
    let matched = 0;
    for (let u = 0; u < n; u++) {
        if (tryAugment(u, new Array(n).fill(false))) matched++;
    }
    return n - matched;
}

export interface ExpansionScore {
    // Stars in R: reachable with T* <= horizon.
    reachable: number;
    // Stars of R that this player captured, and those another player took.
    captured: number;
    lostToOthers: number;
    // (1) Lateness (capture tick - T*) of the farthest-T* stars of R that this
    // player captured (the top `farthestFraction`, at least one star).
    farthestLateness: number;
    // (2) Last capture tick over R minus max T* over R (only meaningful when
    // nothing was lost), and summed lateness over the captured stars of R.
    coverageLateness: number;
    totalLateness: number;
    maxLateness: number;
    // (3) Carriers that captured at least one star of R, and the K* bound for
    // the captured stars of R.
    claimCarriers: number;
    kStar: number;
}

export class ExpansionTracker {
    readonly bound: ExpansionBound;
    readonly startTick: number;
    readonly capture = new Map<number, number>();
    readonly claimCarrierIds = new Set<string>();
    readonly captureCarriers = new Map<number, string[]>();
    private readonly knownCarrierIds = new Set<string>();
    private readonly pid: string;

    constructor(
        container: DependencyContainer,
        private readonly game: Game,
        player: Player,
    ) {
        this.bound = expansionBound(container, game, player);
        this.startTick = game.state.tick;
        this.pid = player._id.toString();
        for (const c of this.game.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() === this.pid) {
                this.knownCarrierIds.add(c._id.toString());
            }
        }
    }

    // Call once after every tick.
    observe() {
        const stars = this.game.galaxy.stars;
        for (const t of this.bound.tStar.keys()) {
            if (this.capture.has(t)) continue;
            if (stars[t].ownedByPlayerId?.toString() !== this.pid) continue;
            this.capture.set(t, this.game.state.tick - this.startTick);
            const id = stars[t]._id.toString();
            const orbiting = this.game.galaxy.carriers.filter(
                (c) =>
                    c.ownedByPlayerId?.toString() === this.pid &&
                    c.orbiting?.toString() === id,
            );
            // A carrier bought on `stars[t]` on the capture tick (e.g. a
            // deferred fork carrier for a branch beyond the horizon) cannot
            // have captured `stars[t]`; prefer carriers that already existed
            // before this tick.
            const arrived = orbiting.filter((c) =>
                this.knownCarrierIds.has(c._id.toString()),
            );
            const capturers = arrived.length > 0 ? arrived : orbiting;
            const ids = capturers.map((c) => c._id.toString());
            this.captureCarriers.set(t, ids);
            for (const cid of ids) {
                this.claimCarrierIds.add(cid);
            }
        }
        for (const c of this.game.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() === this.pid) {
                this.knownCarrierIds.add(c._id.toString());
            }
        }
    }

    score(horizon: number, farthestFraction = 0.1): ExpansionScore {
        const stars = this.game.galaxy.stars;
        const R = [...this.bound.tStar.entries()]
            .filter(([, t]) => t <= horizon)
            .sort((a, b) => b[1] - a[1]);
        const mine = R.filter(([i]) => this.capture.has(i));
        const lost = R.filter(
            ([i]) =>
                !this.capture.has(i) &&
                stars[i].ownedByPlayerId &&
                stars[i].ownedByPlayerId!.toString() !== this.pid,
        ).length;
        const late = (i: number, t: number) => this.capture.get(i)! - t;

        const nFar = Math.max(1, Math.ceil(mine.length * farthestFraction));
        let farthestLateness = 0;
        for (const [i, t] of mine.slice(0, nFar)) {
            farthestLateness = Math.max(farthestLateness, late(i, t));
        }
        let totalLateness = 0;
        let maxLateness = 0;
        for (const [i, t] of mine) {
            totalLateness += late(i, t);
            maxLateness = Math.max(maxLateness, late(i, t));
        }
        const maxT = R.length ? R[0][1] : 0;
        const lastCapture = R.length
            ? Math.max(...R.map(([i]) => this.capture.get(i) ?? Infinity))
            : 0;
        const claimCarriersInR = new Set<string>();
        for (const [i] of mine) {
            for (const cid of this.captureCarriers.get(i) ?? []) {
                claimCarriersInR.add(cid);
            }
        }

        return {
            reachable: R.length,
            captured: mine.length,
            lostToOthers: lost,
            farthestLateness: mine.length ? farthestLateness : Infinity,
            coverageLateness: lastCapture - maxT,
            totalLateness,
            maxLateness,
            claimCarriers: claimCarriersInR.size,
            kStar: minCarriers(
                this.bound,
                mine.map(([i]) => i),
            ),
        };
    }
}
