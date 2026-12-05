// Logistics audit: records every ship movement an Admiral seat makes between
// its own stars, so the movement can be compared offline with a min-cost
// transport solution for the same net change in ship balance.
//
// Evaluation only. It wraps methods on the executor *instance* and on the
// waypoint action service to observe what happens; it changes no decisions.
//
//   npx tsx sim/admiral/eval/logisticsAudit.ts <settings> <seed> <maxTicks> <seats> <out.jsonl>
//   e.g. npx tsx sim/admiral/eval/logisticsAudit.ts standard 1 700 0,3,6 /tmp/la-1.jsonl
//
// Output lines (JSON):
//   {type:"header", ...}
//   {type:"graph", seat, tick, own:[starIdx...], ticks:[[...]]}   once a cycle: own-graph travel ticks between own stars
//   {type:"launch", seat, tick, phase, src, ships, dest, carrier}  a carrier loaded at src by the executor
//   {type:"flow", seat, phase, origin, dest, ships, launchTick, arriveTick}  ships that left `origin` and were put down at own star `dest`
//   {type:"stock", seat, tick, stars:{idx:ships}, transit, front:[idx]}  end-of-cycle balance
//   {type:"end", standings}
import "../../env";
import * as fs from "fs";
import { AdmiralEnv } from "../admiralEnv";

type Cargo = { origin: number; ships: number; launchTick: number; phase: string };


// Instruments one AdmiralEnv. Call onReset() after each env.reset() and
// onTick() before each env.step(); flush() returns the game's lines.
export function attachAudit(env: AdmiralEnv) {
    let lines: string[] = [];
    const emit = (o: any) => lines.push(JSON.stringify(o));
    let admiralSeats: number[] = [];

    const exec: any = env.tacticalExecutor;
    const container: any = (env as any).engine.container;

    // ---- per-game state -------------------------------------------------
    let game: any = null;
    const seatByPid = new Map<string, number>();
    const cargo = new Map<string, Cargo[]>(); // carrierId -> cargo ledger
    let phase = "defense";
    let curSeat = -1;

    const starIdx = new Map<string, number>();
    const idxOf = (id: any) => starIdx.get(id.toString());

    const take = (cid: string, n: number): Cargo[] => {
        const led = cargo.get(cid) ?? [];
        const outC: Cargo[] = [];
        let rem = n;
        while (rem > 0 && led.length) {
            const c = led[0];
            const k = Math.min(rem, c.ships);
            outC.push({ ...c, ships: k });
            c.ships -= k;
            rem -= k;
            if (c.ships <= 0) led.shift();
        }
        return outC;
    };
    const put = (cid: string, c: Cargo) => {
        if (c.ships <= 0) return;
        const led = cargo.get(cid) ?? [];
        led.push(c);
        cargo.set(cid, led);
    };
    const land = (seat: number, cid: string, dest: number, n: number, tick: number) => {
        for (const c of take(cid, n)) {
            if (c.origin === dest) continue; // never left
            emit({ type: "flow", seat, phase: c.phase, origin: c.origin, dest, ships: c.ships, launchTick: c.launchTick, arriveTick: tick });
        }
    };

    // ---- wrap executor phases --------------------------------------------
    const wrapPhase = (name: string, label: string) => {
        const orig = exec[name].bind(exec);
        exec[name] = async (...args: any[]) => {
            const prev = phase;
            phase = label;
            try {
                return await orig(...args);
            } finally {
                phase = prev;
            }
        };
    };
    wrapPhase("_executeClaims", "claim");
    wrapPhase("_dispatchExplorers", "claim");
    wrapPhase("_executeCoordinatedInvasions", "invasion");
    wrapPhase("_executeLogistics", "logistics");
    wrapPhase("_evacuateStar", "evacuate");
    wrapPhase("_rerouteCarriersAfterWarpGate", "reroute");

    // Optional: re-derive the logistics fill target ("want") of every border sink each tick,
    // with the same formula as _executeLogistics, from the arguments it receives.
    if (process.env.AUDIT_WANT === "1") {
        const origLog = exec._executeLogistics;
        exec._executeLogistics = async (...a: any[]) => {
            const [g, player, ownIdx, doomed, , garrisonTarget, hostileBorder, nearby, committed, , , , distMatrix, hsDist, enemyRange, decision] = a;
            const stars = g.galaxy.stars;
            const S = stars.length;
            const minEnemyDist = new Float32Array(S).fill(Infinity);
            for (const u of ownIdx) for (let t = 0; t < S; t++) {
                if (!exec._isEnemy(g, player, stars[t].ownedByPlayerId)) continue;
                const d = distMatrix[u * S + t];
                if (d < minEnemyDist[u]) minEnemyDist[u] = d;
            }
            for (const u of ownIdx) {
                if (doomed.has(u)) continue;
                if (!(hostileBorder[u] || minEnemyDist[u] <= hsDist)) continue;
                let maxDesire = 0;
                let strike = nearby[u];
                for (let t = 0; t < S; t++) {
                    const eOwner = stars[t].ownedByPlayerId;
                    if (!exec._isEnemy(g, player, eOwner)) continue;
                    const eRange = enemyRange.get(eOwner!.toString()) ?? 0;
                    if (distMatrix[u * S + t] <= Math.max(hsDist, eRange)) {
                        const d = decision.attackDesire?.[t] ?? 1.0;
                        if (d > maxDesire) maxDesire = d;
                        if (distMatrix[u * S + t] > eRange) strike += stars[t].ships ?? 0;
                    }
                }
                const want = Math.max(garrisonTarget[u], 20 + strike * 0.65 + 25 * maxDesire);
                const current = Math.floor(stars[u].shipsActual ?? stars[u].ships ?? 0) + (committed.get(u) ?? 0);
                emit({ type: "want", seat: curSeat, tick: g.state.tick, star: u, want: Math.round(want),
                    current, strike: Math.round(strike), desire: Math.round(maxDesire * 100) / 100 });
            }
            return origLog(...a);
        };
    }

    const origLaunch = exec._launchShips.bind(exec);
    exec._launchShips = async (g: any, player: any, srcIdx: number, shipsToSend: number, waypoints: any[], ...rest: any[]) => {
        const r = await origLaunch(g, player, srcIdx, shipsToSend, waypoints, ...rest);
        if (r.launched && r.carrier) {
            const cid = r.carrier._id.toString();
            // Ships already on a reused idle carrier were pooled onto the star first, so all of
            // carrier.ships left srcIdx now (the carrier keeps 1 as an escort when it was pooled).
            cargo.set(cid, []);
            put(cid, { origin: srcIdx, ships: r.carrier.ships, launchTick: g.state.tick, phase });
            const dropWp = waypoints.find((w: any) => w.action === "dropAll") ?? waypoints[waypoints.length - 1];
            emit({
                type: "launch", seat: curSeat, tick: g.state.tick, phase, src: srcIdx, ships: r.carrier.ships,
                dest: idxOf(dropWp.destination), hops: waypoints.length, carrier: cid,
            });
        }
        return r;
    };

    // Other executor paths (defense helpers, claims, invasions) build carriers through
    // _launchShips as well; anything that sends ships differently is caught below by
    // the per-tick reconciliation (`unledgered`).

    const origExecTick = exec.executeTick.bind(exec);
    exec.executeTick = async (g: any, player: any, ...rest: any[]) => {
        const pid = player._id.toString();
        curSeat = seatByPid.get(pid) ?? -1;
        // Step 1 of executeTick pools idle orbiting carriers onto their star: record that as landing.
        for (const c of g.galaxy.carriers) {
            if (c.ownedByPlayerId?.toString() !== pid) continue;
            if (!c.orbiting || (c.waypoints && c.waypoints.length)) continue;
            const i = idxOf(c.orbiting);
            if (i === undefined || g.galaxy.stars[i].ownedByPlayerId?.toString() !== pid) continue;
            if ((c.ships ?? 0) > 1) land(curSeat, c._id.toString(), i, c.ships - 1, g.state.tick);
        }
        phase = "defense";
        try {
            return await origExecTick(g, player, ...rest);
        } finally {
            phase = "defense";
        }
    };

    // ---- waypoint drops / collects during the tick ------------------------
    const wps = container.waypointActionService;
    const origWp = wps.performWaypointAction.bind(wps);
    wps.performWaypointAction = (carrier: any, star: any, waypoint: any) => {
        const pid = carrier.ownedByPlayerId?.toString();
        const seat = pid ? seatByPid.get(pid) : undefined;
        const before = carrier.ships ?? 0;
        const r = origWp(carrier, star, waypoint);
        if (seat !== undefined && game) {
            const after = carrier.ships ?? 0;
            const i = idxOf(star._id)!;
            const cid = carrier._id.toString();
            if (after < before) land(seat, cid, i, before - after, game.state.tick);
            else if (after > before)
                put(cid, { origin: i, ships: after - before, launchTick: game.state.tick, phase: "sweep" });
        }
        return r;
    };


    let lastCycle = -1;
    const snapshotCycle = () => {
        const tick = game.state.tick;
        const distMatrix = exec._pairDistances(game);
        for (const seat of admiralSeats) {
            const player = game.galaxy.players[seat];
            if (player.defeated) continue;
            const pid = player._id.toString();
            const own: number[] = [];
            game.galaxy.stars.forEach((s: any, i: number) => {
                if (s.ownedByPlayerId?.toString() === pid) own.push(i);
            });
            if (!own.length) continue;
            const hsDist = container.distanceService.getHyperspaceDistance(game, player.research.hyperspace.level);
            const g = exec._shortestPathsFromOwn(game, player, distMatrix, hsDist, false);
            const S = game.galaxy.stars.length;
            const ticks = own.map((u) => own.map((v) => {
                const t = g.ticks[u * S + v];
                return Number.isFinite(t) ? Math.round(t * 10) / 10 : -1;
            }));
            emit({ type: "graph", seat, tick, own, ticks });

            const stars: Record<number, number> = {};
            for (const i of own) stars[i] = game.galaxy.stars[i].ships ?? 0;
            let transit = 0;
            let carriers = 0;
            for (const c of game.galaxy.carriers) {
                if (c.ownedByPlayerId?.toString() !== pid) continue;
                carriers++;
                if (c.waypoints?.length) transit += c.ships ?? 0;
            }
            // front = own stars an enemy can reach in one jump (executor's hostileBorder notion)
            const front: number[] = [];
            for (const i of own) {
                for (let j = 0; j < S; j++) {
                    const o = game.galaxy.stars[j].ownedByPlayerId;
                    if (!o || o.toString() === pid) continue;
                    const p = game.galaxy.players.find((pp: any) => pp._id.toString() === o.toString());
                    const r = container.distanceService.getHyperspaceDistance(game, p.research.hyperspace.level);
                    if (distMatrix[i * S + j] <= r) { front.push(i); break; }
                }
            }
            emit({ type: "stock", seat, tick, stars, transit, carriers, front, totalShips: Object.values(stars).reduce((a, b) => a + b, 0) + transit });
        }
    };

    return {
        onReset(opts: { settings?: string; seed?: number; maxTicks?: number; admiralSeats: number[] }) {
            lines = [];
            cargo.clear();
            seatByPid.clear();
            starIdx.clear();
            lastCycle = -1;
            admiralSeats = opts.admiralSeats;
            game = (env as any).game;
            game.galaxy.stars.forEach((s: any, i: number) => starIdx.set(s._id.toString(), i));
            for (const s of admiralSeats) seatByPid.set(game.galaxy.players[s]._id.toString(), s);
            emit({ type: "header", settings: opts.settings, seed: opts.seed, maxTicks: opts.maxTicks, admiralSeats,
                stars: game.galaxy.stars.length, productionTicks: game.settings.galaxy.productionTicks });
        },
        onTick() {
            const cyc = Math.floor(game.state.tick / game.settings.galaxy.productionTicks);
            if (cyc !== lastCycle) {
                snapshotCycle();
                lastCycle = cyc;
            }
        },
        flush(): string[] {
            snapshotCycle();
            emit({ type: "end", tick: game.state.tick, standings: env.standings() });
            const out = lines;
            lines = [];
            return out;
        },
    };
}

if (require.main === module) {
    const [settings, seedS, maxTicksS, seatsS, out] = process.argv.slice(2);
    const seed = Number(seedS ?? 1);
    const maxTicks = Number(maxTicksS ?? 700);
    const admiralSeats = (seatsS ?? "0").split(",").map(Number);
    (async () => {
        const env = new AdmiralEnv();
        const audit = attachAudit(env);
        const t0 = Date.now();
        let res = await env.reset({ settings, seed, maxTicks, fog: process.env.AUDIT_FOG !== "0", cycleOnly: true, admiralSeats, agents: [] } as any);
        audit.onReset({ settings, seed, maxTicks, admiralSeats });
        while (!res.done) {
            audit.onTick();
            for (const s of res.seats) {
                if (admiralSeats.includes(s)) await env.actAdmiral(s, {});
                else await env.act(s, {} as any);
            }
            res = await env.step();
        }
        const lines = audit.flush();
        fs.writeFileSync(out, lines.join("\n") + "\n");
        console.log(`wrote ${lines.length} lines to ${out} (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
        process.exit(0);
    })().catch((e) => {
        console.error(e);
        process.exit(1);
    });
}
