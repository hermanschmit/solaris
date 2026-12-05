"""Compare Admiral's ship repositioning with a min-cost transport solution.

    python3 analyze_logistics.py out.json audit1.jsonl [audit2.jsonl ...]

For every Admiral seat and every window (one production cycle, and five cycles)
it takes the ships the executor moved between its own stars, works out the net
change in ship balance per star, and solves the transportation problem that
produces the same net change at least cost (ship-ticks on the executor's own
travel-time graph at the start of the window). Reports:

  ratio      executor ship-ticks / optimal ship-ticks for the same net change
  gross/net  ships moved / ships that needed to move
  passthru   share of moved ships that went through a star that both sent and
             received in the window (relays and cross-hauling)
  flips      stars that were a net receiver in one cycle and a net sender in the next
  sink_jacc  overlap (Jaccard) of the set of destination stars between consecutive cycles
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import linprog

REPOSITION = {"logistics", "sweep", "defense", "evacuate", "reroute"}


def transport_cost(net, cost):
    """Min-cost transport: net[i] > 0 receives, < 0 sends. cost[i][j] ticks."""
    src = [i for i, v in net.items() if v < 0]
    dst = [j for j, v in net.items() if v > 0]
    if not src or not dst:
        return 0.0
    supply = np.array([-net[i] for i in src], float)
    demand = np.array([net[j] for j in dst], float)
    tot = min(supply.sum(), demand.sum())
    # scale the bigger side down so the problem is balanced
    supply *= tot / supply.sum()
    demand *= tot / demand.sum()
    c = np.array([[cost(i, j) for j in dst] for i in src], float).ravel()
    ns, nd = len(src), len(dst)
    A_eq = []
    b_eq = []
    for a in range(ns):
        row = np.zeros(ns * nd)
        row[a * nd:(a + 1) * nd] = 1
        A_eq.append(row)
        b_eq.append(supply[a])
    for b in range(nd):
        row = np.zeros(ns * nd)
        row[b::nd] = 1
        A_eq.append(row)
        b_eq.append(demand[b])
    r = linprog(c, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=(0, None), method="highs")
    return float(r.fun) if r.success else float("nan")


def analyze(path):
    L = [json.loads(x) for x in open(path)]
    hdr = L[0]
    P = hdr["productionTicks"]
    graphs = defaultdict(dict)  # seat -> cycle -> (own, ticks)
    stocks = defaultdict(dict)
    flows = defaultdict(list)
    launches = defaultdict(list)
    for x in L:
        if x["type"] == "graph":
            graphs[x["seat"]][x["tick"] // P] = x
        elif x["type"] == "stock":
            stocks[x["seat"]][x["tick"] // P] = x
        elif x["type"] == "flow":
            flows[x["seat"]].append(x)
        elif x["type"] == "launch":
            launches[x["seat"]].append(x)
    end = L[-1]
    out = []
    for seat in sorted(graphs):
        rows = []
        for W in (1, 5):
            cycles = sorted(graphs[seat])
            for c0 in cycles[::W]:
                # travel ticks: best value seen in any cycle of the window where both stars were own
                gs = [graphs[seat][c] for c in range(c0, c0 + W) if c in graphs[seat]]
                best = {}
                for g in gs:
                    T = g["ticks"]
                    for a, i in enumerate(g["own"]):
                        for b, j in enumerate(g["own"]):
                            t = T[a][b]
                            if t >= 0 and t < best.get((i, j), 1e9):
                                best[(i, j)] = t
                # close under relays (a star pair may only be linked through stars owned at different times)
                nodes = sorted({i for (i, _) in best})
                ix = {v: k for k, v in enumerate(nodes)}
                D = np.full((len(nodes), len(nodes)), np.inf)
                np.fill_diagonal(D, 0)
                for (i, j), t in best.items():
                    D[ix[i], ix[j]] = min(D[ix[i], ix[j]], t)
                for k in range(len(nodes)):
                    D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
                best = {(i, j): float(D[ix[i], ix[j]]) for i in nodes for j in nodes if np.isfinite(D[ix[i], ix[j]])}

                def cost(i, j):
                    return 0.0 if i == j else best.get((i, j), 999.0)

                fl = [f for f in flows[seat]
                      if f["phase"] in REPOSITION and c0 * P <= f["launchTick"] < (c0 + W) * P]
                fl_ok = [f for f in fl if (f["origin"], f["dest"]) in best]
                if not fl_ok:
                    continue
                net = defaultdict(float)
                inn = defaultdict(float)
                outt = defaultdict(float)
                actual = 0.0
                gross = 0.0
                elapsed = 0.0
                for f in fl_ok:
                    net[f["origin"]] -= f["ships"]
                    net[f["dest"]] += f["ships"]
                    outt[f["origin"]] += f["ships"]
                    inn[f["dest"]] += f["ships"]
                    actual += f["ships"] * cost(f["origin"], f["dest"])
                    elapsed += f["ships"] * (f["arriveTick"] - f["launchTick"])
                    gross += f["ships"]
                need = sum(v for v in net.values() if v > 0)
                opt = transport_cost(net, cost)
                passthru = sum(min(inn[s], outt[s]) for s in inn)
                rows.append(dict(window=W, cycle=c0, flows=len(fl_ok), skipped=len(fl) - len(fl_ok),
                                 gross=gross, need=need, actual=actual, opt=opt, elapsed=elapsed,
                                 passthru=passthru))
        # per-cycle structure: flips and sink stability
        cyc_net = defaultdict(lambda: defaultdict(float))
        cyc_dst = defaultdict(set)
        for f in flows[seat]:
            if f["phase"] not in REPOSITION:
                continue
            c = f["launchTick"] // P
            cyc_net[c][f["origin"]] -= f["ships"]
            cyc_net[c][f["dest"]] += f["ships"]
            cyc_dst[c].add(f["dest"])
        flips = 0
        signed = 0
        jac = []
        cs = sorted(cyc_net)
        for a, b in zip(cs, cs[1:]):
            if b != a + 1:
                continue
            for s, v in cyc_net[a].items():
                w = cyc_net[b].get(s, 0)
                if v > 0 and w != 0:
                    signed += 1
                    if w < 0:
                        flips += 1
            A, B = cyc_dst[a], cyc_dst[b]
            if A | B:
                jac.append(len(A & B) / len(A | B))
        # where ships sit
        front_share = []
        transit_share = []
        for c, s in sorted(stocks[seat].items()):
            tot = s["totalShips"]
            if tot <= 0:
                continue
            fr = sum(v for k, v in s["stars"].items() if int(k) in set(s["front"]))
            front_share.append((c, round(fr / tot, 3), round(s["transit"] / tot, 3), len(s["stars"]), len(s["front"]), s["carriers"]))
        ln = launches[seat]
        by_phase = defaultdict(lambda: [0, 0])
        for x in ln:
            by_phase[x["phase"]][0] += 1
            by_phase[x["phase"]][1] += x["ships"]
        out.append(dict(file=path, seed=hdr["seed"], seat=seat, rows=rows, flips=flips, receivers_next=signed,
                        sink_jaccard=float(np.mean(jac)) if jac else None, stock=front_share,
                        launches={k: v for k, v in by_phase.items()}, end_tick=end.get("tick")))
    return out


def main():
    import glob
    res = []
    for pat in sys.argv[2:]:
        for p in sorted(glob.glob(pat)) or [pat]:
            res += analyze(p)
    json.dump(res, open(sys.argv[1], "w"))
    # summary
    for W in (1, 5):
        for lo, hi, label in ((0, 10, "cycles 0-9"), (10, 25, "cycles 10-24"), (25, 99, "cycles 25+"), (0, 99, "all")):
            A = O = G = N = PT = E = 0.0
            n = 0
            for r in res:
                for row in r["rows"]:
                    if row["window"] == W and lo <= row["cycle"] < hi and row["opt"] == row["opt"]:
                        A += row["actual"]; O += row["opt"]; G += row["gross"]; N += row["need"]
                        PT += row["passthru"]; E += row["elapsed"]; n += 1
            if n:
                print(f"window={W} {label:13s} windows={n:4d} moved={G:8.0f} needed={N:8.0f} gross/net={G/max(N,1):.2f} "
                      f"ship-ticks actual={A:9.0f} optimal={O:9.0f} ratio={A/max(O,1):.2f} "
                      f"passthru={PT/max(G,1):.2f} real-elapsed/graph={E/max(A,1):.2f}")
    fl = sum(r["flips"] for r in res)
    sg = sum(r["receivers_next"] for r in res)
    jac = [r["sink_jaccard"] for r in res if r["sink_jaccard"] is not None]
    print(f"receivers that turned sender next cycle: {fl}/{sg} = {fl/max(sg,1):.2f}; mean sink Jaccard cycle-to-cycle {np.mean(jac):.2f}")
    ph = defaultdict(lambda: [0, 0])
    for r in res:
        for k, v in r["launches"].items():
            ph[k][0] += v[0]; ph[k][1] += v[1]
    print("launches by phase (count, ships):", dict(ph))


if __name__ == "__main__":
    main()
