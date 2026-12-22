"""Analyze sim/researchPilot.ts output: does the next research pick change
final placement by more than the noise?

usage: python3 sim/python/analyze_research_pilot.py out1.jsonl [out2.jsonl ...]

Placement is 0 (first) to 9 (last) of 10. For each branch state (seed,
cycle) there is a table place[rep][tech]. Replicates use the same random
numbers across techs, so within a replicate techs differ only by the pick.
"""
import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]
TECHS = ["scanning", "hyperspace", "terraforming", "experimentation",
         "weapons", "banking", "manufacturing", "specialists"]

states = defaultdict(dict)
for r in rows:
    states[(r["seed"], r["cycle"])][(r["rep"], r["tech"])] = r["place"]

tables = {}
for key, d in states.items():
    reps = sorted({k[0] for k in d})
    if not all((rp, t) in d for rp in reps for t in TECHS) or len(reps) < 2:
        continue
    tables[key] = np.array([[d[(rp, t)] for t in TECHS] for rp in reps], float)

print(f"{len(rows)} rollouts, {len(tables)} complete branch states "
      f"({sorted({k[1] for k in tables})} cycles)\n")


def anova(tabs):
    # Per state two-way (rep x tech) decomposition, pooled over states.
    ss_tech = ss_rep = ss_res = 0.0
    df_tech = df_res = 0
    total = 0.0
    for t in tabs:
        R, T = t.shape
        m = t.mean()
        tech = t.mean(0) - m
        rep = t.mean(1) - m
        res = t - m - tech[None] - rep[:, None]
        ss_tech += R * (tech ** 2).sum()
        ss_rep += T * (rep ** 2).sum()
        ss_res += (res ** 2).sum()
        total += ((t - m) ** 2).sum()
        df_tech += T - 1
        df_res += (R - 1) * (T - 1)
    F = (ss_tech / df_tech) / (ss_res / df_res)
    try:
        from scipy.stats import f as fdist
        p = fdist.sf(F, df_tech, df_res)
    except ImportError:
        p = float("nan")
    return dict(share_tech=ss_tech / total, share_rep=ss_rep / total,
                share_noise=ss_res / total, F=F, p=p, df=(df_tech, df_res),
                noise_sd=np.sqrt(ss_res / df_res))


def cv_gain(tabs):
    # Leave one replicate out: pick the tech with the best mean on the other
    # replicates, score it on the held-out one, against a random pick
    # (mean over techs) and against always weapons.
    best, rand, weap, oracle = [], [], [], []
    for t in tabs:
        R = t.shape[0]
        for r in range(R):
            others = np.delete(t, r, 0).mean(0)
            b = np.flatnonzero(others == others.min())
            best.append(t[r, b].mean())
            rand.append(t[r].mean())
            weap.append(t[r, TECHS.index("weapons")])
            oracle.append(t[r].min())
    best, rand, weap, oracle = map(np.array, (best, rand, weap, oracle))
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    return dict(pick_vs_random=(best - rand).mean(), se1=se(best - rand),
                pick_vs_weapons=(best - weap).mean(), se2=se(best - weap),
                hindsight_vs_random=(oracle - rand).mean())


def split_half(tabs):
    # Rank agreement between two halves of the replicates.
    from itertools import combinations
    cors = []
    for t in tabs:
        R = t.shape[0]
        if R < 4:
            continue
        a, b = t[: R // 2].mean(0), t[R // 2:].mean(0)
        if a.std() == 0 or b.std() == 0:
            continue
        ra, rb = a.argsort().argsort(), b.argsort().argsort()
        cors.append(np.corrcoef(ra, rb)[0, 1])
    return np.mean(cors) if cors else float("nan"), len(cors)


def per_tech(tabs):
    # Paired difference of each tech from the mean of all techs.
    d = np.concatenate([t - t.mean(1, keepdims=True) for t in tabs])
    return {k: (d[:, i].mean(), d[:, i].std(ddof=1) / np.sqrt(len(d)))
            for i, k in enumerate(TECHS)}


def report(name, tabs):
    if not tabs:
        return
    a = anova(tabs)
    g = cv_gain(tabs)
    sh, n = split_half(tabs)
    print(f"== {name}: {len(tabs)} states ==")
    print(f"  variance shares: tech {a['share_tech']:.1%}, replicate "
          f"{a['share_rep']:.1%}, noise {a['share_noise']:.1%}; "
          f"F={a['F']:.2f} p={a['p']:.2g} df={a['df']}; noise sd "
          f"{a['noise_sd']:.2f} places")
    print(f"  split-half rank correlation of techs: {sh:.2f} ({n} states)")
    print(f"  held-out pick vs random tech: {g['pick_vs_random']:+.2f} ± "
          f"{g['se1']:.2f} places; vs always weapons: "
          f"{g['pick_vs_weapons']:+.2f} ± {g['se2']:.2f}; hindsight best vs "
          f"random: {g['hindsight_vs_random']:+.2f}")
    pt = per_tech(tabs)
    print("  per tech, places vs average pick (negative is better):")
    for k, (m, s) in sorted(pt.items(), key=lambda x: x[1][0]):
        print(f"    {k:16s} {m:+.2f} ± {s:.2f}")
    print()


report("all", list(tables.values()))
for c in sorted({k[1] for k in tables}):
    report(f"cycle {c}", [t for k, t in tables.items() if k[1] == c])

# Is the best tech state dependent? Leave one state out: the best fixed
# tech from other states vs the held-out state's own best (from other
# replicates).
keys = list(tables)
if len(keys) > 2:
    fixed, own = [], []
    for k in keys:
        other = np.concatenate([tables[j] - tables[j].mean(1, keepdims=True)
                                for j in keys if j != k]).mean(0)
        f = other.argmin()
        t = tables[k]
        for r in range(t.shape[0]):
            o = np.delete(t, r, 0).mean(0)
            b = np.flatnonzero(o == o.min())
            fixed.append(t[r, f] - t[r].mean())
            own.append(t[r, b].mean() - t[r].mean())
    fixed, own = np.array(fixed), np.array(own)
    print(f"best fixed tech (from other states) vs random: {fixed.mean():+.2f}"
          f" ± {fixed.std(ddof=1)/np.sqrt(len(fixed)):.2f}; state's own best "
          f"vs random: {own.mean():+.2f} ± {own.std(ddof=1)/np.sqrt(len(own)):.2f}")
    d = own - fixed
    print(f"state-specific minus fixed: {d.mean():+.2f} ± "
          f"{d.std(ddof=1)/np.sqrt(len(d)):.2f}")

# Shorter horizons: the focal seat's star and ship shares 2, 5 and 10
# cycles after the pick, with the same tech-vs-noise test and the per-tech
# shift from the average pick.
print()
for mk in ["c2", "c5", "c10"]:
    for q in ["stars", "ships"]:
        S = defaultdict(dict)
        for r in rows:
            if mk in r["marks"]:
                S[(r["seed"], r["cycle"])][(r["rep"], r["tech"])] = r["marks"][mk][q]
        tabs = []
        for d in S.values():
            reps = sorted({k[0] for k in d})
            if len(reps) >= 2 and all((a, t) in d for a in reps for t in TECHS):
                tabs.append(np.array([[d[(a, t)] for t in TECHS] for a in reps]))
        if not tabs:
            continue
        a = anova(tabs)
        sh, _ = split_half(tabs)
        pt = per_tech(tabs)
        top = sorted(pt.items(), key=lambda x: -x[1][0])
        print(f"+{mk[1:]} cycles, {q} share: F={a['F']:.2f} p={a['p']:.2g} "
              f"split-half {sh:.2f}; best {top[0][0]} {top[0][1][0]:+.4f}, "
              f"worst {top[-1][0]} {top[-1][1][0]:+.4f}")
