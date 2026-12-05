"""Noise in the logistics fill target ("want") of border stars.

    python3 analyze_want.py "/tmp/lw/net/*.jsonl" [...]

Needs audit files recorded with AUDIT_WANT=1.
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np


def ema(x, n):
    a = 2 / (n + 1)
    out = np.empty_like(x)
    m = x[0]
    for i, v in enumerate(x):
        m = a * v + (1 - a) * m
        out[i] = m
    return out


for pat in sys.argv[1:]:
    series = defaultdict(list)
    for f in sorted(glob.glob(pat)):
        for line in open(f):
            x = json.loads(line)
            if x["type"] == "want":
                series[(f, x["seat"], x["star"])].append(x)
    steps = []          # relative tick-to-tick change
    steps_cb = []       # same, at cycle boundaries only
    resid = {5: [], 20: []}
    flips = {"raw": 0, "ema5": 0, "ema20": 0}
    ticks = 0
    share_desire = []
    for k, xs in series.items():
        xs.sort(key=lambda r: r["tick"])
        # contiguous runs of consecutive ticks only
        runs, cur = [], [xs[0]]
        for a, b in zip(xs, xs[1:]):
            if b["tick"] == a["tick"] + 1:
                cur.append(b)
            else:
                runs.append(cur)
                cur = [b]
        runs.append(cur)
        for r in runs:
            if len(r) < 10:
                continue
            w = np.array([z["want"] for z in r], float)
            c = np.array([z["current"] for z in r], float)
            t = np.array([z["tick"] for z in r])
            share_desire += [25 * z["desire"] / z["want"] for z in r if z["want"] > 0]
            d = np.abs(np.diff(w)) / np.maximum(w[:-1], 1)
            steps += list(d)
            steps_cb += list(d[(t[1:] % 20) == 1])
            for n in (5, 20):
                e = ema(w, n)
                resid[n] += list(np.abs(w - e) / np.maximum(e, 1))
            for name, ww in (("raw", w), ("ema5", ema(w, 5)), ("ema20", ema(w, 20))):
                sink = (ww - c) >= 5
                flips[name] += int(np.sum(sink[1:] != sink[:-1]))
            ticks += len(r)
    s = np.array(steps)
    print(pat, f"border-star ticks={ticks} stars={len(series)}")
    print(f"  tick-to-tick |change| / want: median {np.median(s):.3f}  p90 {np.percentile(s, 90):.3f}  "
          f"share of ticks changing >10%: {np.mean(s > 0.10):.3f}  >25%: {np.mean(s > 0.25):.3f}")
    if steps_cb:
        cb = np.array(steps_cb)
        print(f"  at cycle boundaries (new AdmiralNet decision): median {np.median(cb):.3f}  p90 {np.percentile(cb, 90):.3f}")
    for n in (5, 20):
        r = np.array(resid[n])
        print(f"  distance from {n}-tick EMA: median {np.median(r):.3f}  p90 {np.percentile(r, 90):.3f}")
    print(f"  desire term share of want: median {np.median(share_desire):.2f}")
    print(f"  sink on/off switches per 100 border-star ticks: raw {100*flips['raw']/ticks:.1f}  "
          f"ema5 {100*flips['ema5']/ticks:.1f}  ema20 {100*flips['ema20']/ticks:.1f}")
