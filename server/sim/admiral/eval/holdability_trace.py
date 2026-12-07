"""Head-to-head games with a star-ownership trace, to see *why* a config wins.

    python3 sim/admiral/eval/holdability_trace.py trace_dir variant.json \
        --pairs 8 --first-seed 960000 --max-ticks 800

Plays the same games as head_to_head_config.py (variant config vs current
defaults, seats swapped) and writes one JSON per game with each Admiral seat's
owned-star list every production cycle. Then prints, per side:
  stars lost to another player per seat, peak and final star counts, and
  "thin" stars: own stars with at most one other own star within 2 light years.
"""
import argparse
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import admiral_env  # noqa: E402
from admiral_rollout import evaluate_suite  # noqa: E402

_orig_reset = admiral_env.AdmiralEnv.reset
_orig_step = admiral_env.AdmiralEnv.step
TRACE_DIR = None


def _reset(self, *args, **kw):
    r = _orig_reset(self, *args, **kw)
    cfgs = kw.get("executor_configs") or {}
    self._trace = {
        "seed": int(kw.get("seed", 0)),
        "variant": sorted(int(s) for s, c in cfgs.items() if any(
            k.startswith("hold") and k != "holdMinMult" and v for k, v in c.items())),
        "admirals": sorted(int(s) for s in kw.get("admiral_seats") or []),
        "cycles": [],
    }
    hdr = self.header()
    self._trace["xy"] = [[s["x"], s["y"]] for s in hdr["stars"]] if "stars" in hdr else None
    self._trace["ly"] = hdr.get("lightYear")
    self._sample(r)
    return r


def _sample(self, r):
    for seat in r.get("seats", []) or self._trace["admirals"]:
        try:
            tf = self.observe(int(seat), truth_frame=True)["truthFrame"]
            self._trace["cycles"].append([tf["tick"], tf["owner"]])
            return
        except Exception:
            continue


def _step(self):
    r = _orig_step(self)
    self._sample(r)
    if r.get("done"):
        t = self._trace
        name = f"g{t['seed']}_{'-'.join(map(str, t['variant']))}.json"
        with open(os.path.join(TRACE_DIR, name), "w") as f:
            json.dump(t, f)
    return r


admiral_env.AdmiralEnv.reset = _reset
admiral_env.AdmiralEnv.step = _step
admiral_env.AdmiralEnv._sample = _sample


def analyze(trace_dir):
    side = {"variant": [], "baseline": []}
    for fn in glob.glob(os.path.join(trace_dir, "*.json")):
        t = json.load(open(fn))
        cyc = t["cycles"]
        xy, ly = t.get("xy"), t.get("ly") or 50
        for seat in t["admirals"]:
            key = "variant" if seat in t["variant"] else "baseline"
            lost, peak, thin = 0, 0, []
            prev = None
            for _, owner in cyc:
                mine = [i for i, o in enumerate(owner) if o == seat]
                peak = max(peak, len(mine))
                if prev is not None:
                    lost += sum(1 for i in prev if owner[i] >= 0 and owner[i] != seat)
                prev = mine
                if xy and mine:
                    n_thin = 0
                    for i in mine:
                        nb = sum(1 for j in mine if j != i and math.dist(xy[i], xy[j]) <= 2 * ly)
                        n_thin += nb <= 1
                    thin.append(n_thin / len(mine))
            final = len(prev or [])
            side[key].append(dict(lost=lost, peak=peak, final=final,
                                  thin=sum(thin) / len(thin) if thin else float("nan")))
    for k, rows in side.items():
        if not rows:
            continue
        n = len(rows)
        avg = lambda f: sum(r[f] for r in rows) / n  # noqa: E731
        print(f"{k:9s} seats {n:3d}  stars lost {avg('lost'):6.1f}  peak {avg('peak'):5.1f}"
              f"  final {avg('final'):5.1f}  thin share {avg('thin'):.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace_dir")
    p.add_argument("variant")
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--first-seed", type=int, default=960_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-ticks", type=int, default=800)
    p.add_argument("--analyze-only", action="store_true")
    a = p.parse_args()
    TRACE_DIR = a.trace_dir
    os.makedirs(TRACE_DIR, exist_ok=True)
    if not a.analyze_only:
        over = json.load(open(a.variant))
        s = evaluate_suite(
            seeds=list(range(a.first_seed, a.first_seed + a.pairs)),
            checkpoint="untrained", opponent="untrained",
            executor_config=over, opponent_executor_config={"holdMinMult": 0.15},
            workers=a.workers, max_ticks=a.max_ticks, swap_seats=True)
        print(json.dumps({k: s.get(k) for k in ("place_advantage", "place_advantage_se", "games")}))
    analyze(TRACE_DIR)
