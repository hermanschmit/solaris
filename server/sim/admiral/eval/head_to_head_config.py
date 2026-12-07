"""Play TacticalExecutorConfig variants head-to-head against a baseline config.

    python3 sim/admiral/eval/head_to_head_config.py out.jsonl variants.json \
        --pairs 16 --first-seed 960000 --max-ticks 800

Both sides run the same AdmiralNet (default: untrained), so only the executor
config differs. Each seed is played twice with the seats swapped. variants.json
maps a name to config overrides; --baseline is a JSON file of overrides for the
other side (default: none, i.e. the current defaults).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from admiral_rollout import evaluate_suite  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("variants")
p.add_argument("--baseline", default=None)
p.add_argument("--checkpoint", default="untrained")
p.add_argument("--pairs", type=int, default=16)
p.add_argument("--first-seed", type=int, default=960_000)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--max-ticks", type=int, default=800)
a = p.parse_args()

variants = json.load(open(a.variants))
base = json.load(open(a.baseline)) if a.baseline else {}
seeds = list(range(a.first_seed, a.first_seed + a.pairs))
for name, over in variants.items():
    s = evaluate_suite(
        seeds=seeds,
        checkpoint=a.checkpoint,
        opponent=a.checkpoint,
        # A non-empty dict, so the rival seats get exactly `base`.
        executor_config=dict(over) or {"holdMinMult": 0.15},
        opponent_executor_config=dict(base) or {"holdMinMult": 0.15},
        workers=a.workers,
        max_ticks=a.max_ticks,
        swap_seats=True,
    )
    rec = {"variant": name, "overrides": over, "baseline": base, **{k: s.get(k) for k in (
        "place_advantage", "place_advantage_se", "admiral_mean_place",
        "opponent_mean_place", "admiral_win_rate", "opponent_win_rate",
        "admiral_top3_rate", "opponent_top3_rate", "games")}}
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
