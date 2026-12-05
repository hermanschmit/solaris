"""Compare TacticalExecutorConfig variants on the same mirrored seed bank.

    python3 sim/admiral/eval/ablate_executor_config.py out.jsonl variants.json \
        --checkpoint untrained --opponent untrained --pairs 16 --first-seed 950000

variants.json maps a name to config overrides on top of the defaults, e.g.
{"default": {}, "keep": {"invasionKeepFillFrac": 0.6}}. Each variant plays the
same seeds with seats swapped against the frozen v1 baseline (as the tuner does).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from admiral_rollout import evaluate_suite  # noqa: E402
from tune_tactical_executor import default_config  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("variants")
p.add_argument("--checkpoint", default="untrained")
p.add_argument("--opponent", default="untrained")
p.add_argument("--pairs", type=int, default=16)
p.add_argument("--first-seed", type=int, default=950_000)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--max-ticks", type=int, default=600)
a = p.parse_args()

variants = json.load(open(a.variants))
seeds = list(range(a.first_seed, a.first_seed + a.pairs))
for name, over in variants.items():
    cfg = default_config()
    cfg.update(over)
    s = evaluate_suite(
        seeds=seeds,
        checkpoint=a.checkpoint,
        opponent=a.opponent,
        opponent_baseline="v1",
        executor_config=cfg,
        workers=a.workers,
        max_ticks=a.max_ticks,
        swap_seats=True,
    )
    rec = {"variant": name, "overrides": over, **{k: s.get(k) for k in (
        "place_advantage", "place_advantage_se", "admiral_mean_place",
        "opponent_mean_place", "admiral_win_rate", "opponent_win_rate", "games")}}
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
