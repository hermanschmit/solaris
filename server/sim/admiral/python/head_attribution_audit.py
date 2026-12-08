#!/usr/bin/env python3
"""Axis 6 Diagnostic: Zero-Head / Prior-Only Ablation for AdmiralNet.

Creates temporary checkpoints in /dev/shm/admiral_work where one head group's
final linear layer is zeroed (reverting that head to its built-in domain prior)
and evaluates each ablated checkpoint via mirror-paired --swap-seats against
the frozen static v1 baseline on seeds 940000..940039 (or custom range).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ADMIRAL_PY = Path(__file__).resolve().parent
if str(ADMIRAL_PY) not in sys.path:
    sys.path.insert(0, str(ADMIRAL_PY))

from admiral_rollout import evaluate_suite

HEAD_GROUPS: dict[str, list[str]] = {
    "frontier": ["frontier_head"],
    "posture": ["posture_head"],
    "target": ["target_none_head", "target_emp_head"],
    "budget": ["budget_head"],
    "knobs": ["knob_head"],
    "research": ["research_keep_head", "research_tech_head"],
    "spec": ["spec_head", "spec_star_head"],
    "belief": ["belief_head"],
}


def make_ablated_checkpoint(src_ckpt: Path, group: str, dst_ckpt: Path) -> int:
    payload = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    prefixes = HEAD_GROUPS[group]
    zeroed = 0
    for k, v in sd.items():
        if any(k.startswith(p + ".") for p in prefixes):
            if k.endswith(".weight") or k.endswith(".bias"):
                sd[k] = torch.zeros_like(v)
                zeroed += 1
    # Restore canonical prior biases so zeroing reverts cleanly to built-in priors
    if group == "posture" and "posture_head.2.bias" in sd:
        sd["posture_head.2.bias"][0] = 1.8
    if group == "target" and "target_none_head.2.bias" in sd:
        sd["target_none_head.2.bias"].fill_(1.6)
    if group == "research" and "research_keep_head.2.bias" in sd:
        sd["research_keep_head.2.bias"].fill_(0.5)
    if group == "spec" and "spec_head.2.bias" in sd:
        sd["spec_head.2.bias"][0] = 3.0
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dst_ckpt)
    return zeroed


def main() -> None:
    p = argparse.ArgumentParser(description="Axis 6 Zero-Head Attribution Audit")
    p.add_argument("--checkpoint", default="data/baselines/runA_ema490.pt")
    p.add_argument("--opponent", default="data/baselines/runA_ema490.pt")
    p.add_argument("--opponent-baseline", default="v1")
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--first-seed", type=int, default=940000)
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--groups", nargs="*", default=list(HEAD_GROUPS.keys()))
    p.add_argument("--work-dir", default="/dev/shm/admiral_work/head_audit")
    p.add_argument("--out", default="/opt/admiral/logs/head_audit.jsonl")
    args = p.parse_args()

    src = Path(args.checkpoint)
    work = Path(args.work_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.first_seed, args.first_seed + args.games))

    for grp in args.groups:
        dst = work / f"{src.stem}_no_{grp}.pt"
        n_zero = make_ablated_checkpoint(src, grp, dst)
        t0 = time.time()
        summary = evaluate_suite(
            seeds=seeds,
            checkpoint=dst,
            opponent=args.opponent,
            opponent_baseline=args.opponent_baseline,
            workers=args.workers,
            swap_seats=True,
        )
        dt = time.time() - t0
        rec = {
            "checkpoint": str(src),
            "ablated_group": grp,
            "tensors_zeroed": n_zero,
            "elapsed_s": round(dt, 1),
            "metrics": summary,
        }
        with out_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[no_{grp:8s}] PlAdv={summary['place_advantage']:+.3f}±{summary['place_advantage_se']:.3f} "
            f"mean_pl={summary['admiral_mean_place']:.3f} "
            f"win={summary['admiral_win_rate']*300:.1f}% ({dt:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
