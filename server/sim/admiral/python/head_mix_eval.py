"""Systematic decision-space head-mixing tournament between two AdmiralNet checkpoints.

Evaluates 5-gene hybrids (`S-B-K-M-F`: spatial, budget, knobs, macro, fog/belief)
between `--ckpt-a` (Model A, e.g. `data/admiral3/ema_490.pt`) and `--ckpt-b`
(Model B, e.g. `data/admiral_runB/ema_700.pt`) against `--opponent` (defaults to
`--ckpt-a`) across identical paired seeds, printing a ranked leaderboard.

Example:
    python3 sim/admiral/python/head_mix_eval.py \
        --ckpt-a data/admiral3/ema_490.pt \
        --ckpt-b data/admiral_runB/ema_700.pt \
        --games 40 --workers 12 --first-seed 920000
"""

import argparse
import json
from pathlib import Path

from admiral_agent import format_head_mix, parse_head_mix
from admiral_rollout import evaluate_suite

DEFAULT_DIAGNOSTIC_MIXES: list[tuple[str, str]] = [
    ("A-B-B-B-AB", "A spatial/closing + B eco/knobs/tech + ensemble fog"),
    ("A-B-A-A-AB", "A + B budget split + ensemble fog"),
    ("A-A-B-A-AB", "A + B tactical knobs (margin/triage) + ensemble fog"),
    ("A-A-A-B-AB", "A + B research & specialists + ensemble fog"),
    ("A-A-A-A-AB", "A + 50/50 ensemble fog beliefs only"),
    ("B-A-A-A-AB", "B spatial/targeting + A eco/knobs/tech + ensemble fog"),
]


def main():
    parser = argparse.ArgumentParser(
        description="Run a head-mixing ablation tournament between two AdmiralNet checkpoints."
    )
    parser.add_argument("--ckpt-a", required=True, help="Model A checkpoint (.pt), e.g. data/admiral3/ema_490.pt")
    parser.add_argument("--ckpt-b", required=True, help="Model B checkpoint (.pt), e.g. data/admiral_runB/ema_700.pt")
    parser.add_argument(
        "--opponent",
        default=None,
        help="Opponent Model A checkpoint (.pt); defaults to --ckpt-a.",
    )
    parser.add_argument(
        "--opponent-b",
        default=None,
        help="Optional Opponent Model B checkpoint (.pt); defaults to --ckpt-b when --opponent-mix is set.",
    )
    parser.add_argument(
        "--opponent-mix",
        default=None,
        help="Optional 5-gene head-mix spec S-B-K-M-F for the opponent (e.g. 'A-B-B-B-A').",
    )
    parser.add_argument(
        "--mix",
        action="append",
        default=[],
        help="Specific head-mix spec(s) (e.g. 'A-B-B-B-AB' or 'B=B,K=B'). Runs the 6 diagnostic hybrids if omitted.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=40,
        help="Number of galaxy seeds (plays 2x mirror games per seed when --swap-seats is enabled).",
    )
    parser.add_argument(
        "--swap-seats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Play each seed twice with learner/opponent seats swapped to cancel spawn bias (default: enabled).",
    )
    parser.add_argument("--first-seed", type=int, default=920_000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seats", type=int, default=3)
    parser.add_argument("--max-ticks", type=int, default=3000)
    parser.add_argument("--search", action="store_true", help="Enable 1-cycle lookahead planner on the hybrid.")
    parser.add_argument("--search-plans", type=int, default=4)
    parser.add_argument("--search-worlds", type=int, default=2)
    parser.add_argument("--out", default=None, help="Optional JSONL file to append each hybrid's summary.")
    args = parser.parse_args()

    opponent = args.opponent if args.opponent is not None else args.ckpt_a
    opp_mix_code = (
        format_head_mix(parse_head_mix(args.opponent_mix))
        if args.opponent_mix
        else None
    )
    opponent_b = (
        args.opponent_b
        if args.opponent_b is not None
        else (args.ckpt_b if opp_mix_code is not None else None)
    )
    seeds = list(range(args.first_seed, args.first_seed + args.games))

    if args.mix:
        mix_entries = [(format_head_mix(parse_head_mix(m)), m) for m in args.mix]
    else:
        mix_entries = [
            (format_head_mix(parse_head_mix(m)), desc)
            for m, desc in DEFAULT_DIAGNOSTIC_MIXES
        ]

    games_desc = (
        f"{args.games} seed pairs = {2 * args.games} mirror games"
        if args.swap_seats
        else f"{args.games} unpaired games"
    )
    opp_desc = (
        f"{opponent} + {opponent_b} [{opp_mix_code}]"
        if opp_mix_code and opponent_b
        else str(opponent)
    )
    print(
        f"Head-Mix Tournament ({games_desc}, seeds {seeds[0]}..{seeds[-1]}, workers={args.workers})\n"
        f"  Model A : {args.ckpt_a}\n"
        f"  Model B : {args.ckpt_b}\n"
        f"  Opponent: {opp_desc}\n",
        flush=True,
    )

    rows = []
    for code, desc in mix_entries:
        print(f"Running [{code}] ({desc}) ...", flush=True)
        summary = evaluate_suite(
            seeds=seeds,
            checkpoint=args.ckpt_a,
            checkpoint_b=args.ckpt_b,
            head_mix=code,
            opponent=opponent,
            opponent_b=opponent_b,
            opponent_head_mix=opp_mix_code,
            workers=args.workers,
            seats=args.seats,
            max_ticks=args.max_ticks,
            use_search=args.search,
            search_plans=args.search_plans,
            search_worlds=args.search_worlds,
            swap_seats=args.swap_seats,
        )
        row = {
            "mix": code,
            "opponent_mix": opp_mix_code,
            "description": desc,
            **summary,
        }
        rows.append(row)
        print(f"  -> {json.dumps(summary)}", flush=True)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "a") as fp:
                fp.write(json.dumps(row) + "\n")

    # Sort best to worst: highest 1st-place win rate first, then highest place_advantage / lowest mean_place
    rows.sort(
        key=lambda r: (
            r.get("admiral_win_rate", 0.0),
            r.get("place_advantage", -r["admiral_mean_place"]),
        ),
        reverse=True,
    )

    print("\n=== Head-Mix Leaderboard (Sorted by Win% then Place Adv.) ===")
    print(
        f"{'Mix (S-B-K-M-F)':<16} {'MeanPl':>7} {'TeamWin%':>9} {'Top3%':>7} "
        f"{'OppPl':>7} {'OppWin%':>9} {'PlAdv':>8} {'±SE':>7}  Description"
    )
    print("-" * 108)
    for r in rows:
        team_win = 100.0 * r["admiral_win_rate"] * args.seats
        opp_win = 100.0 * r.get("opponent_win_rate", 0.0) * args.seats
        top3 = 100.0 * r["admiral_top3_rate"]
        opp_pl = r.get("opponent_mean_place", float("nan"))
        adv = r.get("place_advantage", float("nan"))
        se = r.get("place_advantage_se", float("nan"))
        print(
            f"{r['mix']:<16} {r['admiral_mean_place']:>7.2f} {team_win:>8.1f}% {top3:>6.1f}% "
            f"{opp_pl:>7.2f} {opp_win:>8.1f}% {adv:>+8.2f} {se:>7.2f}  {r['description']}"
        )


if __name__ == "__main__":
    main()
