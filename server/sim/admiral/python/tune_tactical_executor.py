#!/usr/bin/env python3
"""Multi-fidelity mirror-paired hyperparameter tuner for `TacticalExecutorConfig`.

Supports three optimization backends:
  - `optuna`  (TPE / CMA-ES via `pip install optuna`, recommended lightweight backend)
  - `vizier`  (Open-source Google Vizier via `pip install google-vizier`)
  - `evo`     (Zero-dependency built-in (mu+lambda) Gaussian evolutionary search)

Uses Common Random Numbers (fixed mirror `--swap-seats` seed banks) with 2-stage
screening (`--screen-pairs` -> `--full-pairs`) against the frozen static baseline
(`--opponent-baseline v1`) and optional final verification on strictly held-out
validation seeds (`--val-first-seed`, `--val-pairs`).

Example (run from `server/`):
    python3 sim/admiral/python/tune_tactical_executor.py \
      --backend optuna \
      --checkpoint data/baselines/runA_ema490.pt \
      --opponent data/baselines/runA_ema490.pt \
      --opponent-baseline v1 \
      --trials 60 --screen-pairs 16 --full-pairs 40 \
      --val-pairs 60 --workers 16 \
      --out-dir data/tuner_run1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ADMIRAL_PY = Path(__file__).resolve().parent
if str(ADMIRAL_PY) not in sys.path:
    sys.path.insert(0, str(ADMIRAL_PY))

from admiral_rollout import evaluate_suite

# Search space: (kind, lo, hi, default)
SEARCH_SPACE: dict[str, tuple[str, float, float, float]] = {
    # Specialist economy
    "mineralExtractorMinSavings": ("int", 80, 320, 150),
    "mineralExtractorEcoMinSavings": ("int", 100, 360, 180),
    "mineralExtractorMinBudget": ("int", 150, 450, 250),
    "mineralExtractorWgMinCost": ("int", 200, 500, 300),
    "siegeBreakerReqMin": ("int", 25, 80, 40),
    "siegeBreakerProactiveMinShips": ("int", 40, 140, 70),
    "colonelMinShips": ("int", 45, 150, 75),
    "infiltratorMinShips": ("int", 45, 150, 75),
    "lieutenantMinShips": ("int", 55, 180, 90),
    # Expansion & subtree sizing
    "frontierNearMult": ("float", 1.2, 3.6, 2.4),
    "frontierMidMult": ("float", 1.1, 2.6, 1.75),
    "backlinePenalty": ("float", 0.35, 1.0, 0.72),
    "binaryStarClaimMult": ("float", 1.0, 2.4, 1.45),
    "highNatResClaimMult": ("float", 1.0, 2.0, 1.3),
    "maxSubtreeSeedShips": ("int", 2, 7, 5),
    "pathfinderMinSubtree": ("int", 1, 4, 2),
    "explorerMinSubtree": ("int", 2, 5, 3),
    "maxClaimReserveCarriers": ("int", 3, 10, 6),
    # Combat & border deterrence
    "borderGuardCap": ("int", 8, 45, 22),
    "borderGuardFrac": ("float", 0.05, 0.35, 0.15),
    # Ship-count targets on own stars (see docs/admiral/LOGISTICS_AUDIT.md)
    "garrisonBaseCap": ("int", 15, 80, 40),
    "garrisonBaseFrac": ("float", 0.05, 0.4, 0.2),
    "logisticsFillBase": ("int", 0, 50, 20),
    "logisticsFillStrikeFrac": ("float", 0.2, 1.2, 0.65),
    "logisticsFillDesireShips": ("float", 0.0, 60.0, 25.0),
    "logisticsHubWant": ("int", 0, 100, 40),
    "logisticsStockpileMin": ("int", 2, 20, 8),
    "logisticsStockpileProdFrac": ("float", 0.2, 1.5, 0.7),
    "logisticsFillEmaAlpha": ("float", 0.05, 1.0, 1.0),
    "invasionKeepFillFrac": ("float", 0.0, 1.0, 0.0),
}

# Named subsets for --params.
PARAM_GROUPS = {
    "ship_targets": [
        "borderGuardCap",
        "borderGuardFrac",
        "garrisonBaseCap",
        "garrisonBaseFrac",
        "logisticsFillBase",
        "logisticsFillStrikeFrac",
        "logisticsFillDesireShips",
        "logisticsHubWant",
        "logisticsStockpileMin",
        "logisticsStockpileProdFrac",
        "logisticsFillEmaAlpha",
        "invasionKeepFillFrac",
    ],
}

# Parameters held at their defaults when --params narrows the search.
FIXED: dict = {}


def restrict_search_space(spec: str | None) -> None:
    """Search only the named parameters (comma list and/or PARAM_GROUPS names)."""
    global SEARCH_SPACE, FIXED
    if not spec:
        return
    keys: list[str] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok in PARAM_GROUPS:
            keys += PARAM_GROUPS[tok]
        elif tok in SEARCH_SPACE:
            keys.append(tok)
        else:
            raise SystemExit(f"unknown parameter or group: {tok}")
    full = SEARCH_SPACE
    FIXED = {
        k: (int(v[3]) if v[0] == "int" else float(v[3]))
        for k, v in full.items()
        if k not in keys
    }
    SEARCH_SPACE = {k: full[k] for k in full if k in keys}


def default_config() -> dict:
    out = dict(FIXED)
    out.update(
        {
            k: (int(v[3]) if v[0] == "int" else float(v[3]))
            for k, v in SEARCH_SPACE.items()
        }
    )
    return out


def _round_config(raw: dict) -> dict:
    out = dict(FIXED)
    for k, (kind, lo, hi, _) in SEARCH_SPACE.items():
        val = float(raw[k])
        val = min(max(val, lo), hi)
        out[k] = int(round(val)) if kind == "int" else round(val, 4)
    return out


class MirrorEvaluator:
    """Two-stage Common-Random-Numbers evaluator against a static baseline."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.screen_seeds = list(
            range(args.first_seed, args.first_seed + args.screen_pairs)
        )
        self.extra_seeds = list(
            range(
                args.first_seed + args.screen_pairs,
                args.first_seed + args.full_pairs,
            )
        )
        self.best_full_score = -1e9
        self.best_config: dict = default_config()
        self.history: list[dict] = []
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "trials.jsonl"

    def _run_seeds(self, cfg: dict, seeds: list[int]) -> dict:
        return evaluate_suite(
            seeds=seeds,
            checkpoint=self.args.checkpoint,
            opponent=self.args.opponent,
            opponent_baseline=self.args.opponent_baseline,
            executor_config=cfg,
            workers=self.args.workers,
            max_ticks=self.args.max_ticks,
            swap_seats=True,
        )

    def score_of(self, summary: dict) -> float:
        pl_adv = float(summary.get("place_advantage", 0.0))
        if self.args.win_weight > 0.0:
            win_adv = float(summary.get("admiral_win_rate", 0.0)) - float(
                summary.get("opponent_win_rate", 0.0)
            )
            return pl_adv + self.args.win_weight * win_adv
        return pl_adv

    def evaluate(self, trial_id: int, raw_cfg: dict) -> tuple[float, dict]:
        cfg = _round_config(raw_cfg)
        t0 = time.time()
        s1 = self._run_seeds(cfg, self.screen_seeds)
        score1 = self.score_of(s1)

        promoted = False
        final_summary = s1
        final_score = score1
        # Promote to Stage 2 (full seed bank) if within threshold of current best
        if (
            self.extra_seeds
            and (
                trial_id == 0
                or score1 >= self.best_full_score - self.args.promote_margin
            )
        ):
            promoted = True
            s2 = self._run_seeds(cfg, self.extra_seeds)
            n1 = len(self.screen_seeds)
            n2 = len(self.extra_seeds)
            w1, w2 = n1 / (n1 + n2), n2 / (n1 + n2)
            comb_pl_adv = w1 * s1["place_advantage"] + w2 * s2["place_advantage"]
            comb_se = float(
                np.sqrt(
                    (w1 * s1["place_advantage_se"]) ** 2
                    + (w2 * s2["place_advantage_se"]) ** 2
                )
            )
            final_summary = {
                "games": s1["games"] + s2["games"],
                "seed_pairs": n1 + n2,
                "admiral_mean_place": w1 * s1["admiral_mean_place"]
                + w2 * s2["admiral_mean_place"],
                "opponent_mean_place": w1 * s1["opponent_mean_place"]
                + w2 * s2["opponent_mean_place"],
                "admiral_win_rate": w1 * s1["admiral_win_rate"]
                + w2 * s2["admiral_win_rate"],
                "opponent_win_rate": w1 * s1["opponent_win_rate"]
                + w2 * s2["opponent_win_rate"],
                "place_advantage": comb_pl_adv,
                "place_advantage_se": comb_se,
            }
            final_score = self.score_of(final_summary)

        if (promoted or not self.extra_seeds) and final_score > self.best_full_score:
            self.best_full_score = final_score
            self.best_config = dict(cfg)
            (self.out_dir / "best_config.json").write_text(
                json.dumps(self.best_config, indent=2) + "\n"
            )

        rec = {
            "trial": trial_id,
            "promoted": promoted,
            "score": round(final_score, 4),
            "screen_score": round(score1, 4),
            "place_advantage": round(float(final_summary["place_advantage"]), 4),
            "place_advantage_se": round(
                float(final_summary["place_advantage_se"]), 4
            ),
            "admiral_win_rate": round(float(final_summary["admiral_win_rate"]), 4),
            "sec": round(time.time() - t0, 1),
            "config": cfg,
        }
        self.history.append(rec)
        with self.log_path.open("a") as fp:
            fp.write(json.dumps(rec) + "\n")
        print(
            f"[trial {trial_id:03d}] promoted={promoted} score={final_score:+.3f} "
            f"PlAdv={rec['place_advantage']:+.3f}±{rec['place_advantage_se']:.3f} "
            f"win={rec['admiral_win_rate']*300:.1f}% ({rec['sec']}s)",
            flush=True,
        )
        return final_score, rec


def run_optuna(evaluator: MirrorEvaluator, trials: int, seed: int) -> None:
    import optuna

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(default_config())

    def objective(trial):
        cfg = {}
        for k, (kind, lo, hi, _) in SEARCH_SPACE.items():
            if kind == "int":
                cfg[k] = trial.suggest_int(k, int(lo), int(hi))
            else:
                cfg[k] = trial.suggest_float(k, float(lo), float(hi))
        score, _ = evaluator.evaluate(trial.number, cfg)
        return score

    study.optimize(objective, n_trials=trials)


def run_vizier(evaluator: MirrorEvaluator, trials: int, seed: int) -> None:
    from vizier.service import clients, pyvizier as vz

    problem = vz.ProblemStatement()
    root = problem.search_space.root
    for k, (kind, lo, hi, _) in SEARCH_SPACE.items():
        if kind == "int":
            root.add_int_param(k, int(lo), int(hi))
        else:
            root.add_float_param(k, float(lo), float(hi))
    problem.metric_information.append(
        vz.MetricInformation(name="score", goal=vz.ObjectiveMetricGoal.MAXIMIZE)
    )
    study_config = vz.StudyConfig.from_problem(problem)
    study_config.algorithm = "DEFAULT"
    study = clients.Study.from_study_config(
        study_config, owner="admiral", study_id=f"tactical_exec_{seed}"
    )

    for tid in range(trials):
        if tid == 0:
            cfg = default_config()
            score, _ = evaluator.evaluate(tid, cfg)
            continue
        suggestions = study.suggest(count=1)
        s = suggestions[0]
        cfg = {k: s.parameters[k].value for k in SEARCH_SPACE}
        score, _ = evaluator.evaluate(tid, cfg)
        s.complete(vz.Measurement(metrics={"score": score}))


def run_evo(evaluator: MirrorEvaluator, trials: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    # Trial 0: default baseline config
    score0, _ = evaluator.evaluate(0, default_config())
    archive: list[tuple[float, dict]] = [(score0, default_config())]

    for tid in range(1, trials):
        # Pick elite parent from top 3 and apply Gaussian perturbation on 3-6 keys
        archive.sort(key=lambda x: x[0], reverse=True)
        parent = dict(archive[int(rng.integers(0, min(3, len(archive))))][1])
        keys = list(SEARCH_SPACE.keys())
        n_mut = int(rng.integers(3, min(7, len(keys) + 1)))
        for k in rng.choice(keys, size=n_mut, replace=False):
            _, lo, hi, _ = SEARCH_SPACE[k]
            sigma = 0.18 * (hi - lo)
            parent[k] = float(parent[k]) + float(rng.normal(0.0, sigma))
        score, rec = evaluator.evaluate(tid, parent)
        archive.append((score, rec["config"]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mirror-paired hyperparameter tuner for TacticalExecutorConfig."
    )
    parser.add_argument(
        "--backend",
        default="evo",
        choices=["optuna", "vizier", "evo"],
        help="Optimization backend (default: evo; use optuna or vizier if installed).",
    )
    parser.add_argument(
        "--checkpoint",
        default="data/baselines/runA_ema490.pt",
        help="Admiral checkpoint for learner seats.",
    )
    parser.add_argument(
        "--opponent",
        default="data/baselines/runA_ema490.pt",
        help="Opponent checkpoint (recommended: same as --checkpoint with --opponent-baseline v1).",
    )
    parser.add_argument(
        "--opponent-baseline",
        default="v1",
        choices=["v1", "none"],
        help="Frozen static baseline for opponent seats (default: v1).",
    )
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--screen-pairs", type=int, default=16)
    parser.add_argument("--full-pairs", type=int, default=40)
    parser.add_argument("--first-seed", type=int, default=940_000)
    parser.add_argument(
        "--promote-margin",
        type=float,
        default=0.12,
        help="Promote Stage-1 trials within this margin of best Stage-2 score.",
    )
    parser.add_argument(
        "--win-weight",
        type=float,
        default=0.0,
        help="Optional weight on (admiral_win_rate - opp_win_rate) added to place_advantage.",
    )
    parser.add_argument("--val-first-seed", type=int, default=950_000)
    parser.add_argument(
        "--val-pairs",
        type=int,
        default=0,
        help="If > 0, run final untouched held-out validation bank on best_config.json.",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-ticks", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data/tuner_run")
    parser.add_argument(
        "--params",
        default=None,
        help="Search only these parameters (comma list, or a group: "
        + ", ".join(PARAM_GROUPS)
        + "); the rest stay at their defaults.",
    )
    args = parser.parse_args()
    restrict_search_space(args.params)
    if args.opponent_baseline == "none":
        args.opponent_baseline = None

    evaluator = MirrorEvaluator(args)
    if args.backend == "optuna":
        run_optuna(evaluator, args.trials, args.seed)
    elif args.backend == "vizier":
        run_vizier(evaluator, args.trials, args.seed)
    else:
        run_evo(evaluator, args.trials, args.seed)

    print("\n=== BEST CONFIG ===", flush=True)
    print(json.dumps(evaluator.best_config, indent=2), flush=True)

    if args.val_pairs > 0:
        val_seeds = list(
            range(args.val_first_seed, args.val_first_seed + args.val_pairs)
        )
        val_summary = evaluator._run_seeds(evaluator.best_config, val_seeds)
        (evaluator.out_dir / "validation_summary.json").write_text(
            json.dumps(val_summary, indent=2) + "\n"
        )
        print("\n=== HELD-OUT VALIDATION ===", flush=True)
        print(json.dumps(val_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
