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
    "claimChainMaxHops": ("int", 0, 16, 12),
    "maxClaimReserveCarriers": ("int", 3, 10, 6),
    # Combat & border deterrence
    "borderGuardCap": ("int", 8, 45, 22),
    "borderGuardFrac": ("float", 0.05, 0.35, 0.15),
    # Axis 1 additive mechanisms (promoted defaults from axis1_combo.json)
    "stripNegativeWeaponCarriers": ("bool", 0, 1, 1),
    "smugglerFerryMinShips": ("int", 0, 220, 80),
    "smugglerFerryMinEta": ("int", 0, 36, 14),
    "rivalKnockoutBonus": ("float", 0.0, 1.2, 0.5),
    "frontierFurthestFirstBonus": ("float", 0.0, 1.0, 0.45),
    "voronoiBorderGuardScale": ("float", 0.0, 0.8, 0.35),
    "specialistsTechMinScience": ("int", 0, 55, 0),
    "specialistsTechTargetLevel": ("int", 0, 8, 0),
    # Tactical scenario strategy switches & scale-invariant relative thresholds
    # (promoted defaults from tactical_tuned_v2.json)
    "defensiveSpecialistTriage": ("bool", 0, 1, 1),
    "defensiveSpecMinEmpireShare": ("float", 0.01, 1.0, 0.9022),
    "explorerDefensiveRush": ("bool", 0, 1, 1),
    "explorerRushMinEmpireShare": ("float", 0.01, 1.0, 0.8427),
    "evacuateDebuffCarriers": ("bool", 0, 1, 1),
    "scuttleDebuffMinEmpireShare": ("float", 0.01, 1.0, 0.2562),
    "evacuateAvoidC2c": ("bool", 0, 1, 0),
    "multiWaveDefense": ("bool", 0, 1, 1),
    "emergencyWarpGateDefense": ("bool", 0, 1, 1),
    "emergencyWarpGateMaxCostRatio": ("float", 0.0, 2.0, 0.4137),
    "scorchedEarthDoomedStar": ("bool", 0, 1, 1),
    "demolitionControllerMinEmpireShare": ("float", 0.02, 1.0, 0.441),
    "offenseReinforcementAware": ("bool", 0, 1, 1),
    "offenseEnemyReserveWeight": ("float", 0.0, 1.0, 0.6605),
    "exactCombatAndFogSizing": ("bool", 0, 1, 1),
    "hiddenGarrisonEnemyMeanMult": ("float", 0.0, 2.5, 0.3804),
    "invasionKeepGarrisonFrac": ("float", 0.5, 1.0, 0.9516),
    "holdExposureCutoff": ("float", 0.0, 1.0, 0.75),
    "contestedClaimHedge": ("bool", 0, 1, 1),
    "contestedClaimHedgeMult": ("float", 0.0, 2.2, 1.8169),
    "warMachineLifecycle": ("bool", 0, 1, 1),
    "warMachineFreezeCycles": ("float", 0.0, 2.0, 1.9849),
    "deadStarShipRetrieval": ("bool", 0, 1, 1),
    "deadStarBuyCarrierMinShare": ("float", 0.01, 1.0, 0.0971),
    "emergencyIndustryDefense": ("bool", 0, 1, 1),
    "emergencyIndustryMaxCostRatio": ("float", 0.0, 2.0, 1.0),
    "deferForkClaimCarriers": ("bool", 0, 1, 1),
    "ecoDeficitCatchup": ("bool", 0, 1, 1),
    "ecoDeficitMaxShiftFrac": ("float", 0.0, 1.0, 0.75),
    "abortDoomedReinforcements": ("bool", 0, 1, 1),
    "reuseIdleCarriers": ("bool", 0, 1, 1),
    "idleCarrierPullMaxTicks": ("int", 0, 24, 12),
    "protectUtilitySpecialists": ("bool", 0, 1, 1),
    "afkBlitzMeta": ("bool", 0, 1, 1),
    "aiBlitzMeta": ("bool", 0, 1, 0),
    "aiEnemyReserveScale": ("float", 0.0, 1.0, 0.25),
    "aiAttackMarginScale": ("float", 0.5, 1.0, 0.72),
    "aiBorderGuardScale": ("float", 0.0, 1.0, 0.35),
    "aiPinningProbes": ("bool", 0, 1, 1),
}

# Non-redundant tactical strategy parameters searched by `--tactical-only` (and
# preferred over redundant `(bool, float)` pairs where the continuous knob smoothly
# turns the feature off at its boundary: 0.0 or 1.0).
TACTICAL_WRAPPER_BOOLS: tuple[str, ...] = (
    "defensiveSpecialistTriage",
    "explorerDefensiveRush",
    "emergencyWarpGateDefense",
    "emergencyIndustryDefense",
    "offenseReinforcementAware",
    "contestedClaimHedge",
    "ecoDeficitCatchup",
    "reuseIdleCarriers",
)

TACTICAL_SEARCH_KEYS: tuple[str, ...] = (
    "defensiveSpecMinEmpireShare",
    "explorerRushMinEmpireShare",
    "evacuateDebuffCarriers",
    "scuttleDebuffMinEmpireShare",
    "evacuateAvoidC2c",
    "multiWaveDefense",
    "emergencyWarpGateMaxCostRatio",
    "emergencyIndustryMaxCostRatio",
    "scorchedEarthDoomedStar",
    "demolitionControllerMinEmpireShare",
    "offenseEnemyReserveWeight",
    "exactCombatAndFogSizing",
    "hiddenGarrisonEnemyMeanMult",
    "invasionKeepGarrisonFrac",
    "holdExposureCutoff",
    "contestedClaimHedgeMult",
    "warMachineLifecycle",
    "warMachineFreezeCycles",
    "deadStarShipRetrieval",
    "deadStarBuyCarrierMinShare",
    "deferForkClaimCarriers",
    "ecoDeficitMaxShiftFrac",
    "abortDoomedReinforcements",
    "idleCarrierPullMaxTicks",
    "protectUtilitySpecialists",
    "afkBlitzMeta",
    "aiBlitzMeta",
    "aiEnemyReserveScale",
    "aiAttackMarginScale",
    "aiBorderGuardScale",
    "aiPinningProbes",
)


def default_config() -> dict:
    out = {}
    for k, (kind, _, _, d) in SEARCH_SPACE.items():
        if kind == "bool":
            out[k] = bool(d)
        elif kind == "int":
            out[k] = int(d)
        else:
            out[k] = float(d)
    return out


def _round_config(raw: dict) -> dict:
    out = {}
    for k, (kind, lo, hi, d) in SEARCH_SPACE.items():
        if k not in raw:
            val = float(d)
        else:
            val = float(raw[k])
        val = min(max(val, lo), hi)
        if kind == "bool":
            out[k] = bool(round(val))
        elif kind == "int":
            out[k] = int(round(val))
        else:
            out[k] = round(val, 4)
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
        self.best_full_pl_adv = -1e9
        self.best_full_win_rate = -1.0
        self.best_config: dict = default_config()
        if getattr(args, "init_config", None):
            loaded = json.loads(Path(args.init_config).read_text())
            self.best_config = _round_config({**default_config(), **loaded})
        self.base_config: dict = dict(self.best_config)
        if getattr(args, "tactical_only", False):
            # Ensure wrapper booleans are enabled so the continuous thresholds have
            # smooth control all the way to their off-boundaries (0.0 or 1.0).
            for bk in TACTICAL_WRAPPER_BOOLS:
                self.base_config[bk] = True
                self.best_config[bk] = True
            self.active_space = {k: SEARCH_SPACE[k] for k in TACTICAL_SEARCH_KEYS}
        else:
            # Exclude redundant wrapper booleans whose continuous knobs already cover OFF.
            self.active_space = {
                k: v for k, v in SEARCH_SPACE.items() if k not in TACTICAL_WRAPPER_BOOLS
            }
            for bk in TACTICAL_WRAPPER_BOOLS:
                self.base_config[bk] = True
                self.best_config[bk] = True
        self.history: list[dict] = []
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "trials.jsonl"

    def _run_seeds(self, cfg: dict, seeds: list[int]) -> dict:
        return evaluate_suite(
            seeds=seeds,
            checkpoint=self.args.checkpoint,
            checkpoint_b=getattr(self.args, "checkpoint_b", None),
            head_mix=getattr(self.args, "head_mix", None),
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

    def _is_lex_better(self, summary: dict) -> bool:
        pl_adv = float(summary.get("place_advantage", -1e9))
        win_rate = float(summary.get("admiral_win_rate", 0.0))
        band = float(getattr(self.args, "lex_band", 0.10))
        if self.best_full_pl_adv <= -1e8:
            return True
        if pl_adv > self.best_full_pl_adv + band:
            return True
        if pl_adv >= self.best_full_pl_adv - band and win_rate > self.best_full_win_rate + 1e-9:
            return True
        if abs(win_rate - self.best_full_win_rate) <= 1e-9 and pl_adv > self.best_full_pl_adv:
            return True
        return False

    def evaluate(self, trial_id: int, raw_cfg: dict) -> tuple[float, dict]:
        """Run Stage-1 screening and optional Stage-2 full-bank evaluation.

        Note: Unpromoted trials return the Stage-1 screen score (`screen_seeds`)
        while promoted trials return the lower-variance combined Stage-1+Stage-2
        score. Both are fed to the optimizer on the same objective scale so clear
        losers fail fast while promising configs get sharper estimates.
        """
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

        if (promoted or not self.extra_seeds):
            if final_score > self.best_full_score:
                self.best_full_score = final_score
            if self._is_lex_better(final_summary):
                self.best_full_pl_adv = max(
                    self.best_full_pl_adv, float(final_summary["place_advantage"])
                )
                self.best_full_win_rate = float(final_summary["admiral_win_rate"])
                self.best_config = dict(cfg)
                (self.out_dir / "best_config.json").write_text(
                    json.dumps(self.best_config, indent=2) + "\n"
                )

        rec = {
            "trial": trial_id,
            "promoted": promoted,
            "score": round(final_score, 4),
            "screen_score": round(score1, 4),
            "admiral_mean_place": round(float(final_summary["admiral_mean_place"]), 4),
            "place_advantage": round(float(final_summary["place_advantage"]), 4),
            "place_advantage_se": round(
                float(final_summary["place_advantage_se"]), 4
            ),
            "admiral_win_rate": round(float(final_summary["admiral_win_rate"]), 4),
            "opponent_win_rate": round(float(final_summary["opponent_win_rate"]), 4),
            "sec": round(time.time() - t0, 1),
            "config": cfg,
        }
        self.history.append(rec)
        with self.log_path.open("a") as fp:
            fp.write(json.dumps(rec) + "\n")
        print(
            f"[trial {trial_id:03d}] promoted={promoted} score={final_score:+.3f} "
            f"PlAdv={rec['place_advantage']:+.3f}±{rec['place_advantage_se']:.3f} "
            f"mean_pl={rec['admiral_mean_place']:.3f} "
            f"win={rec['admiral_win_rate']*100:.1f}% ({rec['sec']}s)",
            flush=True,
        )
        return final_score, rec


def run_optuna(evaluator: MirrorEvaluator, trials: int, seed: int) -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=8)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    init_trial = {
        k: (int(evaluator.best_config[k]) if isinstance(evaluator.best_config[k], bool) else evaluator.best_config[k])
        for k in evaluator.active_space
    }
    study.enqueue_trial(init_trial)

    def objective(trial):
        cfg = dict(evaluator.base_config)
        for k, (kind, lo, hi, _) in evaluator.active_space.items():
            if kind == "bool":
                cfg[k] = bool(trial.suggest_int(k, 0, 1))
            elif kind == "int":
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
    for k, (kind, lo, hi, _) in evaluator.active_space.items():
        if kind in ("int", "bool"):
            root.add_int_param(k, int(lo), int(hi))
        else:
            root.add_float_param(k, float(lo), float(hi))
    problem.metric_information.append(
        vz.MetricInformation(name="score", goal=vz.ObjectiveMetricGoal.MAXIMIZE)
    )
    study_config = vz.StudyConfig.from_problem(problem)
    study_config.algorithm = "DEFAULT"
    study = clients.Study.from_study_config(
        study_config, owner="admiral", study_id=f"tactical_exec_{seed}_{int(time.time())}"
    )

    for tid in range(trials):
        if tid == 0:
            cfg = dict(evaluator.best_config)
            score, _ = evaluator.evaluate(tid, cfg)
            init_params = {
                k: (int(cfg[k]) if isinstance(cfg[k], bool) else cfg[k])
                for k in evaluator.active_space
            }
            trial0 = vz.Trial(parameters=init_params)
            trial0.complete(vz.Measurement(metrics={"score": score}))
            study.add_trial(trial0)
            continue
        suggestions = study.suggest(count=1)
        s = suggestions[0]
        cfg = dict(evaluator.base_config)
        for k, (kind, _lo, _hi, _) in evaluator.active_space.items():
            val = s.parameters[k].value
            cfg[k] = bool(val) if kind == "bool" else val
        score, _ = evaluator.evaluate(tid, cfg)
        s.complete(vz.Measurement(metrics={"score": score}))


def run_evo(evaluator: MirrorEvaluator, trials: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    # Trial 0: initial/default config
    init_cfg = dict(evaluator.best_config)
    score0, _ = evaluator.evaluate(0, init_cfg)
    archive: list[tuple[float, dict]] = [(score0, init_cfg)]

    keys = list(evaluator.active_space.keys())
    for tid in range(1, trials):
        # Pick elite parent from top 3 and apply Gaussian perturbation on 3-6 keys
        archive.sort(key=lambda x: x[0], reverse=True)
        parent = dict(archive[int(rng.integers(0, min(3, len(archive))))][1])
        n_mut = int(rng.integers(3, min(7, len(keys) + 1)))
        for k in rng.choice(keys, size=n_mut, replace=False):
            kind, lo, hi, _ = evaluator.active_space[k]
            if kind == "bool":
                parent[k] = not bool(parent[k])
            else:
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
        "--checkpoint-b",
        default=None,
        help="Optional Model B checkpoint for 5-gene head mixing.",
    )
    parser.add_argument(
        "--head-mix",
        default=None,
        help="Optional 5-gene head-mix spec S-B-K-M-F.",
    )
    parser.add_argument(
        "--init-config",
        default=None,
        help="Optional path to a .json TacticalExecutorConfig to warm-start Trial 0.",
    )
    parser.add_argument(
        "--tactical-only",
        action="store_true",
        help="Freeze base/Axis-1 parameters at --init-config (or defaults) and tune only the 19 tactical strategy parameters.",
    )
    parser.add_argument(
        "--lex-band",
        type=float,
        default=0.10,
        help="Lexicographic placement tie-band (within which higher win rate wins).",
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
    args = parser.parse_args()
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
