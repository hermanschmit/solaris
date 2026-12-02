# Admiral — Autonomous Research & Exploration Axes

This document defines the menu of allowed and encouraged research directions for autonomous `/goal` optimization runs on `Admiral`, complementing [`EVAL_PROTOCOL.md`](./EVAL_PROTOCOL.md), [`EXPERIMENTS_AND_LESSONS.md`](./EXPERIMENTS_AND_LESSONS.md), and [`BACKLOG.md`](./BACKLOG.md).

> **Operating Invariants Across All Axes:**
> 1. **Lexicographic Objective:** Optimize mirror-paired Mean Placement / `place_advantage` (`--opponent data/baselines/runA_ema490.pt --opponent-baseline v1 --swap-seats`) first; treat candidates within `|Δ place| <= 0.10` as tied on placement and rank them strictly by higher **Win Rate**.
> 2. **Single-Codebase Parameterized Executor Rule:** Never fork competing git branches for `tacticalExecutor.ts` variants. Every new mechanism or heuristic added to `tacticalExecutor.ts` **must** be controlled by new fields in `TacticalExecutorConfig` whose default values in `DEFAULT_TACTICAL_EXECUTOR_CONFIG` are exact no-ops (`false` / `0` / `1.0`), so all competing executor variants are expressed purely as `.json` files.

---

## Axis 1 — Additive Parameterized `TacticalExecutor` Upgrades (`server/sim/admiral/tacticalExecutor.ts`)

- Use `compare_sbd_profiles.py` and loss-game trace inspection (seats placing 5th–10th) to design surgical solver mechanisms, **exposing every new mechanism as backwards-compatible `TacticalExecutorConfig` hyperparameters** (defaulting to off/identity in `DEFAULT_TACTICAL_EXECUTOR_CONFIG` until final consolidation):
  - **Late-Game *Smuggler* Blitz & Mega-Ferries (`BACKLOG.md` #2):** Hire *Smuggler* (`id=5`, `2x` speed) on high-ship rear-to-front ferries or cross-border blitz strikes when `eta_2x` beats defender reinforcement windows (`enableSmugglerRaids`, `smugglerMinShips`, etc.), paired with `stripNegativeWeaponCarrierOnArrival` (`action: "dropAll"` auto-strip on arrival so *Smuggler* `-1`, *Explorer* `-3`, and *Admiral* `-1` never defend counter-attacks).
  - **Tick-0 Spawn & Basin Topology Scalers (`BACKLOG.md` #4):** Parameterize early defense deterrence, *Mineral Extractor* priority, and expansion aggressiveness by local Voronoi geometry (`voronoiBorderGuardScale`, `binaryBasinTerraformBoost`, border porosity).
  - **Single-Rival Knockout Concentration:** Add knobs that concentrate Warp-Gate highways and *Siege Breaker* / *Colonel* Time-on-Target strikes onto weakened or bleeding rivals rather than stalling across multiple active borders.
- **Verification & Registration:** Verify each newly added mechanism has exact `0.0` overhead/drift when set to its default no-op value, screen active settings on `940000`–`940015` -> `940000`–`940039`, and register surviving fields into `tune_tactical_executor.py`.

---

## Axis 2 — Joint Hyperparameter Optimization via Optuna / Vizier (`tune_tactical_executor.py`)

- Run multi-fidelity Common-Random-Numbers mirror tuning (`--backend optuna` CMA-ES/TPE or `--backend vizier`) jointly over the original 20 `TacticalExecutorConfig` parameters **plus** newly added feature flags/thresholds, saving top distinct winners as named `.json` presets (`server/data/configs/*.json`).
- Adapt or wrap the tuner objective so trials explicitly optimize the **lexicographic goal** (`place_advantage` first, breaking ties within `0.10` placement by higher `win_rate`).
- Pit top `.json` presets directly against each other in-process via `--executor-config candA.json --opponent-executor-config candB.json --swap-seats`.
- Re-tune `TacticalExecutorConfig` after major `AdmiralNet` checkpoint improvements, and pass the strongest `.json` config into PPO rollouts when co-training policy + tuned executor.

---

## Axis 3 — 5-Gene Head Mixing & Offline Hybrid Distillation (`head_mix_eval.py`, `admiral_distill.py`)

- Test 5-gene (`S-B-K-M-F`) combinations across Run A (`runA_ema490.pt`), Run B (`runB_ema700.pt`), Run C (`runC_ema200.pt`), and newly trained checkpoints — e.g., pairing Run C's early *Pathfinder* / island-breakout spatial & specialist tempo with Run A's strong Science + Warp-Gate `budget_head` and Run B's survival/closing traits.
- Distill winning multi-backbone hybrids into fast single-backbone `.pt` checkpoints via `admiral_distill.py`, following `EXPERIMENTS_AND_LESSONS.md` Trap #4 (zero-initialize the final linear layer of swapped `knob_head` + `--head-warmup-epochs 2` + decomposed simplex/concentration `budget_head` loss).

---

## Axis 4 — `AdmiralNet` Cross-Lineage League PPO, Anchoring & Model Soup (`admiral_train.py`)

- Run targeted cross-lineage League PPO (`admiral_train.py --async-rollouts --workers 42`) against a diverse, high-pressure opponent pool (`runA_ema490.pt`, `runB_ema700.pt`, `runC_ema200.pt`, `commander_ema1117.pt`, plus built-in AI & personas — **never** pure self-play!).
- Prevent `budget_head` drift (`EXPERIMENTS_AND_LESSONS.md` Trap #6 & `BACKLOG.md` #3):
  - Use gentle warm-start learning rates (`--lr 2.5e-5 --lr-trunk 6e-6`) when fine-tuning converged or distilled checkpoints.
  - Optionally add KL anchoring on `budget_head` toward a strong Science/Warp-Gate teacher (`runA_ema490.pt`) and/or add a late-game (`c12+`) logit floor/prior so PPO explores `Specialists` tech once `science >= 35` and `min(W, M) >= 6` without starving Warp Gates or Science.
- Evaluate EMA sweeps and checkpoint weight-averaging ("model soup") across top league snapshots.

---

## Axis 5 — Lookahead Search (`--search`) & Expert Iteration (`admiral_agent.py`)

- Test structured candidate plan diversity inside `AdmiralSearchPlanner` (proposing distinct postures/targets rather than uniform temperature-`1.15` samples) scored by an updated `fog_critic`.
- If wall-clock ROI beats raw PPO iterations, test Expert Iteration (generating search-selected cycle-start actions across CPU workers and distilling them back into single-pass `AdmiralNet` weights).

---

## Axis 6 — Additional Directions & Notes

*(Add further research hypotheses, domain heuristics, or constraints below.)*
