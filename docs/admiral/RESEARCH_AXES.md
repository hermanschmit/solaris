# Admiral — Autonomous Research & Exploration Axes

This document defines the menu of allowed and encouraged research directions for autonomous `/goal` optimization runs on `Admiral`, complementing [`EVAL_PROTOCOL.md`](./EVAL_PROTOCOL.md), [`EXPERIMENTS_AND_LESSONS.md`](./EXPERIMENTS_AND_LESSONS.md), [`BACKLOG.md`](./BACKLOG.md), and the completed 72-hour campaign log [`GOAL_72H_LOG.md`](./GOAL_72H_LOG.md).

> **Operating Invariants Across All Axes:**
> 1. **Lexicographic Objective:** Optimize mirror-paired Mean Placement / `place_advantage` (`--opponent data/baselines/runA_ema490.pt --opponent-baseline v1 --swap-seats`) first; treat candidates within `|Δ place| <= 0.10` as tied on placement and rank them strictly by higher **Win Rate**.
> 2. **Single-Codebase Parameterized Executor Rule:** Never fork competing git branches for `tacticalExecutor.ts` variants. Every new mechanism or heuristic added to `tacticalExecutor.ts` **must** be controlled by new fields in `TacticalExecutorConfig` whose default values in `DEFAULT_TACTICAL_EXECUTOR_CONFIG` are exact no-ops (`false` / `0` / `1.0`), so all competing executor variants are expressed purely as `.json` files.

> **72-Hour Campaign Baseline (Dec 2026, `admiral-72h-campaign`):**
> Stacking **Axis 1** (`axis1_combo.json`, now promoted into `DEFAULT_TACTICAL_EXECUTOR_CONFIG`) + **Axis 4** (3-generation synchronous zero-staleness budget-anchored League PPO: `pposync3_best.pt`) + **Axis 5** (unstructured stochastic lookahead `--search 4x1`) lifted Held-Out (`950000`–`950059`, 120g vs static `v1` `runA_ema490.pt`) from `4.233 / +0.000 / 50.0%` to **`3.869 / +0.622 ± 0.104 (+5.96σ) / 65.8% team win`**, with zero-search 160g pooled dev reaching **`4.029 / +0.490 ± 0.091 (+5.36σ) / 62.5%`**. Future campaigns should start from `pposync3_best.pt` + the promoted `DEFAULT_TACTICAL_EXECUTOR_CONFIG`.

---

## Axis 1 — Additive Parameterized `TacticalExecutor` Upgrades (`server/sim/admiral/tacticalExecutor.ts`)

- **72h Campaign Status — Explored & Promoted (6 of 8 Knobs):**
  - **Proven & Promoted into `DEFAULT_TACTICAL_EXECUTOR_CONFIG`** (archived in `server/data/configs/axis1_combo.json`): `stripNegativeWeaponCarriers: true`, `smugglerFerryMinShips: 80`, `smugglerFerryMinEta: 14`, `rivalKnockoutBonus: 0.5`, `frontierFurthestFirstBonus: 0.45`, `voronoiBorderGuardScale: 0.35`. Alone on `runA_ema490` these added `+2.5%` held-out win rate; co-trained with League PPO they unlocked strong synergy.
  - **Ruled Out (kept at `0`):** Heuristic `specialistsTechMinScience` / `specialistsTechTargetLevel` forcing hurt placement (`axis1_combo_spec.json` regressed vs `axis1_combo.json`).
- **Remaining Open Directions:**
  - **Offensive *Smuggler* Cross-Border Blitz Raids (`BACKLOG.md` #2):** Current promoted knobs cover rear-to-front *Smuggler* mega-ferries + arrival stripping; proactive cross-border *Smuggler* strikes when `eta_2x` beats defender reinforcement windows remain unexplored.
  - **Binary-Basin Terraform Boost & Border Porosity (`BACKLOG.md` #4):** Parameterize early *Mineral Extractor* priority and expansion aggressiveness using local basin geometry beyond `voronoiBorderGuardScale`.
  - **Built-In AI / AFK Seat Blitz Meta (`BACKLOG.md` #8):** Add parameterized `isAIControlled`-aware offense knobs (AI neighbor-reserve discount, tighter AI attack margins, relaxed border-guard locks on pure-AI fronts, and multi-hop backline penetration chains) so Admiral devours kicked/AFK AI neighbors as fast as top humans without weakening play against strong opponents.
  - **Synchronized Time-on-Target / Closing-Game Aggression:** Knobs specifically targeting 1st-place conversion (e.g., Warp-Gate highway concentration and multi-carrier arrival sync against the #1/#2 rival in late cycles).
  - Always verify exact `0.0` drift when new fields are at no-op defaults before registering them in `tune_tactical_executor.py`.

---

## Axis 2 — Joint Hyperparameter Optimization via Optuna / Vizier (`tune_tactical_executor.py`)

- **72h Campaign Status — Partially Explored (Limited ROI on `runA`):**
  - **Lessons / Dead Ends:** Univariate Optuna TPE across all 28 `TacticalExecutorConfig` dimensions on `runA_ema490` failed to beat hand-crafted `axis1_combo.json` under noisy 32–80g screens; `google-vizier[jax]` hit a `jax 0.12.1` compatibility issue (non-JAX Vizier worked but lacked GP correlation).
- **Remaining Open Directions:**
  - **Correlated CMA-ES on a Compact 8–12D Subset Paired With `pposync3_best.pt`:** Re-tune only the highest-leverage thresholds (`borderGuard*`, `frontier*`, `smuggler*`, `rivalKnockoutBonus`, `siegeBreaker*`) jointly against **`pposync3_best.pt`** (not `runA`) using `--backend optuna` with `CmaEsSampler` and the lexicographic objective (`place_advantage`, tie-breaking within `0.10` by `win_rate`).
  - Re-evaluate top `.json` presets both zero-search and under `--search 4x1` / `8x3`, and pit presets directly head-to-head via `--executor-config candA.json --opponent-executor-config candB.json --swap-seats`.

---

## Axis 3 — 5-Gene Head Mixing & Offline Hybrid Distillation (`head_mix_eval.py`, `admiral_distill.py`)

- **72h Campaign Status — Explored & Superseded by League PPO:**
  - Distilling the `CAAA_AC` head mix (`distill_CAAA_AC.pt`) produced a clean single-backbone checkpoint, but synchronous budget-anchored League PPO directly from `runA` -> `pposync1` -> `pposync2` -> `pposync3` outperformed offline mixing by a wide margin.
- **Remaining Open Directions:**
  - **Cross-Generation Ensemble Distillation:** Distill an ensemble of `pposync3_best.pt` + `pposync2_ema180.pt` (which have complementary placement vs win-rate profiles) or distill multi-world lookahead policies (see Axis 5 Expert Iteration) into a single fast backbone.

---

## Axis 4 — `AdmiralNet` Cross-Lineage League PPO, Anchoring & Model Soup (`admiral_train.py`)

- **72h Campaign Status — Explored & Proven Primary Engine:**
  - **Proven Recipe (3 Consecutive Generations, Still Climbing at Iter 100):**
    - **Synchronous zero-staleness rollouts** (28 workers / 28 games per iter, `--learner-threads 28` for PyTorch CPU updates).
    - **Budget-head KL anchoring** (`--anchor-ckpt data/baselines/runA_ema490.pt --anchor-budget-kl 0.40`) to prevent Science/Warp-Gate drift.
    - **Frozen zero-lift heads** (`--freeze-groups posture,target`) to cut action-space credit-assignment noise.
    - **Diverse elite league** (`runA`, `runB`, `runC`, `commander`, plus promoted `pposync*` champions — never pure self-play) and gentle decaying LR (`1.2e-5/3e-6` -> `8e-6/2e-6`).
    - **Late-window Model Soup:** Averaging converged late snapshots (`pposync2_soup_late3` = `ema_140/160/180`) improved zero-search PlAdv when all members were converged, whereas averaging earlier unconverged snapshots diluted performance.
  - **Ruled Out:** `--async-rollouts` with ~3.0-iter staleness degraded PPO stability vs synchronous zero-staleness updates; never disable beliefs on PPO-trained checkpoints (`--no-beliefs` crashed `-0.419 ± 0.110 / -3.81σ` because PPO learned a critical belief head).
- **Remaining Open Directions:**
  - **Continue to `PPO_SYNC4+`:** `PPO_SYNC3` improved monotonically from `ema40` (`+0.363`) -> `ema60` (`+0.410`) -> `ema80` (`+0.438`) -> `ema100` (`+0.490 / 62.5%` zero-search) with zero plateau — another 100–200 synchronous iters from `pposync3_best.pt` (with `pposync3_best` added to the league and `lr 5e-6 / 1.5e-6`) is the highest-confidence next gain.
  - **1st-Place / Closing-Game Reward Shaping:** Slightly up-weight 1st-place terminal bonus (while keeping rank reward intact) to push team win rate past `70%` without sacrificing mean placement.
  - **Block-Wise / Coordinate PPO:** Fine-tune `spatial`/`frontier` or `research` heads individually while freezing `budget` + `trunk` to squeeze remaining credit-assignment SNR.
  - **`isAIControlled`-Aware Policy & Mid-Game AFK Takeover Training (`BACKLOG.md` #8):** Expose per-seat `isAIControlled` flags to `AdmiralNet` and inject mid-game strong-to-AI seat takeovers during league training so the policy learns to immediately pivot aggression and win the land-grab race against rival humans/Admirals whenever a neighbor gets kicked.

---

## Axis 5 — Lookahead Search (`--search`) & Expert Iteration (`admiral_agent.py`)

- **72h Campaign Status — Explored & Proven Major Multiplier:**
  - **Proven & Promoted to Default:** **Unstructured stochastic 1-cycle lookahead** (`structured_plans=False, greedy_bonus=0.0, T=0.85`) beat structured heuristic perturbations by `+0.26–0.31` PlAdv across both executors (`admiral_agent.py` & `admiral_rollout.py`). Scaling `3x1` -> `4x1` added further lift, pushing Held-Out `950k` to **`3.869 / +0.622 ± 0.104 (+5.96σ) / 65.8%`** (`+2.78s` for `3x1` / `+3.64s` for `4x1` on 1 thread at cycle-start ticks).
  - **Ruled Out:** Structured heuristic plan perturbations (`--search-structured`) fought the learned policy and consistently underperformed unstructured sampling.
- **Remaining Open Directions (High ROI, Especially for 1-Hour Live Ticks):**
  - **Multi-World Belief Averaging (`W > 1`):** Current champion used `4x1` (`W=1` single sampled belief world). For live games with 30–120s compute budgets at cycle start, sweep `6x2`, `8x3`, and `12x4` to suppress fog-of-war hallucinations and prevent value-head over-optimization.
  - **Dual-Critic Leaf Scoring (`model_b`):** `AdmiralSearchAgent` already supports averaging `0.5 * fog_vals_a + 0.5 * fog_vals_b`. Evaluate pairing `pposync3_best.pt` + `pposync2_ema180.pt` as a 2-model leaf critic to stabilize larger `K` (`8–16`).
  - **Longer Lookahead Horizon (`lookahead_ticks = 36` or `48`):** Test 1.5–2 cycle rollouts so Economy/Science investments and long carrier chains resolve before leaf scoring.
  - **In-Flight Enemy Carrier Determinization (`BACKLOG.md` #9):** Activate `include_transit_share=True` with a learned sparse `(u -> v)` edge-flow belief head so `sample_world` spawns realistic mid-flight unseen enemy carriers at step 0 instead of parking 100% of hidden enemy ships stationary on stars.
  - **Expert Iteration (ExIt):** Generate `--search 4x1` / `8x3` cycle-start action targets across CPU workers and distill them back into single-pass `AdmiralNet` weights (turning 3–30s search strength into `< 0.1s` policy strength, then stacking search on top again).

---

## Axis 6 — Head Attribution, Action-Space Pruning & Low-Dimensional Macro Policies (`admiral_net.py`, `admiral_agent.py`)

- **72h Campaign Status — Zero-Head Audit Completed (`head_attribution_audit.py`):**
  - **Proven Crown-Jewel Heads (DO NOT PRUNE):** `budget` (`-0.171` PlAdv when zeroed) and **`spec` (`-0.121` PlAdv when zeroed)** — refuting the pre-campaign hypothesis that `spec` was a prune candidate!
  - **Proven Zero-Lift Heads (Safe to Freeze):** `posture` and `target` showed `~0` lift when zeroed and were frozen (`--freeze-groups posture,target`) throughout `PPO_SYNC1`–`PPO_SYNC3`.
  - **Belief Head Proven Vital:** `--no-beliefs` crashed `-0.419 ± 0.110 (-3.81σ)` on PPO models — keep `belief_logits` enabled and trained.
- **Remaining Open Directions:**
  - **Re-Run `head_attribution_audit.py` on `pposync3_best.pt`:** Check how head attribution shifted after 440 total synchronous PPO iterations (especially `frontier`, `knobs`, and `research`).
  - **Short-Horizon Arrival & Sparse Link-Flow Belief Heads (`BACKLOG.md` #9):** Since `belief_logits` is already proven vital, extend it with supervised `.sbd` targets for `t + 6` / `t + 12` unseen arrivals per star (and/or sparse `(u -> v)` carrier link flow) so both `AdmiralNet` and `TacticalExecutor` anticipate how star garrisons will shift over the next few ticks.
  - **Input-Group Occlusion & No-Graph Surrogate Probes:** Still unrun — measure whether `knobs` or `research` can be simplified or detached from the moving 512-dim trunk.
  - **Contextual MDP / Tech-Tree Policy for `research`:** Still open for late-game `Specialists` tech (`BACKLOG.md` #3) without hard-coded executor forcing.
  - **Permanent Pruning / Hysteresis for `posture`:** Since `posture` was frozen for all 3 PPO generations with no loss, test removing or simplifying it cleanly.

---

## Axis 7 — Additional Directions & Notes

- **Live Diplomatic / Multi-Human Play Validation:** Current benchmarks evaluate 3 Admiral seats vs 3 baseline seats + 4 built-in AI seats in non-diplomatic Standard Solaris. Future work should also benchmark 1-Admiral-vs-9-opponents FFA dynamics and live diplomatic hooks (`TacticalDiplomacyHooks`).
- **Parallelized Live Lookahead:** Currently `env.lookahead_admiral` runs `K × W` 24-tick TypeScript rollouts sequentially in one Node process (`~0.9s` per rollout). Parallelizing across Node worker threads would cut `8x3` latency from `~22s` to `< 4s` on a 6–8 vCPU server.

