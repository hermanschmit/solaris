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
- **Decouple Action-Space Credit Assignment (Coordinate / Block-Wise PPO):** Keep **one shared `.sbd`-pretrained Graph Transformer backbone** (do not split into multiple separate encoder subnets, which increases inference cost and risks `admiral2`-style cold-start collapse), and optionally freeze `backbone` + converged head groups while fine-tuning a single head group (`S`, `B`, `K`, or `M`) at a time to cut active RL action dimensionality from ~45 correlated dimensions to 3–5.
- Evaluate EMA sweeps and checkpoint weight-averaging ("model soup") across top league snapshots.

---

## Axis 5 — Lookahead Search (`--search`) & Expert Iteration (`admiral_agent.py`)

- Test structured candidate plan diversity inside `AdmiralSearchPlanner` (proposing distinct postures/targets rather than uniform temperature-`1.15` samples) scored by an updated `fog_critic`.
- If wall-clock ROI beats raw PPO iterations, test Expert Iteration (generating search-selected cycle-start actions across CPU workers and distilling them back into single-pass `AdmiralNet` weights).

---

## Axis 6 — Head Attribution, Action-Space Pruning & Low-Dimensional Macro Policies (`admiral_net.py`, `admiral_agent.py`)

Because `backbone` (~1.27M params) is already compact and `.sbd`-pretrained while simulation CPU ticks dominate wall-clock time, the main training bottleneck is **action-space credit-assignment noise** across 8 simultaneous heads—not input/parameter dimensionality. Before refactoring any head, run a fast falsifiable diagnostic on existing checkpoints (`runA_ema490.pt`, `runB_ema700.pt`, `runC_ema200.pt`):

### 1. Diagnostic Audit (Zero Retraining Required)
- **Zero-Head / Prior-Only Ablation (`--swap-seats` on `940000`–`940039`):** Zero one head's neural residual at a time (reverting it to its built-in domain prior) to measure actual `place_advantage` and win-rate lift per head.
- **Input-Group Occlusion & Prior-Flip Audit (Offline `.sbd` States):** Over ~2,000 stratified early/mid/late states, measure per-head output variance, argmax prior-flip rate, KL/L1 shift when shuffling/masking each input block (`star_x`, `edge_x`, `player_x`, `deltas`, `upgradeCosts`, `tech_x`, `time_x`), and Gradient × Input rankings.
- **No-Graph Macro Surrogate Probe:** For each `g`-only head (`budget`, `knobs`, `posture`, `research`, `spec`), fit a lightweight linear/tree surrogate from ~15–25 explicit macro/tech/time/border-summary scalars (no star graph). Fidelity `> 90%` (`R² > 0.90` or `> 90%` action agreement) empirically confirms that head does not require the 200-star Graph Transformer.

### 2. Targeted Pruning & Simplification (Gated by Audit Results)
- **Keep on the Shared Graph Transformer:** `frontier`, `target_player`, `belief_logits`, `fog_critic`, and `truth_critic` genuinely require 200-star relational geometry, multi-hop hyperspace corridors, fog conservation, and topological value estimation.
- **Externalize Prior-Dominated / Low-SNR Heads to `TacticalExecutorConfig` (Optuna/Vizier-Tuned):**
  - **`spec_star` & `spec`:** Strongest prune candidates. `spec_star` fires rarely (`hired_mask` is false `> 90%` of cycles) and `sp_star_prior` already encodes star placement; `spec` depends on ~4 scalars (`tokens`, `n_own_specs`, `science`, `under_attack`). Replace with parameterized deterministic/threshold rules if zero-head ablation shows `<= 0` lift.
  - **`knobs` (`attackMargin`, `maxAttackTicks`, `triageThreshold`):** Conceptually identical to the 20 scalar thresholds in `tune_tactical_executor.py`; fold into `TacticalExecutorConfig` (or a 3-phase early/mid/late schedule) if state variance is low.
- **Replace `research` With a Small-State Contextual MDP / Tech-Tree Policy:** Research is a monotone discrete progression (~15–25 choices/game) with delayed rewards where PPO struggled to explore late-game `Specialists` tech (`BACKLOG.md` #3). Replace with a compact state-conditioned policy over `(own_levels, max_rival_weapons_gap, hs_unlock_2c, science_rate, phase)` (not a context-free Markov chain)—bootstrapped from winning `.sbd` trajectories and tuned via CMA-ES/Optuna/bandit.
- **Simplify or Stabilize `posture` & `budget`:**
  - **`posture`:** Since `decode_admiral_decision` uses `posture` solely to rescale `budget`, `knobs`, and `attackDesire`, test either pruning it or adding hysteresis via a regime-switching Markov transition `P(posture_t | posture_{t-1}, macro_state_t)` to prevent cycle-to-cycle whipsawing.
  - **`budget`:** Empirically high-impact and must remain state-reactive (not a blind Markov chain), but test feeding a compact ~15–25 feature macro vector detached from the moving 512-dim latent `g` so trunk updates cannot induce Warp-Gate/Science drift.

---

## Axis 8 — Per-Star Ship-Balance Head + Transport Solver (`admiral_net.py`, `tacticalExecutor.ts`)

Motivation and measurements: [`LOGISTICS_AUDIT.md`](./LOGISTICS_AUDIT.md). Mid-game repositioning is already within ~4–8% of min-cost routing per cycle. The cost is in churn instead: ~19 launches per seat per cycle, 44–53% of ships in flight, and only ~25% of destination stars repeated from one cycle to the next. The border reserve is also defined three inconsistent ways (baseline garrison, logistics fill target, invasion guard), so logistics fills border stars and invasions drain them.

1. **Expose the hard-coded targets first (cheap, tunable via Axis 2).** Today only the invasion guard (`borderGuardCap`, `borderGuardFrac`) is in `TacticalExecutorConfig`. The baseline garrison (`min(40, 0.2 × enemy ships in range)`), the logistics fill target (`20 + 0.65 × strike + 25 × attackDesire`, advance hubs 40) and the source stockpile floor (`max(8, 0.7 × production)`) are literals in `executeTick` / `_executeLogistics`. Add them as config fields with today's values as defaults (exact no-op), plus an optional unified-reserve flag that makes logistics fill and invasions drain toward the same number, and an optional EMA on the fill target. Register them in `tune_tactical_executor.py`.
2. **`garrison` head.** Add a masked per-own-star head (same pattern as `frontier`) that outputs log-share residuals of mobile ships. Decode it as `softmax(prior_logits + residual) × total ships` into the existing, already-honoured `AdmiralDecision.garrisonTarget`. Zero-init it so the prior reproduces step 1's heuristic targets. Shares, not counts, so the head works from 10 to 50,000 ships. Gate it with Axis 6's zero-head ablation.
3. **Transport solver behind a config flag.** Each cycle, solve min-cost transport (or a time-expanded min-cost flow over the next 20–40 ticks) from current and inbound ships to the target, with defence and invasion staging as deadline demands at higher priority. Hold the target fixed for the cycle, add a deadband (ignore deviations under ~15%), and round flows into launches with a per-carrier fixed cost. Judge it with the audit metrics (launches/cycle, share in flight, sink Jaccard, LP ratio) as well as placement and win rate.

---

## Axis 7 — Additional Directions & Notes

*(Add further research hypotheses, domain heuristics, or constraints below.)*
