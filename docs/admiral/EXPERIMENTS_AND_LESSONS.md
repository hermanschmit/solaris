# Admiral — Experiment History, Benchmarks & Lessons Learned

This document is the canonical record of all `Admiral` neural/executor experiments through **PR #72** (`sim-engine`). Any autonomous optimization run or human contributor should read this before proposing experiments so we never re-run dead ends or misread noisy benchmarks.

---

## 1. Architecture Summary (`AdmiralNet` + `TacticalExecutor`)

- **Neural Policy (`server/sim/admiral/python/admiral_net.py`):** Graph-attention transformer (`BiasedStarAttention`) producing 5 logical decision groups:
  - **`S` (Spatial):** `frontier_mu` (star priority / attack desire), `posture_logits`, `target_logits`
  - **`B` (Budget):** `budget_alpha` (Dirichlet over `[science, industry, economy, warpGate, carrierReserve]`)
  - **`K` (Knobs):** `knob_mean` (`attackMargin`, `triageThreshold`, etc.)
  - **`M` (Macro):** `res_logits` (research tech) + `sp_logits` / `sp_star_logits` (star specialist hire)
  - **`F` (Fog):** `belief_logits` + `fog_value` / `fog_place_val` (conserved fog-of-war belief & leaf critic)
- **Tactical Executor (`server/sim/admiral/tacticalExecutor.ts`):** Translates high-level neural decisions into tick-by-tick Solaris actions (cycle spending, *Mineral Extractor* pre-upgrade discounts, synchronized ToT invasions, offensive carrier specialists, *Pathfinder*/*Explorer* breakouts, multi-hop subtree claims, warp-gate traffic routing, carrier rerouting, and defense triage).

---

## 2. Chronological Experiment Log

### A. Initial Un-Swapped Benchmarks (40 Games, 3 Seats Each)
> **Warning:** Un-swapped 40-game evals have up to **`-0.46` systematic seat-order bias** (`A-A-A-A-A` self-control on `920000`–`920039` scored `4.57` vs `4.11`). Always use **`--swap-seats`** for A/B decisions!

| Checkpoint / Run | Opponent (+ 4 Built-in AI) | Seeds | Mean Place | Team Win% | Top-3% | Opp MeanPl | PlAdv |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run A (`admiral3/ema_490.pt`)** | 7 Built-in AI | `900000`–`900039` | **2.31** *(2.00 ceiling)* | **100.0%** | **87.5%** | — | — |
| **Run A (`admiral3/ema_490.pt`)** | Commander (`league1/ema_1117.pt`) | `910000`–`910039` | **3.77** | **80.0%** | **60.8%** | 4.66 | **+0.89** |
| **Run B (`ema_500.pt`, pure self-play)** | 7 Built-in AI | `900000`–`900039` | 2.42 | 100.0% | 85.8% | — | — |
| **Run B (`ema_500.pt`, pure self-play)** | Run A (`ema_490.pt`) | `920000`–`920039` | 4.63 | 35.0% | 44.2% | 3.98 | -0.65 |
| **Run B (`ema_700.pt`, cross-lineage)** | Run A (`ema_490.pt`) | `920000`–`920039` | 4.28 | 35.0% | 50.0% | 4.18 | -0.09 |
| **Run B (`ema_700.pt`, cross-lineage)** | Commander (`league1/ema_1117.pt`) | `910000`–`910039` | 3.88 | 65.0% | 54.2% | 4.43 | +0.54 |

### B. Mirror-Paired Head-Mix & Distillation Leaderboard (`--swap-seats`, 40 Pairs = 80 Games vs. Run A `ema_490.pt`, Seeds `920000`–`920039`)

| Candidate (`S-B-K-M-F`) | Mean Place | Team Win% | Top-3% | Opp MeanPl | PlAdv (`±SE`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B-A-A-A-AB`** *(2-backbone hybrid)* | 4.21 | **58.8%** *(47–33)* | 50.8% | 4.28 | **+0.07 ± 0.09** | #1 1st-place closer (B spatial + A eco/knobs/macro + AB fog) |
| **`A-B-B-B-A`** *(2-backbone hybrid)* | **4.15** | **51.2%** *(41–39)* | **51.7%** | 4.34 | **+0.19 ± 0.09** | #1 all-around Pareto winner (`+2.1σ` PlAdv) |
| **`A-B-B-B-AB`** *(2-backbone hybrid)* | **4.09** | 46.2% *(37–43)* | **51.7%** | 4.33 | **+0.24 ± 0.11** | #1 survival / mean place (`+2.2σ` PlAdv) |
| **`A-A-A-A-AB`** *(fog ensemble only)* | 4.21 | 48.8% *(39–41)* | 50.0% | 4.29 | +0.07 ± 0.10 | Fog belief + critic ensemble alone |
| **`B-B-B-B-B`** *(pure `ema_700.pt`)* | 4.15 | 40.0% *(32–48)* | 51.7% | 4.30 | +0.15 ± 0.12 | Strong survival, passive closing |
| **`admiral_ABBB_A.pt`** *(distilled 1-backbone)* | **4.15** | 45.0% *(36–44)* | 49.2% | 4.24 | **+0.09 ± 0.12** | Distilled from `A-B-B-B-A` via `admiral_distill.py` |
| **`admiral_BAAA_AB.pt`** *(distilled 1-backbone)* | 4.19 | **48.8%** *(39–41)* | 48.3% | 4.24 | **+0.05 ± 0.11** | Distilled from `B-A-A-A-AB` via `admiral_distill.py` |
| **`Run C (ema_200.pt)`** *(PPO fine-tune of `ABBB_A`)* | 4.29 | 50.0% *(40–40)* | 47.9% | **4.11** | **-0.18 ± 0.10** | Beat `A-B-B-B-A` (`+0.13 ± 0.10`), lost to `Run A` (see cycle below) |

- **Championship Finals (`B-A-A-A-AB` vs. `A-B-B-B-A`, 80 mirror games, `920000`–`920039`):** `B-A-A-A-AB` won 1st-place finishes `52.5%` to `47.5%`, while `A-B-B-B-A` won Mean Place `4.16` vs. `4.28` (`+0.12 ± 0.08`).
- **Run C (`ema_200.pt`) vs. `A-B-B-B-A` (80 mirror games, `920000`–`920039`):** Run C won **`4.17` vs. `4.30` (`+0.13 ± 0.10`, `52.5%` vs. `47.5%` team win)** — establishing an intransitive cycle: **`Run C > A-B-B-B-A > Run A > Run C`**.

### C. Post-PR #70/#71/#72 `.sbd` Telemetry (`compare_sbd_profiles.py`, vs. Commander `ema_1117.pt`)
- **Pre-PR #72 (`admiral_ABBB_A.pt`, 40 mirror games):** Admiral won `75.0%` (`3.79` vs `4.63`, `+0.84` PlAdv). *Lieutenant* over-fired (`5.52/seat`, med `c10.1`) at `>= 50` ships, starving 3-token *Colonel* (`0.00`) and *Infiltrator* (`0.75`).
- **Post-PR #72 (`Run C ema_200.pt`, 20 mirror games):** Admiral won `75.0%` (`4.10` vs `4.68`, `+0.58 ± 0.27` PlAdv).
  - **Big Wins:** *Pathfinder* (`id=14`) hit **`1.22/seat` (med `c1.0`)**, driving a **`+6.7` star lead by Cycle 5** (`24.6` vs `17.9`). Specialist mix balanced cleanly: *Space Dock* `7.63`, *Siege Breaker* `3.77`, *Lieutenant* `3.02` (med `c17.0`), *Colonel* `0.53`, *Infiltrator* `0.72`.
  - **Why Run C lost to Run A:** Run C's `budget_head` drifted away from **Warp Gates (`3.8 -> 0.4/seat`)** and **Science (`c12 Science: 28 -> 13`, `Research Station: 2.01 -> 1.02`)**, letting Run A out-tech and out-tempo Run C in mid-game.

---

## 3. Dead Ends & Traps NOT To Repeat

1. **Never evaluate without `--swap-seats` (mirror pairing):** Un-swapped 40-game evals have up to `-0.46` seat-assignment bias. Always use `--swap-seats` and report `place_advantage ± place_advantage_se` (seed-clustered SE).
2. **Never trust 16-game training evals for promotion:** 16-game eval SE is `±0.70–0.79` place — far larger than real `+0.10–0.25` strength gains. Also note that `admiral_train.py`'s `vs_commander` eval uses the **last** `--commander-ckpt` passed (so passing `ema_700.pt` last makes `vs_commander` evaluate against `ema_700.pt`, not `league1/ema_1117.pt`).
3. **Pure self-play without cross-lineage opponents collapses against aggressive tempo:** Run B trained in pure self-play (`ema_500.pt`) lost `35%` (`-0.65` PlAdv) to Run A (`ema_490.pt`). Adding `ema_490.pt` + Commander league checkpoints recovered `+0.56` PlAdv by `ema_700.pt`.
4. **Offline distillation (`admiral_distill.py`) traps (already fixed in PR #66):**
   - Copying biased parent weights into swapped `knob_head` causes `tanh` saturation — always zero-init final linear layers of swapped head groups and use `--head-warmup-epochs 2` + pre-tanh `atanh` Smooth-L1 loss.
   - Naive Dirichlet KL over-penalizes small coordinates — decompose `budget_head` loss into simplex KL + simplex Smooth-L1 + scalar total log-concentration.
5. **Low-threshold 2-token *Lieutenant* hiring starves 3-token specialists:** Setting `lieutenantMinShips = 50` caused Admiral to burn 2 tokens on minor skirmishes before reaching 3 tokens for *Siege Breaker* / *Colonel* / *Infiltrator* (fixed in PR #72 to `90` ships).
6. **Warm-starting PPO at full LR (`8e-5`) drifts `budget_head`:** Run C warm-started from `admiral_ABBB_A.pt` at `lr=8e-5` had warm `kl_spatial` (`0.03–0.058`) and drifted Warp Gate / Science shares down. Future fine-tunes from converged checkpoints should use lower LR (`--lr 3e-5 --lr-trunk 8e-6`) and/or anchor against a static baseline.
7. **Do not let `TacticalExecutor` changes move the benchmark ruler:** Always compare new code/configs against the frozen static baseline (`--opponent-baseline v1`) using `runA_ema490.pt`.
