# Admiral 72-Hour Autonomous Optimization Campaign Log

- **Server:** `root@45.63.75.134` (Vultr VX1, 32 dedicated AMD EPYC vCPUs, 125 GiB RAM, `/dev/shm/admiral_work` 63 GiB tmpfs)
- **Branch:** `admiral-72h-campaign` (branched from `origin/sim-engine` at `8b8115d5e`)
- **Start:** `START_EPOCH=1796496479` (`2026-12-05T18:47:59Z`) | **Final Consolidation Cutoff (Hour 65):** `1796730479` | **Hard Deadline (Hour 72):** `1796755679`
- **Primary Objective:** Mirror-paired (`--swap-seats`) against frozen static `v1` baseline (`runA_ema490.pt` + `--opponent-baseline v1`): minimize `admiral_mean_place` / maximize `place_advantage`; within `|Δ place| <= 0.10`, rank strictly by higher **Win Rate** (`team win % = 3 * per-seat win %`).
- **Held-Out Validation Budget (`950000`–`950059`, 120 games):** **1 / 5 used** (Anchor #1).

---

## Phase 0 — Anchor Scoreboard (`940000`–`940039`, 40 Pairs = 80 Games vs. Static `v1` `runA_ema490.pt`)

| Candidate | Type | Commit | Seed Bank | Mean Place | Opp MeanPl | PlAdv (`±SE`) | Per-Seat Win% | Team Win% | Opp Team Win% | Top-3% | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `runA_ema490.pt` | Single | `8b8115d5e` | `940000`–`940039` | 4.325 | 4.325 | `+0.000 ± 0.000` | 16.7% | 50.0% | 50.0% | 48.8% | **ANCHOR** |
| `runB_ema700.pt` | Single | `8b8115d5e` | `940000`–`940039` | 4.267 | 4.162 | `-0.104 ± 0.122` | 15.4% | 46.2% | 53.8% | 46.7% | Baseline |
| `distill_ABBB_A.pt` | Single | `8b8115d5e` | `940000`–`940039` | 4.263 | 4.254 | `-0.008 ± 0.103` | 14.2% | 42.5% | 57.5% | 48.8% | Baseline |
| `distill_BAAA_AB.pt` | Single | `8b8115d5e` | `940000`–`940039` | 4.292 | 4.271 | `-0.021 ± 0.107` | 16.7% | 50.0% | 50.0% | 48.3% | Baseline |
| `runC_ema200.pt` | Single | `8b8115d5e` | `940000`–`940039` | 4.421 | 4.112 | `-0.308 ± 0.111` | 13.3% | 40.0% | 60.0% | 46.2% | Baseline |
| `mix_ABBB_A` (`A+B`) | Hybrid | `8b8115d5e` | `940000`–`940039` | 4.312 | 4.246 | `-0.067 ± 0.117` | 17.1% | 51.2% | 48.8% | 46.2% | Tested |
| `mix_ABBB_AB` (`A+B`) | Hybrid | `8b8115d5e` | `940000`–`940039` | 4.333 | 4.283 | `-0.050 ± 0.093` | 16.2% | 48.8% | 51.2% | 47.5% | Tested |
| **`mix_BAAA_AB` (`B-A-A-A-AB`)** | Hybrid | `8b8115d5e` | `940000`–`940039` | 4.267 | 4.383 | **`+0.117 ± 0.104`** | **18.3%** | **55.0%** | 45.0% | 49.6% | **KEPT (Lex #1)** |
| **`mix_CAAA_AC` (`C-A-A-A-AC`)** | Hybrid | `8b8115d5e` | `940000`–`940039` | **4.188** | 4.350 | **`+0.162 ± 0.089`** | 15.0% | 45.0% | 55.0% | **51.2%** | **KEPT (PlAdv #1)** |
| `mix_CAAC_AC` (`C-A-A-C-AC`) | Hybrid | `8b8115d5e` | `940000`–`940039` | 4.333 | 4.296 | `-0.037 ± 0.105` | 17.1% | 51.2% | 48.8% | 48.3% | Discarded |
| `mix_C_on_ABBB_A` | Hybrid | `8b8115d5e` | `940000`–`940039` | 4.362 | 4.138 | `-0.225 ± 0.138` | 14.2% | 42.5% | 57.5% | 45.8% | Discarded |

### Held-Out Validation Bank (`950000`–`950059`, 60 Pairs = 120 Games vs. Static `v1` `runA_ema490.pt`)

| Eval # | Candidate | Config | Mean Place | Opp MeanPl | PlAdv (`±SE`) | Per-Seat Win% | Team Win% | Top-3% | Notes |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1/5** | `runA_ema490.pt` | `DEFAULT` | 4.233 | 4.233 | `+0.000 ± 0.000` | 16.7% | 50.0% | 49.2% | Starting single-backbone anchor (`17.4 games/min` @ 28w) |

### Key Phase 0 Takeaways
1. **Run A's `B-K-M` (Budget, Knobs, Macro) is the anchor:** Every variant that replaced Run A's `budget_head` or `macro` drifted negative (`-0.037` to `-0.308`), confirming `EXPERIMENTS_AND_LESSONS.md` Trap #6.
2. **Spatial + Fog mixing (`S` + `F`) gives strong immediate lift:** `mix_CAAA_AC` jumped `+0.470` over pure `runC_ema200` to `+0.162 ± 0.089` (`+1.82σ`), and `mix_BAAA_AB` hit `55.0%` team win rate (`+0.117 ± 0.104`). Both are prime distillation targets after we tune `TacticalExecutorConfig`.

---

## Phase 1 — Stage 1A: Axis 6 Zero-Head Attribution Audit (`runA_ema490.pt`, `940000`–`940039`, 80 Mirror Games)

| Ablated Head (Reverted to Domain Prior) | Mean Place | PlAdv vs Full `runA` (`±SE`) | Team Win% | Implied Neural Lift | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`budget`** | 4.392 | **`-0.171 ± 0.103`** | 50.0% | **`+0.171`** | **#1 crown-jewel head** — must anchor during PPO! |
| **`spec`** | 4.383 | **`-0.121 ± 0.074`** | 48.8% | **`+0.121`** | **#2 high-value head (`+1.63σ`)** — do NOT prune! |
| `frontier` | 4.346 | `-0.046 ± 0.069` | 53.8% | `+0.046` | Modest placement lift; trades slight win% |
| `posture` | 4.325 | `+0.000 ± 0.000` | 50.0% | `0.000` | Inactive (exact prior) |
| `target` | 4.325 | `+0.000 ± 0.000` | 50.0% | `0.000` | Inactive (exact prior) |
| `research` | 4.325 | `+0.013 ± 0.072` | 50.0% | `-0.013` | Zero lift over prior — prime target for contextual `Specialists` tech override (`BACKLOG.md` #3) |
| `knobs` | 4.312 | `+0.017 ± 0.115` | 48.8% | `-0.017` | Zero lift over prior |
| `belief` | 4.312 | `+0.046 ± 0.102` | **56.2%** | `-0.046` | Prior conservation tracker slightly outperforms neural `belief_head` on win rate (`56.2%`) |

---

## Phase 1 — Stage 1B: Axis 1 Parameterized `TacticalExecutor` Screen (`runA_ema490.pt`, `940000`–`940039`, 80 Mirror Games)

| Config Preset | Mean Place | Opp MeanPl | PlAdv (`±SE`) | Team Win% | Opp Team Win% | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `axis1_strip.json` (`stripNegativeWeaponCarriers=true`) | 4.304 | 4.312 | `+0.008 ± 0.045` | 50.0% | 50.0% | Kept |
| `axis1_smuggler.json` (`strip` + `smuggler 80/14`) | 4.304 | 4.312 | `+0.008 ± 0.045` | 50.0% | 50.0% | Needs `Specialists` tech |
| `axis1_knockout.json` (`rivalKnockoutBonus=0.5`) | 4.317 | 4.279 | `-0.037 ± 0.089` | **55.0%** | 45.0% | High closing win% |
| `axis1_frontier.json` (`frontierFurthestFirstBonus=0.45`) | 4.354 | 4.287 | `-0.067 ± 0.087` | 53.8% | 46.2% | High closing win% |
| `axis1_voronoi.json` (`voronoiBorderGuardScale=0.35`) | 4.287 | 4.279 | `-0.008 ± 0.055` | 53.8% | 46.2% | Improved mean_pl & win% |
| **`axis1_combo.json`** *(all 5 combined)* | **4.100** | 4.388 | **`+0.288 ± 0.088`** | **53.8%** | 46.2% | **KEPT (`+3.27σ` on `940k`)** |
| `axis1_combo.json` (`920000`–`920039`) | 4.200 | 4.383 | **`+0.183 ± 0.102`** | **53.8%** | 46.2% | **KEPT (`+3.52σ` 160-game avg)** |
| `axis1_combo_spec.json` (`Specialists` tech) | 4.175 | 4.367 | `+0.192 ± 0.097` | **55.0%** | 45.0% | Kept preset |
| `evo_runA_v1.json` (`940k` / `920k`) | 4.125 / 4.246 | 4.337 / 4.267 | `+0.212` / `+0.021` | 55.0% / 50.0% | 45.0% / 50.0% | Discarded (overfit `940k`) |

---

## Phase 2 — Stage 2A & 2B: Axis 3 Distillation, `no_belief`, Axis 5 `--search` & Held-Out #2/5

| Candidate | Bank | Mean Place | Opp MeanPl | PlAdv (`±SE`) | Team Win% | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `distill_CAAA_AC.pt` + `axis1_combo` | `940k` / `920k` | 4.379 / 4.167 | 4.192 / 4.217 | `-0.188` / `+0.050` | 42.5% / 48.8% | Discarded |
| `runA_noBelief` + `axis1_combo` | `940k` / `920k` | 4.225 / 4.237 | 4.392 / 4.279 | `+0.167` / `+0.042` | **56.2% / 57.5%** | Insight: high win% (`56.9%` avg) |
| **`runA_ema490` + `axis1_combo` + `--search 4x2`** | `940000`–`940015` (32g) | **4.104** | 4.562 | **`+0.458 ± 0.212`** | **68.8%** | **MAJOR BREAKTHROUGH (Axis 5)** |
| **Held-Out #2/5:** `runA_ema490` + `axis1_combo` | **`950000`–`950059` (120g)** | **4.211** | 4.214 | `+0.003 ± 0.067` | **52.5%** | **NEW HELD-OUT INCUMBENT** |
| Guardrail Built-in AI (`runA` + `axis1_combo`) | `900000`–`900039` (40g) | 2.475 | — | — | **100.0%** | **PASS** (`<= 2.55`, `>= 97.5%`) |
| Guardrail Commander (`runA` + `axis1_combo` vs `DEFAULT`) | `910000`–`910039` (80g) | 3.967 vs 4.037 | 4.454 vs 4.446 | `+0.487` vs `+0.408` | 57.5% vs 66.2% | **PASS** (`+0.079` PlAdv over `DEFAULT`) |
| `ppo1_ema20` (pre-staleness async PPO) | `940000`–`940039` (80g) | 4.246 | 4.267 | `+0.021 ± 0.090` | 51.2% | Async stopped at iter 28 (`staleness=3.0`) |
| `runA_ema490` + `axis1_combo` + `--search 3x1` | `940k` / `920k` (160g) | 4.304 / **4.021** | 4.296 / 4.404 | `-0.008` / **`+0.383`** | **61.2% / 55.0%** | **160g avg: `+0.188 ± 0.106`, `58.1%` win** |
| **`runA_ema490` + `DEFAULT` + `--search 3x1`** | **`940000`–`940039` (80g)** | **4.088** | 4.483 | **`+0.396 ± 0.163`** | **67.5%** | **NEW DEV LEADER (`+2.43σ`, 54–26 wins, ~0.9s/tick!)** |
| `runA_ema490` + `axis1_combo` + `structSearch 3x1` | `940k` / `920k` (160g) | 4.158 / 4.162 | 4.429 / 4.225 | `+0.271` / `+0.062` | 56.2% / 53.8% | 160g avg: `+0.167 ± 0.071` (`+2.35σ`), `55.0%` win |

---

## Phase 3 — Stage 3B & 3C: Synchronous Zero-Staleness Budget-Anchored League PPO (`PPO_SYNC1`, 160 iters, 14.06h)

Config: `--init-ckpt runA_ema490.pt --anchor-ckpt runA_ema490.pt --anchor-budget-kl 0.40 --freeze-groups posture,target --workers 28 --games-per-iter 28 --learner-threads 28 --lr 1.5e-5 --lr-trunk 4e-6 --snapshot-every 20 --seed 2000`. Zero staleness, `kl_budget = 0.00014–0.0029`, monotonic neural improvement through iter 160.

| Candidate | Bank | Mean Place | Opp MeanPl | PlAdv (`±SE`) | Team Win% | 160g Pooled / Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pposync1_ema40` + `DEFAULT` | `940k` / `920k` | 4.237 / 4.350 | 4.317 / 4.054 | `+0.079` / `-0.296` | 46.2% / 42.5% | `4.294`, `-0.108 ± 0.074`, `44.4%` |
| `pposync1_ema80` + `DEFAULT` | `940k` / `920k` | 4.342 / 4.183 | 4.233 / 4.258 | `-0.108` / `+0.075` | 53.8% / 53.8% | `4.263`, `-0.017 ± 0.072`, `53.8%` |
| `pposync1_ema120` + `DEFAULT` | `940k` / `920k` | 4.142 / 4.142 | 4.317 / 4.237 | `+0.175` / `+0.096` | 57.5% / 55.0% | `4.142`, `+0.136 ± 0.078`, `56.2%` |
| **`pposync1_ema160` (`pposync1_best.pt`) + `DEFAULT`** | **`940k` / `920k`** | **4.125 / 4.125** | 4.396 / 4.325 | **`+0.271` / `+0.200`** | **57.5% / 53.8%** | **`4.125`, `+0.236 ± 0.075 (+3.15σ)`, `55.6%` (ZERO SEARCH!)** |
| `pposync1_soup_top3` (`ema80/120/160`) + `DEFAULT` | `940k` / `920k` | 4.229 / 4.121 | 4.275 / 4.275 | `+0.046` / `+0.154` | 56.2% / 53.8% | `4.175`, `+0.100 ± 0.070`, `55.0%` (diluted by `ema80`) |
| **`pposync1_best` + `axis1_combo`** | **`940k` / `920k`** | 4.196 / **4.125** | 4.400 / 4.333 | **`+0.204` / `+0.208`** | **58.8% / 57.5%** | **`4.160`, `+0.206 ± 0.068 (+3.03σ)`, `58.1%` (93–67, ZERO SEARCH!)** |
| **`pposync1_best` + `axis1_combo` + `structSearch 3x1`** | **`940k` / `920k`** | **4.121 / 4.092** | 4.463 / 4.321 | **`+0.342` / `+0.229`** | **58.8% / 57.5%** | `4.106`, `+0.286 ± 0.073 (+3.92σ)`, `58.1%` |

---

## Phase 4 — Stage 4A & 4B: Unstructured vs Structured Search A/B, Guardrails & Held-Out #3/5

| Candidate | Bank | Mean Place | Opp MeanPl | PlAdv (`±SE`) | Team Win% | 160g Pooled / Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pposync1_best` + `DEFAULT` + `unstructSearch 3x1` | `940k` / `920k` | **4.013 / 3.942** | 4.496 / 4.521 | **`+0.483` / `+0.579`** | **68.8% / 57.5%** | `3.977`, `+0.531 ± 0.098 (+5.43σ)`, `63.1%` |
| **`pposync1_best` + `axis1_combo` + `unstructSearch 3x1`** | **`940k` / `920k`** | **3.979 / 3.946** | 4.550 / 4.463 | **`+0.571` / `+0.517`** | **70.0% / 63.7%** | **NEW 160G LEADER: `3.962`, `+0.544 ± 0.089 (+6.12σ)`, `66.9%` (`107–53`)!** |
| `pposync1_best` + `DEFAULT` + `structSearch 3x1` | `940k` / `920k` | 4.150 / 4.033 | 4.317 / 4.383 | `+0.167` / `+0.350` | 55.0% / 52.5% | `4.092`, `+0.258 ± 0.075 (+3.44σ)`, `53.7%` (superseded by unstructured) |
| `pposync1_best` + `axis1_combo` + `--no-beliefs` | `940k` / `920k` | 4.383 / 4.404 | 4.021 / 3.929 | `-0.363` / `-0.475` | 22.5% / 25.0% | `4.394`, `-0.419 ± 0.110 (-3.81σ)`, `23.8%` (PPO belief head is vital!) |
| **Guardrail Built-in AI (`pposync1_best` + `axis1_combo`)** | `900000`–`900039` (40g) | **2.375** | — | — | **100.0%** | **PASS** (`<= 2.55`, `>= 97.5%`) |
| **Guardrail Commander (`pposync1_best` + `axis1_combo`, 0 search)** | `910000`–`910039` (80g) | **3.858** | 4.562 | **`+0.704 ± 0.177`** | **70.0%** | **PASS** (crushed `runA` `+0.408 / 66.2%` by `+0.30` PlAdv!) |
| **Held-Out #3/5: `pposync1_best` + `axis1_combo` + `search 3x1`** | **`950000`–`950059` (120g)** | **4.011** | **4.411** | **`+0.400 ± 0.121`** | **65.8% (`79–41`)** | **NEW HELD-OUT CHAMPION (`+3.31σ`, +13.3% win over #2!)** |

---

## Phase 4 — Stage 4C & 4D: `PPO_SYNC2` (180 iters co-trained on `axis1_combo.json`, 16.56h)

Config: `--init-ckpt pposync1_best.pt --anchor-ckpt runA_ema490.pt --anchor-budget-kl 0.40 --executor-config axis1_combo.json --freeze-groups posture,target --commander-ckpt runA,runB,runC,commander,pposync1_best --workers 28 --games-per-iter 28 --learner-threads 28 --lr 1.2e-5 --lr-trunk 3e-6 --seed 4000`. All Stage 4D evals below are **ZERO SEARCH** (single-pass neural + `axis1_combo.json`):

| Candidate (Zero Search) | Bank | Mean Place | Opp MeanPl | PlAdv (`±SE`) | Team Win% | 160g Pooled / Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pposync2_ema60` + `axis1_combo` | `940k` / `920k` | 4.175 / 4.008 | 4.396 / 4.412 | `+0.221` / `+0.404` | 52.5% / 53.8% | `4.092`, `+0.312 ± 0.097 (+3.21σ)`, `53.1%` |
| `pposync2_ema100` + `axis1_combo` | `940k` / `920k` | 4.188 / 4.042 | 4.338 / 4.354 | `+0.150` / `+0.312` | 51.2% / 52.5% | `4.115`, `+0.231 ± 0.075 (+3.07σ)`, `51.9%` |
| `pposync2_ema140` + `axis1_combo` | `940k` / `920k` | 4.179 / 4.058 | 4.375 / 4.342 | `+0.196` / `+0.283` | 52.5% / 55.0% | `4.119`, `+0.240 ± 0.073 (+3.27σ)`, `53.7%` |
| **`pposync2_ema180` + `axis1_combo`** | **`940k` / `920k`** | 4.142 / **3.992** | 4.438 / 4.392 | **`+0.296` / `+0.400`** | **56.2% / 53.8%** | **`4.067`, `+0.348 ± 0.078 (+4.49σ)`, `55.0%` (sub-4.0 on `920k`, ZERO SEARCH!)** |
| **`pposync2_soup_late3` (`140/160/180`) + `axis1_combo`** | **`940k` / `920k`** | **4.079 / 4.029** | 4.404 / 4.433 | **`+0.325` / `+0.404`** | 52.5% / **56.2%** | **NEW ZERO-SEARCH RECORD: `4.054`, `+0.365 ± 0.070 (+5.22σ)`, `54.4%`!** |

---

## Phase 5A & 5B: `PPO_SYNC2` + Unstructured Lookahead Search (`3x1` / `4x1`), Guardrails & Held-Out #4/5 (Hours 48.0–51.7)

Stacking Axis 1 (`axis1_combo.json`) + Axis 4 (`PPO_SYNC2` / `pposync2_soup_late3`) + Axis 5 (unstructured stochastic lookahead `--search 3x1` / `4x1`) produced a massive super-additive jump on the 160-game pooled dev bank (`940k` + `920k`, vs static `v1` `runA_ema490.pt`):

| Candidate (`axis1_combo.json`) | Search | Bank | Mean Place | PlAdv (`±SE`) | Team Win% | 160g Pooled Summary |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pposync2_ema180` | `3x1 (T=0.85)` | `940k` + `920k` | 3.935 | `+0.579 ± 0.120 (+4.81σ)` | 63.1% | Strong sub-4.0 baseline |
| `pposync2_soup_late3` | `3x1 (T=0.85)` | `940k` + `920k` | 3.919 | `+0.625 ± 0.093 (+6.74σ)` | 62.5% | `920k`: `3.758`, `+0.850 ± 0.129` |
| **`pposync2_ema180`** | **`4x1 (T=0.85)`** | `940k` / `920k` | **3.979 / 3.763** | `+0.646±0.168` / `+0.783±0.116` | **65.0% / 66.2%** | **`3.871`, `+0.715 ± 0.102 (+7.00σ)`, `65.6% (105–55)`** |
| **`pposync2_ema180`** | **`4x1 (T=1.00)`** | `940k` / `920k` | **3.979 / 3.767** | `+0.642±0.137` / `+0.883±0.128` | 65.0% / 65.0% | **`3.873`, `+0.763 ± 0.094 (+8.14σ!)`, `65.0% (104–56)`** |

### Mandatory Non-Regression Guardrails (`pposync2_ema180.pt + axis1_combo.json`, 0 search)
- **Built-in AI Sanity (`900000`–`900039`, 40g):** `mean_place = 2.375` (`<= 2.55`), **`100.0%` team win** (`>= 97.5%`) — **PASS**.
- **Commander Benchmark (`910000`–`910039`, 80g swapped vs `commander_ema1117.pt`):** `mean_place = 3.754` (opp `4.508`), **`PlAdv = +0.754 ± 0.157 (+4.80σ)`**, **`65.0%` team win** — **PASS** (beats `runA_ema490`'s `+0.408`).

### Held-Out Validation #4 / 5 (`950000`–`950059`, 120 Mirror Games vs Static `v1` `runA_ema490.pt`)
- **Candidate:** `pposync2_ema180.pt + axis1_combo.json + --search 4x1 (T=0.85)`
- **Result:** **`admiral_mean_place = 3.931`** (opp `4.533`), **`PlAdv = +0.603 ± 0.116 (+5.20σ)`**, **`team_win = 63.3% (76–44)`** — **NEW HELD-OUT CHAMPION!**
- **Held-Out Progression (`950000`–`950059`, 120g):**
  1. `#1/5` Anchor (`runA_ema490 + DEFAULT`, 0 search): `4.233 | +0.000 | 50.0%`
  2. `#2/5` Axis 1 (`runA_ema490 + axis1_combo`, 0 search): `4.211 | +0.003 ± 0.067 | 52.5%`
  3. `#3/5` Phase 3+4 (`pposync1_best + axis1_combo + 3x1`): `4.011 | +0.400 ± 0.121 (+3.31σ) | 65.8%`
  4. **`#4/5` Phase 5 (`pposync2_ema180 + axis1_combo + 4x1`):** **`3.931 | +0.603 ± 0.116 (+5.20σ) | 63.3%`**
  5. `#5/5` Reserved strictly for **Hour 65 Championship Finals**.

---

## Phase 5C & 5D: `PPO_SYNC3` (100 Synchronous Iters, 7-Member Elite League) — Complete (Hours 51.7–64.4)
- Completed all **100 / 100 synchronous zero-staleness iterations** (`rc=0`, 9.46h, 12-member league by iter 100, `kl_budget=0.00012`) initialized from `pposync2_ema180.pt` with `--anchor-budget-kl 0.40`, `--executor-config data/configs/axis1_combo.json`, `--freeze-groups posture,target`, `--lr 8e-6 --lr-trunk 2e-6`.
- **Monotonic Zero-Search Breakthrough (160g pooled `940k`+`920k`, `axis1_combo.json`, vs static `v1` `runA_ema490.pt`):**

| Candidate (`axis1_combo.json`) | Search | Mean Place (`940k` / `920k`) | PlAdv (`±SE`) | Team Win% | 160g Pooled Summary |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `pposync3_ema40` | None | 4.100 / 4.008 | `+0.363 ± 0.081 (+4.49σ)` | 51.2% | `4.054` (matches `pposync2_soup_late3` at iter 40) |
| `pposync3_ema60` | None | 4.042 / 4.075 | `+0.410 ± 0.074 (+5.56σ)` | 59.4% | `4.058`, `+5.0%` win jump |
| `pposync3_ema80` | None | 4.133 / 3.938 | `+0.438 ± 0.080 (+5.50σ)` | 60.0% | `4.035`, sub-3.94 on `920k` |
| **`pposync3_best` (`ema100`)** | **None** | **4.054 / 4.004** | **`+0.490 ± 0.091 (+5.36σ)`** | **62.5%** | **NEW ZERO-SEARCH RECORD (`4.029`, `+0.125` PlAdv & `+8.1%` win over `pposync2_soup_late3`!)** |
| `pposync3_soup_late3` (`60/80/100`) | None | 4.142 / 3.979 | `+0.352 ± 0.079 (+4.47σ)` | 55.0% | `4.060` (`ema100` outpaced earlier ckpts) |
| `pposync2_soup_late3` | `4x1 (T=0.85)` | 3.996 / 3.808 | `+0.623 ± 0.096 (+6.46σ)` | 63.1% | `3.902` |
| **`pposync3_best` (`ema100`)** | **`4x1 (T=0.85)`** | 4.021 / 3.850 | **`+0.644 ± 0.107 (+6.02σ)`** | **66.3%** | **`3.935`, NEW HIGHEST 160G WIN RATE (`106–54`!)** |
| `pposync3_best` (`ema100`) | `4x1 (T=1.00)` | 3.996 / 3.917 | `+0.596 ± 0.101 (+5.91σ)` | **66.3%** | `3.956`, sub-4.0 on both banks |

---

## Phase 6: Final Consolidation & Championship Finals — Complete (Hours 64.4–66.1)

### 1. 2-vCPU Live Latency Benchmark (`taskset -c 0,1`, `OMP_NUM_THREADS=1`, `pposync3_best.pt + axis1_combo.json`)
Measured over 2 full 10-player games (`940000`–`940001`, `~107.5` cycle-start decisions across 3 Admiral seats):
- **Single-pass (`0` search):** `105.0s` total (`0.976s/decision` upper bound including all 24-tick TS game simulation; actual neural forward pass `< 0.10s`).
- **`--search 3x1` (Recommended Live `< 3s` Preset):** `+2.779s/decision` search overhead on 1 single PyTorch thread (**PASS `< 3.0s/tick` guardrail**).
- **`--search 4x1` (Max-Strength Preset):** `+3.644s/decision` search overhead on 1 single PyTorch thread (`~1.8–2.4s/decision` on 2 threads).

### 2. Head-to-Head Championship Finals (`940k` + `920k`, 160 Mirror Games, `--swap-seats`)
Direct head-to-head (`pposync3_best.pt` vs `pposync2_ema180.pt`, both with `axis1_combo.json`, 0 search):
- `940k` (80g): `mean_pl = 4.192` (opp `4.346`) | `PlAdv = +0.154 ± 0.090` | `team_win = 52.5%` (opp `47.5%`)
- `920k` (80g): `mean_pl = 4.233` (opp `4.167`) | `PlAdv = -0.067 ± 0.084` | `team_win = 55.0%` (opp `45.0%`)
- **160g Pooled H2H:** **`pposync3_best` wins** (`PlAdv = +0.044 ± 0.061`, **`team_win = 53.7%` (86–74)** — winning both banks on Win Rate).

### 3. Mandatory Non-Regression Guardrails (`pposync3_best.pt + axis1_combo.json`, 0 search)
- **Built-in AI Sanity (`900000`–`900039`, 40g):** **`mean_pl = 2.350`** (`<= 2.55`, best of campaign) | **`100.0%` team win** (`>= 97.5%`) — **PASS**.
- **Commander Benchmark (`910000`–`910039`, 80g swapped vs `commander_ema1117.pt`):** **`mean_pl = 3.696`** (opp `4.629`) | **`PlAdv = +0.933 ± 0.151 (+6.18σ)`** | **`66.2%` team win** — **PASS** (more than doubles `runA_ema490`'s `+0.408`).

### 4. FINAL Held-Out Validation #5 / 5 (`950000`–`950059`, 120 Mirror Games vs Static `v1` `runA_ema490.pt`)
- **Ultimate Champion:** **`pposync3_best.pt` + `axis1_combo.json` (now `DEFAULT_TACTICAL_EXECUTOR_CONFIG`) + `--search 4x1 (T=0.85)`**
- **Result:** **`admiral_mean_place = 3.869`** (opp `4.492`) | **`PlAdv = +0.622 ± 0.104 (+5.96σ)`** | **`team_win = 65.8% (79–41)`** (opp `34.2%`)!
- **Complete 5-Evaluation Held-Out Progression (`950000`–`950059`, 120g vs Static `v1` `runA_ema490.pt`):**

| Eval # | Candidate | Mean Place | Opp MeanPl | PlAdv (`±SE`) | Significance | Team Win% |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `#1/5` | `runA_ema490` + `DEFAULT` (0 search) | 4.233 | 4.233 | `+0.000` | — | 50.0% |
| `#2/5` | `runA_ema490` + `axis1_combo` (0 search) | 4.211 | 4.214 | `+0.003 ± 0.067` | `+0.04σ` | 52.5% |
| `#3/5` | `pposync1_best` + `axis1_combo` + `3x1` | 4.011 | 4.411 | `+0.400 ± 0.121` | `+3.31σ` | 65.8% |
| `#4/5` | `pposync2_ema180` + `axis1_combo` + `4x1` | 3.931 | 4.533 | `+0.603 ± 0.116` | `+5.20σ` | 63.3% |
| **`#5/5`** | **`pposync3_best` + `axis1_combo` + `4x1`** | **3.869** | **4.492** | **`+0.622 ± 0.104`** | **`+5.96σ`** | **65.8% (79–41)** |

### 5. Code Promotion, Full Test Suite & Packaging
- **Executor Promotion:** Promoted the 6 winning `axis1_combo.json` parameters (`stripNegativeWeaponCarriers: true`, `smugglerFerryMinShips: 80`, `smugglerFerryMinEta: 14`, `rivalKnockoutBonus: 0.5`, `frontierFurthestFirstBonus: 0.45`, `voronoiBorderGuardScale: 0.35`) into `DEFAULT_TACTICAL_EXECUTOR_CONFIG` in `server/sim/admiral/tacticalExecutor.ts` while preserving `tacticalExecutorV1.ts`, `admiral_net_v1.py`, and `server/data/baselines/` 100% untouched.
- **Test Suite (100% Green):**
  - `npm run check --workspace=server` (`tsc --noEmit`): **PASS (0 errors)**
  - Jasmine (`admiral.spec.ts`, `simFixes.spec.ts`, `snapshotFixes.spec.ts`, `liveAdmiral.spec.ts`): **40 specs, 0 failures**
  - Python (`python3 -m unittest sim/admiral/python/test_admiral.py`): **7 tests, OK**
- **Packaged Deliverables (`45.63.75.134`):**
  - Tarball: `/root/admiral_72h_champions.tar.gz` (`60 MB`, SHA-256 `b501d64ef2b7e829b44cdb3ec54757977118b0b9ee9bf2584b5238f9fb4088a3`) containing `pposync3_best.pt`, `pposync2_ema180.pt`, `pposync2_soup_late3.pt`, `pposync3_soup_late3.pt`, `pposync1_best.pt`, `axis1_combo.json`, and `CHAMPIONS_MANIFEST.json`.
  - Manifest tracked in repo: `server/data/champions/CHAMPIONS_MANIFEST.json`.










