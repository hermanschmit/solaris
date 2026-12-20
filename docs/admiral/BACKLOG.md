# Admiral — Open Development Backlog

Consolidated from empirical human `.sbd` comparisons (5 finished human games / 24 seats), Tick-0 topology analysis (`analyze_sbd_topology.py`, 24 human + 200 AI seats), and Admiral vs. Commander head-to-head telemetry.

> **Completed Milestones (already on `sim-engine`):**
> - PR #40–#45: Traffic-weighted Warp Gates + carrier rerouting, frontier-first Binary Star claims, scheduled assaults (`@<tick>`), Commander-league training.
> - PR #60–#66: Empirical `.sbd` profiler (`compare_sbd_profiles.py`), 5-gene head mixing, mirror `--swap-seats` + clustered SE, hybrid-vs-hybrid eval, topology study (`analyze_sbd_topology.py`), offline hybrid distillation (`admiral_distill.py`) + `--init-ckpt`.
> - PR #70–#72: Specialist economy overhaul (Issue #67), island-spawn `HS2Unlock2c` breakout + 1-token *Pathfinder* + 3-hop subtree sizing + multi-hop `prev` bugfix (Issue #68), *Lieutenant* (`90` ships) / *Colonel* (`75` ships) threshold tuning.

---

## Priority 1 — High-ROI Simulator & Policy Improvements (Autonomous 48h `/goal` Targets)

### 1. Systematic `TacticalExecutorConfig` Hyperparameter Optimization
- **Why:** `TacticalExecutor` exposes ~26 scalar thresholds (specialist ship thresholds, *Mineral Extractor* credit savings floors, frontier/binary/natural-resource claim multipliers, defense/border-guard/logistics caps, warp-gate traffic thresholds). Hand-tuning single knobs (like *Lieutenant* `50 -> 90`) already showed big profile shifts.
- **Approach:** Use `tune_tactical_executor.py` (Optuna CMA-ES/TPE or Google Vizier) with Common Random Numbers + 2-stage mirror screening (`--swap-seats`) against the frozen static baseline (`--opponent-baseline v1` + `runA_ema490.pt`), verifying the winner on untouched held-out seeds (`950000`–`950059`).

### 2. Late-Game *Smuggler* (`id=5`, `2x` Speed) Raid & Mega-Ferry Support + Arrival Auto-Strip
- **Empirical signal:** In longer human wars (`c15–c32`), *Smuggler* is the **#1 human winner carrier specialist (`3.0/winner`, `29%` share, med `c21.9`)**, halving transit time across non-gated border gaps to strike before defender reinforcements arrive.
- **Design:** Allow `TacticalExecutor` to hire *Smuggler* (`id=5`) on high-ship rear-to-front ferries or cross-border blitz strikes where `eta_2x` beats known defender reinforcement windows, **paired with mandatory arrival ship-stripping** (`action: "dropAll"` on `t_arr` so *Smuggler*'s `-1` weapons penalty — and *Explorer*'s `-3` / *Admiral*'s `-1` — never defends a counter-attack).

### 3. Fix `Specialists` Tech Exploration & `budget_head` Stability in PPO Fine-Tuning
- **Empirical signal:** Human winners devote **`21.0%` of late-game (`c12+`) science** to `Specialists` tech (reaching level `7.0`), whereas even after PR #70's `tech_x` prior boost, un-retrained checkpoints and Run C stayed at `0%` `Specialists` research share (and Run C's `budget_head` drifted away from Warp Gates `3.8 -> 0.4` and Science `28 -> 13`).
- **Ideas to test:**
  - Add a direct logit prior / floor on `res_logits` (or lower LR + KL penalty to `runA_ema490.pt` anchor on `budget_head` during PPO fine-tuning) so PPO explores `Specialists` tech once `science >= 35` and `min(W, M) >= 6` without collapsing Warp Gate or Science budgets.
  - Explore **head-mixing `Run C` + `Run A`** (e.g., `C-A-A-A-AC` or `A-C-A-A-A`) to combine Run C's early breakout + specialist tempo with Run A's Science/Warp-Gate budget.

### 4. Topology-Aware Spawn Priors (`VoronoiNbrs`, `VorBinary`)
- **Empirical signal (`topology_study.json`):** Tick-0 geometry predicts `63.3%` of Admiral seat orderings (`VoronoiNbrs` alone shifts Top-3 from `85% -> 20%`). `VorBinary` (Binary Stars in Voronoi basin) is the #1 single correlate of Human victory (`r = +0.54**`).
- **Ideas:** Feed `voronoi_neighbors` / `border_porosity` / `binary_basin_count` into posture/budget heuristics or `admiral_net.py` (e.g., slightly higher early `Terraforming` + *Mineral Extractor* weight on binary-rich basins; tighter border deterrence on 4-front center spawns).

### 5. Per-Seat `isAIControlled` Belief Routing
- **Why:** If a self-play-trained model (like Run B / Run C) drifts on built-in AI benchmarks (`2.67` vs. Run A's `2.31`), routing built-in AI / AFK seats through a fast-snowballing belief/value net while routing human/strong seats through the strong-opponent net preserves maximum snowball speed in mixed lobbies.

### 6. Frontier-First Closest-Origin Expansion Consolidation (Issue #86)
- **Observed issue:** When ~10 frontier neutral stars are reachable, `TacticalExecutor._executeClaims` can spawn ~10 separate carriers, with far-frontier claims sometimes originating from deeper interior stars once the closest frontier star's ships/carrier are consumed by nearer targets.
- **Design:** Prioritize reaching the outermost edge of the frontier fastest by assigning the closest owned frontier star(s) to launch branches toward the furthest frontier targets first, consolidating multi-hop claims where appropriate, and letting interior stars handle closer fill-in claims and pathway fortification/reinforcement.

### 7. Fix `preStartOrders` Tick-0 Spend-Order Inversion & `lookaheadAdmiral` Parity (PR #90 Follow-Up)
- **Empirical ablation (40 mirrored seed pairs / 80 games, `pposync3_best.pt` + `--search` vs `runA_ema490.pt` `v1`, seeds `940000`–`940039`):**
  - PR #90 default (`claimChainMaxHops=12`, `preStartOrders=true`): `+0.354 ± 0.152` (`4.10` vs `4.45`, win `17.1%` vs `16.3%`).
  - Chaining off (`claimChainMaxHops=0`, `preStartOrders=true`): `+0.233 ± 0.147` (`4.16` vs `4.40`).
  - **`preStartOrders=false`** (`claimChainMaxHops=12`): **`+0.817 ± 0.127`** (`3.86` vs `4.68`, win `22.9%` vs `10.4%`).
- **Root causes to fix before re-enabling `preStartOrders` by default:**
  1. **Tick-0 credit-spend inversion:** At `tick === 0`, `cycleRem = 0 % 20 = 0`, so `isFirstTick` is `false` (skipping Cycle-1 Science/Industry upgrades), while `_executeClaims` runs with `claimCarrierReserve = 0` (`tick <= prodTicks`). Claim carriers spend starting credits at Tick 0 *before* Cycle-1 Science/Industry upgrades run on Tick 1, starving opening infrastructure and contradicting the policy's `budgetSplit`.
  2. **Lookahead / training parity:** `lookaheadAdmiral` rollouts and existing checkpoints (`pposync3_best.pt`) were trained without Tick-0 execution. Re-enabling `preStartOrders` requires either reserving `upgradeReserve` on `tick === 0` (or running Cycle-1 upgrades on `tick === 0` and skipping them on `tick === 1`), mirroring that behavior in `lookaheadAdmiral`, and re-verifying on the 40-pair mirror benchmark.

### 8. Dedicated Built-In AI / AFK Seat Assault Meta & Training (Complementing #5)
- **Observed live-game signal (source: *New Kenor*, `server/data/human_sbd/g_6b105551ad47b0b976a89ed3.sbd`):** In real 10-player FFA games, 1–4 seats routinely go AFK and are replaced by Solaris's built-in AI (in *New Kenor*, P2 `Lin`, P3 `emperor extra`, and P4 `Moralist` stayed AFK at exact initial `E/I/S = 5/5/1` or `6/5/1`, 6 stars, and 1 stationary carrier from Ticks 1–47 before AI takeover at Tick 48, while P1 went AFK at Tick 10 and P0 stayed AFK until Tick 40). Active human neighbors tore through the AI seats (`P8 -> P4: 17 stars`, `P6 -> P3: 8 stars`, `P7 -> P2: 7 stars`) starting Ticks 71–80, whereas Admiral took `0` stars from P2 and didn't capture its first P3 star until Tick 115.
- **Pre-AI AFK Detection & Exact Ship Accounting (before the AI takeover tick):**
  - **Easy AFK detector:** Flag a neighbor as likely AFK as soon as their public scoreboard `E / I / S` remains stuck at initial values past Cycle 1 (or unchanged across `>= 1` full cycle with constant star count and zero carrier departures).
  - **Zero defense + deterministic ship counts:** Until the AFK timeout triggers AI takeover (`t48` in *New Kenor*), an AFK seat **will not move carriers, spend credits, or defend**, and its ship distribution is almost exact (`startingShips + floor(tick * I * (M + 5) / productionTicks)` accumulating on home/industry stars, with outer starting stars frozen at initial garrisons). Admiral can exploit this window by sizing exact zero-margin strikes against undefended AFK outer stars *before* the AI wakes up and scatters 5–10 carriers with stockpiled cash.
- **Why Admiral currently lags after AI takeover:** Admiral treats built-in AI seats identically to skilled reactive humans — counting full S8 neighbor reserves (`offenseEnemyReserveWeight`), applying human-grade `attackMargin` / fog caution, holding conservative border garrisons (`voronoiBorderGuardScale`, `invasionKeepGarrisonFrac`), and attacking star-by-star instead of exploiting `server/services/ai.ts` mechanics.
- **Design (Executor + Policy + Training):**
  1. **Post-game `.sbd` forensic findings (*New Kenor* + `server/services/ai.ts`):**
     - **1-ship pinning (`ai.ts:1077-1081`):** Any incoming attack on an AI star triggers `assignments.delete(order.star)`, freezing that entire star from reinforcing neighbors or attacking.
     - **Simultaneous multi-star fan-out & bait/magnet probes (`abandonHopelessDefence: false` in `DEFAULT_AI_CONFIG`):** Because live Solaris AI greedily processes `DefendStar` by `starValueWeights = 1*E + 2*I + 3*S` and never abandons hopeless defenses, threatening a high-value star pulls neighboring garrisons out of position (emptying rear stars for `1–12` ship captures, as P6 did to P3 at Tick 92 and P8 did to P4 at Ticks 122–134).
     - **Synchronized twin combat-specialist stacks:** Both P7 (`Infiltrator` + `Lieutenant`, `C14+C17`) and P8 (`Siege Breaker` + `Infiltrator`, `C26+C135`) paired two distinct combat specialists arriving on the same tick against `W1` AI/passive defenders for 3:1–4:1 exchange ratios.
     - **Cycle-boundary capture timing (`protectAttackedStars: false`):** Live AI still bulk-upgrades attacked stars at Tick 1/19, handing free infrastructure to an attacker arriving right afterward.
  2. **Parameterized `TacticalExecutorConfig` AFK/AI-blitz knobs (exact no-op defaults):** Expose per-target `isAIControlled` and `suspectedAfk` awareness in `TacticalExecutor` (AI/AFK neighbor-reserve discount, tighter attack margin, relaxed border-guard lock on pure-AI/AFK fronts, 1-ship pin / multi-star simultaneous fan-out against AI seats, twin combat-specialist pairing, and multi-hop penetration chains).
  3. **Policy & PPO league training:** Feed explicit per-player `isAIControlled` (and AFK stagnation features) into `AdmiralNet` observations and train/evaluate in mixed lobbies that include static built-in AI seats and mid-game AFK-to-AI takeovers so Admiral learns to immediately shift `attackDesire`, `budgetSplit`, and front allocation to win the race against rival humans/Admirals.

### 9. Unseen Carrier Link-Flow & Short-Horizon Arrival Belief Heads (`belief_tracker.py`, `admiral_net.py`)
- **Current limitation:** `belief_head` (`[B, S, 4]`) only predicts a static per-star snapshot for *now* (`ships, eco, ind, sci`), and `constrain_beliefs` is called with `include_transit_share=False` — placing 100% of unseen enemy ships stationary on hidden/Nebula stars rather than modeling ships currently in flight along `(u -> v)` links. `_ghosts` only tracks carriers we previously *visibly* saw.
- **Why it matters:** Knowing not just how many ships sit on a star *now* but how unseen ships are flowing along links into frontier/Nebula stars over the next few ticks directly improves offense sizing (avoiding blind walk-ins to fog-fed hubs), proactive border defense, and `--search` lookahead (`sample_world`, which currently spawns all hidden enemy ships stationary on stars at step 0).
- **Design (supervised directly from existing `.sbd` carrier traces):**
  1. **Per-star short-horizon arrival / flow channels (`O(S)`):** Extend `belief_head` with 1–2 channels predicting expected unseen arrivals or `ships(t + k)` (e.g., `t + 6`, `t + 12`) at each star, directly consumable by `TacticalExecutor` offense sizing and border defense.
  2. **Sparse directed edge-flow head `(u -> v)` + active `transit_ships` conservation:** Predict unseen in-transit ship flow over reachable hyperspace/warp-gate star-pair edges (activating `include_transit_share=True` in `constrain_beliefs`) so `sample_world` for `--search` lookahead can spawn realistic mid-flight enemy carriers instead of stationary garrisons.

---

## Priority 2 — Live Hybrid Diplomatic Mode (Deferred Until Live Play / Separate Track)

- **Issue #69 — Live Alliance Research Division & Cycle 1–3 Multi-Front Diplomatic Advisories (`server/sim/admiral/live/researchCoordinator.ts`):**
  - Humans gain `44–49%` of tech levels via alliance trades (`+21.2` traded levels/winner), sharing a single `Banking`/`Terraforming` researcher. Upgrade `researchCoordinator.ts` to propose complementary research tracks and flag `VoronoiNbrs >= 3` spawns for early Cycle 1–3 alliance proposals.
- **Live Opponent Topology & Threat Ranker in Private Notes (`server/sim/admiral/live/`):**
  - Defer until after 1–2 initial Live Hybrid games. Enable **only** when `darkGalaxy` is `"disabled"` or `"start"` (auto-skip dark/fog/ultraDark galaxies). Compute Tick-1 `SpawnScore` + public scoreboard `LiveTrajectory` (flagging anomalous `E+I`/star growth as hidden Binary Stars `Bin?`) and splice cleanly into Private Notes at cycle boundaries.
