# Admiral — Open Development Backlog

Consolidated from empirical human `.sbd` comparisons (5 finished human games / 24 seats), Tick-0 topology analysis (`analyze_sbd_topology.py`, 24 human + 200 AI seats), and Admiral vs. Commander head-to-head telemetry.

> **Completed Milestones (already on `sim-engine`):**
> - PR #40–#45: Traffic-weighted Warp Gates + carrier rerouting, frontier-first Binary Star claims, scheduled assaults (`@<tick>`), Commander-league training.
> - PR #60–#66: Empirical `.sbd` profiler (`compare_sbd_profiles.py`), 5-gene head mixing, mirror `--swap-seats` + clustered SE, hybrid-vs-hybrid eval, topology study (`analyze_sbd_topology.py`), offline hybrid distillation (`admiral_distill.py`) + `--init-ckpt`.
> - PR #70–#72: Specialist economy overhaul (Issue #67), island-spawn `HS2Unlock2c` breakout + 1-token *Pathfinder* + 3-hop subtree sizing + multi-hop `prev` bugfix (Issue #68), *Lieutenant* (`90` ships) / *Colonel* (`75` ships) threshold tuning.
> - 72h Campaign + PR #100–#118: `axis1_combo` promoted (*Smuggler* rear-to-front mega-ferries + arrival negative-weapon stripping, `voronoiBorderGuardScale`, `rivalKnockoutBonus`, `frontierFurthestFirstBonus`), 3-generation synchronous budget-anchored League PPO (`pposync3_best.pt`), `--search 4x1`, S1–S18 parameterized tactical scenarios & switches (129/129 green, including S14 deferred fork claim carriers, S15 cycle-anchored cash reserve + eco deficit catch-up, S16 doomed-reinforcement abort/bounce-out, S17 idle carrier reuse, S18 utility specialist protection), `.sbd` anomaly miner (`mine_sbd_anomalies.py`), nebula belief debug map, and automatic empty In-Game Notes seeding.

---

## Priority 1 — High-ROI Simulator & Policy Improvements (Autonomous 48h `/goal` Targets)

### 1. Correlated CMA-ES Re-Tuning of `TacticalExecutorConfig` on `pposync3_best.pt`
- **Status:** Stage-1 Optuna TPE tuning of the S1–S13 tactical switches was completed and promoted (`PR #105`). Remaining opportunity: re-tune a compact 8–12D correlated subset (including newer S14–S18 knobs) jointly on `pposync3_best.pt` using Optuna `CmaEsSampler` with Common Random Numbers + 2-stage mirror screening (`--swap-seats`), verifying winners on held-out seeds (`950000`–`950059`).

### 2. Offensive *Smuggler* (`id=5`, `2x` Speed) Cross-Border Blitz Strikes
- **Status:** Rear-to-front *Smuggler* mega-ferries (`smugglerFerryMinShips`, `smugglerFerryMinEta`) and mandatory negative-weapon arrival stripping (`stripNegativeWeaponCarriers`) are **shipped and promoted** into `DEFAULT_TACTICAL_EXECUTOR_CONFIG`.
- **Remaining:** Proactive offensive cross-border *Smuggler* strikes where `eta_2x` beats known defender reinforcement windows in late wars (`c15–c32`).

### 3. Fix `Specialists` Tech Exploration & `budget_head` Stability in PPO Fine-Tuning
- **Empirical signal:** Human winners devote **`21.0%` of late-game (`c12+`) science** to `Specialists` tech (reaching level `7.0`), whereas even after PR #70's `tech_x` prior boost, un-retrained checkpoints and Run C stayed at `0%` `Specialists` research share (and Run C's `budget_head` drifted away from Warp Gates `3.8 -> 0.4` and Science `28 -> 13`).
- **Ideas to test:**
  - Add a direct logit prior / floor on `res_logits` (or lower LR + KL penalty to `runA_ema490.pt` anchor on `budget_head` during PPO fine-tuning) so PPO explores `Specialists` tech once `science >= 35` and `min(W, M) >= 6` without collapsing Warp Gate or Science budgets.
  - Address `Terraforming` under-researching in `AdmiralNet` (remove/parameterize the `-1.00/lvl` static prior above level 2 and add a tech-ID embedding to `research_tech_head`).

### 4. Topology-Aware Spawn Priors (`VoronoiNbrs`, `VorBinary`)
- **Empirical signal (`topology_study.json`):** Tick-0 geometry predicts `63.3%` of Admiral seat orderings (`VoronoiNbrs` alone shifts Top-3 from `85% -> 20%`). `VorBinary` (Binary Stars in Voronoi basin) is the #1 single correlate of Human victory (`r = +0.54**`).
- **Ideas:** Feed `voronoi_neighbors` / `border_porosity` / `binary_basin_count` into posture/budget heuristics or `admiral_net.py` (e.g., slightly higher early `Terraforming` + *Mineral Extractor* weight on binary-rich basins; tighter border deterrence on 4-front center spawns).

### 5. Per-Seat `isAIControlled` Belief Routing
- **Why:** If a self-play-trained model (like Run B / Run C) drifts on built-in AI benchmarks (`2.67` vs. Run A's `2.31`), routing built-in AI / AFK seats through a fast-snowballing belief/value net while routing human/strong seats through the strong-opponent net preserves maximum snowball speed in mixed lobbies.

### 6. Frontier-First Closest-Origin Expansion Consolidation (Issue #86)
- **Status:** Fork-carrier purchase deferral (`deferForkClaimCarriers`, S14, PR #113) and `frontierFurthestFirstBonus` are **shipped**, cutting early carrier bloat dramatically.
- **Remaining:** Prioritize assigning the closest owned frontier star(s) to outermost frontier branches before deeper interior stars consume them on nearer fill-ins.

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

### 10. Chokepoint / Cut-Vertex Attack Desire & Staging (`tacticalExecutor.ts`, `admiral_net.py`)
- **Current limitation:** `_executeCoordinatedInvasions` scores each reachable enemy star `t` using only `t`'s local `_starStrategicValue` (`score = value / (max(5, baseRequired) * sqrt(minEta))`), and `AdmiralNet`'s `frontier_head` has no explicit articulation-point or cut-component features. Because outlying enemy stars are usually cheaper to capture (`baseRequired` is smaller) than the bridge star connecting them to the enemy's core, Admiral tends to nibble outliers first instead of cutting off the bridge to starve and trap the pocket behind it.
- **Design (gated behind a tunable `TacticalExecutorConfig` switch, e.g. `chokepointCutValueScale`):**
  1. **Enemy hyperspace + wormhole cut value:** For each enemy empire `ePid`, build its 1-hop hyperspace + wormhole adjacency graph `G_e` at its current Hyperspace level and compute `cutOffValue(t)` = total `_starStrategicValue` (and/or trapped ship mass) of enemy stars disconnected from `ePid`'s largest/highest-value component if `t` is removed.
  2. **Holdability & priority-only boost:** Add a capped bonus (`min(baseValue * cap, cutOffValue * chokepointCutValueScale)`) to target priority `value` in `_executeCoordinatedInvasions` — **never** reducing required attack sizing (`offenseReinforcementAware` + `holdExposureCutoff` still enforce that we can hold the bridge against pincer counter-attacks from both the core and the cut-off pocket, and discount the bonus if the enemy is 1 Hyperspace level from bypassing `t`).
  3. **Staging propagation:** Propagate the boosted effective desire into `_executeLogistics` (`maxDesire`) so rear ships actually mass opposite high-value bridge stars rather than idling behind a well-defended chokepoint.

### 11. Opponent Specialist-Token Ledger & Ambush Sizing (`beliefTracker`, `admiral_net.py`, `tacticalExecutor.ts`)
- **Current limitation:** Last-minute defensive specialist drops — especially a *General* (`5` tokens, `+3` Weapons), *Colonel* (`3` tokens, `+2` Weapons), *Lieutenant* (`2` tokens, `+1` Weapons), or *Orbital Cannon* (`2` tokens, `+1` Defender Bonus) — can flip an evenly sized invasion into a wipe. `AdmiralNet` already pre-trains `aux_opp_state_head` on `[log1p(credits)/8, log1p(spec_tokens)/4, researchingNow]` (`admiral_pretrain.py`), but that prediction is never exported to `TacticalExecutor` or surfaced in the belief map, and no deterministic token ledger is maintained across ticks.
- **Exact public accounting (modulo private token gifts/trades):**
  1. **Exact income:** `startingCreditsSpecialists`, per-cycle `research.specialists.level`, and `stats.totalStars` are all public (outside Ultra Dark out-of-scan), making cumulative earned tokens exact under both `simplified` and `dependsOnStarCount` (`playerCycleRewards.ts`).
  2. **Spend tracking & bounds:** `stats.totalStarSpecialists` and `stats.totalCarrierSpecialists` are public on every tick. Tracking cumulative hires (positive deltas + newly-seen specialist IDs, never refunding killed/expired specialists) yields exact remaining tokens for zero-spend opponents and tight `(upperBound, expected)` balances once fog hires occur (combining exact costs of seen specialists with a cost prior / `aux_opp_state_head` for unseen fog hires).
- **Tactical consumption (gated behind a tunable `TacticalExecutorConfig` weight):**
  - Instead of a flat global `attackMargin` hike, feed each active human/Admiral opponent's estimated unspent tokens (skipping AFK / built-in AI seats) into `_requiredShipsForTarget` as a fractional weapons-ambush buffer (`+1` W at `>= 2` tokens, `+2` W at `>= 3`, `+3` W at `>= 5`), scaled to high-value/decisive targets so early/mid-game `W3 -> W6` swings are respected without stalling cheap frontier skirmishes — and tighten immediately once a rival spends tokens elsewhere.

---

## Priority 2 — Live Hybrid Diplomatic Mode (Deferred Until Live Play / Separate Track)

- **Issue #69 — Live Alliance Research Division & Cycle 1–3 Multi-Front Diplomatic Advisories (`server/sim/admiral/live/researchCoordinator.ts`):**
  - Humans gain `44–49%` of tech levels via alliance trades (`+21.2` traded levels/winner), sharing a single `Banking`/`Terraforming` researcher. Upgrade `researchCoordinator.ts` to propose complementary research tracks and flag `VoronoiNbrs >= 3` spawns for early Cycle 1–3 alliance proposals.
- **Live Opponent Topology & Threat Ranker in Private Notes (`server/sim/admiral/live/`):**
  - Defer until after 1–2 initial Live Hybrid games. Enable **only** when `darkGalaxy` is `"disabled"` or `"start"` (auto-skip dark/fog/ultraDark galaxies). Compute Tick-1 `SpawnScore` + public scoreboard `LiveTrajectory` (flagging anomalous `E+I`/star growth as hidden Binary Stars `Bin?`) and splice cleanly into Private Notes at cycle boundaries.
