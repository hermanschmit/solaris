# Mid-game ship logistics: how it works, how far from optimal, and the "target balance" idea

5 Dec 2026. Based on `sim-engine` at 8b8115d (after PR #89; PR #90 is still open and only touches early expansion). No Admiral or TacticalExecutor code was changed. The evaluation tools are in `server/sim/admiral/eval/` (copies and raw logs in the project folder, `notes/logistics-audit/`).

## Short answer

- **You're right about the structure.** No component decides "how many ships should sit at each star". Five separate routines (defence, claims, invasions, logistics, evacuation) each decide for themselves, every tick, and take ships from a shared pool in a fixed order. Logistics gets whatever is left. Each one is a local greedy rule.
- **The routing isn't where the waste is.** For the net change in ship balance the executor actually produced, its moves cost only **4–8% more ship-ticks than a min-cost transport solution** within a cycle, and **13–21% more** over five cycles. A solver that only finds better routes for the same moves would save little.
- **The chaos comes from targets that keep changing and pull against each other.** With AdmiralNet and the belief tracker playing, an Admiral seat launches about **19 carriers per cycle**, and in the mid-game **40–53% of its ships are in flight** at any moment. Only **24% of the stars it ships to in one cycle are shipped to again in the next**, and **25%** of the stars that received ships in one cycle send ships out in the next. The border-star "how many to keep here" number is defined three different ways in three routines (below), so logistics fills a border star and invasions drain it.
- **Your formulation fits, and the hook already exists.** `AdmiralDecision.garrisonTarget` (one number per own star) is in the executor's interface and is used by logistics, defence and invasions. AdmiralNet never sets it. Its outputs today are frontier scores on up to 32 *non-own* stars, posture, target empire, budget split and three knobs. So the net has no direct say over where ships wait. Adding a per-own-star target head and replacing the five ad-hoc reserves with one transport solve is the clean version of your idea. The main win would be legibility and stability, not ship-ticks.

## 1. What the executor does today

`TacticalExecutor.executeTick` runs **every tick** for each Admiral seat. AdmiralNet decides once a cycle. Each tick it:

1. **Pools** ships from idle carriers onto their stars, and records ships already in flight (`committedTargets`).
2. **Defence and triage.** For each incoming enemy wave it sums the free ships that can arrive in time. If enough can come, it sends exactly the extra needed. If not, the star is marked doomed and evacuated just before impact.
3. **Spending.** Infrastructure, warp gates and specialists.
4. **Claims** of neutral stars.
5. **Invasions.** Mode A is a synchronised strike from 1–3 border stars that arrive within 8 ticks of each other. Mode B is a single armada from one rear star. Launch stars keep a guard of `min(22, 0.15 × other enemy ships in range)`.
6. **Logistics** (`_executeLogistics`), using whatever ships are left:
   - **Sinks:** own stars an enemy can reach, or within one jump of an enemy star. Each wants `max(garrisonTarget, 20 + 0.65 × enemy ships that could strike + 25 × max attackDesire nearby)`. "Advance hub" perimeter stars want 40. Demand is that number minus current and inbound ships.
   - **Sources:** interior stars with no demand. A star with no idle carrier must have built up at least `max(8, 0.7 × its production per cycle)` ships first.
   - **Assignment:** greedy. Sources go in order of surplus. Each picks the one sink with the highest `demand / eta²` and sends its **whole surplus** there, not just what that sink needs. Each source launches at most once per tick, and at most one ferry runs on each first hop.
   - **Ferries** do a round trip and come home empty. On the way they collect from interior stars they pass.
   - **Border stars are never sources.** Ships reaching the front only leave through invasions, defence or evacuation.

The "how many ships belong at a border star" number is set three ways:

| Where | Rule |
|---|---|
| Baseline garrison (defence, and the reserve kept at logistics sources) | `min(40, 0.2 × enemy ships in range)` |
| Logistics fill target | `20 + 0.65 × enemy strike ships + 25 × attackDesire` |
| Invasion guard (how far invasions may drain it) | `min(22, 0.15 × other enemy ships in range)` |

So logistics fills a border star up to one number, invasions empty it down to another, and logistics refills it the next tick. Because AdmiralNet re-scores `attackDesire` every cycle, and `25 × desire` can be hundreds of ships (desire runs to about 40 after posture and target multipliers), the fill targets also jump between cycles.

## 2. Measurements

**Setup.** Standard 10-player settings, seeds 1–8, three Admiral seats per game, the other seven are built-in AI, at most 800 ticks. Three variants:

- **net:** untrained AdmiralNet via `admiral_rollout` (policy heads at their domain priors, and belief tracker priors under fog). `ckpt_580.pt` in the project folder is a Commander checkpoint, not an Admiral one, so no trained Admiral weights were available here. Games ended at ticks 259–422 because the Admirals won quickly.
- **std:** the executor with an empty decision under fog. With no beliefs supplied, hidden stars show their last-seen ships.
- **omni:** the same without fog.

The harness wraps executor and waypoint methods on the instance to log every launch, with the phase it came from, and every drop. It never changes a decision.

**Routing compared with optimal.** For each window it takes the moves between own stars (logistics, defence, evacuation, sweeps), computes each star's net change, and solves the transportation problem that produces the same net change at least cost. Cost is travel ticks on the executor's own travel graph.

| Variant | Window | Ships moved / ships that had to move | Ship-ticks vs optimal | Share of moved ships passing through a star that also sent |
|---|---|---|---|---|
| net | 1 cycle | 1.08 | **1.07** | 0.07 |
| net | 5 cycles | 1.27 | **1.18** | 0.21 |
| std | 1 cycle | 1.09 | 1.06 | 0.08 |
| std | 5 cycles | 1.30 | 1.18 | 0.23 |
| omni | 1 cycle | 1.10 | 1.04 | 0.09 |
| omni | 5 cycles | 1.31 | 1.13 | 0.23 |

Within a cycle the greedy rule picks nearly the same moves a min-cost solver would. The waste shows up over several cycles, when ships move one way and later go back or move on. That is a symptom of the target changing, not of bad routing.

**Stability and launch volume** (whole game unless a row says otherwise):

| | net | std | omni |
|---|---|---|---|
| Carriers launched per seat per cycle | 19.1 | 14.1 | 11.6 |
| …invasions / logistics / defence / evacuation / claims | 8.2 / 6.2 / 1.7 / 1.5 / 1.5 | 7.9 / 2.7 / 1.6 / 1.2 / 0.7 | 3.7 / 4.3 / 1.6 / 1.1 / 0.9 |
| Stars shipped to in consecutive cycles (Jaccard) | 0.24 | 0.29 | 0.31 |
| Receivers that become senders next cycle | 25% | 26% | 23% |
| Ships in flight, cycles 10–19 | **44–47%** | – | 24–26% |
| Invasion launches whose target is ours within 3 cycles | 64% | 29% | 57% |
| Invasion ships on launches whose target wasn't taken | 41% | 48% | 46% |

The std run's many 4-ship "invasions" (51% of its invasion launches) come from running with no beliefs: never-seen stars show 0 ships. They mostly disappear with the belief tracker (6% in net), so treat std's invasion numbers as an artefact.

**What this means for a human watching.** With about 19 launches a cycle, half the fleet in the air, and destinations that mostly change from one cycle to the next, there's no stable picture to read. Each move is reasonable locally, and the moves within a cycle are close to cost-optimal, but nothing ties them to a stated goal.

## 3. Your formulation

> AdmiralNet sets a desired ship balance per star; TacticalExecutor solves a transport problem to reach it.

**What it gets right**

- **It names the missing object.** One target vector replaces the three border-reserve rules and the separate fill and drain logic. Logistics, defence and invasion launches can all be read as "move toward the target".
- **It's legible and cooperative.** You can show the target on the map ("Admiral wants 300 at Vega") and the difference between current and target. A human player can also *edit* the target, which works better than editing individual orders.
- **It's the right RL action.** One number per own star is a small, dense, interpretable action. That suits the arena goal better than tuning the heuristics' constants (`attackDesire`, knobs). The interface field `garrisonTarget` is already there and already honoured, so only a head and a solver are missing.

**Where it needs care** (the measurements point here)

1. **Stability matters more than optimality.** Plain min-cost flow re-solved every tick against a target that moves every cycle will still churn. The data shows the churn comes from targets moving, not from bad routes. You need hysteresis: fix the target for the cycle, ignore deviations under some fraction (say 15%), and charge each carrier launch a fixed cost. That fixed charge makes it a fixed-charge transport problem, but a greedy or LP-rounding solution is fine at this size (≤ 60 own stars).
2. **Time and production.** Ships appear at stars while others are in flight. Use a target for a time ("at tick T"), not for now, and count inbound and expected production as supply. A time-expanded network over the next 20–40 ticks with integer travel times is small enough: 60 stars × 40 ticks.
3. **Invasions and defence are deadline demands, not balances.** Model them as extra demand at a staging star with a must-arrive-by tick and a priority (defence > invasion staging > balance). Mode A's time-on-target maps directly onto this. Doomed-star triage then just means the demand can't be met by its deadline.
4. **Scale.** Have the head output *shares* of mobile ships (a softmax over own stars, times current ships), not counts. Counts range from 10 to 50,000. Zero-initialise it so it reproduces today's heuristic targets, so training starts from current play.
5. **Who sets the target for stars the net doesn't score.** The frontier head only covers up to 32 non-own stars. The new head covers own stars, using the same masked per-star pattern.

**Expected gains, plainly.** In ship-ticks, at most about 7% within a cycle and about 18% over five cycles. That's an upper bound if the targets stayed the same. The larger, harder-to-measure gains: fewer launches and less in flight (half the fleet in the air can't defend anything), no fill-then-drain at the border, and a plan you can read. The next useful measurement is a prototype solver behind a flag, run on these seeds with the same harness. It would show launches per cycle, share in flight, Jaccard and win rate before and after. That changes executor code, so I haven't started it.

## How to reproduce

From `server/`:

```sh
# executor priors, fog on (AUDIT_FOG=0 for full vision)
npx tsx sim/admiral/eval/logisticsAudit.ts standard 1 800 0,3,6 /tmp/la/std-1.jsonl
# AdmiralNet + belief tracker (any Admiral checkpoint, or "untrained")
AUDIT_DIR=/tmp/la/net python3 sim/admiral/eval/run_net_audit.py --checkpoint untrained --games 8 --first-seed 1 --workers 4 --max-ticks 800
# reports
python3 sim/admiral/eval/analyze_logistics.py /tmp/out.json "/tmp/la/net/*.jsonl"
python3 sim/admiral/eval/analyze_invasions.py "/tmp/la/net/*.jsonl"
```

Raw logs from this run are in the project folder (`notes/logistics-audit/runs.tgz`). Caveats: the harness attributes ships to the phase that launched them, and a carrier that passes several stars in one tick is credited at the last one. The "target taken within 3 cycles" check only looks at ownership at cycle boundaries.
## Follow-up: how noisy is the border target? (5 Dec)

Recorded with `AUDIT_WANT=1`. On every tick this re-derives `_executeLogistics`' fill target for each border star from the arguments it is given. Data: 4 AdmiralNet games (758 border stars, 74k border-star ticks) and 2 executor-only games (fog on).

| | net | std |
|---|---|---|
| Median tick-to-tick change in want | 0.4% | 0% |
| Ticks where want moves >10% / >25% | 9% / 3% | 12% / 7% |
| Median / p90 distance from a 20-tick EMA | 7% / 28% | 3% / 48% |
| Sink on/off switches per 100 border-star ticks: raw / EMA5 / EMA20 | 1.9 / 1.7 / 1.5 | 2.4 / 1.8 / 1.5 |
| Border star loses >50% of its ships in one tick, per 100 ticks | 1.7 | 1.3 |
| Share of want from the 25 × desire term (median) | 18% | 38% |

The target is mostly steady, with occasional big jumps. The jumps happen when an enemy fleet comes into reach or out of view, or a nearby star changes hands. A 20-tick average would cut sink on/off switching by about 20–35%. Border stars being drained in a single tick (invasion launches) happens about as often as a switch. So averaging helps a little, but most of the churn comes from the fill-then-drain conflict and from the border itself moving. Caveat: these are untrained heads. A trained net that re-scores `attackDesire` more sharply each cycle would add jumps at cycle boundaries; today the median change at a boundary is 0.2%.

## Follow-up: what "optimal" means here

It is not NP-hard, because the problem is deliberately narrow. For each window: take the net change in ships per own star that the executor actually produced. Then find the cheapest flow that produces the same change, with cost = ships × shortest-path travel ticks. That is the classic transportation problem, a linear program solved exactly (HiGHS via scipy). Its constraint matrix is totally unimodular, so with integer supplies there is an integer optimum. Runtime is milliseconds for 60 stars.

What it leaves out is exactly what makes the real thing hard: a fixed cost per carrier launched (fixed-charge transportation is NP-hard), carriers picking up at several stars on one route (`collectAll`, a pickup-and-delivery routing problem), arrival deadlines and ships produced while carriers are in flight. So the number is a **lower bound on ship-ticks for the same net effect**, not a better plan that could actually be executed. A practical executor would solve the LP (or a time-expanded min-cost flow, still polynomial), then round it into launches with simple rules. It does not need to solve the NP-hard version exactly.

## Follow-up: ship-count targets exposed and tuned (5 Dec)

**What changed in the executor.** The hard-coded targets are now `TacticalExecutorConfig` fields. Their defaults are the old literals, so nothing changes unless a config is passed: three 400-tick standard games gave byte-identical audit logs before and after, and the 15 Admiral specs pass.

| Field | Default | Meaning |
|---|---|---|
| `garrisonBaseCap`, `garrisonBaseFrac` | 40, 0.2 | Baseline border garrison `min(cap, ceil(frac × enemy ships in range))` |
| `logisticsFillBase`, `logisticsFillStrikeFrac`, `logisticsFillDesireShips` | 20, 0.65, 25 | Front-star fill target `base + frac × strike ships + desireShips × attackDesire` |
| `logisticsHubWant` | 40 | Fill target on advance perimeter hubs |
| `logisticsStockpileMin`, `logisticsStockpileProdFrac` | 8, 0.7 | An interior star without an idle carrier ships only once it holds `max(min, ceil(frac × production per cycle))` |
| `logisticsFillEmaAlpha` | 1.0 (off) | EMA weight on the newest fill target |
| `invasionKeepFillFrac` | 0 (off) | Invasion launchers keep at least this fraction of their fill target, so invasions stop draining border stars below what logistics refills them to |

Fill targets are computed once per tick and shared by invasions and logistics. `tune_tactical_executor.py` has the new fields and a `--params` option (group `ship_targets`, which also includes `borderGuardCap`/`borderGuardFrac`) to search only those while holding the rest at defaults.

**Tuning run.** Optuna TPE ran 16 trials. Each was 8 mirrored seed pairs (seeds 940000+), with promising trials extended to 16. The game was 10-player standard with a 600-tick limit. Learner and opponent were both untrained AdmiralNet; the opponent used the frozen v1 executor. No trained Admiral checkpoint was available in this environment. On the tuning seeds, defaults scored −0.21 places. All 15 other trials scored between +0.06 and +0.77; the best was trial 2, at +0.77 ± 0.22.

**Held-out check** (16 new seed pairs from 950000, 32 games per variant, same seeds for every variant):

| Variant | Place advantage vs v1 | Admiral mean place |
|---|---|---|
| Defaults | −0.01 ± 0.14 | 4.28 |
| `invasionKeepFillFrac` 0.6 only | +0.27 ± 0.18 | 3.98 |
| `logisticsFillEmaAlpha` 0.4 only | +0.04 ± 0.16 | 4.21 |
| Both | +0.18 ± 0.23 | 4.05 |
| **Best tuned** (`sim/admiral/configs/ship_targets_tuned_v1.json`) | **+0.46 ± 0.23** | 3.96 |

The invasion floor (stop draining border stars) carries most of the gain. The fill-target EMA alone does nothing measurable, which matches the noise measurement above. The best tuned config's other changes push the same way: hub target 40 → 2, a higher garrison fraction, a larger stockpile before an interior star ships, a weaker invasion guard, and more weight on `attackDesire`. Win rate did not move (12.5% vs 13.5%), so the gain is in placement, not wins. At about 1.7 standard errors, it is suggestive but not settled.

**Legibility with the tuned config** (logistics audit, the same 8 AdmiralNet games as section 2):

| | Defaults | Tuned |
|---|---|---|
| Carrier launches per seat per cycle | 19.1 | 15.2 |
| …of which invasions | 8.2 | 4.3 |
| Ships in flight, cycles 10–19 | 45% | 28% |
| Receivers that become senders next cycle | 25% | 18% |
| Destination-star overlap cycle to cycle (Jaccard) | 0.24 | 0.32 |
| Invasion ships on launches whose target wasn't taken | 41% | 33% |
| Routing vs min-cost, 1 / 5 cycles | 1.07 / 1.18 | 1.03 / 1.10 |

**Caveats.** Both sides were untrained nets, so these are the executor's priors. A trained checkpoint changes `attackDesire` and budget, and the tuned `logisticsFillDesireShips` (56) amplifies `attackDesire`. Re-run the held-out check with a trained Admiral and `--opponent-baseline v1` before changing defaults. Command:
`python3 sim/admiral/eval/ablate_executor_config.py out.jsonl variants.json --checkpoint <admiral.pt> --opponent <admiral.pt> --pairs 32`.
