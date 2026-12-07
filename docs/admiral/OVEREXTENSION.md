# Overextension: should star value include how defensible a star is?

7 Dec 2026. Branch `claude/project-thread-tzg2ub`, built on PR #91 (ship-count targets). Everything is behind `TacticalExecutorConfig` fields that are off by default, so current play is unchanged.

## Short answer

- **The idea is sound, but a discount on star value doesn't change what Admiral does.** Admiral's star value only sets the *order* in which it claims and invades. It still goes after every target it can afford. Eight variants of a multiplicative discount (distance from the production centre, enemy-vs-own reach, own neighbours, nearby enemy count, and combinations) all played the current Admiral to a draw, and a trace showed the same number of stars lost.
- **A cutoff works better than a discount.** Skipping a target when an enemy star is more than twice as close to it as our nearest industry star gained **+0.43 ± 0.21 places** over 48 head-to-head games (24 seat-swapped pairs) against the current Admiral, about 2 standard errors. Admiral seats ended with **36 stars instead of 29** and lost fewer stars (44 vs 48 per seat over 800 ticks).
- **Inverse distance from the production centre is the weakest measure.** It penalises safe pockets far from home just as much as exposed salients, and it doesn't look at enemies at all. What matters is **relative reach**: who can get ships to the star first.
- **A cutoff that is too strict is worse than none.** Gating on all terms together (reach, neighbours, enemy count, floor 0.3) stopped expansion: peak 20 stars against 63, **−0.48 places**.

## Where star value is computed

| Agent | Code | Formula | Used for |
|---|---|---|---|
| Built-in AI (Commander's base) | `AIService._getStarScore`, `server/services/ai.ts` | `starValueWeights · infrastructure + starResourceWeight · natural resources` | Invasion orders, scaled by `hyperspaceRange / distance` from the launching star. That is already an inverse-distance term, but from the launcher, not from the empire. |
| Admiral | `TacticalExecutor._starStrategicValue`, `server/sim/admiral/tacticalExecutor.ts` | `10 + 0.4·natural + 4·eco + 6·ind + 5·sci`, ×1.2–1.4 for binary, wormhole, pulsar, black hole, +15 warp gate | Claims: `value × attackDesire × frontierMult × qualityMult / ETA^0.8`. Invasions: `value × attackDesire / (ships needed × √ETA)`. |

Admiral's claim scoring already does the **opposite** of your idea for neutral stars. `frontierNearMult` (2.4×) boosts stars that an enemy is about as close to as we are, and `backlinePenalty` (0.72×) discounts safe ones. That rule, added in PR #42, means "grab contested stars before the neighbour does". So any defensibility term pulls against it.

AdmiralNet's `attackDesire` also multiplies the value. A trained net could learn defensibility itself if it had the right inputs. Today it sees distances and owners per star pair, but not a ready-made exposure feature.

## What was built

`TacticalExecutor._holdabilityMultipliers` computes a factor in (0, 1] per star, once per tick for claims and once for invasions:

| Field | Term |
|---|---|
| `holdCentroidWeight` | `(1 + distance to the industry-weighted centre of own stars / hyperspace range)^-w`. This is your original idea. |
| `holdExposureWeight` | `(dOwnIndustry / dEnemy)^-w` when the nearest enemy star is closer than our nearest star with industry, else 1. |
| `holdSupportWeight` | `((min(own or allied stars within range, 3) + 1) / 4)^w`. A chain link has 1 neighbour, a star inside a blob has 3 or more. |
| `holdThreatWeight`, `holdThreatRadiusHops` | `(1 + enemy stars within radius × hyperspace range)^-w`. This is your "how many enemies are nearby". |
| `holdAllySupport` | Allied stars count as neighbours (on by default once any hold weight is set). Allies are already excluded from the enemy terms. |
| `holdMinMult` | Floor on the product (0.15). |
| `holdSkipBelow` | Skip claim and invasion targets whose factor is below this. 0 = off. |
| `holdApplyClaims`, `holdApplyInvasions` | Where to apply it. |

## Results

**Setup.** 10-player standard, 800-tick limit, fog on. Each game has 3 Admiral seats with the variant config and 3 with today's defaults, plus 4 built-in AIs. Every seed is played twice with the two sides' seats swapped. Both sides use the untrained AdmiralNet, so only the executor config differs. No trained Admiral checkpoint was available here. "Place advantage" is how many places better the variant's seats finished on average; positive is better.

**Discounts (16 pairs, 32 games each, seeds 960000+)**

| Variant | Place advantage |
|---|---|
| Centroid distance, w = 1 | −0.10 ± 0.16 |
| Enemy-vs-own reach, w = 1 | 0.00 ± 0.18 |
| Reach, w = 2 | −0.16 ± 0.17 |
| Own neighbours, w = 1 | +0.11 ± 0.10 |
| Reach + neighbours | −0.04 ± 0.12 |
| Nearby enemies, w = 0.5 | −0.14 ± 0.14 |
| Nearby enemies, w = 1 | −0.07 ± 0.18 |
| Reach + neighbours + enemies | +0.08 ± 0.11 |

All are inside noise. The trace (6 pairs, reach + neighbours + enemies) shows why: stars lost per seat 42.9 vs 43.3, share of thinly connected stars 0.62 vs 0.61. Behaviour barely changed.

**Cutoffs (with ownership trace)**

| Variant | Pairs | Place advantage | Stars lost per seat | Peak stars | Final stars |
|---|---|---|---|---|---|
| All terms, skip below 0.3 | 8 | −0.48 ± 0.28 | 8 vs 53 | 20 vs 63 | 13 vs 49 |
| Reach only, skip if enemy is 2× closer (`holdExposureWeight` 1, `holdSkipBelow` 0.5) | 24 | **+0.43 ± 0.21** | 44 vs 48 | 49 vs 45 | **36 vs 29** |

The 24 pairs of the reach cutoff came in three batches of 8 on different seeds: +0.69, +0.46 and +0.15. Every batch was positive and every batch ended with about 5–10 more stars. "Stars lost" counts every star that changed to another owner between production cycles, so it includes stars that were retaken later. About 45 per seat in 800 ticks shows how much stars change hands in these games.

## Caveats

- Both sides used the untrained net. A trained AdmiralNet shapes `attackDesire` and may already avoid some exposed targets, so the gain may shrink. Re-run with a trained checkpoint before changing defaults.
- +0.43 ± 0.21 is about 2 standard errors. It is suggestive, not settled. 48 more games would make it clearer.
- Only the 2× threshold was tried for the reach cutoff. 1.5× and 3× are the next obvious points.
- Allies almost never form in these arena games, so the ally term is untested.

## Suggested next steps

1. Re-run the reach cutoff with a trained Admiral checkpoint on both sides, and sweep the threshold (skip below 0.33, 0.5, 0.67).
2. Give AdmiralNet the reach ratio and neighbour count as per-star input features, so `attackDesire` can learn defensibility rather than relying on a fixed rule.
3. Apply the same reach ratio to infrastructure spending. The executor already halves science and cuts economy on hostile-border stars, but it does not check whether an enemy can reach the star faster than we can.

## Reproduce

From `server/`:

```sh
# discounts, head-to-head against today's defaults
python3 sim/admiral/eval/head_to_head_config.py out.jsonl sim/admiral/eval/holdability/variants.json --pairs 16 --max-ticks 800
# cutoff, with ownership trace and stars-lost summary
python3 sim/admiral/eval/holdability_trace.py /tmp/trace sim/admiral/eval/holdability/gate_exposure.json --pairs 8 --first-seed 960000
```
