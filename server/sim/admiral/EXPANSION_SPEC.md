# Opening expansion: specification

What `TacticalExecutor` should do when it claims unclaimed stars, how that is
measured, and what the tests check. Code: `_executeClaims` and
`_extendClaimChain` in [tacticalExecutor.ts](./tacticalExecutor.ts). Metrics:
[expansionMetrics.ts](./expansionMetrics.ts). Tests:
[expansion.spec.ts](./expansion.spec.ts).

## Goals, in priority order

1. **Reach the farthest reachable stars as early as possible.**
2. **Capture every reachable star as early as possible.**
3. **Use as few carriers as possible**, but only without giving up 1 or 2.

## Engine timing facts the spec relies on

- A carrier always stops at each waypoint star, so a hop takes
  `ceil(distance / speed)` ticks. Any movement left over in the arrival tick
  is lost. Wormhole pairs take 1 tick.
- Waypoint actions (drop, collect, garrison) happen in the arrival tick. The
  carrier leaves for its next waypoint on the next tick, so **a drop costs no
  extra tick**.
- A carrier built at a star can be ordered in the same pass and moves on the
  next tick, so **building costs no extra tick**.
- Capturing an unclaimed star with no garrison costs no ships. One ship can
  capture a whole chain of stars.
- In a tick, the executor runs after movement and combat. A carrier that
  arrives on tick _t_ can be re-ordered at the end of tick _t_ and moves on
  tick _t+1_, with no idle tick.
- A player can give orders before the first tick. Admiral seats now do this
  (`preStartOrders`, default on), so opening carriers move on tick 1.

## Reference bounds

**T\*(v), earliest arrival.** This is a multi-source shortest path from the
player's own stars to unclaimed star _v_. It may pass through own and
unclaimed, non-dead stars. Edges are hops within hyperspace range, and each
hop costs `ceil(d / speed)` ticks, or 1 tick for a wormhole. The bound is
measured from the state in which orders are given, so with pre-start orders
the ideal capture tick of _v_ is exactly T\*(v).

**R, the reachable set.** R is every star with T\*(v) ≤ H, where H is the test
horizon: 40 ticks, two production cycles, on the standard settings.

**K\*, fewest carriers.** A carrier can capture star _a_ and then star _b_
without making _b_ late only if T\*(a) + hop(a, b) = T\*(b), which is a "tight"
edge. Carriers may share stars, so K\* is a minimum chain cover of the
transitive closure of the tight-edge DAG. By Dilworth's theorem, K\* =
|targets| − maximum bipartite matching. K\* is the same whether a branch's
carrier is built at a starting star on tick 0 or at the branch star when the
branch star is captured, because both arrive at the same tick. Building at the
frontier only helps when starting ships or credits run short.

## Measured properties (`ExpansionTracker.score`)

| # | Property | Definition | Target |
|---|----------|------------|--------|
| 1 | `farthestLateness` | Max of (capture tick − T\*) over the farthest 10% of captured stars in R (at least one) | 0 |
| 2 | `maxLateness` / `totalLateness` | Max / sum of (capture tick − T\*) over captured stars in R | 0 |
| 2 | `coverageLateness` | Last capture tick over R − max T\* over R (∞ if any star in R was not captured) | 0 when nothing is contested |
| 3 | `claimCarriers` vs `kStar` | Carriers present at a star of R in the tick it was captured, vs K\* for the captured stars | equal when nothing is contested |

Scores compare lexicographically in this order.

## Required executor behaviour

1. **Chain to the leaf.** A claim carrier sent to a target keeps going past
   it. Each next hop goes to an eligible unclaimed star that the carrier
   reaches no later than any own star could (`arrival + hop ≤ T*`). Among the
   possible next stars, it picks the one whose subtree holds the farthest such
   star. Every star on the route is then committed, so no other carrier is
   sent for it. The chain length is capped by `claimChainMaxHops` (default 12,
   0 disables) and by the 30-waypoint limit. In dark-mode games the route only
   uses stars in scanning range.
2. **One ship per carrier, plus hedges.** A claim carrier takes 1 ship, plus 1
   for each planned seed drop and the leaf's out-of-range subtree seed (capped
   by `maxSubtreeSeedShips`). It no longer takes one ship per hop. Seed ships
   never take the last ships another pending claim needs from the same
   fastest star, because that would push the claim to a slower source and
   make it late.
3. **Pre-start orders.** `AdmiralEnv` runs Admiral seats' executors once at
   tick 0, before the first tick. Turn it off with
   `reset({ preStartOrders: false })`.

Target choice is unchanged. Candidates are still ranked by value × desire ×
frontier × quality / ETA^0.8. The ranking decides which star a source serves
first. The chain rule makes sure that serving a near star doesn't cost an
extra carrier for the stars behind it.

## Tests (`expansion.spec.ts`)

- **Isolated straight chain** (4 stars, 2 ly apart, 2.5 ly range): all
  captured at T\*, 1 carrier (K\* = 1). The old executor used 4 carriers and
  was 1 tick late.
- **Isolated tree** (hub → 2 leaves + a 2-star tail): all captured at T\*,
  3 carriers = K\*. The old executor used 4 carriers and missed a star.
- **Pre-start orders:** lateness 0 with them, 1 without.
- **Standard seeds 1, 3, 5, 6, 7, 8** with built-in AI neighbours: every star
  this seat takes is captured at T\*. Where nothing in R was lost to a
  neighbour, coverage is on time and carriers = K\*.

Before/after on standard seeds 1–8 (H = 40):

| seed | old max lateness | new | old carriers / K\* | new carriers / K\* |
|------|-----------------|-----|--------------------|--------------------|
| 1 | 1 | 0 | 12 / 8 | 10 / 8 |
| 3 | 10 | 0 | 16 / 7 | 9 / 7 |
| 5 | 7 | 0 | 11 / 7 | 10 / 8 |
| 6 | 1 | 0 | 11 / 9 | 10 / 9 |
| 7 | 1 | 0 | 4 / 2 | 2 / 2 |
| 8 | 8 | 0 | 9 / 5 | 5 / 5 |

Seeds 2 and 4 are crowded: neighbours take or retake most of R. Lateness and
K\* there reflect fights, not routing, so the tests leave them out.

## Not covered

- Contested expansion. Racing a neighbour to a star is about how many ships
  arrive, not routing. The frontier multipliers still decide which contested
  stars come first.
- Hyperspace research during the window. T\* is computed once, from the start
  state.
- Warp gates. None exist at the start.
