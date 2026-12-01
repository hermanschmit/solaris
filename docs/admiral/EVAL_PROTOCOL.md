# Admiral — Evaluation Protocol, Static Baseline & Checkpoint Archiving

Use this protocol for **all** benchmark comparisons (human or autonomous `/goal` swarm) so results are statistically valid, reproducible, and free of moving-baseline drift or seed overfitting.

---

## 1. Golden Rules for Valid Benchmarks

1. **Always use `--swap-seats` (mirror pairing):** Every seed is played twice with learner and opponent seats swapped, canceling Tick-0 spawn geometry bias (`r_oos = +0.559`) and cutting `PlAdv` SE roughly in half.
2. **Primary optimization metric:** **`place_advantage`** (`opp_mean_place - admiral_mean_place`, positive = better) with seed-clustered **`place_advantage_se`**. Only promote a change when `place_advantage > 0` by at least **`+1.5σ` to `+2.0σ`** on the held-out validation bank (and built-in AI mean place does not regress significantly).
3. **Never touch frozen baselines or held-out validation seeds:**
   - **Frozen static baseline code:** `server/sim/admiral/baselines/tacticalExecutorV1.ts` and `server/sim/admiral/python/baselines/admiral_net_v1.py` — **DO NOT MODIFY**.
   - **Canonical static baseline checkpoint:** `server/data/baselines/runA_ema490.pt` (a copy of `admiral3/ema_490.pt`).

---

## 2. Seed Bank Partitioning (Prevent Overfitting!)

| Bank | Seeds (`--first-seed` / `--games` with `--swap-seats`) | Total Games | Allowed Usage |
| :--- | :--- | :---: | :--- |
| **Fast Screen (Tuner Stage 1)** | `940000`–`940015` (`--games 16 --swap-seats`) | 32 | Rapid pruning of bad Vizier/Optuna/code trials (~20–40s on 32–64 CPUs). |
| **Full Tuning Eval (Tuner Stage 2)** | `940000`–`940039` (`--games 40 --swap-seats`) | 80 | Comparing top candidates during optimization (`SE ≈ ±0.10`). |
| **Historical Dev Bank** | `920000`–`920039` (`--games 40 --swap-seats`) | 80 | Cross-checking against historical Run A / Run B / Run C numbers. |
| **Held-Out Validation Bank** | `950000`–`950059` (`--games 60 --swap-seats`) | **120** | **STRICTLY UNTOUCHED** during search/tuning. Run **only** on final champion candidates (`SE ≈ ±0.08`). |
| **Built-in AI Sanity Bank** | `900000`–`900039` (`--games 40`, no swap needed) | 40 | Verify no regression vs. 7 Built-in AI (target: `<= 2.55` mean place, `100%` team win). |
| **Commander Benchmark Bank** | `910000`–`910039` (`--games 40 --swap-seats`) | 80 | Verify strong margin over Commander (`league1/ema_1117.pt`). |

---

## 3. Standard Commands (Run from `server/`)

### Against the Frozen Static Baseline (`v1` + `runA_ema490.pt`)
```bash
python3 sim/admiral/python/admiral_rollout.py \
  --checkpoint data/baselines/runA_ema490.pt \
  --opponent data/baselines/runA_ema490.pt \
  --opponent-baseline v1 \
  --games 40 --swap-seats --workers 16 --first-seed 940000
```

### With a Candidate `TacticalExecutorConfig` JSON
```bash
python3 sim/admiral/python/admiral_rollout.py \
  --checkpoint data/baselines/runA_ema490.pt \
  --executor-config data/tuner_best.json \
  --opponent data/baselines/runA_ema490.pt \
  --opponent-baseline v1 \
  --games 60 --swap-seats --workers 16 --first-seed 950000
```

### Empirical `.sbd` Behavioral Profiling
```bash
python3 sim/admiral/python/admiral_rollout.py \
  --checkpoint data/baselines/runA_ema490.pt \
  --opponent data/baselines/commander_ema1117.pt \
  --games 10 --swap-seats --workers 10 --first-seed 910000 \
  --record-dir data/sbd_check

python3 sim/python/compare_sbd_profiles.py \
  --eval data/sbd_check --focus both
```

---

## 4. Packaging & Archiving Checkpoints (`server/data/baselines/`)

Checkpoints (`.pt`) are gitignored. To archive all historical/baseline checkpoints into one self-contained directory (and optional tarball for `scp` to a cloud CPU/GPU box), run from `server/`:

```bash
python3 sim/admiral/python/pack_baselines.py --tar
```

This creates `server/data/baselines/` containing:
- `runA_ema490.pt` *(canonical static baseline — Run A)*
- `runB_ema700.pt` *(Run B cross-lineage champion)*
- `distill_ABBB_A.pt` *(distilled single-backbone `A-B-B-B-A`)*
- `distill_BAAA_AB.pt` *(distilled single-backbone `B-A-A-A-AB`)*
- `runC_ema200.pt` *(Run C fine-tuned on PR #70–#72)*
- `commander_ema1117.pt` *(Commander league champion)*
- `MANIFEST.json` *(metadata, source paths, SHA-256 hashes, and reference benchmark notes)*

And writes `server/data/admiral_baselines.tar.gz` ready for `scp` -> `tar -xzf admiral_baselines.tar.gz -C server/data/`.
