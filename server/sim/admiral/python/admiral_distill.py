"""Offline `.sbd` Knowledge Distillation of Head-Mixed `AdmiralNet` Hybrids (`admiral_distill.py`).

Distills one or more 5-gene decision-space hybrids (`S-B-K-M-F`: `spatial`,
`budget`, `knobs`, `macro`, `fog`) formed from `(Model A, Model B)` into
standalone single-backbone `AdmiralNet` `.pt` checkpoints (`arch: "admiral_v3"`).

Why offline `.sbd` distillation works cleanly:
1. Extracts realistic early/mid/late-game fog & truth states across multiple
   `.sbd` archives (`data/admiral3/belief`, `data/admiral_runB/belief`,
   `data/sbd_fresh`, etc.) **once** in parallel worker processes, reconstructing
   exact `own_facts` (including marginal upgrade costs & `affordableStarSpecialists`).
2. Warm-starts the student from the spatial parent (`ckpt_a` when `S=A`, `ckpt_b`
   when `S=B`) + exact `frontier_log_std` / `knob_log_std`, then jointly trains
   the trunk (lower LR) and all heads (higher LR) via exact distribution-level
   KL / Smooth-L1 distillation across:
     - `S` (`spatial`): masked Gaussian KL + MSE on `frontier_mu`/`frontier_std`,
       Categorical KL on `posture_logits` and `alive_enemy_mask`-masked `target_logits`
     - `B` (`budget`): exact Dirichlet KL + simplex-mean MSE on `budget_alpha`
     - `K` (`knobs`): Gaussian KL + MSE on `knob_mean`/`knob_std`
     - `M` (`macro`): masked Categorical KL on `res_logits`, `sp_logits`, and
       per-specialist star pointer `sp_star_logits`
     - `F` (`fog`): Smooth-L1 on `belief_logits` (upweighting hidden enemy stars 2x)
       + auxiliary conservation-constrained `.sbd` truth anchor
     - Dual Critics (`fog_critic` & `truth_critic`): 50/50 ensemble distributional
       rank KL + light `.sbd` `final_rank` anchor so the distilled `.pt` is
       immediately ready for `--search` lookahead AND PPO continuation (`admiral_train.py --init-ckpt`).

Example (distill both Pareto winners in one `.sbd` pass):
    python3 sim/admiral/python/admiral_distill.py \
        --ckpt-a data/admiral3/ema_490.pt \
        --ckpt-b data/admiral_runB/ema_700.pt \
        --sbd-dirs data/admiral3/belief data/admiral_runB/belief data/sbd_fresh \
        --target A-B-B-B-A=data/admiral_ABBB_A.pt \
        --target B-A-A-A-AB=data/admiral_BAAA_AB.pt \
        --max-games 800 --samples-per-game 24 --epochs 12 --workers 8
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
_UPSTREAM_PY = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", "python"))
_SERVER_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", ".."))
for _p in (_THIS_DIR, _UPSTREAM_PY):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import belief_data as bd  # noqa: E402
import presets  # noqa: E402
from admiral_agent import format_head_mix, parse_head_mix  # noqa: E402
from admiral_net import (  # noqa: E402
    KEEP_BIAS,
    MAX_SPECIALIST_ID,
    VISIBLE,
    AdmiralNet,
    build_admiral_inputs,
)
from admiral_pretrain import (  # noqa: E402
    _build_truth_frame_and_facts,
    _compute_final_ranks,
    _extract_natural_resources,
    _reconstruct_own_facts,
    discover_sbd_files,
)
from admiral_rollout import load_admiral_model  # noqa: E402
from admiral_train import (  # noqa: E402
    _build_gpu_edge_x,
    compute_auxiliary_belief_loss,
    make_admiral_optimizer,
    save_admiral_checkpoint,
)
from belief_tracker import BeliefTracker  # noqa: E402


def _load_star_specialist_costs() -> list[tuple[int, float]]:
    """Load official star specialist `(id, token_cost)` pairs from `config/game/specialists.json`."""
    spec_json = Path(_SERVER_DIR) / "config" / "game" / "specialists.json"
    if not spec_json.exists():
        # Fallback if moved: standard Solaris star specialist costs
        return [(sid, 2.0) for sid in range(1, MAX_SPECIALIST_ID + 1)]
    data = json.loads(spec_json.read_text())
    out = []
    for entry in data.get("star", []):
        sid = int(entry.get("id", 0))
        active = entry.get("active", {}).get("official", True)
        cost = float(entry.get("baseCostCreditsSpecialists", 1))
        if active and 1 <= sid <= MAX_SPECIALIST_ID:
            out.append((sid, cost))
    return out


_STAR_SPEC_COSTS = _load_star_specialist_costs()


def _affordable_star_specialists(spec_budget: float) -> list[int]:
    return [sid for sid, cost in _STAR_SPEC_COSTS if cost <= spec_budget + 1e-6]


def _extract_distill_worker(job: tuple) -> dict | None:
    """Worker: extract full policy + truth-critic distillation inputs from one `.sbd` game."""
    (
        game_id,
        sbd_path,
        samples_per_game,
        expected_players,
        expected_stars,
        seed,
    ) = job
    try:
        g = bd.Game(sbd_path)
    except Exception:
        return None

    if g.P != expected_players or g.S != expected_stars or g.T < 2:
        return None

    rng = np.random.default_rng(int(seed) + int(game_id) * 1009)
    nr_arr = _extract_natural_resources(g.header["stars"])
    final_ranks = _compute_final_ranks(g)

    start_t = min(g.cycle, max(1, g.T // 6))
    cand_ticks = np.arange(start_t, g.T, dtype=np.int32)
    if len(cand_ticks) == 0:
        cand_ticks = np.arange(0, g.T, dtype=np.int32)

    alive_seats = [
        p
        for p in range(g.P)
        if g.players[start_t, p, g.pf["defeated"]] == 0
        and (g.owner[start_t] == p).any()
    ]
    if not alive_seats:
        alive_seats = list(range(g.P))

    n_seats_pick = min(len(alive_seats), 4, max(1, samples_per_game))
    chosen_seats = [
        int(x) for x in rng.choice(alive_seats, size=n_seats_pick, replace=False)
    ]
    per_seat_quota = max(1, int(math.ceil(samples_per_game / float(n_seats_pick))))

    lists: dict[str, list] = {
        "fog_star_x": [],
        "fog_player_x": [],
        "tech_x": [],
        "owner_rel": [],
        "time_x": [],
        "own_mask": [],
        "frontier_mask": [],
        "free_own_mask": [],
        "alive_enemy_mask": [],
        "research_mask": [],
        "spec_mask": [],
        "truth_star_x": [],
        "truth_player_x": [],
        "aux_owner": [],
        "aux_vis": [],
        "aux_ships": [],
        "aux_infra": [],
        "final_rank": [],
    }
    edge_map: dict[int, int] = {}
    edge_slices: list[np.ndarray] = []
    step_edge_idx: list[int] = []

    collected = 0
    for seat in chosen_seats:
        if collected >= samples_per_game:
            break
        valid_t = [
            int(t)
            for t in cand_ticks
            if g.players[t, seat, g.pf["defeated"]] == 0
            and (g.owner[t] == seat).any()
        ]
        if not valid_t:
            continue

        k_take = min(len(valid_t), per_seat_quota, samples_per_game - collected)
        # Prioritize cycle-start ticks (~70%) where cycle budgets/research/hires execute,
        # plus general mid-cycle ticks (~30%) for live replan & leaf value coverage.
        cycle_t = [
            t for t in valid_t if (int(g.ticks[t]) % max(1, g.cycle)) in (0, 1)
        ]
        other_t = [
            t for t in valid_t if (int(g.ticks[t]) % max(1, g.cycle)) not in (0, 1)
        ]
        picked_set: set[int] = set()
        k_cyc = min(len(cycle_t), int(math.ceil(0.7 * k_take)))
        if k_cyc > 0:
            lin_c = np.round(np.linspace(0, len(cycle_t) - 1, k_cyc)).astype(int)
            for idx_c in lin_c:
                picked_set.add(cycle_t[int(idx_c)])
        rem_need = k_take - len(picked_set)
        pool_rem = other_t if len(other_t) >= rem_need else valid_t
        if rem_need > 0 and pool_rem:
            lin_r = np.linspace(0, len(pool_rem) - 1, rem_need)
            jitter = rng.integers(-2, 3, size=rem_need)
            idx_r = np.clip(
                np.round(lin_r).astype(int) + jitter, 0, len(pool_rem) - 1
            )
            for idx_i in idx_r:
                picked_set.add(pool_rem[int(idx_i)])
        picked_t = sorted(picked_set)[:k_take]

        mem = g.memory(seat)
        for t_idx in picked_t:
            fog_tracker = BeliefTracker(g, seat)
            truth_tracker = BeliefTracker(g, seat)
            for prev_t in sorted({max(0, t_idx - g.cycle), max(0, t_idx - 4)}):
                if prev_t < t_idx:
                    fog_tracker.update(g.view(prev_t, seat, mem))
                    tf_prev, _ = _build_truth_frame_and_facts(g, prev_t)
                    truth_tracker.update(tf_prev)

            fog_view = g.view(t_idx, seat, mem)
            own_facts = _reconstruct_own_facts(g, t_idx, seat, nr_arr)
            own_facts["affordableStarSpecialists"] = _affordable_star_specialists(
                float(own_facts["specialistBudget"])
            )
            fog_in = build_admiral_inputs(
                g, fog_view, seat, own_facts=own_facts, tracker=fog_tracker
            )

            truth_frame, truth_facts = _build_truth_frame_and_facts(g, t_idx)
            truth_in = build_admiral_inputs(
                g,
                truth_frame,
                seat,
                own_facts=own_facts,
                tracker=truth_tracker,
                truth_facts=truth_facts,
            )

            own_hs_lvl = int(g.hyperspace(g.levels[t_idx], seat))
            if own_hs_lvl not in edge_map:
                edge_map[own_hs_lvl] = len(edge_slices)
                edge_slices.append(fog_in["edge_x"][:, :, :3].astype(np.float16))
            step_edge_idx.append(edge_map[own_hs_lvl])

            lists["fog_star_x"].append(fog_in["star_x"])
            lists["fog_player_x"].append(fog_in["player_x"])
            lists["tech_x"].append(fog_in["tech_x"])
            lists["owner_rel"].append(fog_in["owner_rel"].astype(np.int16))
            lists["time_x"].append(fog_in["time_x"])
            lists["own_mask"].append(fog_in["own_mask"])
            lists["frontier_mask"].append(fog_in["frontier_mask"])
            lists["free_own_mask"].append(fog_in["free_own_mask"])
            lists["alive_enemy_mask"].append(fog_in["alive_enemy_mask"])
            lists["research_mask"].append(fog_in["research_mask"])
            lists["spec_mask"].append(fog_in["spec_mask"])
            lists["truth_star_x"].append(truth_in["star_x"])
            lists["truth_player_x"].append(truth_in["player_x"])
            lists["aux_owner"].append(g.owner[t_idx].astype(np.int16))
            lists["aux_vis"].append(fog_view["visibility"].astype(np.uint8))
            lists["aux_ships"].append(g.ships[t_idx].astype(np.float32))
            lists["aux_infra"].append(g.infra[t_idx].astype(np.float32))
            lists["final_rank"].append(int(final_ranks[seat]))
            collected += 1

    if collected == 0:
        return None

    out = {
        "game_id": int(game_id),
        "n_techs": len(g.techs),
        "edge_static": np.stack(edge_slices, axis=0),
        "step_edge_idx": np.asarray(step_edge_idx, dtype=np.int32),
        "final_rank": np.asarray(lists.pop("final_rank"), dtype=np.int64),
    }
    for k, v in lists.items():
        out[k] = np.stack(v, axis=0)
    return out


def extract_distill_dataset(
    sbd_dirs: list[str | Path],
    max_games: int = 600,
    samples_per_game: int = 24,
    workers: int = 8,
    expected_players: int = presets.PLAYERS,
    expected_stars: int = 200,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], np.ndarray, int]:
    """Extract and collate `.sbd` samples once in RAM for one or more distillation runs."""
    files = discover_sbd_files(sbd_dirs, max_games=max_games, seed=seed)
    if not files:
        raise ValueError(f"No .sbd files found in {sbd_dirs}")

    t0 = time.time()
    jobs = [
        (
            i,
            str(fp),
            int(samples_per_game),
            int(expected_players),
            int(expected_stars),
            int(seed),
        )
        for i, fp in enumerate(files)
    ]
    eff_workers = min(max(1, int(workers)), len(jobs))
    if eff_workers > 1:
        with Pool(processes=eff_workers) as pool:
            raw_chunks = pool.map(_extract_distill_worker, jobs)
    else:
        raw_chunks = [_extract_distill_worker(j) for j in jobs]

    chunks = [c for c in raw_chunks if c is not None]
    if not chunks:
        raise RuntimeError(
            f"No valid {expected_players}p/{expected_stars}-star .sbd games extracted from {len(files)} files."
        )

    n_techs = int(chunks[0]["n_techs"])
    edge_tables = []
    step_edge_indices = []
    game_ids = []
    edge_offset = 0

    cat_keys = [
        k
        for k in chunks[0].keys()
        if k not in ("game_id", "n_techs", "edge_static", "step_edge_idx")
    ]
    for c in chunks:
        edge_tables.append(c["edge_static"])
        step_edge_indices.append(c["step_edge_idx"] + edge_offset)
        edge_offset += c["edge_static"].shape[0]
        game_ids.append(
            np.full(len(c["step_edge_idx"]), c["game_id"], dtype=np.int32)
        )

    ds: dict[str, torch.Tensor] = {
        "edge_static": torch.from_numpy(np.concatenate(edge_tables, axis=0)),
        "step_edge_idx": torch.from_numpy(
            np.concatenate(step_edge_indices, axis=0)
        ),
    }
    for k in cat_keys:
        ds[k] = torch.from_numpy(np.concatenate([c[k] for c in chunks], axis=0))

    game_ids_arr = np.concatenate(game_ids, axis=0)
    print(
        json.dumps(
            {
                "event": "distill_dataset_ready",
                "games": len(chunks),
                "samples": len(game_ids_arr),
                "edge_slices": int(ds["edge_static"].shape[0]),
                "extract_sec": round(time.time() - t0, 2),
            }
        ),
        flush=True,
    )
    return ds, game_ids_arr, n_techs


def _masked_categorical_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact NaN-safe KL(teacher || student) over last dimension, respecting boolean `valid_mask`."""
    if valid_mask is not None:
        # Ensure at least 1 valid entry per row to prevent all-masked NaNs
        has_valid = valid_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(has_valid, valid_mask, torch.ones_like(valid_mask))
        s_clean = student_logits.masked_fill(~safe_mask, -1e9)
        t_clean = teacher_logits.masked_fill(~safe_mask, -1e9)
        log_p_s = F.log_softmax(s_clean, dim=-1)
        log_p_t = F.log_softmax(t_clean, dim=-1)
        p_t = log_p_t.exp()
        kl_elem = torch.where(
            safe_mask, p_t * (log_p_t - log_p_s), torch.zeros_like(p_t)
        )
        return kl_elem.sum(dim=-1).mean()

    log_p_s = F.log_softmax(student_logits, dim=-1)
    log_p_t = F.log_softmax(teacher_logits, dim=-1)
    p_t = log_p_t.exp()
    return (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()


def _gaussian_kl(
    mu_t: torch.Tensor,
    std_t: torch.Tensor,
    mu_s: torch.Tensor,
    std_s: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Analytical KL(N(mu_t, std_t^2) || N(mu_s, std_s^2))."""
    var_t = std_t.pow(2).clamp(min=1e-6)
    var_s = std_s.pow(2).clamp(min=1e-6)
    kl = (
        torch.log(std_s.clamp(min=1e-4) / std_t.clamp(min=1e-4))
        + (var_t + (mu_t - mu_s).pow(2)) / (2.0 * var_s)
        - 0.5
    )
    if mask is not None:
        m_f = mask.to(kl.dtype)
        return (kl * m_f).sum() / m_f.sum().clamp(min=1.0)
    return kl.mean()


def _compute_distill_batch(
    student: AdmiralNet,
    teacher_a: AdmiralNet,
    teacher_b: AdmiralNet,
    mix: dict[str, str],
    ds: dict[str, torch.Tensor],
    edge_static_gpu: torch.Tensor,
    idx: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    fog_star_x = ds["fog_star_x"][idx].to(device)
    fog_player_x = ds["fog_player_x"][idx].to(device)
    tech_x = ds["tech_x"][idx].to(device)
    owner_rel = ds["owner_rel"][idx].to(device, dtype=torch.long)
    time_x = ds["time_x"][idx].to(device)
    own_mask = ds["own_mask"][idx].to(device, dtype=torch.bool)
    frontier_mask = ds["frontier_mask"][idx].to(device, dtype=torch.bool)
    free_own_mask = ds["free_own_mask"][idx].to(device, dtype=torch.bool)
    alive_enemy_mask = ds["alive_enemy_mask"][idx].to(device, dtype=torch.bool)
    research_mask = ds["research_mask"][idx].to(device, dtype=torch.bool)
    spec_mask = ds["spec_mask"][idx].to(device, dtype=torch.bool)
    truth_star_x = ds["truth_star_x"][idx].to(device)
    truth_player_x = ds["truth_player_x"][idx].to(device)
    e_idx = ds["step_edge_idx"][idx].to(device, dtype=torch.long)

    fog_edge_x = _build_gpu_edge_x(edge_static_gpu, e_idx, fog_star_x, owner_rel)
    truth_edge_x = _build_gpu_edge_x(
        edge_static_gpu, e_idx, truth_star_x, owner_rel
    )

    fog_batch = {
        "star_x": fog_star_x,
        "edge_x": fog_edge_x,
        "player_x": fog_player_x,
        "tech_x": tech_x,
        "owner_rel": owner_rel,
        "time_x": time_x,
        "own_mask": own_mask,
        "frontier_mask": frontier_mask,
        "free_own_mask": free_own_mask,
        "alive_enemy_mask": alive_enemy_mask,
        "research_mask": research_mask,
        "spec_mask": spec_mask,
    }
    truth_batch = {
        "star_x": truth_star_x,
        "edge_x": truth_edge_x,
        "player_x": truth_player_x,
        "owner_rel": owner_rel,
        "time_x": time_x,
    }

    with torch.no_grad():
        out_a = teacher_a.forward_policy(fog_batch)
        out_b = teacher_b.forward_policy(fog_batch)
        t_rank_a, _, _ = teacher_a.forward_truth_critic(truth_batch)
        t_rank_b, _, _ = teacher_b.forward_truth_critic(truth_batch)

    out_s = student.forward_policy(fog_batch)
    s_truth_rank, _, _ = student.forward_truth_critic(truth_batch)

    # 1. Gene S (`spatial`: `frontier_mu`/`std`, `posture_logits`, `target_logits`)
    s_mode = mix["spatial"]
    if s_mode == "B":
        f_mu_t, f_std_t = out_b["frontier_mu"], out_b["frontier_std"]
        pos_t, trg_t = out_b["posture_logits"], out_b["target_logits"]
    elif s_mode == "AB":
        f_mu_t = 0.5 * (out_a["frontier_mu"] + out_b["frontier_mu"])
        f_std_t = torch.sqrt(
            0.5 * (out_a["frontier_std"].pow(2) + out_b["frontier_std"].pow(2))
        )
        pos_t = 0.5 * (out_a["posture_logits"] + out_b["posture_logits"])
        trg_t = 0.5 * (out_a["target_logits"] + out_b["target_logits"])
    else:
        f_mu_t, f_std_t = out_a["frontier_mu"], out_a["frontier_std"]
        pos_t, trg_t = out_a["posture_logits"], out_a["target_logits"]

    f_mask_f = frontier_mask.to(fog_star_x.dtype)
    f_denom = f_mask_f.sum().clamp(min=1.0)
    loss_frontier_mse = (
        (out_s["frontier_mu"] - f_mu_t).pow(2) * f_mask_f
    ).sum() / f_denom
    f_raw_s = torch.atanh((out_s["frontier_mu"] * 0.5).clamp(-0.995, 0.995))
    f_raw_t = torch.atanh((f_mu_t * 0.5).clamp(-0.995, 0.995))
    loss_frontier_raw = (
        F.smooth_l1_loss(f_raw_s, f_raw_t, reduction="none") * f_mask_f
    ).sum() / f_denom
    loss_frontier_kl = _gaussian_kl(
        f_mu_t, f_std_t, out_s["frontier_mu"], out_s["frontier_std"], frontier_mask
    )
    loss_posture = _masked_categorical_kl(out_s["posture_logits"], pos_t)
    loss_target = _masked_categorical_kl(
        out_s["target_logits"], trg_t, alive_enemy_mask
    )
    loss_spatial = (
        1.5 * loss_frontier_mse
        + 0.75 * loss_frontier_raw
        + 0.25 * loss_frontier_kl
        + 1.0 * loss_posture
        + 1.0 * loss_target
    )

    # 2. Gene B (`budget`: Dirichlet `budget_alpha` — match both simplex mean & log-alpha!)
    b_mode = mix["budget"]
    alpha_a = out_a["budget_alpha"]
    alpha_b = out_b["budget_alpha"]
    mean_a = alpha_a / alpha_a.sum(dim=-1, keepdim=True)
    mean_b = alpha_b / alpha_b.sum(dim=-1, keepdim=True)
    if b_mode == "B":
        alpha_t = alpha_b
        mean_t = mean_b
    elif b_mode == "AB":
        mean_t = 0.5 * (mean_a + mean_b)
        conc_t = 0.5 * (
            alpha_a.sum(dim=-1, keepdim=True) + alpha_b.sum(dim=-1, keepdim=True)
        )
        alpha_t = (mean_t * conc_t).clamp(min=0.2)
    else:
        alpha_t = alpha_a
        mean_t = mean_a

    alpha_s = out_s["budget_alpha"]
    mean_s = alpha_s / alpha_s.sum(dim=-1, keepdim=True)
    loss_budget_simplex_kl = (
        mean_t.clamp(min=1e-6)
        * (mean_t.clamp(min=1e-6).log() - mean_s.clamp(min=1e-6).log())
    ).sum(dim=-1).mean()
    loss_budget_l1 = F.smooth_l1_loss(mean_s, mean_t, beta=0.02)
    conc_s = alpha_s.sum(dim=-1).clamp(min=1e-2)
    conc_t = alpha_t.sum(dim=-1).clamp(min=1e-2)
    loss_budget_conc = F.smooth_l1_loss(conc_s.log(), conc_t.log())
    loss_budget = (
        4.0 * loss_budget_simplex_kl
        + 8.0 * loss_budget_l1
        + 0.25 * loss_budget_conc
    )

    # 3. Gene K (`knobs`: Gaussian `knob_mean` / `knob_std` + unsaturated `atanh` logit loss)
    k_mode = mix["knobs"]
    if k_mode == "B":
        k_mu_t, k_std_t = out_b["knob_mean"], out_b["knob_std"]
    elif k_mode == "AB":
        k_mu_t = 0.5 * (out_a["knob_mean"] + out_b["knob_mean"])
        k_std_t = torch.sqrt(
            0.5 * (out_a["knob_std"].pow(2) + out_b["knob_std"].pow(2))
        )
    else:
        k_mu_t, k_std_t = out_a["knob_mean"], out_a["knob_std"]

    loss_knob_mse = F.mse_loss(out_s["knob_mean"], k_mu_t)
    k_raw_s = torch.atanh((out_s["knob_mean"] * 0.5).clamp(-0.995, 0.995))
    k_raw_t = torch.atanh((k_mu_t * 0.5).clamp(-0.995, 0.995))
    loss_knob_raw = F.smooth_l1_loss(k_raw_s, k_raw_t)
    loss_knob_kl = _gaussian_kl(
        k_mu_t, k_std_t, out_s["knob_mean"], out_s["knob_std"]
    )
    loss_knobs = 2.0 * loss_knob_mse + 1.0 * loss_knob_raw + 0.25 * loss_knob_kl

    # 4. Gene M (`macro`: `res_logits`, `sp_logits`, `sp_star_logits`)
    m_mode = mix["macro"]
    if m_mode == "B":
        res_t = out_b["res_logits"]
        sp_t = out_b["sp_logits"]
        sp_star_t = out_b["sp_star_logits"]
    elif m_mode == "AB":
        res_t = 0.5 * (out_a["res_logits"] + out_b["res_logits"])
        sp_t = 0.5 * (out_a["sp_logits"] + out_b["sp_logits"])
        sp_star_t = 0.5 * (out_a["sp_star_logits"] + out_b["sp_star_logits"])
    else:
        res_t = out_a["res_logits"]
        sp_t = out_a["sp_logits"]
        sp_star_t = out_a["sp_star_logits"]

    loss_res = _masked_categorical_kl(out_s["res_logits"], res_t, research_mask)
    loss_sp = _masked_categorical_kl(out_s["sp_logits"], sp_t, spec_mask)

    # Star pointer `[B, S, MAX_SPEC]` -> transpose to `[B, MAX_SPEC, S]` for per-spec star KL
    has_any_free = free_own_mask.any(dim=1, keepdim=True)
    eff_free = torch.where(has_any_free, free_own_mask, own_mask)
    eff_free_exp = eff_free.unsqueeze(1).expand(-1, MAX_SPECIALIST_ID, -1)
    sp_star_s_tr = out_s["sp_star_logits"].transpose(1, 2)
    sp_star_t_tr = sp_star_t.transpose(1, 2)
    loss_sp_star = _masked_categorical_kl(sp_star_s_tr, sp_star_t_tr, eff_free_exp)
    loss_macro = 1.0 * loss_res + 1.0 * loss_sp + 0.60 * loss_sp_star

    # 5. Gene F (`fog` / `belief_logits`) + ground-truth conservation anchor
    f_mode = mix["fog"]
    if f_mode == "B":
        bel_t = out_b["belief_logits"]
    elif f_mode == "AB":
        bel_t = 0.5 * (out_a["belief_logits"] + out_b["belief_logits"])
    else:
        bel_t = out_a["belief_logits"]

    aux_owner = ds["aux_owner"][idx].to(device, dtype=torch.long)
    aux_vis = ds["aux_vis"][idx].to(device)
    aux_ships = ds["aux_ships"][idx].to(device)
    aux_infra = ds["aux_infra"][idx].to(device)

    fog_w = torch.where(aux_vis != VISIBLE, 2.0, 0.5).unsqueeze(-1)
    bel_l1 = (
        F.smooth_l1_loss(out_s["belief_logits"], bel_t, reduction="none") * fog_w
    ).sum() / fog_w.sum().clamp(min=1.0) / 4.0
    bel_truth_kl = compute_auxiliary_belief_loss(
        out_s["belief_logits"],
        aux_owner,
        aux_vis,
        aux_ships,
        aux_infra,
        n_players=fog_player_x.shape[1],
        star_x=fog_star_x,
    )
    loss_fog = 2.0 * bel_l1 + 0.15 * bel_truth_kl

    # 6. Ensemble Distributional Critics (`fog_critic` + `truth_critic`)
    final_rank = ds["final_rank"][idx].to(device, dtype=torch.long)
    p_fog_ens = 0.5 * (
        F.softmax(out_a["fog_rank_logits"], dim=-1)
        + F.softmax(out_b["fog_rank_logits"], dim=-1)
    ).clamp(min=1e-7)
    log_p_fog_s = F.log_softmax(out_s["fog_rank_logits"], dim=-1)
    loss_fog_critic = (
        (p_fog_ens * (p_fog_ens.log() - log_p_fog_s)).sum(dim=-1).mean()
        + 0.15 * F.cross_entropy(out_s["fog_rank_logits"], final_rank)
    )

    p_truth_ens = 0.5 * (
        F.softmax(t_rank_a, dim=-1) + F.softmax(t_rank_b, dim=-1)
    ).clamp(min=1e-7)
    log_p_truth_s = F.log_softmax(s_truth_rank, dim=-1)
    loss_truth_critic = (
        (p_truth_ens * (p_truth_ens.log() - log_p_truth_s)).sum(dim=-1).mean()
        + 0.15 * F.cross_entropy(s_truth_rank, final_rank)
    )

    total_loss = (
        loss_spatial
        + loss_budget
        + loss_knobs
        + loss_macro
        + loss_fog
        + 0.50 * loss_fog_critic
        + 0.50 * loss_truth_critic
    )

    with torch.no_grad():
        posture_acc = float(
            (out_s["posture_logits"].argmax(-1) == pos_t.argmax(-1))
            .float()
            .mean()
            .item()
        )
        target_acc = float(
            (out_s["target_logits"].argmax(-1) == trg_t.argmax(-1))
            .float()
            .mean()
            .item()
        )
        research_acc = float(
            (out_s["res_logits"].argmax(-1) == res_t.argmax(-1))
            .float()
            .mean()
            .item()
        )
        spec_acc = float(
            (out_s["sp_logits"].argmax(-1) == sp_t.argmax(-1))
            .float()
            .mean()
            .item()
        )
        frontier_mae = float(
            ((out_s["frontier_mu"] - f_mu_t).abs() * f_mask_f).sum().item()
            / float(f_denom.item())
        )
        budget_l1 = float((mean_s - mean_t).abs().sum(dim=-1).mean().item())
        knob_mae = float((out_s["knob_mean"] - k_mu_t).abs().mean().item())
        belief_mae = float((out_s["belief_logits"] - bel_t).abs().mean().item())

    metrics = {
        "loss": float(total_loss.item()),
        "spatial_loss": float(loss_spatial.item()),
        "budget_loss": float(loss_budget.item()),
        "knobs_loss": float(loss_knobs.item()),
        "macro_loss": float(loss_macro.item()),
        "fog_loss": float(loss_fog.item()),
        "posture_acc": posture_acc,
        "target_acc": target_acc,
        "research_acc": research_acc,
        "spec_acc": spec_acc,
        "frontier_mae": frontier_mae,
        "budget_l1": budget_l1,
        "knob_mae": knob_mae,
        "belief_mae": belief_mae,
    }
    return total_loss, metrics


@torch.no_grad()
def evaluate_distill(
    student: AdmiralNet,
    teacher_a: AdmiralNet,
    teacher_b: AdmiralNet,
    mix: dict[str, str],
    ds: dict[str, torch.Tensor],
    edge_static_gpu: torch.Tensor,
    val_idx: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, float]:
    student.eval()
    acc: dict[str, list[float]] = {}
    weights: list[int] = []
    for start in range(0, len(val_idx), batch_size):
        b_np = val_idx[start : start + batch_size]
        idx_t = torch.from_numpy(b_np).long()
        _, m = _compute_distill_batch(
            student,
            teacher_a,
            teacher_b,
            mix,
            ds,
            edge_static_gpu,
            idx_t,
            device,
        )
        weights.append(len(b_np))
        for k, v in m.items():
            acc.setdefault(k, []).append(v)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = max(1.0, float(w_arr.sum()))
    return {
        k: round(float(np.sum(np.asarray(vals) * w_arr) / w_sum), 5)
        for k, vals in acc.items()
    }


def _init_student(
    teacher_a: AdmiralNet,
    teacher_b: AdmiralNet,
    mix: dict[str, str],
    init_mode: str = "auto",
) -> AdmiralNet:
    """Initialize student from the spatial parent (`auto`), `a`, `b`, or `scratch`,
    and copy exact scalar log-std vectors matching `mix`."""
    mode = init_mode.lower()
    if mode == "auto":
        mode = "b" if mix["spatial"] == "B" else "a"

    if mode == "a":
        student = copy.deepcopy(teacher_a).cpu()
    elif mode == "b":
        student = copy.deepcopy(teacher_b).cpu()
    elif mode == "scratch":
        student = AdmiralNet(
            n_techs=teacher_a.n_techs,
            d=teacher_a.d,
            n_layers=teacher_a.n_layers,
            n_heads=teacher_a.n_heads,
        )
    else:
        raise ValueError(f"Unknown --init mode '{init_mode}' (expected auto|a|b|scratch).")

    parent_code = mode.upper()  # "A", "B", or "SCRATCH"

    def _zero_last_layer(seq_mod: torch.nn.Sequential):
        last = seq_mod[-1]
        if hasattr(last, "weight") and last.weight is not None:
            last.weight.zero_()
        if hasattr(last, "bias") and last.bias is not None:
            last.bias.zero_()

    with torch.no_grad():
        if parent_code in ("A", "B"):
            if mix["spatial"] != parent_code:
                _zero_last_layer(student.frontier_head)
                _zero_last_layer(student.posture_head)
                _zero_last_layer(student.target_none_head)
                _zero_last_layer(student.target_emp_head)
            if mix["budget"] != parent_code:
                _zero_last_layer(student.budget_head)
            if mix["knobs"] != parent_code:
                _zero_last_layer(student.knob_head)
            if mix["macro"] != parent_code:
                _zero_last_layer(student.research_keep_head)
                _zero_last_layer(student.research_tech_head)
                _zero_last_layer(student.spec_head)
                _zero_last_layer(student.spec_star_head)
                student.research_keep_head[-1].bias.fill_(0.5)
                student.spec_head[-1].bias[0] = KEEP_BIAS
            if mix["fog"] != parent_code:
                if mix["fog"] != "AB":
                    _zero_last_layer(student.belief_head)

        if mix["spatial"] == "B":
            student.frontier_log_std.copy_(teacher_b.frontier_log_std.cpu())
        elif mix["spatial"] == "AB":
            var_ab = 0.5 * (
                teacher_a.frontier_log_std.cpu().mul(2.0).exp()
                + teacher_b.frontier_log_std.cpu().mul(2.0).exp()
            )
            student.frontier_log_std.copy_(0.5 * var_ab.log())
        else:
            student.frontier_log_std.copy_(teacher_a.frontier_log_std.cpu())

        if mix["knobs"] == "B":
            student.knob_log_std.copy_(teacher_b.knob_log_std.cpu())
        elif mix["knobs"] == "AB":
            var_kb = 0.5 * (
                teacher_a.knob_log_std.cpu().mul(2.0).exp()
                + teacher_b.knob_log_std.cpu().mul(2.0).exp()
            )
            student.knob_log_std.copy_(0.5 * var_kb.log())
        else:
            student.knob_log_std.copy_(teacher_a.knob_log_std.cpu())

    return student


def distill_hybrid_on_dataset(
    ckpt_a: str | Path,
    ckpt_b: str | Path,
    head_mix: str | dict,
    out_path: str | Path,
    ds: dict[str, torch.Tensor],
    game_ids: np.ndarray,
    n_techs: int,
    epochs: int = 12,
    batch_size: int = 64,
    lr_heads: float = 6e-4,
    lr_trunk: float = 1.5e-4,
    head_warmup_epochs: int = 2,
    val_frac: float = 0.10,
    init_mode: str = "auto",
    device: str | torch.device | None = None,
    seed: int = 42,
) -> dict:
    """Distill `(ckpt_a, ckpt_b, head_mix)` into a single-backbone `AdmiralNet` at `out_path`."""
    mix = parse_head_mix(head_mix)
    mix_code = format_head_mix(mix)

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    teacher_a = load_admiral_model(n_techs, ckpt_a)
    teacher_b = load_admiral_model(n_techs, ckpt_b)
    if (
        teacher_a.d != teacher_b.d
        or teacher_a.n_layers != teacher_b.n_layers
        or teacher_a.n_techs != teacher_b.n_techs
    ):
        # Student inherits teacher_a's architecture if teacher_b differs in width/depth
        init_eff = "a" if init_mode == "auto" else init_mode
    else:
        init_eff = init_mode

    student = _init_student(teacher_a, teacher_b, mix, init_mode=init_eff).to(dev)
    teacher_a = teacher_a.to(dev)
    teacher_b = teacher_b.to(dev)
    teacher_a.eval()
    teacher_b.eval()

    uniq_games = np.unique(game_ids)
    rng.shuffle(uniq_games)
    n_val_games = (
        max(1, int(round(len(uniq_games) * val_frac)))
        if len(uniq_games) > 1
        else 0
    )
    if n_val_games > 0:
        val_game_set = set(uniq_games[:n_val_games].tolist())
        is_val = np.isin(game_ids, list(val_game_set))
        val_idx = np.flatnonzero(is_val)
        train_idx = np.flatnonzero(~is_val)
    else:
        n_tot = len(game_ids)
        perm = rng.permutation(n_tot)
        split = max(1, n_tot // 5)
        val_idx = perm[:split]
        train_idx = perm[split:] if split < n_tot else perm

    edge_static_gpu = ds["edge_static"].to(dev)

    optimizer = make_admiral_optimizer(
        student, lr_trunk=lr_trunk, lr_heads=lr_heads
    )
    total_steps = max(1, epochs * max(1, math.ceil(len(train_idx) / batch_size)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=lr_trunk * 0.1
    )

    val_before = evaluate_distill(
        student,
        teacher_a,
        teacher_b,
        mix,
        ds,
        edge_static_gpu,
        val_idx,
        dev,
        batch_size=batch_size,
    )
    print(
        json.dumps(
            {
                "event": "distill_val_baseline",
                "mix": mix_code,
                "out": str(out_path),
                **val_before,
            }
        ),
        flush=True,
    )

    best_val = dict(val_before)
    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    warmup_ep = int(head_warmup_epochs) if init_eff != "scratch" else 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        student.train()
        freeze_trunk = ep <= warmup_ep
        for p in student.backbone.parameters():
            p.requires_grad_(not freeze_trunk)
        order = rng.permutation(train_idx)
        train_losses = []
        for start in range(0, len(order), batch_size):
            b_np = order[start : start + batch_size]
            idx_t = torch.from_numpy(b_np).long()
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _compute_distill_batch(
                student,
                teacher_a,
                teacher_b,
                mix,
                ds,
                edge_static_gpu,
                idx_t,
                dev,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_losses.append(float(loss.item()))
        for p in student.backbone.parameters():
            p.requires_grad_(True)

        val_m = evaluate_distill(
            student,
            teacher_a,
            teacher_b,
            mix,
            ds,
            edge_static_gpu,
            val_idx,
            dev,
            batch_size=batch_size,
        )
        improved = val_m["loss"] <= best_val["loss"]
        if improved:
            best_val = dict(val_m)
            best_state = {
                k: v.detach().cpu().clone() for k, v in student.state_dict().items()
            }
        print(
            json.dumps(
                {
                    "event": "distill_epoch",
                    "mix": mix_code,
                    "epoch": ep,
                    "train_loss": round(float(np.mean(train_losses)), 5),
                    "sec": round(time.time() - ep_t0, 2),
                    "best": improved,
                    **val_m,
                }
            ),
            flush=True,
        )

    student.load_state_dict(best_state)
    student.eval()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_admiral_checkpoint(out_p, student, optimizer=None, iteration=0)

    # Record provenance metadata alongside the standard `admiral_v3` state dict
    saved = torch.load(out_p, map_location="cpu", weights_only=False)
    saved["distilled_from"] = {
        "ckpt_a": str(ckpt_a),
        "ckpt_b": str(ckpt_b),
        "head_mix": mix_code,
        "init_mode": init_eff,
        "val_before": val_before,
        "val_best": best_val,
    }
    tmp = str(out_p) + ".tmp"
    torch.save(saved, tmp)
    os.replace(tmp, out_p)

    summary = {
        "mix": mix_code,
        "out": str(out_p),
        "val_before": val_before,
        "val_best": best_val,
    }
    print(json.dumps({"event": "distill_saved", **summary}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Distill head-mixed AdmiralNet hybrids into standalone single-backbone .pt checkpoints."
    )
    parser.add_argument("--ckpt-a", required=True, help="Model A checkpoint (.pt), e.g. data/admiral3/ema_490.pt")
    parser.add_argument("--ckpt-b", required=True, help="Model B checkpoint (.pt), e.g. data/admiral_runB/ema_700.pt")
    parser.add_argument(
        "--sbd-dirs",
        nargs="+",
        required=True,
        help="One or more directories (or .sbd files) of SBD1 game recordings.",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Repeatable '<HEAD_MIX>=<OUT_PT>' target (e.g. 'A-B-B-B-A=data/admiral_ABBB_A.pt').",
    )
    parser.add_argument(
        "--head-mix",
        default=None,
        help="Single head-mix spec S-B-K-M-F (used with --out when --target is not passed).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output .pt path (used with --head-mix when --target is not passed).",
    )
    parser.add_argument("--max-games", type=int, default=600)
    parser.add_argument("--samples-per-game", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-4, help="Head learning rate.")
    parser.add_argument("--lr-trunk", type=float, default=1.5e-4, help="Backbone learning rate.")
    parser.add_argument(
        "--head-warmup-epochs",
        type=int,
        default=2,
        help="Epochs to freeze backbone while warming up swapped heads (default: 2).",
    )
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--init",
        default="auto",
        choices=["auto", "a", "b", "scratch"],
        help="Student initialization: 'auto' (spatial parent, recommended), 'a', 'b', or 'scratch'.",
    )
    parser.add_argument("--expected-players", type=int, default=presets.PLAYERS)
    parser.add_argument("--expected-stars", type=int, default=200)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    targets: list[tuple[str, str]] = []
    for t_spec in args.target:
        if "=" not in t_spec:
            raise ValueError(
                f"Invalid --target '{t_spec}' (expected '<HEAD_MIX>=<OUT_PATH>', e.g. 'A-B-B-B-A=data/admiral_ABBB_A.pt')."
            )
        m_str, p_str = t_spec.split("=", 1)
        targets.append((format_head_mix(parse_head_mix(m_str.strip())), p_str.strip()))

    if args.head_mix or args.out:
        if not (args.head_mix and args.out):
            raise ValueError("Provide both --head-mix and --out, or use --target <MIX>=<OUT>.")
        targets.append(
            (format_head_mix(parse_head_mix(args.head_mix)), str(args.out))
        )

    if not targets:
        raise ValueError(
            "Specify at least one distillation target via --target <MIX>=<OUT> or --head-mix <MIX> --out <OUT>."
        )

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    ds, game_ids, n_techs = extract_distill_dataset(
        sbd_dirs=args.sbd_dirs,
        max_games=args.max_games,
        samples_per_game=args.samples_per_game,
        workers=args.workers,
        expected_players=args.expected_players,
        expected_stars=args.expected_stars,
        seed=args.seed,
    )

    for idx_t, (mix_code, out_path) in enumerate(targets):
        distill_hybrid_on_dataset(
            ckpt_a=args.ckpt_a,
            ckpt_b=args.ckpt_b,
            head_mix=mix_code,
            out_path=out_path,
            ds=ds,
            game_ids=game_ids,
            n_techs=n_techs,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr_heads=args.lr,
            lr_trunk=args.lr_trunk,
            head_warmup_epochs=args.head_warmup_epochs,
            val_frac=args.val_frac,
            init_mode=args.init,
            device=args.device,
            seed=args.seed + idx_t * 101,
        )


if __name__ == "__main__":
    main()
