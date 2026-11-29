#!/usr/bin/env python3
"""Empirically compare Human, Admiral, and Commander play profiles from .sbd files.

Analyzes technology development (including separating organic self-research and
experimentation from diplomatic tech trades), Economy / Industry / Science
(E/I/S) & Warp-Gate profiles (composition, per-star density, intra-cycle
upgrade timing, and natural-resource targeting), and Specialist usage (star vs.
carrier split, token reserve discipline, and top hires by game phase).

Examples (from server/ or repo root):
    # Inspect human winner(s) alone:
    python3 server/sim/python/compare_sbd_profiles.py --human data/human_sbd

    # Compare Human winners vs. Admiral and Commander head-to-head eval .sbd files:
    python3 server/sim/python/compare_sbd_profiles.py \\
        --human data/human_sbd \\
        --eval data/eval_sbd \\
        --focus both \\
        --json data/profile_comparison.json

    # Compare separate .sbd directories:
    python3 server/sim/python/compare_sbd_profiles.py \\
        --human data/human_sbd \\
        --admiral data/admiral3/belief \\
        --commander data/league1/belief
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import belief_data as bd  # noqa: E402

SPECIALISTS_JSON = THIS_DIR.parents[1] / "config" / "game" / "specialists.json"
DEFAULT_CYCLES = (1, 3, 5, 8, 12, 16, 20)
PHASES = (("early", 0, 5), ("mid", 5, 12), ("late", 12, 10_000))

# Star specialist IDs with special mechanics in Solaris:
STAR_SPEC_RESEARCH_STATION = 11  # x2 science contribution on star
STAR_SPEC_CRYO_CHAMBER = 15      # auto-assigns General (carrier spec 4) on new carrier
CARRIER_SPEC_GENERAL = 4


def load_specialist_catalog(path: Path = SPECIALISTS_JSON) -> dict[str, dict[int, dict]]:
    """Return {'star': {id: entry}, 'carrier': {id: entry}} from specialists.json."""
    if not path.exists():
        return {"star": {}, "carrier": {}}
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        kind: {int(s["id"]): s for s in raw.get(kind, [])}
        for kind in ("star", "carrier")
    }


def collect_sbd_files(paths: list[str] | None) -> list[Path]:
    """Expand a list of .sbd file paths and/or directories into sorted .sbd Paths."""
    if not paths:
        return []
    seen: set[Path] = set()
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path does not exist: {raw}")
        candidates = [p] if p.is_file() else sorted(p.rglob("*.sbd"))
        for c in candidates:
            if c.suffix == ".sbd":
                rp = c.resolve()
                if rp not in seen:
                    seen.add(rp)
                    out.append(c)
    return out


def compute_final_placements(g: bd.Game) -> dict[int, int]:
    """Return {seat: placement (1..P)} matching Solaris / commander_rollout rules."""
    winner = g.header.get("winner")
    winner_seat = int(winner) if winner is not None else -1
    t_last = g.T - 1
    c_rows = g.carriers_at(t_last)
    c_owners = c_rows[:, g.cf["owner"]].astype(int) if len(c_rows) else np.empty(0, int)
    c_ships = c_rows[:, g.cf["ships"]] if len(c_rows) else np.empty(0, np.float32)

    key_rows = []
    for p in range(g.P):
        own = g.owner[t_last] == p
        stars = int(own.sum())
        ships = int(g.ships[t_last, own].sum()) + int(c_ships[c_owners == p].sum())
        defeated = int(g.players[t_last, p, g.pf["defeated"]]) > 0
        key_rows.append((winner_seat != p, defeated, -stars, -ships, p))

    key_rows.sort()
    return {row[-1]: rank for rank, row in enumerate(key_rows, start=1)}


def resolve_cohort_seats(header: dict, P: int, role: str) -> tuple[list[int], bool]:
    """Return (eligible_seats, is_explicitly_tagged) for `role` in one .sbd game.

    Handles:
      - Live finished human exports (`isAIControlled` per seat)
      - Tagged Admiral / Commander .sbd files (`admiralSeats`, `commanderSeats`)
      - Legacy Commander .sbd files (`agents` without `admiralSeats` / `generator=='admiral'`)
      - Legacy untagged .sbd files passed to an explicit cohort flag (falls back to all seats)
    """
    is_live = header.get("source") == "live_finished_game" or "isAIControlled" in header
    has_explicit_ai_tags = "admiralSeats" in header or "commanderSeats" in header

    if role == "human":
        if "isAIControlled" in header:
            is_ai = header["isAIControlled"]
            seats = [p for p in range(P) if p < len(is_ai) and not bool(is_ai[p])]
            return seats, True
        if has_explicit_ai_tags or header.get("generator") in ("admiral", "commander"):
            return [], True
        return list(range(P)), False

    if role == "admiral":
        if "admiralSeats" in header:
            return [int(s) for s in header["admiralSeats"] if 0 <= int(s) < P], True
        if is_live or header.get("generator") in ("commander", "commander_eval"):
            return [], True
        if "agents" in header and header.get("agents") is not None:
            return [int(s) for s in header["agents"] if 0 <= int(s) < P], False
        return list(range(P)), False

    if role == "commander":
        if "commanderSeats" in header:
            return [int(s) for s in header["commanderSeats"] if 0 <= int(s) < P], True
        if is_live:
            return [], True
        # Legacy Commander recordings (`AgentEnv.reset`) store `agents` without `admiralSeats`
        if "agents" in header and header.get("agents") is not None and header.get("generator") != "admiral":
            return [int(s) for s in header["agents"] if 0 <= int(s) < P], True
        if header.get("generator") == "admiral":
            return [], False
        return list(range(P)), False

    if role == "builtin":
        if has_explicit_ai_tags:
            claimed = {int(s) for s in header.get("admiralSeats", [])} | {
                int(s) for s in header.get("commanderSeats", [])
            }
            return [p for p in range(P) if p not in claimed], True
        if "isAIControlled" in header:
            is_ai = header["isAIControlled"]
            return [p for p in range(P) if p < len(is_ai) and bool(is_ai[p])], True
        if "agents" in header and header.get("agents") is not None:
            claimed = {int(s) for s in header["agents"]}
            return [p for p in range(P) if p not in claimed], True
        return list(range(P)), False

    raise ValueError(f"Unknown cohort role: {role}")


def select_seats_for_focus(
    eligible: list[int], placements: dict[int, int], focus: str
) -> list[int]:
    """Filter `eligible` seats according to `focus` ('winner', 'cohort-best', 'all')."""
    if not eligible:
        return []
    if focus == "winner":
        return [s for s in eligible if placements[s] == 1]
    if focus == "cohort-best":
        best_s = min(eligible, key=lambda s: (placements[s], s))
        return [best_s]
    if focus == "all":
        return sorted(eligible)
    raise ValueError(f"Unknown focus mode: {focus}")


def _phase_name(cycle_val: float) -> str:
    for name, lo, hi in PHASES:
        if lo <= cycle_val < hi:
            return name
    return "late"


def _star_mean_nat_res(header_stars: list[dict]) -> np.ndarray:
    """Return [S] mean natural resource (avg of eco, ind, sci) per star."""
    out = np.zeros(len(header_stars), dtype=np.float64)
    for i, s in enumerate(header_stars):
        nr = s.get("naturalResources") or {}
        if isinstance(nr, dict):
            vals = [float(nr.get(k) or 0.0) for k in ("economy", "industry", "science")]
            out[i] = float(np.mean(vals))
        else:
            out[i] = float(nr)
    return out


def _seat_has_private_data(g: bd.Game, p: int) -> bool:
    """Return True if seat `p` includes private treasury/researchingNow fields
    (Solaris ViewpointKind.Finished omits credits, creditsSpecialists,
    researchingNow, and research progress for seats other than the requester)."""
    if "hasPrivatePlayerData" in g.header and p < len(g.header["hasPrivatePlayerData"]):
        return bool(g.header["hasPrivatePlayerData"][p])
    r_now_col = g.pf["researchingNow"]
    cr_col = g.pf["credits"]
    sp_col = g.pf["creditsSpecialists"]
    return bool(
        np.any(g.players[:, p, r_now_col] >= 0)
        or np.any(g.players[:, p, cr_col] != 0)
        or np.any(g.players[:, p, sp_col] != 0)
    )


def snapshot_metrics(
    g: bd.Game, t_idx: int, p: int, has_private: bool = True
) -> dict[str, Any]:
    """Extract macro empire state for player `p` at snapshot index `t_idx`."""
    own = g.owner[t_idx] == p
    stars = int(own.sum())
    garrison_ships = int(g.ships[t_idx, own].sum())

    c_rows = g.carriers_at(t_idx)
    if len(c_rows):
        c_own = c_rows[:, g.cf["owner"]].astype(int) == p
        carriers = int(c_own.sum())
        carrier_ships = int(c_rows[c_own, g.cf["ships"]].sum())
        active_car_specs = int((c_rows[c_own, g.cf["specialist"]] > 0).sum())
    else:
        carriers = 0
        carrier_ships = 0
        active_car_specs = 0

    total_ships = garrison_ships + carrier_ships
    eco = int(g.infra[t_idx, own, 0].sum())
    ind = int(g.infra[t_idx, own, 1].sum())
    sci = int(g.infra[t_idx, own, 2].sum())
    total_infra = eco + ind + sci

    warp_gates = int(g.warp[t_idx, own].sum())
    active_star_specs = int((g.specialist[t_idx, own] > 0).sum())

    credits = int(g.players[t_idx, p, g.pf["credits"]]) if has_private else None
    spec_tokens = (
        int(g.players[t_idx, p, g.pf["creditsSpecialists"]]) if has_private else None
    )
    levels = {
        tech: int(g.levels[t_idx, p, ti]) for ti, tech in enumerate(g.techs)
    }

    return {
        "tick": int(g.ticks[t_idx]),
        "cycle": float(g.ticks[t_idx]) / max(1, g.cycle),
        "stars": stars,
        "ships": total_ships,
        "garrison_ships": garrison_ships,
        "carrier_ships": carrier_ships,
        "carriers": carriers,
        "economy": eco,
        "industry": ind,
        "science": sci,
        "e_share": (eco / total_infra) if total_infra > 0 else 0.0,
        "i_share": (ind / total_infra) if total_infra > 0 else 0.0,
        "s_share": (sci / total_infra) if total_infra > 0 else 0.0,
        "e_per_star": eco / max(stars, 1),
        "i_per_star": ind / max(stars, 1),
        "s_per_star": sci / max(stars, 1),
        "ships_per_ind": total_ships / max(ind, 1),
        "warp_gates": warp_gates,
        "warp_share": warp_gates / max(stars, 1),
        "credits": credits,
        "spec_tokens": spec_tokens,
        "active_star_specs": active_star_specs,
        "star_spec_coverage": active_star_specs / max(stars, 1),
        "active_carrier_specs": active_car_specs,
        "carrier_spec_coverage": active_car_specs / max(carriers, 1),
        "levels": levels,
        "total_tech_levels": int(sum(levels.values())),
    }


def extract_seat_trajectory(
    g: bd.Game,
    p: int,
    placement: int,
    role: str,
    cycles: tuple[int, ...],
    spec_catalog: dict[str, dict[int, dict]],
) -> dict[str, Any]:
    """Extract full cycle, research/trade, upgrade-timing, and specialist profile for seat `p`."""
    cycle_len = max(1, int(g.cycle))
    nat_res = _star_mean_nat_res(g.header["stars"])
    has_private = _seat_has_private_data(g, p)
    r_now_col = g.pf["researchingNow"]
    has_rnow = bool(np.any(g.players[:, p, r_now_col] >= 0))
    is_live_human = (
        role == "human"
        and (
            g.header.get("source") == "live_finished_game"
            or (
                "isAIControlled" in g.header
                and p < len(g.header["isAIControlled"])
                and not bool(g.header["isAIControlled"][p])
            )
        )
    )

    # 1. Snapshots at milestone cycles + Final
    by_cycle: dict[str, dict[str, Any]] = {}
    max_tick = int(g.ticks[-1])
    step_est = int(np.median(np.diff(g.ticks))) if g.T > 1 else 1
    tol = max(step_est, cycle_len // 2)
    for c in cycles:
        target = c * cycle_len
        if max_tick < target:
            continue
        idx = int(np.searchsorted(g.ticks, target, side="right") - 1)
        idx = max(0, min(idx, g.T - 1))
        if abs(int(g.ticks[idx]) - target) <= tol:
            by_cycle[str(c)] = snapshot_metrics(g, idx, p, has_private=has_private)

    by_cycle["final"] = snapshot_metrics(g, g.T - 1, p, has_private=has_private)

    # 2. Research queue allocation (`researchingNow` ticks, or organic science-pts on spectated seats)
    defeated_col = g.pf["defeated"]
    exp_idx = g.techs.index("experimentation") if "experimentation" in g.techs else -1

    research_ticks_by_phase: dict[str, Counter] = {
        ph: Counter() for ph, _, _ in PHASES
    }
    tech_gains = {
        "organic": Counter(),
        "experimentation": Counter(),
        "traded": Counter(),
    }
    # Cumulative science bank used when `researchingNow`/`progress` are masked (spectated games)
    sci_bank = 0.0

    # 3. Infra upgrade timing & target star natural resource quality
    upgrade_timing = {
        k: {"early": 0, "mid": 0, "late": 0}
        for k in ("economy", "industry", "science", "warp_gate")
    }
    upgrade_nr_weighted_sum = {k: 0.0 for k in ("economy", "industry", "science", "warp_gate")}
    upgrade_nr_count = {k: 0 for k in ("economy", "industry", "science", "warp_gate")}

    # 4. Specialist hires (star & carrier)
    star_hires: list[dict[str, Any]] = []
    carrier_hires: list[dict[str, Any]] = []
    cryo_auto_generals = 0

    prev_carriers: dict[int, tuple[int, int]] = {}  # cid -> (owner, spec_id)
    if g.T > 0:
        c0 = g.carriers_at(0)
        for row in c0:
            prev_carriers[int(row[g.cf["id"]])] = (
                int(row[g.cf["owner"]]),
                int(row[g.cf["specialist"]]),
            )
        if has_rnow and int(g.players[0, p, defeated_col]) == 0:
            rn0 = int(g.players[0, p, r_now_col])
            if 0 <= rn0 < len(g.techs):
                research_ticks_by_phase[_phase_name(float(g.ticks[0]) / cycle_len)][
                    g.techs[rn0]
                ] += 1

    for t in range(1, g.T):
        curr_tick = int(g.ticks[t])
        prev_tick = int(g.ticks[t - 1])
        dt = max(1, curr_tick - prev_tick)
        cyc_float = curr_tick / cycle_len
        phase = _phase_name(cyc_float)

        if has_rnow and int(g.players[t, p, defeated_col]) == 0:
            rn = int(g.players[t, p, r_now_col])
            if 0 <= rn < len(g.techs):
                research_ticks_by_phase[phase][g.techs[rn]] += dt

        # --- Infra upgrades & Star Specialist hires on continuously owned stars ---
        same_own = (g.owner[t - 1] == p) & (g.owner[t] == p)
        act_tick = prev_tick if is_live_human else curr_tick
        mod = act_tick % cycle_len
        if mod <= 3:
            t_bucket = "early"
        elif mod >= cycle_len - 3:
            t_bucket = "late"
        else:
            t_bucket = "mid"

        if same_own.any():
            for idx_k, k_name in enumerate(("economy", "industry", "science")):
                diff = g.infra[t, :, idx_k] - g.infra[t - 1, :, idx_k]
                up_mask = same_own & (diff > 0)
                if up_mask.any():
                    pts = int(diff[up_mask].sum())
                    upgrade_timing[k_name][t_bucket] += pts
                    upgrade_nr_weighted_sum[k_name] += float(
                        (diff[up_mask] * nat_res[up_mask]).sum()
                    )
                    upgrade_nr_count[k_name] += pts

            wg_new = same_own & (g.warp[t] > 0) & (g.warp[t - 1] == 0)
            if wg_new.any():
                n_wg = int(wg_new.sum())
                upgrade_timing["warp_gate"][t_bucket] += n_wg
                upgrade_nr_weighted_sum["warp_gate"] += float(nat_res[wg_new].sum())
                upgrade_nr_count["warp_gate"] += n_wg

            prev_sp = g.specialist[t - 1]
            curr_sp = g.specialist[t]
            sp_hired = same_own & (curr_sp > 0) & (curr_sp != prev_sp)
            for s_idx in np.flatnonzero(sp_hired):
                sp_id = int(curr_sp[s_idx])
                meta = spec_catalog["star"].get(sp_id, {})
                star_hires.append(
                    {
                        "id": sp_id,
                        "name": meta.get("name", f"StarSpec#{sp_id}"),
                        "cost_tokens": int(meta.get("baseCostCreditsSpecialists", 0)),
                        "tick": curr_tick,
                        "cycle": cyc_float,
                        "phase": phase,
                        "star": int(s_idx),
                    }
                )

        # --- Carrier Specialist hires ---
        curr_carriers: dict[int, tuple[int, int]] = {}
        c_rows = g.carriers_at(t)
        for row in c_rows:
            cid = int(row[g.cf["id"]])
            c_owner = int(row[g.cf["owner"]])
            c_spec = int(row[g.cf["specialist"]])
            curr_carriers[cid] = (c_owner, c_spec)
            if c_owner != p or c_spec <= 0:
                continue

            if cid in prev_carriers:
                prev_owner, prev_spec = prev_carriers[cid]
                if prev_owner == p and prev_spec != c_spec:
                    meta = spec_catalog["carrier"].get(c_spec, {})
                    carrier_hires.append(
                        {
                            "id": c_spec,
                            "name": meta.get("name", f"CarrierSpec#{c_spec}"),
                            "cost_tokens": int(meta.get("baseCostCreditsSpecialists", 0)),
                            "tick": curr_tick,
                            "cycle": cyc_float,
                            "phase": phase,
                        }
                    )
            else:
                src_star = int(row[g.cf["source"]])
                is_cryo = (
                    c_spec == CARRIER_SPEC_GENERAL
                    and 0 <= src_star < g.S
                    and g.owner[t, src_star] == p
                    and int(g.specialist[t, src_star]) == STAR_SPEC_CRYO_CHAMBER
                )
                if is_cryo:
                    cryo_auto_generals += 1
                else:
                    meta = spec_catalog["carrier"].get(c_spec, {})
                    carrier_hires.append(
                        {
                            "id": c_spec,
                            "name": meta.get("name", f"CarrierSpec#{c_spec}"),
                            "cost_tokens": int(meta.get("baseCostCreditsSpecialists", 0)),
                            "tick": curr_tick,
                            "cycle": cyc_float,
                            "phase": phase,
                        }
                    )
        prev_carriers = curr_carriers

        # --- Effective science generated on step (t-1 -> t) ---
        own_prev = g.owner[t - 1] == p
        own_curr = g.owner[t] == p
        sci_prev = float(
            (
                g.infra[t - 1, own_prev, 2]
                * np.where(g.specialist[t - 1, own_prev] == STAR_SPEC_RESEARCH_STATION, 2, 1)
            ).sum()
        )
        sci_curr = float(
            (
                g.infra[t, own_curr, 2]
                * np.where(g.specialist[t, own_curr] == STAR_SPEC_RESEARCH_STATION, 2, 1)
            ).sum()
        )
        eff_sci = max(sci_prev, sci_curr) * dt
        sci_bank += eff_sci

        # --- Technology Level-Gain Attribution (Organic vs. Experimentation vs. Trade) ---
        lvl_diff = g.levels[t, p] - g.levels[t - 1, p]
        jumped = np.flatnonzero(lvl_diff > 0)
        if not len(jumped):
            continue

        n_prod_crossed = (curr_tick // cycle_len) - (prev_tick // cycle_len)
        exp_lvl = int(g.levels[t - 1, p, exp_idx]) if exp_idx >= 0 else 0
        exp_pts = (
            float((50 * exp_lvl + max(sci_prev, sci_curr)) * max(1, n_prod_crossed))
            if (n_prod_crossed > 0 and exp_lvl > 0)
            else 0.0
        )

        if not has_rnow:
            # Spectated / non-self seat (`researchingNow` & `progress` omitted by Solaris API):
            # Use cumulative Science & Experimentation Conservation Budget (standard cost = 100 * L).
            active_slots_left = max(1, dt)
            exp_slots_left = n_prod_crossed if exp_lvl > 0 else 0
            # Cheapest jumps first so organic single-level completions claim sci_bank before big trade jumps
            ordered_masked = sorted(
                [int(k) for k in jumped],
                key=lambda k: (int(lvl_diff[k]), int(g.levels[t - 1, p, k])),
            )
            for k in ordered_masked:
                delta = int(lvl_diff[k])
                tech_name = g.techs[k]
                prev_lvl = max(1, int(g.levels[t - 1, p, k]))
                std_cost = 100.0 * prev_lvl
                organic_lvls = 0
                exp_lvls = 0

                if active_slots_left > 0 and sci_bank >= 0.85 * std_cost:
                    # On dt==1, conductResearch completes >1 level only if eff_sci alone spans next level
                    max_org = 1
                    rem_bank = sci_bank - std_cost
                    while (
                        max_org < delta
                        and rem_bank >= 100.0 * (prev_lvl + max_org)
                        and (dt > 1 or eff_sci >= 100.0 * (prev_lvl + max_org))
                    ):
                        rem_bank -= 100.0 * (prev_lvl + max_org)
                        max_org += 1
                    organic_lvls = min(delta, max_org)
                    spent = sum(100.0 * (prev_lvl + j) for j in range(organic_lvls))
                    sci_bank = max(0.0, sci_bank - spent)
                    active_slots_left -= 1
                    research_ticks_by_phase[phase][tech_name] += int(round(spent))

                rem = delta - organic_lvls
                if rem > 0 and exp_slots_left > 0:
                    exp_std_pts = 50.0 * exp_lvl * max(1, n_prod_crossed)
                    cur_cost = 100.0 * (prev_lvl + organic_lvls)
                    if exp_std_pts + sci_bank >= 0.85 * cur_cost:
                        exp_lvls = 1
                        shortfall = max(0.0, cur_cost - exp_std_pts)
                        sci_bank = max(0.0, sci_bank - shortfall)
                        exp_slots_left -= 1

                traded_lvls = delta - organic_lvls - exp_lvls
                if organic_lvls > 0:
                    tech_gains["organic"][tech_name] += organic_lvls
                if exp_lvls > 0:
                    tech_gains["experimentation"][tech_name] += exp_lvls
                if traded_lvls > 0:
                    tech_gains["traded"][tech_name] += traded_lvls
            continue

        prev_rnow = int(g.players[t - 1, p, r_now_col])

        def _min_req_for(lvl_val: int) -> float:
            lv = max(1, lvl_val)
            return float(min(50 * lv, int(50 * (1.25 ** (lv - 1)))))

        curr_rnow = int(g.players[t, p, r_now_col])
        prev_rnow_stayed_active = (
            dt == 1
            and 0 <= prev_rnow < len(g.techs)
            and prev_rnow not in jumped
            and (
                curr_rnow == prev_rnow
                or float(g.progress[t, p, prev_rnow])
                > float(g.progress[t - 1, p, prev_rnow])
            )
        )

        active_candidates: list[int] = []
        if prev_rnow in jumped and (
            float(g.progress[t - 1, p, prev_rnow]) + eff_sci
            >= _min_req_for(int(g.levels[t - 1, p, prev_rnow]))
            or dt > 1
        ):
            active_candidates.append(prev_rnow)
        elif not prev_rnow_stayed_active:
            for k in jumped:
                k_int = int(k)
                min_req = _min_req_for(int(g.levels[t - 1, p, k_int]))
                if float(g.progress[t - 1, p, k_int]) + eff_sci >= min_req:
                    active_candidates.append(k_int)
                    if dt == 1:
                        break

        exp_slots_left = n_prod_crossed if exp_lvl > 0 else 0

        ordered_jumped = sorted(
            [int(k) for k in jumped],
            key=lambda k: (
                k not in active_candidates,
                -(1 if float(g.progress[t, p, k]) > 0 else 0),
                -float(g.progress[t - 1, p, k]),
            ),
        )

        for k in ordered_jumped:
            delta = int(lvl_diff[k])
            tech_name = g.techs[k]
            prev_lvl = max(1, int(g.levels[t - 1, p, k]))
            min_req = _min_req_for(prev_lvl)
            prev_prog = float(g.progress[t - 1, p, k])
            curr_prog = float(g.progress[t, p, k])

            organic_lvls = 0
            exp_lvls = 0

            if k in active_candidates:
                avail = prev_prog + eff_sci
                if avail >= min_req or dt > 1:
                    max_buy = max(1, int(avail // min_req))
                    organic_lvls = min(delta, max_buy)

            rem = delta - organic_lvls
            if rem > 0 and exp_slots_left > 0:
                avail_exp = prev_prog + exp_pts + (eff_sci if k in active_candidates else 0.0)
                if avail_exp >= min_req or (curr_prog > 0.0 and n_prod_crossed > 0):
                    max_exp = max(1, int(max(avail_exp, min_req) // min_req))
                    exp_lvls = min(rem, max_exp)
                    exp_slots_left -= 1

            traded_lvls = delta - organic_lvls - exp_lvls
            if organic_lvls > 0:
                tech_gains["organic"][tech_name] += organic_lvls
            if exp_lvls > 0:
                tech_gains["experimentation"][tech_name] += exp_lvls
            if traded_lvls > 0:
                tech_gains["traded"][tech_name] += traded_lvls

    return {
        "game_path": g.path,
        "game_id": g.header.get("gameId") or Path(g.path).stem,
        "game_name": g.header.get("gameName"),
        "seat": p,
        "alias": (
            g.header["players"][p].get("alias", f"Seat {p}")
            if p < len(g.header.get("players", []))
            else f"Seat {p}"
        ),
        "placement": placement,
        "won": placement == 1,
        "production_ticks": cycle_len,
        "total_ticks": int(g.ticks[-1]),
        "total_cycles": float(g.ticks[-1]) / cycle_len,
        "step": step_est,
        "by_cycle": by_cycle,
        "research_ticks_by_phase": {
            ph: dict(cnt) for ph, cnt in research_ticks_by_phase.items()
        },
        "tech_gains": {k: dict(cnt) for k, cnt in tech_gains.items()},
        "upgrade_timing": upgrade_timing,
        "upgrade_star_nat_res": {
            k: (upgrade_nr_weighted_sum[k] / upgrade_nr_count[k])
            if upgrade_nr_count[k] > 0
            else None
            for k in upgrade_nr_count
        },
        "upgrade_counts": upgrade_nr_count,
        "star_hires": star_hires,
        "carrier_hires": carrier_hires,
        "cryo_auto_generals": cryo_auto_generals,
    }


def aggregate_cohort(
    label: str,
    role: str,
    files: list[Path],
    focus: str,
    cycles: tuple[int, ...],
    spec_catalog: dict[str, dict[int, dict]],
) -> dict[str, Any]:
    """Load `files`, extract matching seat profiles for `role` & `focus`, and aggregate."""
    seat_profiles: list[dict[str, Any]] = []
    games_with_cohort = 0
    games_won_by_cohort = 0
    untagged_games = 0
    tech_order: list[str] = []

    for fpath in files:
        g = bd.Game(fpath)
        if not tech_order:
            tech_order = list(g.techs)
        placements = compute_final_placements(g)
        eligible, is_tagged = resolve_cohort_seats(g.header, g.P, role)
        if not eligible:
            continue
        games_with_cohort += 1
        if not is_tagged:
            untagged_games += 1
        if any(placements[s] == 1 for s in eligible):
            games_won_by_cohort += 1

        chosen = select_seats_for_focus(eligible, placements, focus)
        for p in chosen:
            seat_profiles.append(
                extract_seat_trajectory(g, p, placements[p], role, cycles, spec_catalog)
            )

    n_seats = len(seat_profiles)
    cycle_keys = [str(c) for c in cycles] + ["final"]
    cycle_summary: dict[str, dict[str, Any]] = {}

    scalar_fields = (
        "stars",
        "ships",
        "carriers",
        "economy",
        "industry",
        "science",
        "e_share",
        "i_share",
        "s_share",
        "e_per_star",
        "i_per_star",
        "s_per_star",
        "ships_per_ind",
        "warp_gates",
        "warp_share",
        "credits",
        "spec_tokens",
        "active_star_specs",
        "star_spec_coverage",
        "active_carrier_specs",
        "carrier_spec_coverage",
        "total_tech_levels",
    )

    for ck in cycle_keys:
        rows = [sp["by_cycle"][ck] for sp in seat_profiles if ck in sp["by_cycle"]]
        if not rows:
            continue
        agg: dict[str, Any] = {"n": len(rows)}
        for fld in scalar_fields:
            vals = [r[fld] for r in rows if r[fld] is not None]
            agg[fld] = float(np.mean(vals)) if vals else None
        tot_eis = agg["economy"] + agg["industry"] + agg["science"]
        agg["e_share"] = agg["economy"] / tot_eis if tot_eis > 0 else 0.0
        agg["i_share"] = agg["industry"] / tot_eis if tot_eis > 0 else 0.0
        agg["s_share"] = agg["science"] / tot_eis if tot_eis > 0 else 0.0
        agg["e_per_star"] = agg["economy"] / agg["stars"] if agg["stars"] > 0 else 0.0
        agg["i_per_star"] = agg["industry"] / agg["stars"] if agg["stars"] > 0 else 0.0
        agg["s_per_star"] = agg["science"] / agg["stars"] if agg["stars"] > 0 else 0.0
        agg["ships_per_ind"] = (
            agg["ships"] / agg["industry"] if agg["industry"] > 0 else 0.0
        )
        agg["warp_share"] = agg["warp_gates"] / agg["stars"] if agg["stars"] > 0 else 0.0
        agg["star_spec_coverage"] = (
            agg["active_star_specs"] / agg["stars"] if agg["stars"] > 0 else 0.0
        )
        agg["carrier_spec_coverage"] = (
            agg["active_carrier_specs"] / agg["carriers"] if agg["carriers"] > 0 else 0.0
        )
        agg["levels"] = {
            t: float(np.mean([r["levels"].get(t, 0) for r in rows]))
            for t in tech_order
        }
        cycle_summary[ck] = agg

    # Research queue share by phase
    research_share_by_phase: dict[str, dict[str, float]] = {}
    for ph, _, _ in PHASES:
        tot_cnt: Counter = Counter()
        for sp in seat_profiles:
            tot_cnt.update(sp["research_ticks_by_phase"].get(ph, {}))
        denom = sum(tot_cnt.values())
        research_share_by_phase[ph] = {
            t: (tot_cnt[t] / denom if denom > 0 else 0.0) for t in tech_order
        }

    # Tech level gains per seat
    gains_by_source: dict[str, dict[str, float]] = {}
    totals_by_source: dict[str, float] = {}
    for src in ("organic", "experimentation", "traded"):
        cnt: Counter = Counter()
        for sp in seat_profiles:
            cnt.update(sp["tech_gains"].get(src, {}))
        gains_by_source[src] = {
            t: (cnt[t] / max(n_seats, 1)) for t in tech_order
        }
        totals_by_source[src] = sum(cnt.values()) / max(n_seats, 1)

    # Upgrade timing & natural resources
    timing_summary: dict[str, dict[str, float]] = {}
    nat_res_summary: dict[str, float | None] = {}
    for k in ("economy", "industry", "science", "warp_gate"):
        e_cnt = sum(sp["upgrade_timing"][k]["early"] for sp in seat_profiles)
        m_cnt = sum(sp["upgrade_timing"][k]["mid"] for sp in seat_profiles)
        l_cnt = sum(sp["upgrade_timing"][k]["late"] for sp in seat_profiles)
        tot = e_cnt + m_cnt + l_cnt
        timing_summary[k] = {
            "total_per_seat": tot / max(n_seats, 1),
            "early_share": e_cnt / tot if tot > 0 else 0.0,
            "mid_share": m_cnt / tot if tot > 0 else 0.0,
            "late_share": l_cnt / tot if tot > 0 else 0.0,
        }
        nr_vals = [
            (sp["upgrade_star_nat_res"][k], sp["upgrade_counts"][k])
            for sp in seat_profiles
            if sp["upgrade_star_nat_res"][k] is not None and sp["upgrade_counts"][k] > 0
        ]
        if nr_vals:
            w_sum = sum(v * w for v, w in nr_vals)
            w_tot = sum(w for _, w in nr_vals)
            nat_res_summary[k] = float(w_sum / w_tot)
        else:
            nat_res_summary[k] = None

    # Specialist hires summary
    def _summarize_hires(key: str) -> tuple[list[dict[str, Any]], float, float, dict[str, float]]:
        name_cnt: Counter = Counter()
        first_cycles: dict[str, list[float]] = {}
        phase_cnt: Counter = Counter()
        total_tokens = 0
        for sp in seat_profiles:
            seen_in_seat: dict[str, float] = {}
            for h in sp[key]:
                nm = h["name"]
                name_cnt[nm] += 1
                phase_cnt[h["phase"]] += 1
                total_tokens += h["cost_tokens"]
                if nm not in seen_in_seat:
                    seen_in_seat[nm] = h["cycle"]
            for nm, cyc in seen_in_seat.items():
                first_cycles.setdefault(nm, []).append(cyc)

        tot_hires = sum(name_cnt.values())
        top_list = [
            {
                "name": nm,
                "hires_per_seat": c / max(n_seats, 1),
                "share": c / tot_hires if tot_hires > 0 else 0.0,
                "median_first_cycle": float(np.median(first_cycles[nm])),
            }
            for nm, c in name_cnt.most_common()
        ]
        by_phase = {
            ph: phase_cnt[ph] / max(n_seats, 1) for ph, _, _ in PHASES
        }
        return (
            top_list,
            tot_hires / max(n_seats, 1),
            total_tokens / max(n_seats, 1),
            by_phase,
        )

    top_star_specs, star_hires_per_seat, star_tokens_per_seat, star_phase = _summarize_hires(
        "star_hires"
    )
    top_car_specs, car_hires_per_seat, car_tokens_per_seat, car_phase = _summarize_hires(
        "carrier_hires"
    )
    tot_hires_per_seat = star_hires_per_seat + car_hires_per_seat

    cycles_len = [sp["total_cycles"] for sp in seat_profiles]
    return {
        "label": label,
        "role": role,
        "focus": focus,
        "files_scanned": len(files),
        "games_with_cohort": games_with_cohort,
        "games_won_by_cohort": games_won_by_cohort,
        "game_win_rate": (
            games_won_by_cohort / games_with_cohort if games_with_cohort > 0 else 0.0
        ),
        "untagged_legacy_games": untagged_games,
        "seats_profiled": n_seats,
        "mean_placement": (
            float(np.mean([sp["placement"] for sp in seat_profiles])) if n_seats else 0.0
        ),
        "game_cycles_mean": float(np.mean(cycles_len)) if cycles_len else 0.0,
        "game_cycles_median": float(np.median(cycles_len)) if cycles_len else 0.0,
        "game_cycles_min": float(np.min(cycles_len)) if cycles_len else 0.0,
        "game_cycles_max": float(np.max(cycles_len)) if cycles_len else 0.0,
        "technologies": tech_order,
        "cycle_summary": cycle_summary,
        "research_share_by_phase": research_share_by_phase,
        "tech_gains_per_seat": gains_by_source,
        "tech_gain_totals_per_seat": totals_by_source,
        "upgrade_timing": timing_summary,
        "upgrade_star_nat_res": nat_res_summary,
        "specialists": {
            "star_hires_per_seat": star_hires_per_seat,
            "carrier_hires_per_seat": car_hires_per_seat,
            "total_hires_per_seat": tot_hires_per_seat,
            "star_hire_share": (
                star_hires_per_seat / tot_hires_per_seat
                if tot_hires_per_seat > 0
                else 0.0
            ),
            "tokens_spent_per_seat": star_tokens_per_seat + car_tokens_per_seat,
            "cryo_auto_generals_per_seat": (
                sum(sp["cryo_auto_generals"] for sp in seat_profiles) / max(n_seats, 1)
            ),
            "star_hires_by_phase": star_phase,
            "carrier_hires_by_phase": car_phase,
            "top_star": top_star_specs,
            "top_carrier": top_car_specs,
        },
        "seat_profiles": [
            {
                "game_id": sp["game_id"],
                "game_name": sp["game_name"],
                "seat": sp["seat"],
                "alias": sp["alias"],
                "placement": sp["placement"],
                "total_cycles": sp["total_cycles"],
            }
            for sp in seat_profiles
        ],
    }


def print_report(cohorts: list[dict[str, Any]], cycles: tuple[int, ...]) -> None:
    """Print side-by-side empirical tables for all non-empty cohorts."""
    active = [c for c in cohorts if c["seats_profiled"] > 0]
    if not active:
        print("No matching seats found across the supplied .sbd paths.")
        return

    focus = active[0]["focus"]
    banner = "=" * 96
    print(f"\n{banner}")
    print(f"EMPIRICAL SBD PROFILE COMPARISON  (focus = {focus})")
    print(banner)

    # --- 1. Cohort Overview ---
    print("\n1. COHORT OVERVIEW & GAME TEMPO")
    print(
        f"  {'Cohort':<12} {'Games':>6} {'Seats':>6} {'WinRate':>8} {'MeanPlc':>8} "
        f"{'Cycles(mean/med/range)':>26} {'FinStars':>9} {'FinShips':>9}"
    )
    print("  " + "-" * 90)
    for c in active:
        fin = c["cycle_summary"].get("final", {})
        rng_str = (
            f"{c['game_cycles_mean']:4.1f} / {c['game_cycles_median']:4.1f} "
            f"({c['game_cycles_min']:.0f}-{c['game_cycles_max']:.0f})"
        )
        print(
            f"  {c['label']:<12} {c['games_with_cohort']:>6d} {c['seats_profiled']:>6d} "
            f"{c['game_win_rate']:>7.1%} {c['mean_placement']:>8.2f} "
            f"{rng_str:>26} {fin.get('stars', 0):>9.1f} {fin.get('ships', 0):>9.0f}"
        )
        if c["untagged_legacy_games"] > 0:
            print(
                f"    * note: {c['untagged_legacy_games']} legacy .sbd file(s) lacked explicit per-seat role tags."
            )

    # --- 2. E / I / S, Fleet & Warp-Gate Trajectory ---
    print("\n2. ECONOMY / INDUSTRY / SCIENCE (E/I/S), FLEET & WARP GATES BY CYCLE")
    print(
        f"  {'Cycle':<7} {'Cohort':<12} {'n':>4} {'Stars':>6} {'Ships':>7} "
        f"{'E / I / S':>15} {'E:I:S Mix':>14} {'Ships/I':>8} {'Warp%':>7} {'Credits':>8}"
    )
    print("  " + "-" * 94)
    for ck in [str(x) for x in cycles] + ["final"]:
        rows_here = [(c, c["cycle_summary"][ck]) for c in active if ck in c["cycle_summary"]]
        if not rows_here:
            continue
        c_disp = f"c{ck}" if ck != "final" else "Final"
        for idx, (c, row) in enumerate(rows_here):
            eis = f"{row['economy']:4.0f}/{row['industry']:4.0f}/{row['science']:3.0f}"
            mix = f"{row['e_share']*100:2.0f}/{row['i_share']*100:2.0f}/{row['s_share']*100:2.0f}%"
            cr_str = f"{row['credits']:8.0f}" if row["credits"] is not None else "     n/a"
            lbl = c_disp if idx == 0 else ""
            print(
                f"  {lbl:<7} {c['label']:<12} {row['n']:>4d} {row['stars']:>6.1f} "
                f"{row['ships']:>7.0f} {eis:>15} {mix:>14} "
                f"{row['ships_per_ind']:>8.1f} {row['warp_share']:>6.1%} {cr_str}"
            )
        print("  " + "." * 94)

    print("\n  Intra-Cycle Upgrade Timing (Early post-payout / Mid / Late pre-payout) & Mean Star NatRes:")
    print(
        f"  {'Cohort':<12} {'Infra':<10} {'Bought/Seat':>11} "
        f"{'Early%':>8} {'Mid%':>8} {'Late%':>8} {'MeanNatRes':>12}"
    )
    print("  " + "-" * 75)
    for k_name in ("economy", "industry", "science", "warp_gate"):
        for c in active:
            tm = c["upgrade_timing"][k_name]
            nr = c["upgrade_star_nat_res"][k_name]
            nr_str = f"{nr:6.1f}" if nr is not None else "   n/a"
            print(
                f"  {c['label']:<12} {k_name:<10} {tm['total_per_seat']:>11.1f} "
                f"{tm['early_share']:>7.0%} {tm['mid_share']:>7.0%} {tm['late_share']:>7.0%} {nr_str:>12}"
            )

    # --- 3. Technology Development & Trade Attribution ---
    techs = active[0]["technologies"]
    short_tech = {
        "scanning": "Scan",
        "hyperspace": "Hyper",
        "terraforming": "Terra",
        "experimentation": "Expmt",
        "weapons": "Weap",
        "banking": "Bank",
        "manufacturing": "Mfg",
        "specialists": "Spec",
    }
    print("\n3. TECHNOLOGY DEVELOPMENT & RESEARCH VS. DIPLOMATIC TRADES")
    hdr_techs = " ".join(f"{short_tech.get(t, t[:5]):>6}" for t in techs)
    print(f"  {'Snap':<7} {'Cohort':<12} {hdr_techs}")
    print("  " + "-" * (21 + 7 * len(techs)))
    for ck in ("5", "12", "final"):
        rows_here = [(c, c["cycle_summary"][ck]) for c in active if ck in c["cycle_summary"]]
        if not rows_here:
            continue
        c_disp = f"c{ck}" if ck != "final" else "Final"
        for idx, (c, row) in enumerate(rows_here):
            lv_str = " ".join(f"{row['levels'].get(t, 0):>6.2f}" for t in techs)
            lbl = c_disp if idx == 0 else ""
            print(f"  {lbl:<7} {c['label']:<12} {lv_str}")

    print("\n  Active Research Share (`researchingNow` % of ticks, or organic sci-pts on spectated seats):")
    print(f"  {'Phase':<7} {'Cohort':<12} {hdr_techs}")
    print("  " + "-" * (21 + 7 * len(techs)))
    for ph, lo, hi in PHASES:
        ph_lbl = f"c{lo}-{hi}" if hi < 1000 else f"c{lo}+"
        for idx, c in enumerate(active):
            sh = c["research_share_by_phase"][ph]
            sh_str = " ".join(f"{sh.get(t, 0)*100:>5.0f}%" for t in techs)
            lbl = ph_lbl if idx == 0 else ""
            print(f"  {lbl:<7} {c['label']:<12} {sh_str}")

    print("\n  Tech Level-Gain Attribution per Seat (Self-Researched vs. Experimentation vs. Traded):")
    print(
        f"  {'Cohort':<12} {'Total+Lvls':>10} {'SelfRes':>12} {'ExpmtProc':>12} {'Traded':>12}  Top Traded Techs"
    )
    print("  " + "-" * 92)
    for c in active:
        tots = c["tech_gain_totals_per_seat"]
        grand = max(sum(tots.values()), 1e-9)
        org, exp, trd = tots["organic"], tots["experimentation"], tots["traded"]
        top_trd = sorted(
            c["tech_gains_per_seat"]["traded"].items(), key=lambda kv: -kv[1]
        )
        top_trd_str = ", ".join(
            f"{short_tech.get(k, k)}:+{v:.2f}" for k, v in top_trd if v >= 0.05
        )[:34] or "-"
        print(
            f"  {c['label']:<12} {org+exp+trd:>10.2f} "
            f"{org:>6.2f}({org/grand:>4.0%}) "
            f"{exp:>6.2f}({exp/grand:>4.0%}) "
            f"{trd:>6.2f}({trd/grand:>4.0%})  {top_trd_str}"
        )

    # --- 4. Specialist Usage ---
    print("\n4. SPECIALIST USAGE & TOKEN RESERVE PROFILE")
    print(
        f"  {'Cohort':<12} {'StarHires':>9} {'CarHires':>9} {'Star%':>7} "
        f"{'TokSpent':>9} {'Tok@c5/Fin':>12} {'StarCov@Fin':>12} {'CarCov@Fin':>11}"
    )
    print("  " + "-" * 88)
    for c in active:
        sp = c["specialists"]
        tok_c5 = c["cycle_summary"].get("5", {}).get("spec_tokens")
        tok_fin = c["cycle_summary"].get("final", {}).get("spec_tokens")
        scov = c["cycle_summary"].get("final", {}).get("star_spec_coverage", 0.0)
        ccov = c["cycle_summary"].get("final", {}).get("carrier_spec_coverage", 0.0)
        c5_s = f"{tok_c5:4.1f}" if tok_c5 is not None else " n/a"
        fin_s = f"{tok_fin:4.1f}" if tok_fin is not None else " n/a"
        tok_str = f"{c5_s}/{fin_s}"
        print(
            f"  {c['label']:<12} {sp['star_hires_per_seat']:>9.2f} "
            f"{sp['carrier_hires_per_seat']:>9.2f} {sp['star_hire_share']:>6.0%} "
            f"{sp['tokens_spent_per_seat']:>9.1f} {tok_str:>12} "
            f"{scov:>11.1%} {ccov:>10.1%}"
        )

    for c in active:
        sp = c["specialists"]
        top_s = ", ".join(
            f"{x['name']} ({x['hires_per_seat']:.2f}/seat, med c{x['median_first_cycle']:.1f})"
            for x in sp["top_star"][:5]
        ) or "none"
        top_c = ", ".join(
            f"{x['name']} ({x['hires_per_seat']:.2f}/seat, med c{x['median_first_cycle']:.1f})"
            for x in sp["top_carrier"][:5]
        ) or "none"
        print(f"\n  [{c['label']}] Top Star Specialists:    {top_s}")
        print(f"  [{c['label']}] Top Carrier Specialists: {top_c}")
        if sp["cryo_auto_generals_per_seat"] > 0:
            print(
                f"  [{c['label']}] Cryo Chamber auto-Generals spawned: "
                f"{sp['cryo_auto_generals_per_seat']:.2f}/seat (excluded from manual carrier hires)"
            )


def write_csv_summary(path: Path, cohorts: list[dict[str, Any]], cycles: tuple[int, ...]) -> None:
    """Write flat cycle-by-cohort rows to `path` for spreadsheet/plotting workflows."""
    active = [c for c in cohorts if c["seats_profiled"] > 0]
    if not active:
        return
    techs = active[0]["technologies"]
    fieldnames = [
        "focus",
        "cohort",
        "cycle",
        "n",
        "stars",
        "ships",
        "carriers",
        "economy",
        "industry",
        "science",
        "e_share",
        "i_share",
        "s_share",
        "e_per_star",
        "i_per_star",
        "s_per_star",
        "ships_per_ind",
        "warp_gates",
        "warp_share",
        "credits",
        "spec_tokens",
        "active_star_specs",
        "active_carrier_specs",
        *[f"level_{t}" for t in techs],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in active:
            for ck in [str(x) for x in cycles] + ["final"]:
                if ck not in c["cycle_summary"]:
                    continue
                row = c["cycle_summary"][ck]
                out_row = {
                    "focus": c["focus"],
                    "cohort": c["label"],
                    "cycle": ck,
                    "n": row["n"],
                    **{
                        k: (round(row[k], 4) if row[k] is not None else "")
                        for k in fieldnames[4:]
                        if not k.startswith("level_")
                    },
                    **{f"level_{t}": round(row["levels"].get(t, 0.0), 4) for t in techs},
                }
                writer.writerow(out_row)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Empirically compare Human, Admiral, and Commander play profiles from .sbd recordings."
    )
    p.add_argument(
        "--human",
        nargs="+",
        default=None,
        help="Directory(ies) or .sbd file(s) of finished human games (e.g. data/human_sbd).",
    )
    p.add_argument(
        "--admiral",
        nargs="+",
        default=None,
        help="Directory(ies) or .sbd file(s) for Admiral seats.",
    )
    p.add_argument(
        "--commander",
        nargs="+",
        default=None,
        help="Directory(ies) or .sbd file(s) for Commander seats.",
    )
    p.add_argument(
        "--builtin",
        nargs="+",
        default=None,
        help="Optional directory(ies) or .sbd file(s) for built-in AI seats.",
    )
    p.add_argument(
        "--eval",
        nargs="+",
        default=None,
        help="Convenience flag for tagged head-to-head eval .sbd directory(ies) (populates both Admiral and Commander cohorts).",
    )
    p.add_argument(
        "--include-builtin",
        action="store_true",
        help="When --eval is used, also include the built-in AI seats as a 4th cohort.",
    )
    p.add_argument(
        "--focus",
        choices=("winner", "cohort-best", "all", "both"),
        default="winner",
        help="Which seats to profile per cohort: overall game winner ('winner', default), best-placing cohort seat ('cohort-best'), all cohort seats ('all'), or print 'winner' + 'all' ('both').",
    )
    p.add_argument(
        "--cycles",
        default=",".join(str(c) for c in DEFAULT_CYCLES),
        help=f"Comma-separated production cycles to tabulate alongside Final (default: {','.join(str(c) for c in DEFAULT_CYCLES)}).",
    )
    p.add_argument("--json", default=None, help="Optional path to write full JSON summary.")
    p.add_argument("--csv", default=None, help="Optional path to write per-cycle CSV table.")
    return p.parse_args(argv)


def run_comparison(args: argparse.Namespace) -> list[dict[str, Any]]:
    cycles = tuple(int(x.strip()) for x in args.cycles.split(",") if x.strip())
    spec_catalog = load_specialist_catalog()

    adm_inputs = list(args.admiral or []) + list(args.eval or [])
    cmd_inputs = list(args.commander or []) + list(args.eval or [])
    bi_inputs = list(args.builtin or []) + (
        list(args.eval or []) if args.include_builtin else []
    )

    cohort_specs = [
        ("Human", "human", collect_sbd_files(args.human)),
        ("Admiral", "admiral", collect_sbd_files(adm_inputs)),
        ("Commander", "commander", collect_sbd_files(cmd_inputs)),
        ("BuiltInAI", "builtin", collect_sbd_files(bi_inputs)),
    ]
    cohort_specs = [(lbl, r, fls) for lbl, r, fls in cohort_specs if fls]
    if not cohort_specs:
        raise ValueError(
            "Provide at least one .sbd source via --human, --admiral, --commander, --builtin, or --eval."
        )

    focus_modes = ["winner", "all"] if args.focus == "both" else [args.focus]
    all_reports: list[dict[str, Any]] = []
    for fm in focus_modes:
        cohorts = [
            aggregate_cohort(lbl, role, fls, fm, cycles, spec_catalog)
            for lbl, role, fls in cohort_specs
        ]
        print_report(cohorts, cycles)
        all_reports.extend(cohorts)

    if args.json:
        out_json = Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"cycles": list(cycles), "cohorts": all_reports}, f, indent=2)
        print(f"\nWrote JSON profile report to {out_json}")

    if args.csv:
        out_csv = Path(args.csv)
        write_csv_summary(out_csv, all_reports, cycles)
        print(f"Wrote CSV cycle summary to {out_csv}")

    return all_reports


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_comparison(args)


if __name__ == "__main__":
    main()
