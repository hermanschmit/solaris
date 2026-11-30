#!/usr/bin/env python3
"""Analyze Tick-0 galaxy & spawn topology vs. victory/defeat across .sbd cohorts.

Computes 18 static Tick-0 geographical features per seat purely from the .sbd
header and initial star ownership (hyperspace connectivity & 'island tax',
neighbor home-star proximity, radial/angular boundary exposure & Voronoi
adjacency degree, Voronoi basin size/resources/special stars, and border
chokepoint ratio), then measures how strongly each feature predicts placement
and victory in Human FFA vs. Admiral, Commander, and Built-in AI games.

Examples (from server/ or repo root):
    # Analyze Human .sbd games alone:
    python3 server/sim/python/analyze_sbd_topology.py --human data/human_sbd

    # Compare Human FFA vs. Admiral & Commander head-to-head eval .sbd games:
    python3 server/sim/python/analyze_sbd_topology.py \\
        --human data/human_sbd \\
        --eval data/eval_sbd \\
        --include-builtin \\
        --json data/topology_study.json \\
        --csv data/topology_seats.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import belief_data as bd  # noqa: E402
from compare_sbd_profiles import (  # noqa: E402
    collect_sbd_files,
    compute_final_placements,
    resolve_cohort_seats,
)

# (feature_key, short_label, family, description)
FEATURE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    # 1. Hyperspace Connectivity & Expansion Funnel
    ("hs1_comp_stars", "HS1CompStars", "connectivity", "Total stars in starting hs=1 connected component"),
    ("hs1_reach_1c", "HS1Reach1c", "connectivity", "Unowned stars reachable within 1 cycle at hs=1"),
    ("hs1_reach_2c", "HS1Reach2c", "connectivity", "Unowned stars reachable within 2 cycles at hs=1"),
    ("hs2_unlock_2c", "HS2Unlock2c", "connectivity", "Extra unowned stars within 2c unlocked by hs=1 -> hs=2"),
    # 2. Neighbor Capital Proximity ("Knife-Fight Risk")
    ("nearest_home_cyc", "NearHomeCyc", "proximity", "Cycles (at hs=2) to nearest rival homeStar"),
    ("second_home_cyc", "2ndHomeCyc", "proximity", "Cycles (at hs=2) to 2nd-nearest rival homeStar"),
    ("mean3_home_cyc", "Mean3HomeCyc", "proximity", "Mean cycles to 3 nearest rival homeStars"),
    # 3. Boundary Exposure ("Corner / Rim vs. Center")
    ("radial_norm", "RadialRim", "exposure", "Distance from galaxy centroid / max radius (0=center, 1=rim)"),
    ("max_angle_gap_deg", "MaxBackyardDeg", "exposure", "Widest empty angular sector around homeStar (deg)"),
    ("voronoi_degree", "VoronoiNbrs", "exposure", "Distinct rival Voronoi territories bordering own basin (hs=2)"),
    # 4. Voronoi Basin Size, Resources & Special Stars
    ("voronoi_stars", "VoronoiStars", "basin", "Stars closest to this seat in hs=2 travel ticks"),
    ("excl_voronoi_stars", "ExclVorStars", "basin", "Safe Voronoi stars closer by >= 0.5 cycles than any rival"),
    ("voronoi_nat_res", "VoronoiNatRes", "basin", "Sum of mean natural resources across Voronoi basin"),
    ("start_nat_res_mean", "StartNatRes", "basin", "Mean natural resources of initial starting stars"),
    ("voronoi_binary", "VorBinary", "basin", "Binary stars inside Voronoi basin"),
    ("voronoi_def_stars", "VorDefStars", "basin", "Asteroid fields + Nebulas inside Voronoi basin"),
    ("voronoi_wormholes", "VorWormholes", "basin", "Wormhole endpoints inside Voronoi basin"),
    # 5. Chokepoint Defensibility
    ("border_porosity", "BorderPorosity", "chokepoint", "Fraction of Voronoi stars exposed to rival Voronoi cells at hs=2"),
)

FEATURE_KEYS = tuple(x[0] for x in FEATURE_SPECS)

# Compact non-redundant subset for Leave-One-Game-Out multivariate Spawn-Luck C-index
CORE_MODEL_FEATURES = (
    "hs1_reach_2c",
    "nearest_home_cyc",
    "radial_norm",
    "max_angle_gap_deg",
    "voronoi_degree",
    "voronoi_stars",
    "voronoi_nat_res",
    "border_porosity",
)


def _student_t_two_sided_p(t_val: float, df: int) -> float:
    """Exact two-sided p-value for Student's t distribution via Simpson integration."""
    if df <= 0 or not math.isfinite(t_val):
        return 1.0
    x = abs(float(t_val))
    if x == 0.0:
        return 1.0
    if df > 200 and x > 8.0:
        return 0.0
    # For very large |t| with small df, integrate in transformed variable u = df / (df + s^2)
    # Using regularized incomplete beta via trigonometric / Simpson quadrature on theta = atan(s / sqrt(df)):
    # P(|T| > x) = 1 - (2 / B(0.5, df/2)) * integral_{0}^{atan(x/sqrt(df))} cos^(df-1)(theta) d_theta
    theta_max = math.atan(x / math.sqrt(df))
    n_steps = 200  # even
    h = theta_max / n_steps
    log_norm = (
        math.log(2.0)
        + math.lgamma(0.5 * (df + 1.0))
        - 0.5 * math.log(math.pi)
        - math.lgamma(0.5 * df)
    )

    def _f(th: float) -> float:
        c = math.cos(th)
        if c <= 0.0:
            return 0.0
        return math.exp(log_norm + (df - 1.0) * math.log(c))

    acc = _f(0.0) + _f(theta_max)
    for i in range(1, n_steps):
        acc += (4.0 if i % 2 == 1 else 2.0) * _f(i * h)
    cdf_central = (h / 3.0) * acc
    return float(max(0.0, min(1.0, 1.0 - cdf_central)))


def _pearson_r_and_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (r, t_stat, p_two_sided) for 1D arrays x and y."""
    n = len(x)
    if n < 3:
        return 0.0, 0.0, 1.0
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0, 0.0, 1.0
    r = float(np.corrcoef(x, y)[0, 1])
    r = max(-1.0, min(1.0, r))
    if abs(r) >= 1.0 - 1e-12:
        t_stat = math.copysign(1e6, r)
        return r, t_stat, 0.0
    df = n - 2
    t_stat = r * math.sqrt(df / max(1e-15, 1.0 - r * r))
    p_val = _student_t_two_sided_p(t_stat, df)
    return r, t_stat, p_val


def _star_mean_nat_res(header_stars: list[dict]) -> np.ndarray:
    out = np.zeros(len(header_stars), dtype=np.float64)
    for i, s in enumerate(header_stars):
        nr = s.get("naturalResources") or {}
        if isinstance(nr, dict):
            vals = [float(nr.get(k) or 0.0) for k in ("economy", "industry", "science")]
            out[i] = float(np.mean(vals))
        else:
            out[i] = float(nr)
    return out


def extract_game_seat_topology(g: bd.Game) -> list[dict[str, float]]:
    """Compute all 18 Tick-0 topological features for every seat `0..P-1` in `g`."""
    S, P = g.S, g.P
    cycle = max(1.0, float(g.cycle))
    speed = max(1e-6, float(g.speed))
    xy = g.xy.astype(np.float64)
    h_stars = g.header["stars"]
    nat_res = _star_mean_nat_res(h_stars)

    is_binary = np.array([bool(s.get("isBinaryStar")) for s in h_stars], dtype=bool)
    is_def = np.array(
        [bool(s.get("isAsteroidField")) or bool(s.get("isNebula")) for s in h_stars],
        dtype=bool,
    )
    has_wh = np.array([bool(s.get("hasWormHole")) for s in h_stars], dtype=bool)

    owner0 = g.owner[0] if g.T > 0 else g.home
    unowned0 = owner0 < 0

    # Resolve each player's homeStar index + starting cluster indices
    home_idx = np.full(P, -1, dtype=int)
    start_clusters: list[np.ndarray] = []
    for p in range(P):
        hm = np.flatnonzero(g.home == p)
        own_p = np.flatnonzero(owner0 == p)
        if len(hm) > 0:
            home_idx[p] = int(hm[0])
        elif len(own_p) > 0:
            c_xy = xy[own_p].mean(axis=0)
            best_local = int(np.argmin(((xy[own_p] - c_xy) ** 2).sum(axis=1)))
            home_idx[p] = int(own_p[best_local])
        else:
            home_idx[p] = min(p, S - 1)

        if len(own_p) > 0:
            start_clusters.append(own_p)
        else:
            start_clusters.append(np.array([home_idx[p]], dtype=int))

    # Galaxy centroid & max radius
    centroid = xy.mean(axis=0)
    radii = np.sqrt(((xy - centroid) ** 2).sum(axis=1))
    max_radius = max(float(radii.max()), 1e-6)

    # Shortest path matrices (in travel ticks) for hs=1 and hs=2
    paths_hs1 = g.paths(1).astype(np.float64)
    paths_hs2 = g.paths(2).astype(np.float64)
    euclid_ticks = g.travel.astype(np.float64)

    # Travel ticks from each seat's starting cluster [P, S]
    seat_hs1 = np.zeros((P, S), dtype=np.float64)
    seat_hs2 = np.zeros((P, S), dtype=np.float64)
    seat_euclid = np.zeros((P, S), dtype=np.float64)
    for p in range(P):
        cl = start_clusters[p]
        seat_hs1[p] = paths_hs1[cl].min(axis=0)
        seat_hs2[p] = paths_hs2[cl].min(axis=0)
        seat_euclid[p] = euclid_ticks[home_idx[p]]

    # Effective travel distance for Voronoi assignment: hs=2 path ticks where reachable,
    # falling back to large penalty + Euclidean ticks when a star is hs=2-isolated.
    vor_cost = np.where(np.isfinite(seat_hs2), seat_hs2, 1e6 + seat_euclid)
    # Tie-break with tiny Euclidean term from homeStar
    vor_cost_tie = vor_cost + 1e-4 * seat_euclid
    vor_order = np.argsort(vor_cost_tie, axis=0)  # [P, S]
    vor_owner = vor_order[0]  # [S]
    vor_margin_ticks = (
        vor_cost[vor_order[1], np.arange(S)] - vor_cost[vor_order[0], np.arange(S)]
        if P > 1
        else np.full(S, np.inf)
    )

    # Adjacency on hs=2 single-hop graph (fallback to 3-nearest neighbors for isolated stars)
    hs2_hop_ticks = float(g.hyper_range[min(1, len(g.hyper_range) - 1)]) / speed
    adj_hs2 = (euclid_ticks <= hs2_hop_ticks) & (~np.eye(S, dtype=bool))
    for s in range(S):
        if not adj_hs2[s].any() and S > 1:
            nn3 = np.argsort(euclid_ticks[s])[1 : min(4, S)]
            adj_hs2[s, nn3] = True
            adj_hs2[nn3, s] = True

    # Home-to-home distances in cycles (hs=2 graph where connected, else Euclidean)
    home_xy = xy[home_idx]

    feats_per_seat: list[dict[str, float]] = []
    for p in range(P):
        h_s = home_idx[p]
        d1 = seat_hs1[p]
        d2 = seat_hs2[p]

        hs1_comp = int(np.isfinite(d1).sum())
        hs1_r1 = int((unowned0 & (d1 <= 1.0 * cycle)).sum())
        hs1_r2 = int((unowned0 & (d1 <= 2.0 * cycle)).sum())
        hs2_r2 = int((unowned0 & (d2 <= 2.0 * cycle)).sum())
        hs2_unlock = hs2_r2 - hs1_r2

        # Rival home-star distances & angular gaps around `h_s`
        rival_Home_cyc = []
        angles = []
        for q in range(P):
            if q == p:
                continue
            hq = home_idx[q]
            t_pq = paths_hs2[h_s, hq]
            if not np.isfinite(t_pq):
                t_pq = euclid_ticks[h_s, hq]
            rival_Home_cyc.append(float(t_pq) / cycle)
            dx = home_xy[q, 0] - home_xy[p, 0]
            dy = home_xy[q, 1] - home_xy[p, 1]
            if abs(dx) > 1e-9 or abs(dy) > 1e-9:
                angles.append(math.degrees(math.atan2(dy, dx)) % 360.0)

        rival_Home_cyc.sort()
        near1 = rival_Home_cyc[0] if len(rival_Home_cyc) >= 1 else 0.0
        near2 = rival_Home_cyc[1] if len(rival_Home_cyc) >= 2 else near1
        mean3 = float(np.mean(rival_Home_cyc[:3])) if rival_Home_cyc else 0.0

        if len(angles) >= 2:
            angles.sort()
            gaps = [angles[i + 1] - angles[i] for i in range(len(angles) - 1)]
            gaps.append(360.0 - angles[-1] + angles[0])
            max_gap = float(max(gaps))
        elif len(angles) == 1:
            max_gap = 360.0
        else:
            max_gap = 360.0

        # Voronoi cell & border metrics
        v_mask = vor_owner == p
        v_stars = int(v_mask.sum())
        excl_stars = int((v_mask & (vor_margin_ticks >= 0.5 * cycle)).sum())
        v_nat_res = float(nat_res[v_mask].sum())
        v_bin = int(is_binary[v_mask].sum())
        v_def = int(is_def[v_mask].sum())
        v_wh = int(has_wh[v_mask].sum())
        start_nr = float(nat_res[start_clusters[p]].mean())

        nbr_players: set[int] = set()
        border_star_count = 0
        for u in np.flatnonzero(v_mask):
            ext_owners = set(int(vor_owner[w]) for w in np.flatnonzero(adj_hs2[u]) if vor_owner[w] != p)
            if ext_owners:
                border_star_count += 1
                nbr_players.update(ext_owners)

        porosity = border_star_count / max(v_stars, 1)

        feats_per_seat.append(
            {
                "hs1_comp_stars": float(hs1_comp),
                "hs1_reach_1c": float(hs1_r1),
                "hs1_reach_2c": float(hs1_r2),
                "hs2_unlock_2c": float(hs2_unlock),
                "nearest_home_cyc": float(near1),
                "second_home_cyc": float(near2),
                "mean3_home_cyc": float(mean3),
                "radial_norm": float(radii[h_s] / max_radius),
                "max_angle_gap_deg": max_gap,
                "voronoi_degree": float(len(nbr_players)),
                "voronoi_stars": float(v_stars),
                "excl_voronoi_stars": float(excl_stars),
                "voronoi_nat_res": v_nat_res,
                "start_nat_res_mean": start_nr,
                "voronoi_binary": float(v_bin),
                "voronoi_def_stars": float(v_def),
                "voronoi_wormholes": float(v_wh),
                "border_porosity": float(porosity),
            }
        )

    return feats_per_seat


def _logo_spawn_luck_concordance(
    seat_rows: list[dict[str, Any]], feature_keys: tuple[str, ...] = CORE_MODEL_FEATURES
) -> dict[str, Any]:
    """Leave-One-Game-Out L2 ridge model predicting placement_score from within-game
    z-scored Tick-0 features. Uses within-game seat pairs when >=2 cohort seats share
    a game (e.g. Human FFA, BuiltInAI), or across-game seat pairs for 1-seat-per-game
    cohorts (e.g. 1-seat Admiral / Commander evals)."""
    by_game: dict[str, list[int]] = {}
    for idx, r in enumerate(seat_rows):
        by_game.setdefault(r["game_id"], []).append(idx)

    all_games = list(by_game.keys())
    if len(all_games) < 2 or len(seat_rows) < 4:
        return {
            "games_evaluated": len(all_games),
            "pair_scope": "none",
            "pairs_evaluated": 0,
            "c_index": None,
            "r_oos": None,
        }

    X = np.array(
        [[r["z_features"][k] for k in feature_keys] for r in seat_rows],
        dtype=np.float64,
    )
    y = np.array([r["placement_score"] for r in seat_rows], dtype=np.float64)
    preds = np.zeros(len(seat_rows), dtype=np.float64)

    lam = 5.0  # ridge penalty stabilizing small-N cohorts (e.g. 5 human games)
    eye = np.eye(len(feature_keys), dtype=np.float64)

    for gid in all_games:
        test_idx = by_game[gid]
        train_mask = np.ones(len(seat_rows), dtype=bool)
        train_mask[test_idx] = False
        X_tr, y_tr = X[train_mask], y[train_mask]
        y_mean = float(y_tr.mean()) if len(y_tr) else 0.5
        w = np.linalg.solve(X_tr.T @ X_tr + lam * eye, X_tr.T @ (y_tr - y_mean))
        preds[test_idx] = y_mean + X[test_idx] @ w

    def _score_pairs(index_groups: list[list[int]]) -> tuple[float, int]:
        conc = 0.0
        tot = 0
        for idxs in index_groups:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    u, v = idxs[a_i], idxs[b_i]
                    if abs(y[u] - y[v]) < 1e-9:
                        continue
                    tot += 1
                    diff_true = y[u] - y[v]
                    diff_pred = preds[u] - preds[v]
                    if abs(diff_pred) < 1e-12:
                        conc += 0.5
                    elif (diff_true > 0 and diff_pred > 0) or (
                        diff_true < 0 and diff_pred < 0
                    ):
                        conc += 1.0
        return conc, tot

    concordant, total_pairs = _score_pairs(list(by_game.values()))
    pair_scope = "within_game"
    if total_pairs == 0:
        # 1 seat per game (e.g., Admiral or Commander in head-to-head evals):
        # compare out-of-sample spawn-luck predictions across games.
        concordant, total_pairs = _score_pairs([list(range(len(seat_rows)))])
        pair_scope = "across_games"

    r_oos, _, _ = _pearson_r_and_p(preds, y)
    return {
        "games_evaluated": len(all_games),
        "pair_scope": pair_scope,
        "pairs_evaluated": total_pairs,
        "c_index": (concordant / total_pairs) if total_pairs > 0 else None,
        "r_oos": r_oos if total_pairs > 0 else None,
    }


def analyze_cohort_topology(
    label: str,
    role: str,
    files: list[Path],
    game_cache: dict[Path, tuple[bd.Game, dict[int, int], list[dict[str, float]]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract & analyze Tick-0 topology across all seats belonging to `role`."""
    seat_rows: list[dict[str, Any]] = []
    games_included = 0

    for fpath in files:
        rp = fpath.resolve()
        if rp not in game_cache:
            g = bd.Game(fpath)
            pl = compute_final_placements(g)
            topo = extract_game_seat_topology(g)
            game_cache[rp] = (g, pl, topo)
        else:
            g, pl, topo = game_cache[rp]

        eligible, _ = resolve_cohort_seats(g.header, g.P, role)
        if not eligible:
            continue
        games_included += 1

        # Compute within-game z-scores across ALL P seats of the galaxy so relative
        # seat advantage is measured against the whole map regardless of seat role.
        z_map: list[dict[str, float]] = [{} for _ in range(g.P)]
        for fk in FEATURE_KEYS:
            arr = np.array([topo[s][fk] for s in range(g.P)], dtype=np.float64)
            mu = float(arr.mean())
            sd = float(arr.std())
            for s in range(g.P):
                z_map[s][fk] = float((topo[s][fk] - mu) / sd) if sd > 1e-9 else 0.0

        best_in_cohort = min(eligible, key=lambda s: (pl[s], s))
        gid = str(g.header.get("gameId") or fpath.stem)

        for p in sorted(eligible):
            rank = pl[p]
            place_score = (g.P - rank) / max(1, g.P - 1)
            alias = (
                g.header["players"][p].get("alias", f"Seat {p}")
                if p < len(g.header.get("players", []))
                else f"Seat {p}"
            )
            seat_rows.append(
                {
                    "cohort": label,
                    "role": role,
                    "game_id": gid,
                    "game_name": g.header.get("gameName"),
                    "seat": p,
                    "alias": alias,
                    "players": g.P,
                    "stars_total": g.S,
                    "placement": rank,
                    "placement_score": float(place_score),
                    "won": int(rank == 1),
                    "top3": int(rank <= 3),
                    "bottom3": int(rank >= max(1, g.P - 2)),
                    "best_in_cohort": int(p == best_in_cohort),
                    "features": topo[p],
                    "z_features": z_map[p],
                }
            )

    n = len(seat_rows)
    if n == 0:
        return (
            {
                "label": label,
                "role": role,
                "games": 0,
                "seats": 0,
                "win_rate": 0.0,
                "logo_model": {},
                "feature_stats": [],
            },
            [],
        )

    y_score = np.array([r["placement_score"] for r in seat_rows], dtype=np.float64)
    y_won = np.array([r["won"] for r in seat_rows], dtype=np.float64)
    y_top3 = np.array([r["top3"] for r in seat_rows], dtype=np.float64)
    y_best = np.array([r["best_in_cohort"] for r in seat_rows], dtype=np.float64)
    win_mask = y_won > 0.5
    best_mask = y_best > 0.5
    # If cohort has <2 overall winners (e.g. BuiltInAI in Admiral/Commander evals),
    # compare cohort-best seats vs. other cohort seats too.
    ref_mask = win_mask if int(win_mask.sum()) >= 2 else best_mask
    ref_kind = "winner" if int(win_mask.sum()) >= 2 else "cohort_best"

    feature_stats: list[dict[str, Any]] = []
    for fk, short_lbl, fam, desc in FEATURE_SPECS:
        raw_v = np.array([r["features"][fk] for r in seat_rows], dtype=np.float64)
        z_v = np.array([r["z_features"][fk] for r in seat_rows], dtype=np.float64)

        r_z, t_z, p_z = _pearson_r_and_p(z_v, y_score)
        r_raw, _, p_raw = _pearson_r_and_p(raw_v, y_score)

        win_mean = float(raw_v[ref_mask].mean()) if ref_mask.any() else None
        other_mean = float(raw_v[~ref_mask].mean()) if (~ref_mask).any() else None

        # Top-tertile vs Bottom-tertile outcome split on within-game z-score (or raw if ties)
        score_key = z_v if float(np.std(z_v)) > 1e-9 else raw_v
        if float(np.std(score_key)) > 1e-9 and n >= 6:
            order = np.argsort(score_key)
            k_cut = max(2, n // 3)
            bot_idx = order[:k_cut]
            top_idx = order[-k_cut:]
            bot_win = float(y_won[bot_idx].mean())
            top_win = float(y_won[top_idx].mean())
            bot_top3 = float(y_top3[bot_idx].mean())
            top_top3 = float(y_top3[top_idx].mean())
            bot_plc = float(np.mean([seat_rows[i]["placement"] for i in bot_idx]))
            top_plc = float(np.mean([seat_rows[i]["placement"] for i in top_idx]))
        else:
            bot_win = top_win = float(y_won.mean())
            bot_top3 = top_top3 = float(y_top3.mean())
            bot_plc = top_plc = float(np.mean([r["placement"] for r in seat_rows]))

        feature_stats.append(
            {
                "key": fk,
                "short": short_lbl,
                "family": fam,
                "description": desc,
                "mean": float(raw_v.mean()),
                "std": float(raw_v.std()),
                "ref_kind": ref_kind,
                "ref_mean": win_mean,
                "other_mean": other_mean,
                "r_z_place_score": r_z,
                "t_stat": t_z,
                "p_value": p_z,
                "r_raw_place_score": r_raw,
                "p_raw": p_raw,
                "bot_tertile_win_rate": bot_win,
                "top_tertile_win_rate": top_win,
                "bot_tertile_top3_rate": bot_top3,
                "top_tertile_top3_rate": top_top3,
                "bot_tertile_mean_place": bot_plc,
                "top_tertile_mean_place": top_plc,
            }
        )

    logo = _logo_spawn_luck_concordance(seat_rows)

    summary = {
        "label": label,
        "role": role,
        "games": games_included,
        "seats": n,
        "wins": int(y_won.sum()),
        "win_rate": float(y_won.mean()),
        "top3_rate": float(y_top3.mean()),
        "mean_placement": float(np.mean([r["placement"] for r in seat_rows])),
        "logo_spawn_luck_model": logo,
        "feature_stats": feature_stats,
    }
    return summary, seat_rows


def _sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "** "
    if p < 0.05:
        return "*  "
    if p < 0.10:
        return ".  "
    return "   "


def print_topology_report(cohorts: list[dict[str, Any]]) -> None:
    active = [c for c in cohorts if c["seats"] > 0]
    if not active:
        print("No matching seats found across the supplied .sbd paths.")
        return

    banner = "=" * 100
    print(f"\n{banner}")
    print("GALAXY & SPAWN TOPOLOGY VS. VICTORY / PLACEMENT  (Tick-0 Static Geography)")
    print(banner)

    # 1. Headline Spawn-Luck Predictability across Cohorts
    print("\n1. OVERALL TICK-0 MAP DETERMINISM (Leave-One-Game-Out Spawn-Luck Model)")
    print("   (C-index = % of seat pairs whose final rank order is predicted purely from Tick-0 map geometry; 50% = coin flip)")
    print(
        f"  {'Cohort':<12} {'Games':>6} {'Seats':>6} {'Wins':>5} {'MeanPlc':>8} "
        f"{'PairScope':>13} {'OOS Pairs':>10} {'Tick-0 C-Index':>15} {'OOS r(pred,score)':>18}"
    )
    print("  " + "-" * 102)
    for c in active:
        lg = c["logo_spawn_luck_model"]
        scope_str = lg.get("pair_scope") or "n/a"
        ci_str = f"{lg['c_index']*100:6.1f}%" if lg.get("c_index") is not None else "   n/a"
        ro_str = f"{lg['r_oos']:+6.3f}" if lg.get("r_oos") is not None else "   n/a"
        print(
            f"  {c['label']:<12} {c['games']:>6d} {c['seats']:>6d} {c['wins']:>5d} "
            f"{c['mean_placement']:>8.2f} {scope_str:>13} {lg.get('pairs_evaluated', 0):>10d} "
            f"{ci_str:>15} {ro_str:>18}"
        )

    # 2. Per-Cohort Ranked Feature Tables
    for c in active:
        ranked = sorted(
            c["feature_stats"],
            key=lambda s: -abs(s["r_z_place_score"]),
        )
        ref_hdr = "WinMean" if ranked and ranked[0]["ref_kind"] == "winner" else "BestMean"
        print(
            f"\n2. [{c['label']}] TICK-0 TOPOLOGICAL CORRELATES OF PLACEMENT SCORE "
            f"(n={c['seats']} seats across {c['games']} game(s); +r = helps finish higher)"
        )
        print(
            f"  {'Feature':<15} {'Family':<12} {'Mean±SD':>14} {ref_hdr:>9} {'Other':>9} "
            f"{'r(z,score)':>11} {'p-val':>9} {'Bot1/3->Top1/3 Plc (Top3%)':>28}"
        )
        print("  " + "-" * 112)
        for st in ranked:
            msd = f"{st['mean']:6.1f}±{st['std']:4.1f}"
            sig = _sig_stars(st["p_value"])
            ref_s = (
                f"{st['ref_mean']:9.2f}"
                if st["ref_mean"] is not None and math.isfinite(st["ref_mean"])
                else f"{'n/a':>9}"
            )
            oth_s = (
                f"{st['other_mean']:9.2f}"
                if st["other_mean"] is not None and math.isfinite(st["other_mean"])
                else f"{'n/a':>9}"
            )
            tertile_str = (
                f"{st['bot_tertile_mean_place']:4.2f}->{st['top_tertile_mean_place']:4.2f} "
                f"({st['bot_tertile_top3_rate']*100:2.0f}%->{st['top_tertile_top3_rate']*100:2.0f}%)"
            )
            print(
                f"  {st['short']:<15} {st['family']:<12} {msd:>14} "
                f"{ref_s} {oth_s} "
                f"{st['r_z_place_score']:>+8.3f}{sig} {st['p_value']:>9.4f} {tertile_str:>28}"
            )

    # 3. Cross-Cohort Side-by-Side Comparison of r(z_within_game, placement_score)
    if len(active) >= 2:
        print("\n3. CROSS-COHORT COMPARISON: r(within-game z, placement_score)  (* p<.05, ** p<.01, *** p<.001)")
        col_hdr = " ".join(f"{c['label']:>14}" for c in active)
        print(f"  {'Feature':<15} {'Family':<12} {col_hdr}   Description")
        print("  " + "-" * (31 + 15 * len(active) + 42))
        by_key = {
            c["label"]: {s["key"]: s for s in c["feature_stats"]} for c in active
        }
        for fk, short_lbl, fam, desc in FEATURE_SPECS:
            cells = []
            for c in active:
                st = by_key[c["label"]][fk]
                cells.append(f"{st['r_z_place_score']:>+9.3f}{_sig_stars(st['p_value'])}")
            print(f"  {short_lbl:<15} {fam:<12} {' '.join(cells)}   {desc}")


def write_seat_csv(path: Path, all_seat_rows: list[dict[str, Any]]) -> None:
    if not all_seat_rows:
        return
    fieldnames = [
        "cohort",
        "game_id",
        "game_name",
        "seat",
        "alias",
        "placement",
        "placement_score",
        "won",
        "top3",
        "best_in_cohort",
        *FEATURE_KEYS,
        *[f"z_{k}" for k in FEATURE_KEYS],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_seat_rows:
            row = {
                "cohort": r["cohort"],
                "game_id": r["game_id"],
                "game_name": r["game_name"] or "",
                "seat": r["seat"],
                "alias": r["alias"],
                "placement": r["placement"],
                "placement_score": round(r["placement_score"], 4),
                "won": r["won"],
                "top3": r["top3"],
                "best_in_cohort": r["best_in_cohort"],
                **{k: round(r["features"][k], 4) for k in FEATURE_KEYS},
                **{f"z_{k}": round(r["z_features"][k], 4) for k in FEATURE_KEYS},
            }
            writer.writerow(row)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Analyze Tick-0 galaxy & spawn topology vs. victory/defeat across .sbd cohorts."
    )
    p.add_argument("--human", nargs="+", default=None, help="Human .sbd file(s) or directory(ies).")
    p.add_argument("--admiral", nargs="+", default=None, help="Admiral .sbd file(s) or directory(ies).")
    p.add_argument("--commander", nargs="+", default=None, help="Commander .sbd file(s) or directory(ies).")
    p.add_argument("--builtin", nargs="+", default=None, help="Built-in AI .sbd file(s) or directory(ies).")
    p.add_argument(
        "--eval",
        nargs="+",
        default=None,
        help="Tagged head-to-head eval .sbd directory(ies) (populates Admiral + Commander cohorts).",
    )
    p.add_argument(
        "--include-builtin",
        action="store_true",
        help="When --eval is used, also analyze BuiltInAI seats as a separate cohort.",
    )
    p.add_argument("--json", default=None, help="Optional path to write full JSON summary.")
    p.add_argument("--csv", default=None, help="Optional path to write per-seat CSV dataset.")
    return p.parse_args(argv)


def run_topology_study(args: argparse.Namespace) -> list[dict[str, Any]]:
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

    game_cache: dict[Path, tuple[bd.Game, dict[int, int], list[dict[str, float]]]] = {}
    cohort_summaries: list[dict[str, Any]] = []
    all_seat_rows: list[dict[str, Any]] = []

    for lbl, role, fls in cohort_specs:
        summary, seat_rows = analyze_cohort_topology(lbl, role, fls, game_cache)
        cohort_summaries.append(summary)
        all_seat_rows.extend(seat_rows)

    print_topology_report(cohort_summaries)

    if args.json:
        out_json = Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "features": [
                        {"key": k, "short": sh, "family": fam, "description": d}
                        for k, sh, fam, d in FEATURE_SPECS
                    ],
                    "core_model_features": list(CORE_MODEL_FEATURES),
                    "cohorts": cohort_summaries,
                },
                f,
                indent=2,
            )
        print(f"\nWrote JSON topology report to {out_json}")

    if args.csv:
        out_csv = Path(args.csv)
        write_seat_csv(out_csv, all_seat_rows)
        print(f"Wrote per-seat topology CSV ({len(all_seat_rows)} rows) to {out_csv}")

    return cohort_summaries


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_topology_study(args)


if __name__ == "__main__":
    main()
