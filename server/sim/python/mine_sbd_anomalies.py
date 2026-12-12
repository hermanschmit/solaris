#!/usr/bin/env python3
"""Mine .sbd (SBD1) Solaris game replays for tactical anomalies and upsets.

Scans one or more .sbd files or directories and ranks recurring tactical blunders
and brilliant defensive/offensive upsets by frequency and ship/star impact, so
you can prioritize which synthetic scenarios to add to `tacticalScenarios.ts`
and which fixes to implement in `TacticalExecutor`.

Examples (from repo root or server/):
    # Scan a folder of Admiral eval replays (focusing on Admiral seats):
    python3 server/sim/python/mine_sbd_anomalies.py data/eval_sbd --seats admiral

    # Scan human replays for both blunders and brilliant defensive upsets:
    python3 server/sim/python/mine_sbd_anomalies.py data/human_sbd --seats all --top 25

    # Export local 8-star neighborhood snapshots for the top 15 anomalies:
    python3 server/sim/python/mine_sbd_anomalies.py data/eval_sbd --export-dir /tmp/anomalies
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import belief_data as bd  # noqa: E402
from compare_sbd_profiles import collect_sbd_files  # noqa: E402

# Carrier specialists that penalize your own weapons in star combat:
# 1=Admiral (-1), 5=Smuggler (-1), 6=Explorer (-3), 11=Raider (-2), 13=Pirate (-2 vs star), 15=Marauder (-1)
NEGATIVE_WEAPONS_CARRIER_SPECS = {
    1: ("Admiral", -1),
    5: ("Smuggler", -1),
    6: ("Explorer", -3),
    11: ("Raider", -2),
    13: ("Pirate", -2),
    15: ("Marauder", -1),
}

# Star specialists with elevated defensive power:
# 4=Orbital Cannon (+1 def bonus), 7=War Machine (+5 wep), 8=Scrambler (hides ships)
STAR_SPEC_ORBITAL_CANNON = 4
STAR_SPEC_WAR_MACHINE = 7
STAR_SPEC_SCRAMBLER = 8

FAST_CARRIER_SPECS = {
    1: "Admiral",
    5: "Smuggler",
    6: "Explorer",
    11: "Raider",
    12: "Coward",
}


@dataclass
class Anomaly:
    kind: str
    file: str
    tick: int
    tick_index: int
    seat: int
    star_index: int
    star_name: str
    impact: float
    summary: str
    tags: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def _select_seats(g: bd.Game, mode: str) -> set[int]:
    if mode == "all":
        return set(range(g.P))
    rec_info = g.header.get("recordInfo") or {}
    if mode == "admiral":
        seats = rec_info.get("admiralSeats")
        if seats:
            return {int(s) for s in seats}
        return set(range(g.P))
    if mode == "commander":
        seats = rec_info.get("commanderSeats")
        if seats:
            return {int(s) for s in seats}
        return set(range(g.P))
    raise ValueError(f"Unsupported seat mode: {mode}")


def _star_name(g: bd.Game, s: int) -> str:
    if 0 <= s < len(g.header["stars"]):
        return str(g.header["stars"][s].get("name") or f"Star#{s}")
    return f"Star#{s}"


def _carrier_rows_by_id(g: bd.Game, t: int) -> dict[int, np.ndarray]:
    rows = g.carriers_at(t)
    if len(rows) == 0:
        return {}
    id_col = g.cf["id"]
    return {int(r[id_col]): r for r in rows}


def _orbiting_carriers_at_star(
    g: bd.Game, rows: np.ndarray, star_idx: int, owner: int | None = None
) -> list[np.ndarray]:
    if len(rows) == 0:
        return []
    sx, sy = float(g.xy[star_idx, 0]), float(g.xy[star_idx, 1])
    x_col, y_col = g.cf["x"], g.cf["y"]
    o_col, d_col = g.cf["owner"], g.cf["destination"]
    out = []
    for r in rows:
        if owner is not None and int(r[o_col]) != owner:
            continue
        # Orbiting if destination < 0 and located at star coordinates
        if int(r[d_col]) < 0:
            if math.hypot(float(r[x_col]) - sx, float(r[y_col]) - sy) <= 1.0:
                out.append(r)
    return out


def _tokens_at(g: bd.Game, t: int, seat: int) -> float:
    col = g.pf.get("creditsSpecialists")
    if col is None:
        return 0.0
    return float(g.players[t, seat, col])


def _weapons_at(g: bd.Game, t: int, seat: int) -> int:
    if "weapons" in g.techs:
        idx = g.techs.index("weapons")
        return int(g.levels[t, seat, idx])
    return 1


def extract_neighborhood_snapshot(
    g: bd.Game,
    tick_index: int,
    center_star: int,
    max_stars: int = 8,
) -> dict[str, Any]:
    """Extract a minimal local-neighborhood snapshot around `center_star` at `tick_index`
    suitable for turning a real replay anomaly into a synthetic TacticalScenario."""
    t = max(0, min(g.T - 1, tick_index))
    dists = g.travel[center_star]
    nearest = np.argsort(dists)[: min(max_stars, g.S)]
    keep = set(int(i) for i in nearest)

    stars_out = []
    for s in nearest:
        si = int(s)
        meta = g.header["stars"][si]
        stars_out.append(
            {
                "index": si,
                "name": _star_name(g, si),
                "x": round(float(g.xy[si, 0]), 2),
                "y": round(float(g.xy[si, 1]), 2),
                "owner": int(g.owner[t, si]),
                "ships": int(g.ships[t, si]),
                "infrastructure": {
                    "economy": int(g.infra[t, si, 0]),
                    "industry": int(g.infra[t, si, 1]),
                    "science": int(g.infra[t, si, 2]),
                },
                "specialistId": int(g.specialist[t, si])
                if int(g.specialist[t, si]) >= 0
                else None,
                "warpGate": bool(g.warp[t, si] > 0),
                "isNebula": bool(meta.get("isNebula", False)),
                "isAsteroidField": bool(meta.get("isAsteroidField", False)),
                "homeStar": bool(meta.get("homeStar", False)),
            }
        )

    carriers_out = []
    rows = g.carriers_at(t)
    cf = g.cf
    for r in rows:
        src = int(r[cf["source"]])
        dst = int(r[cf["destination"]])
        if src in keep or dst in keep:
            carriers_out.append(
                {
                    "id": int(r[cf["id"]]),
                    "owner": int(r[cf["owner"]]),
                    "ships": int(r[cf["ships"]]),
                    "x": round(float(r[cf["x"]]), 2),
                    "y": round(float(r[cf["y"]]), 2),
                    "source": src if src >= 0 else None,
                    "destination": dst if dst >= 0 else None,
                    "specialistId": int(r[cf["specialist"]])
                    if int(r[cf["specialist"]]) >= 0
                    else None,
                }
            )

    players_out = {}
    for s_info in stars_out:
        o = s_info["owner"]
        if o >= 0 and o not in players_out:
            players_out[o] = {
                "seat": o,
                "weapons": _weapons_at(g, t, o),
                "hyperspace": int(g.hyperspace(g.levels[t], o)),
                "creditsSpecialists": round(_tokens_at(g, t, o), 1),
            }

    return {
        "file": Path(g.path).name,
        "tick": int(g.ticks[t]),
        "carrierSpeed": float(g.speed),
        "centerStar": center_star,
        "players": list(players_out.values()),
        "stars": stars_out,
        "carriers": carriers_out,
    }


def mine_game(
    g: bd.Game,
    seat_mode: str = "all",
    min_ships: int = 15,
    min_infra: int = 6,
) -> list[Anomaly]:
    """Scan a single loaded SBD1 Game for tactical anomalies and defensive upsets."""
    anomalies: list[Anomaly] = []
    seats = _select_seats(g, seat_mode)
    fname = Path(g.path).name
    cf = g.cf
    speed = float(g.speed)

    # Pre-index carrier dicts per tick for O(1) carrier tracking across ticks.
    by_id_per_tick = [_carrier_rows_by_id(g, t) for t in range(g.T)]

    # Track per-(seat, star) recent failed-arrival ticks to flag desynced multi-wave strikes.
    recent_failed_arrivals: dict[tuple[int, int], list[int]] = defaultdict(list)

    for t in range(1, g.T):
        tick_num = int(g.ticks[t])
        prev_rows = g.carriers_at(t - 1)
        curr_rows = g.carriers_at(t)
        prev_map = by_id_per_tick[t - 1]
        curr_map = by_id_per_tick[t]

        # Track attacking ships that disappeared at each star on tick t (for upset detection).
        disappeared_attackers_at: dict[int, list[tuple[int, int, int]]] = defaultdict(list)

        # --------------------------------------------------------------------
        # A. Carrier-anchored detectors: failed assaults & mid-flight c2c wipes
        # --------------------------------------------------------------------
        for cid, pr in prev_map.items():
            owner = int(pr[cf["owner"]])
            ships_prev = int(pr[cf["ships"]])
            dst = int(pr[cf["destination"]])
            src = int(pr[cf["source"]])
            spec = int(pr[cf["specialist"]])

            if dst < 0 or ships_prev < min_ships:
                continue

            px, py = float(pr[cf["x"]]), float(pr[cf["y"]])
            dx, dy = float(g.xy[dst, 0]), float(g.xy[dst, 1])
            dist_to_dst = math.hypot(dx - px, dy - py)

            cr = curr_map.get(cid)
            ships_curr = int(cr[cf["ships"]]) if cr is not None else 0
            ships_lost = ships_prev - ships_curr

            if ships_lost < min_ships:
                continue

            # Determine max step distance (accounting for warp gates & fast specialists).
            warp_pair = (
                src >= 0
                and g.warp[t - 1, src] > 0
                and g.warp[t - 1, dst] > 0
            )
            spec_mult = 2.0 if spec in (5, 11, 12) else 1.5 if spec in (1, 6, 13, 15) else 1.0
            max_step = speed * (3.0 if warp_pair else 1.0) * spec_mult * 1.05

            # 1) Mid-flight carrier-to-carrier wipe: died or lost >=50% ships far from destination.
            if dist_to_dst > max_step and ships_lost >= max(min_ships, ships_prev * 0.5):
                if owner in seats:
                    anomalies.append(
                        Anomaly(
                            kind="midflight_c2c_wipe",
                            file=fname,
                            tick=tick_num,
                            tick_index=t,
                            seat=owner,
                            star_index=dst,
                            star_name=_star_name(g, dst),
                            impact=float(ships_lost),
                            summary=(
                                f"Seat {owner} lost {ships_lost}/{ships_prev} ships mid-flight "
                                f"heading {_star_name(g, src)} -> {_star_name(g, dst)} "
                                f"({dist_to_dst:.0f}u from dest)"
                            ),
                            tags=["c2c"],
                            details={
                                "carrierId": cid,
                                "shipsBefore": ships_prev,
                                "shipsAfter": ships_curr,
                                "source": src,
                                "destination": dst,
                                "distToDest": round(dist_to_dst, 1),
                            },
                        )
                    )
                continue

            # 2) Arrival at enemy star that FAILED to capture it.
            star_owner_after = int(g.owner[t, dst])
            if dist_to_dst <= max_step and star_owner_after != owner and star_owner_after >= 0:
                disappeared_attackers_at[dst].append((owner, ships_lost, spec))

                if owner not in seats:
                    continue

                # Check if defender reinforced `dst` in the 4 ticks leading up to impact.
                t_look = max(0, t - 4)
                ships_earlier = int(g.ships[t_look, dst])
                ships_before = int(g.ships[t - 1, dst])
                # Account for modest natural production (~2 ships/tick max for normal ind).
                est_prod = max(2, int((g.infra[t - 1, dst, 1] * 0.25 + 0.5) * (t - 1 - t_look)))
                reinforced = (
                    int(g.owner[t_look, dst]) == star_owner_after
                    and ships_before - ships_earlier >= max(10, est_prod + 6)
                )

                tags: list[str] = []
                meta = g.header["stars"][dst]
                star_spec = int(g.specialist[t - 1, dst])
                if meta.get("isNebula") or star_spec == STAR_SPEC_SCRAMBLER:
                    tags.append("nebula_or_scrambler")
                if (
                    meta.get("isAsteroidField")
                    or meta.get("homeStar")
                    or star_spec in (STAR_SPEC_ORBITAL_CANNON, STAR_SPEC_WAR_MACHINE)
                ):
                    tags.append("elevated_defender_bonus")

                prev_fails = recent_failed_arrivals[(owner, dst)]
                if any(0 < tick_num - pt <= 3 for pt in prev_fails):
                    tags.append("desynced_multi_wave")
                prev_fails.append(tick_num)

                if reinforced:
                    kind = "failed_assault_into_reinforcements"
                    tags.append("defender_reinforced")
                    summary = (
                        f"Seat {owner} lost {ships_lost} ships attacking {_star_name(g, dst)} "
                        f"(defender reinforced {ships_earlier}->{ships_before} ships before impact)"
                    )
                else:
                    kind = "failed_assault_undersized"
                    tag_str = f" [{', '.join(tags)}]" if tags else ""
                    summary = (
                        f"Seat {owner} lost {ships_lost} ships attacking {_star_name(g, dst)} "
                        f"(defended by {ships_before} ships){tag_str}"
                    )

                anomalies.append(
                    Anomaly(
                        kind=kind,
                        file=fname,
                        tick=tick_num,
                        tick_index=t,
                        seat=owner,
                        star_index=dst,
                        star_name=_star_name(g, dst),
                        impact=float(ships_lost),
                        summary=summary,
                        tags=tags,
                        details={
                            "carrierId": cid,
                            "shipsLost": ships_lost,
                            "defenderShipsEarlier": ships_earlier,
                            "defenderShipsBefore": ships_before,
                            "defenderShipsAfter": int(g.ships[t, dst]),
                            "defenderSeat": star_owner_after,
                        },
                    )
                )

        # --------------------------------------------------------------------
        # B. Star-loss detectors: debuff carrier, gifted gate, 0-ship walk-in,
        #    un-evacuated garrison, missed save
        # --------------------------------------------------------------------
        for s in range(g.S):
            prev_owner = int(g.owner[t - 1, s])
            curr_owner = int(g.owner[t, s])

            # Case B1: Seat `prev_owner` LOST star `s` on tick `t`.
            if prev_owner >= 0 and curr_owner != prev_owner and prev_owner in seats:
                prev_ships = int(g.ships[t - 1, s])
                eco_ind = int(g.infra[t - 1, s, 0]) + int(g.infra[t - 1, s, 1])
                had_gate = bool(g.warp[t - 1, s] > 0)
                still_has_gate = bool(g.warp[t, s] > 0)
                orb_carriers = _orbiting_carriers_at_star(g, prev_rows, s, owner=prev_owner)
                orb_ships = sum(int(r[cf["ships"]]) for r in orb_carriers)
                total_def_ships = prev_ships + orb_ships

                # 3) Negative-weapons friendly carrier left in orbit during star loss.
                debuff_specs = [
                    NEGATIVE_WEAPONS_CARRIER_SPECS[int(r[cf["specialist"]])]
                    for r in orb_carriers
                    if int(r[cf["specialist"]]) in NEGATIVE_WEAPONS_CARRIER_SPECS
                ]
                if debuff_specs:
                    worst_name, worst_pen = min(debuff_specs, key=lambda x: x[1])
                    anomalies.append(
                        Anomaly(
                            kind="debuff_carrier_in_orbit_loss",
                            file=fname,
                            tick=tick_num,
                            tick_index=t,
                            seat=prev_owner,
                            star_index=s,
                            star_name=_star_name(g, s),
                            impact=float(max(total_def_ships, eco_ind * 3)),
                            summary=(
                                f"Seat {prev_owner} lost {_star_name(g, s)} ({total_def_ships} def ships, "
                                f"{eco_ind} E+I) with {worst_name} ({worst_pen} wep) still in orbit"
                            ),
                            tags=["debuff_carrier"],
                            details={
                                "specialist": worst_name,
                                "penalty": worst_pen,
                                "defShips": total_def_ships,
                                "ecoInd": eco_ind,
                            },
                        )
                    )

                # 4) Gifted intact Warp Gate on doomed star loss.
                if had_gate and still_has_gate:
                    anomalies.append(
                        Anomaly(
                            kind="gifted_warp_gate_on_loss",
                            file=fname,
                            tick=tick_num,
                            tick_index=t,
                            seat=prev_owner,
                            star_index=s,
                            star_name=_star_name(g, s),
                            impact=float(20 + eco_ind * 2),
                            summary=(
                                f"Seat {prev_owner} lost {_star_name(g, s)} ({eco_ind} E+I) "
                                f"with an intact Warp Gate handed to seat {curr_owner}"
                            ),
                            tags=["warp_gate"],
                            details={"ecoInd": eco_ind, "newOwner": curr_owner},
                        )
                    )

                # 5) Zero-ship walk-in loss on non-trivial star.
                if total_def_ships == 0 and (eco_ind >= 3 or had_gate):
                    anomalies.append(
                        Anomaly(
                            kind="zero_ship_walkin_loss",
                            file=fname,
                            tick=tick_num,
                            tick_index=t,
                            seat=prev_owner,
                            star_index=s,
                            star_name=_star_name(g, s),
                            impact=float(eco_ind * 2 + (15 if had_gate else 0)),
                            summary=(
                                f"Seat {prev_owner} lost {_star_name(g, s)} ({eco_ind} E+I"
                                f"{', WG' if had_gate else ''}) with 0 defending ships (0-casualty walk-in)"
                            ),
                            tags=["zero_ship_walkin"],
                            details={"ecoInd": eco_ind, "hadGate": had_gate},
                        )
                    )

                # 6) Un-evacuated doomed garrison (lost >= min_ships while overwhelmed, with safe neighbor).
                curr_ships_after = int(g.ships[t, s])
                # Include victorious enemy carriers now orbiting `s`.
                enemy_orb = _orbiting_carriers_at_star(g, curr_rows, s, owner=curr_owner)
                enemy_surv = curr_ships_after + sum(int(r[cf["ships"]]) for r in enemy_orb)
                hs_lvl = int(g.hyperspace(g.levels[t - 1], prev_owner))
                hs_ticks = float(g.hyper_range[int(np.clip(hs_lvl, 1, len(g.hyper_range))) - 1]) / speed
                safe_neighbors = [
                    u
                    for u in range(g.S)
                    if u != s
                    and int(g.owner[t - 1, u]) == prev_owner
                    and int(g.owner[t, u]) == prev_owner
                    and float(g.travel[s, u]) <= hs_ticks
                ]
                if total_def_ships >= min_ships and enemy_surv >= total_def_ships and safe_neighbors:
                    anomalies.append(
                        Anomaly(
                            kind="un_evacuated_doomed_garrison",
                            file=fname,
                            tick=tick_num,
                            tick_index=t,
                            seat=prev_owner,
                            star_index=s,
                            star_name=_star_name(g, s),
                            impact=float(total_def_ships),
                            summary=(
                                f"Seat {prev_owner} lost {total_def_ships} un-evacuated ships on doomed "
                                f"{_star_name(g, s)} (attacker survived with {enemy_surv} ships; "
                                f"{len(safe_neighbors)} safe neighbor(s) in range)"
                            ),
                            tags=["missed_evacuation"],
                            details={
                                "lostShips": total_def_ships,
                                "attackerSurvivors": enemy_surv,
                                "safeNeighbors": len(safe_neighbors),
                            },
                        )
                    )

                # 7) Missed defensive save on valuable star (unspent tokens or idle neighbor reserves).
                if eco_ind >= min_infra or had_gate:
                    tokens = _tokens_at(g, t - 1, prev_owner)
                    idle_nearby = sum(
                        int(g.ships[t - 1, u])
                        for u in safe_neighbors
                        if float(g.travel[s, u]) <= 2.5
                    )
                    if tokens >= 2.0 or idle_nearby >= min_ships:
                        reasons = []
                        if tokens >= 2.0:
                            reasons.append(f"{int(tokens)} unspent spec tokens")
                        if idle_nearby >= min_ships:
                            reasons.append(f"{idle_nearby} idle ships within 2.5 ticks")
                        anomalies.append(
                            Anomaly(
                                kind="missed_defensive_save",
                                file=fname,
                                tick=tick_num,
                                tick_index=t,
                                seat=prev_owner,
                                star_index=s,
                                star_name=_star_name(g, s),
                                impact=float(eco_ind * 3 + (20 if had_gate else 0)),
                                summary=(
                                    f"Seat {prev_owner} lost valuable {_star_name(g, s)} "
                                    f"({eco_ind} E+I{', WG' if had_gate else ''}) with "
                                    + " and ".join(reasons)
                                ),
                                tags=["missed_save"],
                                details={
                                    "ecoInd": eco_ind,
                                    "hadGate": had_gate,
                                    "unspentTokens": tokens,
                                    "idleNearbyShips": idle_nearby,
                                },
                            )
                        )

            # Case B2: Brilliant defensive upset (Seat `curr_owner` HELD star `s` against >= min_ships attack!).
            if (
                prev_owner >= 0
                and curr_owner == prev_owner
                and curr_owner in seats
                and s in disappeared_attackers_at
            ):
                total_att_lost = sum(sh for _, sh, _ in disappeared_attackers_at[s])
                if total_att_lost >= min_ships:
                    t_pre = max(0, t - 3)
                    upset_tags: list[str] = []

                    # Did defender hire a new star specialist or build a new Warp Gate in [t-3, t]?
                    if int(g.specialist[t_pre, s]) < 0 and int(g.specialist[t, s]) >= 0:
                        upset_tags.append(f"hired_star_spec_{int(g.specialist[t, s])}")
                    if g.warp[t_pre, s] == 0 and g.warp[t, s] > 0:
                        upset_tags.append("emergency_warp_gate")

                    # Did an orbiting defender carrier gain a new combat specialist in [t-3, t]?
                    orb_now = _orbiting_carriers_at_star(g, curr_rows, s, owner=curr_owner)
                    for r in orb_now:
                        cid = int(r[cf["id"]])
                        sp_now = int(r[cf["specialist"]])
                        if sp_now >= 0:
                            pr_old = by_id_per_tick[t_pre].get(cid)
                            if pr_old is None or int(pr_old[cf["specialist"]]) != sp_now:
                                upset_tags.append(f"hired_carrier_spec_{sp_now}")
                                break

                    # Did a fast debuff specialist (Explorer/Smuggler) arrive at t-1 and depart by t?
                    orb_prev = _orbiting_carriers_at_star(g, prev_rows, s, owner=curr_owner)
                    for r in orb_prev:
                        cid = int(r[cf["id"]])
                        sp_prev = int(r[cf["specialist"]])
                        if sp_prev in FAST_CARRIER_SPECS:
                            cr_now = curr_map.get(cid)
                            # Departed (destination >= 0) or scuttled (gone) before combat!
                            if cr_now is None or int(cr_now[cf["destination"]]) >= 0:
                                upset_tags.append(
                                    f"drop_and_escape_{FAST_CARRIER_SPECS[sp_prev].lower()}"
                                )
                                break

                    if upset_tags:
                        anomalies.append(
                            Anomaly(
                                kind="defensive_upset_play",
                                file=fname,
                                tick=tick_num,
                                tick_index=t,
                                seat=curr_owner,
                                star_index=s,
                                star_name=_star_name(g, s),
                                impact=float(total_att_lost),
                                summary=(
                                    f"Seat {curr_owner} repelled {total_att_lost}-ship attack on "
                                    f"{_star_name(g, s)} via {', '.join(upset_tags)}"
                                ),
                                tags=upset_tags,
                                details={
                                    "attackerShipsRepelled": total_att_lost,
                                    "upsetTags": upset_tags,
                                    "defShipsAfter": int(g.ships[t, s]),
                                },
                            )
                        )

    return anomalies


def summarize_anomalies(anomalies: list[Anomaly], n_games: int) -> dict[str, Any]:
    by_kind: dict[str, list[Anomaly]] = defaultdict(list)
    for a in anomalies:
        by_kind[a.kind].append(a)

    rows = []
    for kind, items in by_kind.items():
        games_hit = len({a.file for a in items})
        total_impact = sum(a.impact for a in items)
        rows.append(
            {
                "kind": kind,
                "count": len(items),
                "games": games_hit,
                "gamesPct": round(100.0 * games_hit / max(1, n_games), 1),
                "totalImpact": round(total_impact, 1),
                "avgImpact": round(total_impact / max(1, len(items)), 1),
            }
        )
    rows.sort(key=lambda r: (-r["totalImpact"], -r["count"]))
    return {
        "gamesScanned": n_games,
        "totalAnomalies": len(anomalies),
        "byKind": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine .sbd (SBD1) replays for tactical anomalies and defensive upsets."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="One or more .sbd files or directories containing .sbd files.",
    )
    parser.add_argument(
        "--seats",
        choices=["all", "admiral", "commander"],
        default="all",
        help="Which seats to analyze (default: all).",
    )
    parser.add_argument(
        "--min-ships",
        type=int,
        default=15,
        help="Minimum ships lost/involved to report a combat anomaly (default: 15).",
    )
    parser.add_argument(
        "--min-infra",
        type=int,
        default=6,
        help="Minimum E+I on a lost star for missed_defensive_save (default: 6).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Number of highest-impact anomalies to print in detail (default: 20).",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional path to write full JSON summary + anomalies.",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Optional directory to export local 8-star neighborhood snapshots (at tick T-3) for the top anomalies.",
    )
    args = parser.parse_args(argv)

    files = collect_sbd_files(args.paths)
    if not files:
        print("No .sbd files found.", file=sys.stderr)
        return 1

    all_anomalies: list[Anomaly] = []
    games_by_name: dict[str, bd.Game] = {}
    for fp in files:
        g = bd.Game(fp)
        found = mine_game(
            g,
            seat_mode=args.seats,
            min_ships=args.min_ships,
            min_infra=args.min_infra,
        )
        all_anomalies.extend(found)
        if args.export_dir and found:
            games_by_name[fp.name] = g

    summary = summarize_anomalies(all_anomalies, len(files))
    ranked = sorted(all_anomalies, key=lambda a: -a.impact)

    print(
        f"\n=== SBD1 Tactical Anomaly Report ({len(files)} games, seats={args.seats}) ===\n"
    )
    if not summary["byKind"]:
        print("No anomalies detected above thresholds.\n")
    else:
        print(
            f"{'Anomaly Kind':<36} | {'Count':>5} | {'Games':>10} | {'TotalImp':>8} | {'AvgImp':>6}"
        )
        print("-" * 78)
        for row in summary["byKind"]:
            g_str = f"{row['games']}/{len(files)} ({row['gamesPct']:.0f}%)"
            print(
                f"{row['kind']:<36} | {row['count']:>5} | {g_str:>10} | "
                f"{row['totalImpact']:>8.1f} | {row['avgImpact']:>6.1f}"
            )

        print(f"\n--- Top {min(args.top, len(ranked))} Highest-Impact Events ---\n")
        for idx, a in enumerate(ranked[: args.top], 1):
            print(
                f"{idx:>2}. [{a.kind}] {a.file} t={a.tick} (imp={a.impact:.0f}) — {a.summary}"
            )
        print()

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": summary,
            "anomalies": [asdict(a) for a in ranked],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report to {out_path}")

    if args.export_dir:
        exp_dir = Path(args.export_dir)
        exp_dir.mkdir(parents=True, exist_ok=True)
        for idx, a in enumerate(ranked[: args.top], 1):
            g = games_by_name.get(a.file)
            if g is None:
                continue
            snap = extract_neighborhood_snapshot(
                g, max(0, a.tick_index - 3), a.star_index, max_stars=8
            )
            snap["anomaly"] = asdict(a)
            snap_file = exp_dir / f"{idx:02d}_{a.kind}_{Path(a.file).stem}_t{a.tick}.json"
            snap_file.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        print(f"Exported top {min(args.top, len(ranked))} snapshots to {exp_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
