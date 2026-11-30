#!/usr/bin/env python3
"""Unit tests for server/sim/python/analyze_sbd_topology.py."""

from __future__ import annotations

import csv
import gzip
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import analyze_sbd_topology as ast_mod  # noqa: E402
import belief_data as bd  # noqa: E402

TECHS = [
    "scanning",
    "hyperspace",
    "terraforming",
    "experimentation",
    "weapons",
    "banking",
    "manufacturing",
    "specialists",
]


def _pad8(n: int) -> int:
    return (n + 7) & ~7


def write_topology_sbd(
    path: Path,
    star_defs: list[dict],
    owner_t0: list[int],
    owner_t1: list[int],
    ships_t1: list[int],
    defeated_t1: list[int],
    winner: int,
    header_extra: dict | None = None,
    production_ticks: int = 20,
    carrier_speed: float = 10.0,
    hyperspace_range: list[float] | None = None,
) -> None:
    """Write a minimal 2-tick SBD1 recording with custom 2D star geometry."""
    S = len(star_defs)
    P = len(defeated_t1)
    T = 2
    ticks = np.array([0, 200], dtype="<i4")

    stars = np.zeros((T, S, 7), dtype="<i4")
    stars[0, :, 0] = np.asarray(owner_t0, dtype="<i4")
    stars[0, :, 1] = 10
    stars[1, :, 0] = np.asarray(owner_t1, dtype="<i4")
    stars[1, :, 1] = np.asarray(ships_t1, dtype="<i4")
    stars[1, :, 2] = 5  # economy

    visibility = np.full((T, P, S), 2, dtype="u1")
    carriers = np.zeros((0, 10), dtype="<f4")
    coff = np.zeros((T + 1,), dtype="<i4")

    players = np.zeros((T, P, 5 + len(TECHS)), dtype="<i4")
    players[:, :, 5:] = 1
    players[1, :, 4] = np.asarray(defeated_t1, dtype="<i4")
    progress = np.zeros((T, P, len(TECHS)), dtype="<f4")

    named_arrays = [
        ("ticks", ticks, [T], "i4"),
        ("stars", stars, [T, S, 7], "i4"),
        ("visibility", visibility, [T, P, S], "u1"),
        ("carriers", carriers, [0, 10], "f4"),
        ("carrierOffsets", coff, [T + 1], "i4"),
        ("players", players, [T, P, 5 + len(TECHS)], "i4"),
        ("progress", progress, [T, P, len(TECHS)], "f4"),
    ]

    offset = 0
    arr_meta = []
    payloads = []
    for name, data, shape, dtype_code in named_arrays:
        raw_bytes = data.tobytes(order="C")
        arr_meta.append(
            {"name": name, "dtype": dtype_code, "shape": shape, "offset": offset}
        )
        pad_len = _pad8(len(raw_bytes)) - len(raw_bytes)
        payloads.append(raw_bytes + (b"\x00" * pad_len))
        offset += _pad8(len(raw_bytes))

    hs_range = hyperspace_range or [100.0, 160.0, 220.0, 280.0]
    header = {
        "version": 1,
        "productionTicks": production_ticks,
        "carrierSpeed": carrier_speed,
        "hyperspaceRange": hs_range,
        "scanningRange": [150.0, 200.0, 250.0],
        "players": [{"alias": f"Seat_{i}"} for i in range(P)],
        "technologies": TECHS,
        "researchable": TECHS,
        "stars": star_defs,
        "starFields": [
            "owner",
            "ships",
            "economy",
            "industry",
            "science",
            "specialist",
            "warpGate",
        ],
        "carrierFields": [
            "id",
            "owner",
            "x",
            "y",
            "ships",
            "source",
            "destination",
            "specialist",
            "visible",
            "shipsVisible",
        ],
        "playerFields": [
            "credits",
            "creditsSpecialists",
            "researchingNow",
            "researchingNext",
            "defeated",
            *[f"level.{t}" for t in TECHS],
        ],
        "winner": winner,
        **(header_extra or {}),
        "arrays": arr_meta,
    }

    h_bytes = json.dumps(header).encode("utf-8")
    h_pad = b"\x00" * (_pad8(len(h_bytes)) - len(h_bytes))
    blob = (
        b"SBD1"
        + struct.pack("<I", len(h_bytes))
        + h_bytes
        + h_pad
        + b"".join(payloads)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(blob)


def _make_star(
    x: float,
    y: float,
    home: int = -1,
    nr: int = 25,
    binary: bool = False,
    asteroid: bool = False,
    nebula: bool = False,
    wormhole: bool = False,
) -> dict:
    return {
        "x": float(x),
        "y": float(y),
        "homeStar": int(home),
        "naturalResources": {"economy": nr, "industry": nr, "science": nr},
        "isNebula": nebula,
        "isPulsar": False,
        "isBlackHole": False,
        "isAsteroidField": asteroid,
        "isBinaryStar": binary,
        "hasWormHole": wormhole,
    }


class AnalyzeSbdTopologyTest(unittest.TestCase):
    def test_student_t_two_sided_p_accuracy(self):
        """Verify Simpson Student-t p-values against standard critical values."""
        self.assertEqual(ast_mod._student_t_two_sided_p(0.0, 10), 1.0)
        self.assertEqual(ast_mod._student_t_two_sided_p(2.0, 0), 1.0)
        # Standard two-sided alpha=0.05 critical values:
        # df=2: t=4.30265 -> p=0.05
        self.assertAlmostEqual(ast_mod._student_t_two_sided_p(4.30265, 2), 0.05, places=3)
        # df=10: t=2.22814 -> p=0.05
        self.assertAlmostEqual(ast_mod._student_t_two_sided_p(2.22814, 10), 0.05, places=4)
        # df=20: t=2.08596 -> p=0.05
        self.assertAlmostEqual(ast_mod._student_t_two_sided_p(2.08596, 20), 0.05, places=4)
        # df=30: t=3.64596 -> p=0.001
        self.assertAlmostEqual(ast_mod._student_t_two_sided_p(3.64596, 30), 0.001, places=4)
        # Symmetry: negative t gives identical two-sided p
        self.assertAlmostEqual(
            ast_mod._student_t_two_sided_p(-2.22814, 10),
            ast_mod._student_t_two_sided_p(2.22814, 10),
            places=8,
        )

    def test_extract_game_seat_topology_exact_geometry(self):
        """Verify hs=1 island tax, hs=2 unlock, neighbor proximity, radial rim,
        angular gap, and Voronoi special-star counts on an exact 4-seat galaxy."""
        # carrierSpeed=10, cycle=20 -> 1 cycle = 200 distance units.
        # hs=1 range = 100 (10 ticks), hs=2 range = 160 (16 ticks).
        #
        # Seat 0 (Far West Rim, rich connected cluster):
        #   Home at (-300, 0), plus 3 unowned stars within hs=1 hop (80 units apart):
        #   (-220, 0) [binary], (-300, 80) [asteroid], (-380, 0) [nebula].
        # Seat 1 (Far East Rim, hs=1 ISOLATED island):
        #   Home at (+300, 0) [wormhole], nearest unowned stars at (+160, 0) and (+300, 140)
        #   which are 140 units away -> unreachable at hs=1 (<=100), unlocked at hs=2 (<=160)!
        # Seats 2 & 3 (Central Knife-Fight pair):
        #   Seat 2 Home at (0, -30), Seat 3 Home at (0, +30) -> only 60 units (6 ticks = 0.30 cycles) apart!
        stars = [
            _make_star(-300, 0, home=0, nr=50),
            _make_star(-220, 0, nr=45, binary=True),
            _make_star(-300, 80, nr=40, asteroid=True),
            _make_star(-380, 0, nr=40, nebula=True),
            _make_star(300, 0, home=1, nr=20, wormhole=True),
            _make_star(160, 0, nr=20),
            _make_star(300, 140, nr=20),
            _make_star(0, -30, home=2, nr=15),
            _make_star(0, 30, home=3, nr=15),
            _make_star(-80, 0, nr=15),
        ]
        owner_t0 = [0, -1, -1, -1, 1, -1, -1, 2, 3, -1]
        owner_t1 = [0, 0, 0, 0, 1, 1, 1, 2, 3, 0]
        ships_t1 = [50, 20, 20, 20, 30, 10, 10, 5, 0, 10]
        defeated_t1 = [0, 0, 0, 1]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "geom.sbd"
            write_topology_sbd(
                p,
                star_defs=stars,
                owner_t0=owner_t0,
                owner_t1=owner_t1,
                ships_t1=ships_t1,
                defeated_t1=defeated_t1,
                winner=0,
                hyperspace_range=[100.0, 160.0, 220.0],
            )
            g = bd.Game(p)
            topo = ast_mod.extract_game_seat_topology(g)

            self.assertEqual(len(topo), 4)
            s0, s1, s2, s3 = topo

            # Seat 0: connected to (-220,0), (-300,80), (-380,0) at hs=1 (all 80 <= 100 -> 8 ticks <= 20 ticks)
            self.assertGreaterEqual(s0["hs1_comp_stars"], 4.0)
            self.assertEqual(s0["hs1_reach_1c"], 3.0)
            self.assertEqual(s0["start_nat_res_mean"], 50.0)
            self.assertEqual(s0["voronoi_binary"], 1.0)
            self.assertEqual(s0["voronoi_def_stars"], 2.0)  # 1 asteroid + 1 nebula

            # Seat 1: isolated at hs=1 (nearest stars 140 > 100), unlocked at hs=2 (140 <= 160)!
            self.assertEqual(s1["hs1_comp_stars"], 1.0)
            self.assertEqual(s1["hs1_reach_1c"], 0.0)
            self.assertEqual(s1["hs1_reach_2c"], 0.0)
            self.assertEqual(s1["hs2_unlock_2c"], 2.0)
            self.assertEqual(s1["voronoi_wormholes"], 1.0)

            # Seats 2 & 3: central knife-fight (60 units = 6 ticks = 0.30 cycles apart)
            self.assertAlmostEqual(s2["nearest_home_cyc"], 0.30, places=4)
            self.assertAlmostEqual(s3["nearest_home_cyc"], 0.30, places=4)
            self.assertGreater(s0["nearest_home_cyc"], s2["nearest_home_cyc"] * 4.0)
            self.assertGreater(s0["radial_norm"], s2["radial_norm"] * 3.0)

            # Seat 0 is on the far-west rim so all rivals lie roughly eastward -> huge open backyard (>300 deg)
            self.assertGreater(s0["max_angle_gap_deg"], 300.0)

    def test_multi_game_correlations_logo_c_index_and_cli_outputs(self):
        """Across 5 synthetic games where rich connected rim spawns consistently
        place higher than isolated/cramped spawns, verify positive z-correlations,
        LOGO C-index > 0.80, and JSON/CSV CLI outputs (including --eval + --include-builtin)."""
        with tempfile.TemporaryDirectory() as tmp:
            human_dir = Path(tmp) / "human_sbd"
            eval_dir = Path(tmp) / "eval_sbd"

            # Create 5 human 4-player games, permuting which seat index gets the advantaged topology
            for g_idx in range(5):
                perm = [(i + g_idx) % 4 for i in range(4)]
                # Role 0 = rich connected rim (wins: rank 1)
                # Role 1 = moderate connected rim (rank 2)
                # Role 2 = cramped center (rank 3)
                # Role 3 = hs=1 isolated dead-end (rank 4)
                seat_of_role = {r: perm[r] for r in range(4)}

                stars = [
                    # Role 0 cluster (West rim, 4 reachable unowned stars, high nat res)
                    _make_star(-320, 0, home=seat_of_role[0], nr=55),
                    _make_star(-240, 20, nr=50, binary=True),
                    _make_star(-240, -20, nr=45),
                    _make_star(-380, 40, nr=45),
                    _make_star(-380, -40, nr=45),
                    # Role 1 cluster (North rim, 2 reachable unowned stars, medium nat res)
                    _make_star(0, 300, home=seat_of_role[1], nr=35),
                    _make_star(60, 280, nr=35),
                    _make_star(-60, 280, nr=35),
                    # Role 2 cluster (Center, 1 reachable star, cramped near Role 3)
                    _make_star(20, -10, home=seat_of_role[2], nr=20),
                    _make_star(20, -80, nr=20),
                    # Role 3 cluster (Near center + hs=1 isolated)
                    _make_star(70, 10, home=seat_of_role[3], nr=10),
                ]
                owner_t0 = [-1] * len(stars)
                owner_t0[0] = seat_of_role[0]
                owner_t0[5] = seat_of_role[1]
                owner_t0[8] = seat_of_role[2]
                owner_t0[10] = seat_of_role[3]

                owner_t1 = [
                    seat_of_role[0],
                    seat_of_role[0],
                    seat_of_role[0],
                    seat_of_role[0],
                    seat_of_role[0],
                    seat_of_role[1],
                    seat_of_role[1],
                    seat_of_role[1],
                    seat_of_role[2],
                    seat_of_role[2],
                    seat_of_role[3],
                ]
                ships_t1 = [80, 30, 30, 30, 30, 50, 20, 20, 25, 10, 5]
                defeated_t1 = [0, 0, 0, 0]
                defeated_t1[seat_of_role[3]] = 1

                write_topology_sbd(
                    human_dir / f"g_human_{g_idx}.sbd",
                    star_defs=stars,
                    owner_t0=owner_t0,
                    owner_t1=owner_t1,
                    ships_t1=ships_t1,
                    defeated_t1=defeated_t1,
                    winner=seat_of_role[0],
                    header_extra={"gameId": f"h_{g_idx}", "gameName": f"Human {g_idx}"},
                    hyperspace_range=[100.0, 160.0, 220.0],
                )

                # Also write 4 tagged eval games alternating Admiral between Role 0 (wins) and Role 2 (3rd),
                # while BuiltInAI never wins overall (Roles 1 & 3 or Roles 0-not-used)
                if g_idx < 4:
                    adm_seat = seat_of_role[0] if g_idx % 2 == 0 else seat_of_role[2]
                    cmd_seat = seat_of_role[2] if g_idx % 2 == 0 else seat_of_role[0]
                    write_topology_sbd(
                        eval_dir / f"g_eval_{g_idx}.sbd",
                        star_defs=stars,
                        owner_t0=owner_t0,
                        owner_t1=owner_t1,
                        ships_t1=ships_t1,
                        defeated_t1=defeated_t1,
                        winner=seat_of_role[0],
                        header_extra={
                            "gameId": f"e_{g_idx}",
                            "admiralSeats": [adm_seat],
                            "commanderSeats": [cmd_seat],
                        },
                        hyperspace_range=[100.0, 160.0, 220.0],
                    )

            out_json = Path(tmp) / "topo.json"
            out_csv = Path(tmp) / "topo.csv"
            summaries = ast_mod.run_topology_study(
                ast_mod.parse_args(
                    [
                        "--human",
                        str(human_dir),
                        "--eval",
                        str(eval_dir),
                        "--include-builtin",
                        "--json",
                        str(out_json),
                        "--csv",
                        str(out_csv),
                    ]
                )
            )

            by_lbl = {c["label"]: c for c in summaries}
            self.assertIn("Human", by_lbl)
            self.assertIn("Admiral", by_lbl)
            self.assertIn("Commander", by_lbl)
            self.assertIn("BuiltInAI", by_lbl)

            hum = by_lbl["Human"]
            self.assertEqual(hum["games"], 5)
            self.assertEqual(hum["seats"], 20)
            self.assertEqual(hum["wins"], 5)

            f_map = {s["key"]: s for s in hum["feature_stats"]}
            # Rich/connected features should strongly positively correlate with placement_score
            self.assertGreater(f_map["hs1_reach_1c"]["r_z_place_score"], 0.80)
            self.assertLess(f_map["hs1_reach_1c"]["p_value"], 0.001)
            self.assertGreater(f_map["start_nat_res_mean"]["r_z_place_score"], 0.85)
            self.assertGreater(f_map["voronoi_stars"]["r_z_place_score"], 0.70)
            self.assertGreater(
                f_map["hs1_reach_1c"]["top_tertile_top3_rate"],
                f_map["hs1_reach_1c"]["bot_tertile_top3_rate"],
            )

            # Leave-One-Game-Out Spawn-Luck model (within_game pairs for multi-seat Human)
            logo = hum["logo_spawn_luck_model"]
            self.assertEqual(logo["pair_scope"], "within_game")
            self.assertEqual(logo["games_evaluated"], 5)
            self.assertEqual(logo["pairs_evaluated"], 30)  # 5 games * C(4, 2)
            self.assertGreater(logo["c_index"], 0.85)
            self.assertGreater(logo["r_oos"], 0.75)

            # Single-seat-per-game Admiral eval cohort uses across_games LOGO pairs cleanly
            adm_logo = by_lbl["Admiral"]["logo_spawn_luck_model"]
            self.assertEqual(adm_logo["pair_scope"], "across_games")
            self.assertEqual(adm_logo["pairs_evaluated"], 4)  # 2 wins vs 2 losses = 4 non-tied pairs
            self.assertEqual(adm_logo["c_index"], 1.0)

            # BuiltInAI has 0 overall wins -> uses cohort_best reference cleanly
            bi = by_lbl["BuiltInAI"]
            self.assertEqual(bi["wins"], 0)
            self.assertEqual(bi["seats"], 8)
            self.assertEqual(bi["feature_stats"][0]["ref_kind"], "cohort_best")

            # Check strict RFC-8259 JSON (rejecting NaN/Infinity) & CSV artifacts
            self.assertTrue(out_json.exists())
            payload = json.loads(
                out_json.read_text(encoding="utf-8"),
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-JSON constant: {c}")),
            )
            self.assertEqual(len(payload["features"]), len(ast_mod.FEATURE_SPECS))

            self.assertTrue(out_csv.exists())
            with open(out_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            # 20 human + 4 admiral + 4 commander + 8 builtin = 36 seat rows
            self.assertEqual(len(rows), 36)
            self.assertIn("z_hs1_reach_2c", rows[0])


if __name__ == "__main__":
    unittest.main()
