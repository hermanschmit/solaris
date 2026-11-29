#!/usr/bin/env python3
"""Unit tests for server/sim/python/compare_sbd_profiles.py."""

from __future__ import annotations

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

import compare_sbd_profiles as csp  # noqa: E402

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


def write_synthetic_sbd(
    path: Path,
    header_extra: dict,
    ticks: np.ndarray,
    stars: np.ndarray,
    visibility: np.ndarray,
    carriers_per_tick: list[np.ndarray],
    players: np.ndarray,
    progress: np.ndarray,
    nat_resources: list[int] | None = None,
) -> None:
    """Write a valid SBD1 gzipped recording matching BeliefRecorder.save()."""
    T, S, _ = stars.shape
    P = players.shape[1]
    nat_resources = nat_resources or [30 + 5 * i for i in range(S)]

    coff = [0]
    flat_carriers = []
    for c_arr in carriers_per_tick:
        c_f4 = np.asarray(c_arr, dtype="<f4").reshape(-1, 10)
        flat_carriers.append(c_f4)
        coff.append(coff[-1] + len(c_f4))
    carriers_concat = (
        np.concatenate(flat_carriers, axis=0)
        if coff[-1] > 0
        else np.zeros((0, 10), dtype="<f4")
    )

    named_arrays = [
        ("ticks", np.asarray(ticks, dtype="<i4"), [T], "i4"),
        ("stars", np.asarray(stars, dtype="<i4"), [T, S, 7], "i4"),
        ("visibility", np.asarray(visibility, dtype="u1"), [T, P, S], "u1"),
        ("carriers", carriers_concat, [coff[-1], 10], "f4"),
        ("carrierOffsets", np.asarray(coff, dtype="<i4"), [T + 1], "i4"),
        ("players", np.asarray(players, dtype="<i4"), [T, P, 5 + len(TECHS)], "i4"),
        ("progress", np.asarray(progress, dtype="<f4"), [T, P, len(TECHS)], "f4"),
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

    header = {
        "version": 1,
        "productionTicks": 20,
        "carrierSpeed": 10,
        "hyperspaceRange": [float(40 + 15 * i) for i in range(30)],
        "scanningRange": [float(60 + 20 * i) for i in range(30)],
        "players": [{"alias": f"P{i}"} for i in range(P)],
        "technologies": TECHS,
        "researchable": TECHS,
        "stars": [
            {
                "x": float(i * 10),
                "y": 0.0,
                "homeStar": i if i < P else -1,
                "naturalResources": {
                    "economy": nat_resources[i],
                    "industry": nat_resources[i],
                    "science": nat_resources[i],
                },
                "isNebula": False,
                "isPulsar": False,
                "isBlackHole": False,
                "isAsteroidField": False,
                "isBinaryStar": False,
                "hasWormHole": False,
            }
            for i in range(S)
        ],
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
        "winner": 0,
        **header_extra,
        "arrays": arr_meta,
    }

    h_bytes = json.dumps(header).encode("utf-8")
    h_pad = b"\x00" * (_pad8(len(h_bytes)) - len(h_bytes))
    blob = b"SBD1" + struct.pack("<I", len(h_bytes)) + h_bytes + h_pad + b"".join(payloads)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(blob)


class CompareSbdProfilesTest(unittest.TestCase):
    def test_human_trade_timing_and_specialist_attribution(self):
        """Verify organic vs experimentation vs traded tech, human intra-cycle
        upgrade timing, and Cryo Chamber auto-General exclusion."""
        T, P, S = 26, 3, 4
        ticks = np.arange(1, T + 1, dtype=np.int32)  # ticks 1..26
        stars = np.zeros((T, S, 7), dtype=np.int32)
        stars[:, :, 0] = -1  # owner
        stars[:, :, 5] = -1  # specialist

        # Seat 0 owns stars 0 & 1 throughout; Seat 1 owns star 2; Seat 2 (AI) owns star 3
        stars[:, 0, 0] = 0
        stars[:, 1, 0] = 0
        stars[:, 2, 0] = 1
        stars[:, 3, 0] = 2

        stars[:, 0, 1] = 50  # ships
        stars[:, 0, 2] = 5   # economy
        stars[:, 0, 3] = 5   # industry
        stars[:, 0, 4] = 10  # science (10 pts/tick)
        stars[:, 1, 1] = 30
        stars[:, 1, 2] = 4
        stars[:, 1, 3] = 4
        stars[:, 1, 4] = 5   # total science = 15/tick

        # Human pre-payout Economy bulk-buy while clock is at tick 19 -> lands at snapshot tick 20 (idx 19)
        t20_idx = 19  # ticks[19] == 20
        stars[t20_idx:, 0, 2] = 8  # +3 Economy (late pre-payout!)

        # Human post-payout Industry upgrade while clock is at tick 20 -> lands at snapshot tick 21 (idx 20)
        t21_idx = 20  # ticks[20] == 21
        stars[t21_idx:, 1, 3] = 6  # +2 Industry (early post-payout!)

        # Hire Research Station (star spec 11) on star 0 at tick 5 (idx 4) and Cryo Chamber (15) on star 1 at tick 8 (idx 7)
        stars[4:, 0, 5] = 11
        stars[7:, 1, 5] = 15

        vis = np.ones((T, P, S), dtype=np.uint8)
        players = np.zeros((T, P, 5 + len(TECHS)), dtype=np.int32)
        progress = np.zeros((T, P, len(TECHS)), dtype=np.float32)

        terra_idx = TECHS.index("terraforming")
        weap_idx = TECHS.index("weapons")
        bank_idx = TECHS.index("banking")

        # Initial levels = 1 across all techs for all players
        players[:, :, 5:] = 1
        players[:, 0, 0] = 250  # credits
        players[:, 0, 1] = 6    # spec tokens
        players[:, 0, 2] = terra_idx  # researchingNow = terraforming

        # 1) Organic research completion on terraforming at tick 10 (idx 9):
        #    progress was 80 at idx 8, +eff_sci >= 100 -> level 1->2 at idx 9!
        progress[8, 0, terra_idx] = 80.0
        players[9:, 0, 5 + terra_idx] = 2
        progress[9, 0, terra_idx] = 5.0

        # 2) Diplomatic tech trade on weapons (1 -> 3) off-cycle at tick 14 (idx 13), progress stays 0:
        players[13:, 0, 5 + weap_idx] = 3
        progress[13, 0, weap_idx] = 0.0

        # 3) Experimentation proc on banking (1 -> 2) at production tick 20 (idx 19) with leftover progress > 0:
        progress[18, 0, bank_idx] = 60.0
        players[t20_idx:, 0, 5 + bank_idx] = 2
        progress[t20_idx, 0, bank_idx] = 10.0

        # Carriers:
        # Carrier 0 exists from tick 1 on star 0 (no spec), hires Colonel (id=3) at tick 12 (idx 11).
        # Carrier 1 spawns newly at tick 15 (idx 14) on star 1 (which has Cryo Chamber=15) with General (id=4).
        carriers_per_tick = []
        for idx in range(T):
            rows = []
            c0_spec = 3.0 if idx >= 11 else -1.0
            rows.append([0.0, 0.0, 0.0, 0.0, 25.0, 0.0, -1.0, c0_spec, 7.0, 7.0])
            if idx >= 14:
                rows.append([1.0, 0.0, 10.0, 0.0, 20.0, 1.0, -1.0, 4.0, 7.0, 7.0])
            carriers_per_tick.append(np.array(rows, dtype=np.float32))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            human_sbd = tmp_path / "human" / "g_human1.sbd"
            write_synthetic_sbd(
                human_sbd,
                header_extra={
                    "source": "live_finished_game",
                    "gameId": "6ab8d93a73b543000565d5e3",
                    "gameName": "Test Human Game",
                    "isAIControlled": [False, False, True],
                    "winner": 0,
                },
                ticks=ticks,
                stars=stars,
                visibility=vis,
                carriers_per_tick=carriers_per_tick,
                players=players,
                progress=progress,
                nat_resources=[40, 20, 30, 25],
            )

            # Also write a tagged head-to-head eval SBD where seat 1 (Admiral) wins and seat 2 is Commander
            eval_sbd = tmp_path / "eval" / "g900000.sbd"
            eval_stars = stars.copy()
            eval_stars[:, 0, 0] = 1
            eval_stars[:, 1, 0] = 1
            eval_stars[:, 2, 0] = 2
            eval_stars[:, 3, 0] = 0
            write_synthetic_sbd(
                eval_sbd,
                header_extra={
                    "generator": "admiral_eval",
                    "admiralSeats": [1],
                    "commanderSeats": [2],
                    "winner": 1,
                },
                ticks=ticks,
                stars=eval_stars,
                visibility=vis,
                carriers_per_tick=carriers_per_tick,
                players=players,
                progress=progress,
            )

            json_out = tmp_path / "report.json"
            csv_out = tmp_path / "report.csv"
            args = csp.parse_args(
                [
                    "--human",
                    str(human_sbd.parent),
                    "--eval",
                    str(eval_sbd.parent),
                    "--focus",
                    "both",
                    "--cycles",
                    "1",
                    "--json",
                    str(json_out),
                    "--csv",
                    str(csv_out),
                ]
            )
            reports = csp.run_comparison(args)

            # Find Human winner report
            human_win = next(
                r for r in reports if r["label"] == "Human" and r["focus"] == "winner"
            )
            self.assertEqual(human_win["seats_profiled"], 1)
            self.assertAlmostEqual(human_win["tech_gain_totals_per_seat"]["organic"], 1.0)
            self.assertAlmostEqual(
                human_win["tech_gain_totals_per_seat"]["experimentation"], 1.0
            )
            self.assertAlmostEqual(human_win["tech_gain_totals_per_seat"]["traded"], 2.0)
            self.assertAlmostEqual(
                human_win["tech_gains_per_seat"]["traded"]["weapons"], 2.0
            )

            # Verify human pre-payout Economy upgrade at snapshot tick 20 is classified as 'late'
            self.assertAlmostEqual(
                human_win["upgrade_timing"]["economy"]["late_share"], 1.0
            )
            # Verify human post-payout Industry upgrade at snapshot tick 21 is classified as 'early'
            self.assertAlmostEqual(
                human_win["upgrade_timing"]["industry"]["early_share"], 1.0
            )
            self.assertAlmostEqual(human_win["upgrade_star_nat_res"]["economy"], 40.0)
            self.assertAlmostEqual(human_win["upgrade_star_nat_res"]["industry"], 20.0)

            # Verify specialist hires: 2 star hires (Research Station + Cryo Chamber),
            # 1 manual carrier hire (Colonel), and 1 Cryo Chamber auto-General excluded!
            sp = human_win["specialists"]
            self.assertAlmostEqual(sp["star_hires_per_seat"], 2.0)
            self.assertAlmostEqual(sp["carrier_hires_per_seat"], 1.0)
            self.assertAlmostEqual(sp["cryo_auto_generals_per_seat"], 1.0)
            self.assertEqual(sp["top_carrier"][0]["name"], "Colonel")

            # Verify Admiral winner & Commander all-seat resolution from --eval
            adm_win = next(
                r for r in reports if r["label"] == "Admiral" and r["focus"] == "winner"
            )
            cmd_win = next(
                r for r in reports if r["label"] == "Commander" and r["focus"] == "winner"
            )
            cmd_all = next(
                r for r in reports if r["label"] == "Commander" and r["focus"] == "all"
            )
            self.assertEqual(adm_win["seats_profiled"], 1)
            self.assertEqual(cmd_win["seats_profiled"], 0)  # seat 2 placed 2nd
            self.assertEqual(cmd_all["seats_profiled"], 1)

            # Verify JSON and CSV artifacts exist and parse cleanly
            self.assertTrue(json_out.exists())
            self.assertTrue(csv_out.exists())
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(parsed["cycles"], [1])

    def test_legacy_commander_agents_header_resolution(self):
        header = {"version": 1, "settings": "standard", "seed": 42, "agents": [1, 4]}
        seats, is_tagged = csp.resolve_cohort_seats(header, 10, "commander")
        self.assertEqual(seats, [1, 4])
        self.assertTrue(is_tagged)
        bi_seats, bi_tagged = csp.resolve_cohort_seats(header, 10, "builtin")
        self.assertEqual(bi_seats, [0, 2, 3, 5, 6, 7, 8, 9])
        self.assertTrue(bi_tagged)

    def test_spectated_non_participated_human_game(self):
        """Non-participated Solaris Time Machine exports omit credits,
        creditsSpecialists, researchingNow (-1), and progress (0) on all seats.
        Verify science-conservation budget attributes organic research vs trades."""
        T, P, S = 15, 2, 2
        ticks = np.arange(1, T + 1, dtype=np.int32)
        stars = np.zeros((T, S, 7), dtype=np.int32)
        stars[:, :, 5] = -1
        stars[:, 0, 0] = 0
        stars[:, 1, 0] = 1
        stars[:, 0, 1] = 40
        stars[:, 0, 2] = 5
        stars[:, 0, 3] = 5
        stars[:, 0, 4] = 10  # 10 science/tick -> 100 pts by tick 11 (10 steps)

        vis = np.ones((T, P, S), dtype=np.uint8)
        players = np.zeros((T, P, 5 + len(TECHS)), dtype=np.int32)
        progress = np.zeros((T, P, len(TECHS)), dtype=np.float32)
        players[:, :, 2] = -1  # researchingNow masked
        players[:, :, 3] = -1  # researchingNext masked
        players[:, :, 5:] = 1

        terra_idx = TECHS.index("terraforming")
        weap_idx = TECHS.index("weapons")

        # Tick 11 (idx 10, after 10 steps * 10 sci = 100 sci): terraforming 1 -> 2 (organic!)
        players[10:, 0, 5 + terra_idx] = 2
        # Tick 13 (idx 12, only 20 sci accumulated since tick 11): weapons 1 -> 3 (traded +2!)
        players[12:, 0, 5 + weap_idx] = 3

        carriers_per_tick = [np.zeros((0, 10), dtype=np.float32) for _ in range(T)]

        with tempfile.TemporaryDirectory() as tmp:
            sbd_path = Path(tmp) / "g_spectated.sbd"
            write_synthetic_sbd(
                sbd_path,
                header_extra={
                    "source": "live_finished_game",
                    "isAIControlled": [False, False],
                    "hasPrivatePlayerData": [False, False],
                    "winner": 0,
                },
                ticks=ticks,
                stars=stars,
                visibility=vis,
                carriers_per_tick=carriers_per_tick,
                players=players,
                progress=progress,
            )
            args = csp.parse_args(["--human", str(sbd_path), "--cycles", "1"])
            reports = csp.run_comparison(args)
            rep = reports[0]
            self.assertEqual(rep["seats_profiled"], 1)
            self.assertAlmostEqual(rep["tech_gain_totals_per_seat"]["organic"], 1.0)
            self.assertAlmostEqual(rep["tech_gain_totals_per_seat"]["traded"], 2.0)
            self.assertAlmostEqual(
                rep["research_share_by_phase"]["early"]["terraforming"], 1.0
            )
            self.assertIsNone(rep["cycle_summary"]["final"]["credits"])
            self.assertIsNone(rep["cycle_summary"]["final"]["spec_tokens"])


if __name__ == "__main__":
    unittest.main()
