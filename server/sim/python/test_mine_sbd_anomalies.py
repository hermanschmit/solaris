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

import belief_data as bd  # noqa: E402
import mine_sbd_anomalies as msa  # noqa: E402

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


def write_test_sbd(
    path: Path,
    *,
    ticks: np.ndarray,
    stars: np.ndarray,
    carriers_per_tick: list[np.ndarray],
    players: np.ndarray,
    star_coords: list[tuple[float, float]] | None = None,
    star_meta_overrides: dict[int, dict] | None = None,
    record_info: dict | None = None,
) -> None:
    T, S, _ = stars.shape
    P = players.shape[1]
    visibility = np.ones((T, P, S), dtype=np.uint8)
    progress = np.zeros((T, P, len(TECHS)), dtype=np.float32)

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
        ("visibility", visibility, [T, P, S], "u1"),
        ("carriers", carriers_concat, [coff[-1], 10], "f4"),
        ("carrierOffsets", np.asarray(coff, dtype="<i4"), [T + 1], "i4"),
        ("players", np.asarray(players, dtype="<i4"), [T, P, 5 + len(TECHS)], "i4"),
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

    coords = star_coords or [(float(i * 15), 0.0) for i in range(S)]
    star_headers = []
    for i in range(S):
        entry = {
            "name": f"Star{i}",
            "x": float(coords[i][0]),
            "y": float(coords[i][1]),
            "homeStar": False,
            "naturalResources": {"economy": 25, "industry": 25, "science": 25},
            "isNebula": False,
            "isPulsar": False,
            "isBlackHole": False,
            "isAsteroidField": False,
            "isBinaryStar": False,
            "hasWormHole": False,
        }
        if star_meta_overrides and i in star_meta_overrides:
            entry.update(star_meta_overrides[i])
        star_headers.append(entry)

    header = {
        "version": 1,
        "productionTicks": 20,
        "carrierSpeed": 15,
        "hyperspaceRange": [float(125 + 50 * i) for i in range(15)],
        "scanningRange": [float(100 + 50 * i) for i in range(15)],
        "players": [{"alias": f"P{i}"} for i in range(P)],
        "technologies": TECHS,
        "researchable": TECHS,
        "stars": star_headers,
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
        "recordInfo": record_info or {"admiralSeats": [0]},
        "arrays": arr_meta,
    }

    h_bytes = json.dumps(header).encode("utf-8")
    h_pad = b"\x00" * (_pad8(len(h_bytes)) - len(h_bytes))
    blob = (
        b"SBD1" + struct.pack("<I", len(h_bytes)) + h_bytes + h_pad + b"".join(payloads)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(blob)


def _blank_state(T: int, P: int, S: int):
    ticks = np.arange(1, T + 1, dtype=np.int32)
    stars = np.zeros((T, S, 7), dtype=np.int32)
    stars[:, :, 0] = -1  # owner
    stars[:, :, 5] = -1  # specialist
    players = np.zeros((T, P, 5 + len(TECHS)), dtype=np.int32)
    players[:, :, 5:] = 4  # tech levels = 4
    carriers = [np.zeros((0, 10), dtype=np.float32) for _ in range(T)]
    return ticks, stars, carriers, players


class MineSbdAnomaliesTest(unittest.TestCase):
    def test_failed_assault_into_reinforcements_and_midflight_c2c(self):
        T, P, S = 6, 2, 3
        ticks, stars, carriers, players = _blank_state(T, P, S)
        coords = [(0.0, 0.0), (60.0, 0.0), (120.0, 0.0)]

        # Star 0 owned by P0, Star 1 owned by P1 (reinforced from 10 -> 50 at t=2), Star 2 owned by P1
        stars[:, 0, 0] = 0
        stars[:, 1, 0] = 1
        stars[:, 2, 0] = 1
        stars[:2, 1, 1] = 10
        stars[2:, 1, 1] = 50  # reinforced before impact!

        # Carrier 101 (P0, 35 ships) flies Star 0 -> Star 1, arrives at t=4 and dies
        carriers[3] = np.array(
            [
                [101, 0, 50.0, 0.0, 35, 0, 1, -1, 3, 3],
                # Carrier 102 (P0, 25 ships) mid-flight 50u from Star 2, wiped at t=4!
                [102, 0, 70.0, 0.0, 25, 0, 2, -1, 3, 3],
            ],
            dtype=np.float32,
        )
        # At t=4 both 101 and 102 are gone, Star 1 still owned by P1

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g1.sbd"
            write_test_sbd(
                p,
                ticks=ticks,
                stars=stars,
                carriers_per_tick=carriers,
                players=players,
                star_coords=coords,
            )
            g = bd.Game(p)
            anomalies = msa.mine_game(g, seat_mode="admiral", min_ships=15)
            kinds = {a.kind for a in anomalies}
            self.assertIn("failed_assault_into_reinforcements", kinds)
            self.assertIn("midflight_c2c_wipe", kinds)

    def test_star_loss_detectors_debuff_gate_walkin_evac_and_missed_save(self):
        T, P, S = 4, 2, 3
        ticks, stars, carriers, players = _blank_state(T, P, S)
        coords = [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0)]

        # Star 0 (P0): valuable (4 eco, 4 ind), Warp Gate, 20 ships + orbiting Explorer (-3 wep), lost at t=2
        stars[:2, 0, 0] = 0
        stars[2:, 0, 0] = 1
        stars[:2, 0, 1] = 20
        stars[2:, 0, 1] = 40  # attacker overwhelmed with 40 survivors
        stars[:, 0, 2] = 4
        stars[:, 0, 3] = 4
        stars[:, 0, 6] = 1  # intact Warp Gate handed over

        # Star 1 (P0 safe neighbor): 25 idle ships, 1.33 ticks away
        stars[:, 1, 0] = 0
        stars[:, 1, 1] = 25

        # Star 2 (P0): 0 ships, 4 eco, lost at t=2 (0-ship walk-in)
        stars[:2, 2, 0] = 0
        stars[2:, 2, 0] = 1
        stars[:2, 2, 1] = 0
        stars[:, 2, 2] = 4

        players[:, 0, 1] = 3  # 3 unspent specialist tokens

        # Orbiting Explorer (spec=6) at Star 0 at t=1
        carriers[1] = np.array(
            [[201, 0, 0.0, 0.0, 1, 0, -1, 6, 3, 3]], dtype=np.float32
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g2.sbd"
            write_test_sbd(
                p,
                ticks=ticks,
                stars=stars,
                carriers_per_tick=carriers,
                players=players,
                star_coords=coords,
            )
            g = bd.Game(p)
            anomalies = msa.mine_game(g, seat_mode="admiral", min_ships=15)
            kinds = {a.kind for a in anomalies}
            self.assertIn("debuff_carrier_in_orbit_loss", kinds)
            self.assertIn("gifted_warp_gate_on_loss", kinds)
            self.assertIn("zero_ship_walkin_loss", kinds)
            self.assertIn("un_evacuated_doomed_garrison", kinds)
            self.assertIn("missed_defensive_save", kinds)

    def test_defensive_upset_explorer_drop_and_escape_and_cli_export(self):
        T, P, S = 5, 2, 3
        ticks, stars, carriers, players = _blank_state(T, P, S)
        coords = [(0.0, 0.0), (20.0, 0.0), (-30.0, 0.0)]

        # Star 0 owned by P0 throughout; repels 35-ship attack at t=3
        stars[:, 0, 0] = 0
        stars[:, 0, 1] = 45
        stars[:, 1, 0] = 0
        stars[:, 2, 0] = 1

        # At t=2: Explorer (id=301, spec=6) is orbiting Star 0; Enemy attacker (id=302, 35 ships) is 10u away
        carriers[2] = np.array(
            [
                [301, 0, 0.0, 0.0, 1, 0, -1, 6, 3, 3],
                [302, 1, -10.0, 0.0, 35, 2, 0, -1, 3, 3],
            ],
            dtype=np.float32,
        )
        # At t=3: Explorer departed to Star 1 (dest=1), Enemy attacker 302 died at Star 0!
        carriers[3] = np.array(
            [[301, 0, 15.0, 0.0, 1, 0, 1, 6, 3, 3]], dtype=np.float32
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g3.sbd"
            json_out = Path(tmp) / "report.json"
            exp_dir = Path(tmp) / "snaps"
            write_test_sbd(
                p,
                ticks=ticks,
                stars=stars,
                carriers_per_tick=carriers,
                players=players,
                star_coords=coords,
            )
            rc = msa.main(
                [
                    str(p),
                    "--seats",
                    "all",
                    "--json",
                    str(json_out),
                    "--export-dir",
                    str(exp_dir),
                ]
            )
            self.assertEqual(rc, 0)
            report = json.loads(json_out.read_text(encoding="utf-8"))
            kinds = {a["kind"] for a in report["anomalies"]}
            self.assertIn("defensive_upset_play", kinds)
            upsets = [
                a for a in report["anomalies"] if a["kind"] == "defensive_upset_play"
            ]
            self.assertIn("drop_and_escape_explorer", upsets[0]["tags"])
            snaps = list(exp_dir.glob("*.json"))
            self.assertGreaterEqual(len(snaps), 1)
            snap = json.loads(snaps[0].read_text(encoding="utf-8"))
            self.assertEqual(len(snap["stars"]), 3)


if __name__ == "__main__":
    unittest.main()
