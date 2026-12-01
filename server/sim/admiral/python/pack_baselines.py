#!/usr/bin/env python3
"""Organize historical/baseline Admiral & Commander checkpoints into `data/baselines/`
with a `MANIFEST.json` and optional `.tar.gz` archive for cloud transfer (`scp`).

Run from `server/`:
    python3 sim/admiral/python/pack_baselines.py --tar
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_SOURCES = [
    (
        "runA_ema490.pt",
        "data/admiral3/ema_490.pt",
        "Canonical static baseline (Run A): 2.31 vs built-in AI, +0.89 vs Commander, fast Science + Warp Gates.",
    ),
    (
        "runB_ema700.pt",
        "data/admiral_runB/ema_700.pt",
        "Run B cross-lineage champion: strong survival/podiums (+0.15 PlAdv vs Run A), passive closing.",
    ),
    (
        "distill_ABBB_A.pt",
        "data/admiral_ABBB_A.pt",
        "Single-backbone distillation of A-B-B-B-A hybrid (+0.09 +/- 0.12 PlAdv vs Run A).",
    ),
    (
        "distill_BAAA_AB.pt",
        "data/admiral_BAAA_AB.pt",
        "Single-backbone distillation of B-A-A-A-AB hybrid (48.8% team win, +0.05 +/- 0.11 vs Run A).",
    ),
    (
        "runC_ema200.pt",
        "data/admiral_runC/ema_200.pt",
        "Run C PPO fine-tune on PR #70-#72: beats 2-backbone A-B-B-B-A (+0.13 +/- 0.10), loses to Run A (-0.18 +/- 0.10).",
    ),
    (
        "commander_ema1117.pt",
        "data/league1/ema_1117.pt",
        "Commander league champion opponent for cross-architecture benchmarking.",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack Admiral & Commander baseline checkpoints into data/baselines/."
    )
    parser.add_argument(
        "--out-dir",
        default="data/baselines",
        help="Destination directory for organized baseline checkpoints (default: data/baselines).",
    )
    parser.add_argument(
        "--tar",
        action="store_true",
        help="Also create data/admiral_baselines.tar.gz ready for scp.",
    )
    parser.add_argument(
        "--tar-path",
        default="data/admiral_baselines.tar.gz",
        help="Output path for --tar archive (default: data/admiral_baselines.tar.gz).",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Additional NAME=PATH pairs to include (can be repeated).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = list(DEFAULT_SOURCES)
    for spec in args.extra:
        if "=" not in spec:
            raise ValueError(f"--extra must be NAME=PATH, got: {spec}")
        name, src = spec.split("=", 1)
        entries.append((name.strip(), src.strip(), "Extra user-specified checkpoint."))

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "recommended_static_baseline": "runA_ema490.pt",
        "checkpoints": [],
        "missing": [],
    }

    for dest_name, src_str, note in entries:
        src = Path(src_str)
        if not src.exists():
            print(f"[SKIP] Missing: {src_str}")
            manifest["missing"].append({"name": dest_name, "source": src_str})
            continue
        dst = out_dir / dest_name
        shutil.copy2(src, dst)
        size_mb = round(dst.stat().st_size / (1024 * 1024), 2)
        digest = sha256_file(dst)
        print(f"[OK]   {src_str} -> {dst} ({size_mb} MB)")
        manifest["checkpoints"].append(
            {
                "name": dest_name,
                "source": src_str,
                "size_mb": size_mb,
                "sha256": digest,
                "note": note,
            }
        )

    manifest_path = out_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[OK]   Wrote {manifest_path} ({len(manifest['checkpoints'])} checkpoints)")

    if args.tar:
        tar_path = Path(args.tar_path)
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(out_dir, arcname=out_dir.name)
        tar_mb = round(tar_path.stat().st_size / (1024 * 1024), 2)
        print(f"[OK]   Created {tar_path} ({tar_mb} MB)")
        print(f"       Unpack on target box with: tar -xzf {tar_path.name} -C server/data/")


if __name__ == "__main__":
    main()
