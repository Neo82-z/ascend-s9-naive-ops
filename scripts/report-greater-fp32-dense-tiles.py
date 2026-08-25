#!/usr/bin/env python3
"""Report Host-equivalent FP32 dense tile/core coverage."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from operators.greater.dense_tile_model import analyze_dense_tiles


CASES = {
    "key1-control": 4096,
    "key0-tail": 4097,
    "key0-80tiles": 80 * 4096,
    "key0-160tiles": 160 * 4096,
    "key0-large": 2024 * 3000,
    "key0-large-tail": 2024 * 3000 + 1,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cores", type=int, default=40)
    args = parser.parse_args()

    rows = []
    for label, total_elements in CASES.items():
        for tile_cap in (4096, 8192):
            rows.append(
                {
                    "probe": label,
                    **analyze_dense_tiles(
                        total_elements,
                        tile_cap,
                        args.cores,
                    ),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "fp32-dense-tile-coverage.csv"
    json_path = args.output_dir / "fp32-dense-tile-coverage.json"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(
        "probe tile totalTiles activeCores min/maxTilesPerCore "
        "tailFraction pipelineCores/coverage single/dbUbKiB"
    )
    for row in rows:
        print(
            f"{row['probe']:20s} {row['tileElements']:5d} "
            f"{row['totalTiles']:10d} {row['activeCores']:11d} "
            f"{row['minTilesPerCore']:2d}/{row['maxTilesPerCore']:<2d} "
            f"{row['tailFraction']:.6f} "
            f"{row['densePipelineCores']:2d}/{row['densePipelineElementFraction']:.3f} "
            f"{row['estimatedUbBytes'] / 1024:.1f}/"
            f"{row['estimatedDoubleBufferUbBytes'] / 1024:.1f}"
        )
    print(f"FP32_DENSE_TILE_CSV={csv_path.resolve()}")
    print(f"FP32_DENSE_TILE_JSON={json_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
