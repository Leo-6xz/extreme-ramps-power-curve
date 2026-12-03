#!/usr/bin/env python3
"""Is the 2022 step in event composition real, or a channel artifact?

Non-weather events at Hill of Towie run 3-7% in 2016-2019, then EXACTLY 0% in
2020-2021, then 18-39% from 2022. Two full years at zero is not how a plant
behaves; it is how a missing channel behaves.

The shutdown label depends on `stopped_frac`, which comes from
`wtc_PowerRef_endvalue`. If that channel is absent, all-null or pinned at
rated during 2020-2021, no shutdown can be detected there however many
occurred — and the apparent regime change is an artifact of what was recorded
rather than of what happened.

This reports, per year: coverage, how often the setpoint sits below rated, and
how often it sits at zero. A channel that is present and varying in 2022+ but
pinned or absent in 2020-2021 explains the step. One that varies throughout
means the step is real and 2022 changed something at the plant or on the grid.

    python diagnostics/setpoint_availability.py
    python diagnostics/setpoint_availability.py --years 2019 2020 2021 2022
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qc.loaders import load_family  # noqa: E402

RATED = 2300.0
REQUIRED = "wtc_PowerRef_endvalue"
# Requested separately: it exists only in seven months of 2016, so bundling it
# with the required channel makes the absent-from-every-file guard abort the
# whole year rather than reporting on the channel that IS there.
OPTIONAL = ["wtc_PwrRedLowSpeed_mean"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=None)
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        root = json.load(fh)["hot"]

    years = args.years or list(range(2016, 2027))
    print(f"{'year':<6}{'n_rows':>12}{'present':>10}{'nonnull':>10}"
          f"{'p_below':>10}{'p_zero':>10}{'median':>10}{'min':>9}{'unique':>8}")
    print("-" * 85)

    for y in years:
        try:
            df, rep = load_family(root, "tblSCTurbine", [y],
                                  usecols=["TimeStamp", "StationId", REQUIRED])
        except (FileNotFoundError, ValueError) as e:
            print(f"{y:<6}  {type(e).__name__}: {str(e)[:70]}")
            continue

        extra = []
        for c in OPTIONAL:
            try:
                _, r2 = load_family(root, "tblSCTurbine", [y],
                                    usecols=["TimeStamp", "StationId", c])
                miss = r2.get("columns_missing_in_some_files", {}).get(c)
                extra.append(f"{c}: {miss or 'all files'}")
            except ValueError:
                extra.append(f"{c}: absent")

        gaps = rep.get("columns_missing_in_some_files", {})
        col = "wtc_PowerRef_endvalue"
        if col not in df.columns:
            print(f"{y:<6}{rep['n_rows']:>12,}   column absent entirely")
            continue

        v = df[col].to_numpy(dtype=float)
        finite = v[np.isfinite(v)]
        present = "part" if col in gaps else "all"
        if not finite.size:
            print(f"{y:<6}{rep['n_rows']:>12,}{present:>10}{0.0:>10.4f}"
                  f"{'-':>10}{'-':>10}{'-':>10}{'-':>9}{0:>8}")
            continue

        below = float(np.mean((finite < 0.95 * RATED) & (finite > 0.02 * RATED)))
        zero = float(np.mean(finite <= 0.02 * RATED))
        print(f"{y:<6}{rep['n_rows']:>12,}{present:>10}"
              f"{finite.size / max(v.size, 1):>10.4f}"
              f"{below:>10.4f}{zero:>10.4f}{np.median(finite):>10.1f}"
              f"{finite.min():>9.1f}{len(np.unique(finite)):>8}")
        if gaps:
            print(f"       schema gaps: {gaps}")
        if extra:
            print(f"       optional -> {'; '.join(extra)}")

    print("\nReading:")
    print("  p_below  fraction of readings between 2% and 95% of rated —")
    print("           an actual curtailment instruction")
    print("  p_zero   fraction at or below 2% of rated — machine commanded off")
    print("  unique   number of distinct values; 1 means the channel is pinned")
    print("           and carries no information that year")
    print()
    print("  If 2020-2021 show p_zero ~ 0 and few unique values while 2022+")
    print("  show p_zero > 0, the composition step is an ARTIFACT of what was")
    print("  recorded. If the channel varies throughout, the step is REAL and")
    print("  something changed at the plant or on the grid in 2022.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
