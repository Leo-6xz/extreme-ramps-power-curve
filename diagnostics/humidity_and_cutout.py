#!/usr/bin/env python3
"""Two channels that gave implausible regime results.

1. HUMIDITY. `wtc_TwrHumid_mean` has a median of 45.1% over eleven years.
   Moray's annual mean relative humidity is nearer 80%, so either the channel
   is not RH, is scaled differently, or is faulty on some turbines. The icing
   regime needs RH >= 95% and never fired, which is consistent with the
   channel reading ~35 points low — and inconsistent with a Scottish upland
   site where rime icing is a known operational issue.

2. CUT-OUT. The regime run found 5 bins above 25 m/s in eleven years, using
   the FARM MEDIAN wind. Individual turbines cut out far more often; a median
   across 21 machines hides it by construction. This reports how often ANY
   turbine, and how many at once, exceed the threshold.

    python diagnostics/humidity_and_cutout.py --years 2016 2017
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

from qc.loaders import join_families, pivot_stations  # noqa: E402

CUT_OUT_MS = 25.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=[2016, 2017])
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    spec = {"tblSCTurbine": ["wtc_AcWindSp_mean", "wtc_TwrHumid_mean"],
            "tblSCTurTemp": ["wtc_AmbieTmp_mean"]}
    df, rep = join_families(paths["hot"], spec, args.years)
    print(f"{rep['rows_after_join']:,} rows, {rep['n_stations']} turbines, "
          f"years {args.years}")

    wide, _ = pivot_stations(df, [c for v in spec.values() for c in v])
    idx = pd.DatetimeIndex(wide["TimeStamp"]).tz_localize("UTC")
    wide = wide.set_index(idx).drop(columns=["TimeStamp"])
    wide = wide[~wide.index.duplicated(keep="first")].sort_index()

    def block(pre):
        return wide[[c for c in wide.columns if c.startswith(pre)]]

    # ------------------------------------------------------- humidity ------
    h = block("wtc_TwrHumid_mean")
    print(f"\n=== humidity: {h.shape[1]} turbine channels ===")
    v = h.to_numpy(dtype=float).ravel()
    v = v[np.isfinite(v)]
    q = np.percentile(v, [0, 1, 25, 50, 75, 99, 100])
    print(f"  pooled: min {q[0]:.1f}  p1 {q[1]:.1f}  p25 {q[2]:.1f}  "
          f"med {q[3]:.1f}  p75 {q[4]:.1f}  p99 {q[5]:.1f}  max {q[6]:.1f}")
    print(f"  fraction >= 95%: {np.mean(v >= 95):.4f}   "
          f"fraction <= 20%: {np.mean(v <= 20):.4f}")
    print("  Moray's annual mean RH is ~80%; a median far below that means")
    print("  the channel is not plain RH, or some turbines are faulty.")

    print("\n  per-turbine medians:")
    med = h.median().sort_values()
    for c, m_ in med.items():
        n_ok = int(h[c].notna().sum())
        print(f"    {c[-11:]:<12} median {m_:6.1f}  n={n_ok:,}  "
              f"max {h[c].max():6.1f}")
    spread = float(med.max() - med.min())
    print(f"  spread across turbines: {spread:.1f} points")
    print("  A large spread means some sensors are faulty and the farm median")
    print("  is dragged down; a small one means the whole channel is offset.")

    print("\n  monthly median (a real RH signal peaks in winter):")
    mm = h.median(axis=1).groupby(h.index.month).median()
    print("    " + "  ".join(f"{m}:{v_:.0f}" for m, v_ in mm.items()))

    # -------------------------------------------------------- cut-out ------
    w = block("wtc_AcWindSp_mean")
    print(f"\n=== cut-out: {w.shape[1]} turbine channels, "
          f"threshold {CUT_OUT_MS} m/s ===")
    over = w >= CUT_OUT_MS
    n_over = over.sum(axis=1)
    med_w = w.median(axis=1, skipna=True)
    print(f"  bins where the FARM MEDIAN is over threshold: "
          f"{int((med_w >= CUT_OUT_MS).sum()):,}")
    print(f"  bins where ANY turbine is over threshold:     "
          f"{int((n_over > 0).sum()):,}")
    print(f"  bins where a THIRD of the farm is over:       "
          f"{int((n_over >= w.shape[1] / 3).sum()):,}")
    print(f"  bins where MOST of the farm is over:          "
          f"{int((n_over >= w.shape[1] / 2).sum()):,}")
    print(f"  max simultaneous turbines over threshold: {int(n_over.max())}"
          f" of {w.shape[1]}")
    print("  The median hides cut-outs by construction. Use a FRACTION of")
    print("  turbines over threshold, not the median, to define the regime.")

    for frac in (0.1, 0.33, 0.5):
        k = int((n_over >= frac * w.shape[1]).sum())
        print(f"    >= {frac:.0%} of turbines: {k:,} bins "
              f"({k / max(len(w), 1):.5f} of the record)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
