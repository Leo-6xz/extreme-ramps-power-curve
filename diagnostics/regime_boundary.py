#!/usr/bin/env python3
"""Where exactly does the 2022 regime change begin?

Annual aggregates put the step "in 2022" but cannot say which month. The
regime indicator needs a date, and hardcoding 2022-01-01 on annual evidence
would be a guess dressed as a fact.

This computes the monthly rate at which turbines are commanded OFF
(`wtc_PowerRef_endvalue` at or below 2% of rated) and locates the change point
by the largest shift in mean between the segments either side — a plain
binary-segmentation step, no library needed and no parameters to tune.

It also reports the monthly count of distinct setpoint values, which jumped
from ~300 to ~2,100 annually. If both the behaviour and the granularity change
in the same month, that is a control-system change on a specific date and the
boundary is well determined. If they move in different months, the picture is
more complicated and the indicator should say so.

    python diagnostics/regime_boundary.py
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
COL = "wtc_PowerRef_endvalue"


def best_split(y: np.ndarray):
    """Index minimising within-segment variance for a single step."""
    n = len(y)
    if n < 6:
        return None, 0.0
    best, best_cost = None, np.inf
    for k in range(3, n - 2):
        a, b = y[:k], y[k:]
        cost = a.var() * len(a) + b.var() * len(b)
        if cost < best_cost:
            best, best_cost = k, cost
    return best, float(abs(y[best:].mean() - y[:best].mean()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int,
                    default=list(range(2016, 2027)))
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        root = json.load(fh)["hot"]

    rows = []
    for y in args.years:
        try:
            df, _ = load_family(root, "tblSCTurbine", [y],
                                usecols=["TimeStamp", "StationId", COL])
        except (FileNotFoundError, ValueError) as e:
            print(f"{y}: {type(e).__name__}: {str(e)[:60]}", file=sys.stderr)
            continue
        df["month"] = pd.DatetimeIndex(df["TimeStamp"]).to_period("M")
        for m, g in df.groupby("month", sort=True):
            v = g[COL].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if not v.size:
                continue
            rows.append({"month": str(m),
                         "p_zero": float(np.mean(v <= 0.02 * RATED)),
                         "p_below": float(np.mean((v < 0.95 * RATED)
                                                  & (v > 0.02 * RATED))),
                         "n_unique": int(len(np.unique(v))),
                         "n": int(v.size)})
        print(f"  {y} done", file=sys.stderr)

    t = pd.DataFrame(rows)
    if t.empty:
        print("no data", file=sys.stderr)
        return 2

    print("\nmonthly setpoint behaviour:")
    print(t.to_string(index=False,
                      float_format=lambda x: f"{x:.4f}"))

    for metric in ("p_zero", "n_unique"):
        k, delta = best_split(t[metric].to_numpy(dtype=float))
        if k is None:
            continue
        before, after = t[metric][:k], t[metric][k:]
        print(f"\n{metric}: change point at {t['month'].iloc[k]}")
        print(f"  before {before.mean():.4f} (n={len(before)} months)  "
              f"after {after.mean():.4f} (n={len(after)} months)  "
              f"shift {delta:.4f}")

    print("\nIf both metrics break in the same month, the boundary is well")
    print("determined and reflects a control-system change on that date.")
    print("If they differ, use the p_zero date — it is the behaviour the")
    print("indicator is meant to capture — and record the discrepancy.")
    print("\nNOTE: this date is DETECTED FROM DATA, not documented by the")
    print("operator. It is not leakage for a regime indicator (the date is")
    print("known at forecast time either way), but the provenance must be")
    print("stated: it is an inferred boundary, not a supplied one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
