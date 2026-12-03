#!/usr/bin/env python3
"""Run the QC layer over one CSV and write the audit artifacts.

    python run_qc.py --input <csv> --config config/hkust_qc.json --out qc_out

Writes into --out:
    data.csv     values, unchanged except physically imputed night zeros
    flags.csv    the uint16 quality bitmask, same shape as data
    report.json  counts, gap taxonomy, consistency ratios, thresholds used

Nothing is dropped or repaired. Every finding lives in flags.csv, so any
downstream decision to exclude an observation is explicit and reversible,
which is what PART XXVI requires of the experiment manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qc import flags as F               # noqa: E402
from qc.pipeline import QCConfig, run_qc  # noqa: E402


def sha256_head(path: str, nbytes: int = 8 << 20) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read(nbytes)).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="qc_out")
    ap.add_argument("--nrows", type=int, default=None,
                    help="read only the first N rows (for a quick smoke test)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cfg = QCConfig.from_json(args.config)

    print(f"reading {args.input}", flush=True)
    df = pd.read_csv(args.input, nrows=args.nrows)
    print(f"  {len(df):,} rows x {df.shape[1]} columns", flush=True)

    data, fl, report, extra = run_qc(df, cfg)

    report["provenance"] = {
        "input": os.path.abspath(args.input),
        "input_sha256_head16": sha256_head(args.input),
        "config": os.path.abspath(args.config),
        "config_sha256_head16": sha256_head(args.config),
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "nrows_limit": args.nrows,
    }

    data.to_csv(os.path.join(args.out, "data.csv"))
    for name, frame in extra.items():
        if frame is not None:
            frame.to_csv(os.path.join(args.out, f"{name}.csv"))
    fl.to_csv(os.path.join(args.out, "flags.csv"))
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    print(f"\nUTC span      {report['utc_span'][0]} -> {report['utc_span'][1]}")
    print(f"source tz     {report['source_timezone']}")
    if "night_threshold_deg" in report:
        print(f"night cutoff  {report['night_threshold_deg']:.3f} deg "
              f"({report['night_threshold_source']}), "
              f"night fraction {report['night_fraction']:.4f}")
    print(f"duplicate ts  {report['n_duplicate_timestamps']}")
    if "resample" in report:
        r = report["resample"]
        print(f"resampled     {r['grid']} -> {r['n_bins']:,} bins, "
              f"{r['mean_samples_per_bin']:.2f} samples/bin, "
              f"{r['frac_bins_single_sample']:.3f} single-sample, "
              f"{r['frac_bins_empty']:.3f} empty, "
              f"{r['n_stat_columns']} stat columns")
    if report["constant_columns"]:
        print(f"constant cols {report['constant_columns']}")

    print("\nflag counts (cells):")
    for name, n in sorted(report["flag_counts"].items(), key=lambda x: -x[1]):
        if n:
            print(f"  {name:<16} {n:>12,}")
    print(f"\ndead columns  {len(report['dead_columns'])}: "
          f"{report['dead_columns'][:6]}")
    print(f"usable as target: {report['usable_as_target_fraction']:.4f} overall, "
          f"{report['usable_as_target_fraction_live_columns']:.4f} over the "
          f"{report['n_live_columns']} live columns")

    worst = sorted(report["gaps"].items(),
                   key=lambda kv: -kv[1]["longest_run_hours"])[:5]
    print("\nlongest outages (daylight extent):")
    for col, g in worst:
        print(f"  {col[:48]:<48} {g['longest_run_hours']:>8.1f} h "
              f"({g['longest_run_steps']} samples)")

    if "consistency" in report:
        print("\ninter-channel consistency:")
        for col, c in report["consistency"].items():
            print(f"  {col[:44]:<44} median {c['median_ratio']:.3f} "
                  f"min {c['min_ratio']:.3f} flagged {c['n_days_flagged']} days"
                  + (f" ({c['first_flagged'][:10]} .. {c['last_flagged'][:10]})"
                     if c["n_days_flagged"] else ""))

    print(f"\nwrote {args.out}/data.csv, flags.csv, report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
