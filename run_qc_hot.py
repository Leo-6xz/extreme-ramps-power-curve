#!/usr/bin/env python3
"""Run QC over a Hill of Towie table family.

    python run_qc_hot.py --family tblGrid --years 2016 --out qc_out_hot_grid
    python run_qc_hot.py --family tblSCTurGrid --years 2016 2017 \
        --values wtc_ActPower_mean wtc_PrWindSp_mean --out qc_out_hot_turbines

The dataset is 66 GB across 1,612 files, so `--years` is not optional in
practice: start with one year, confirm the report, then widen. Six of the
thirteen families - Temp, Press, DigiIn, DigiOut, Count, Intern - are about 60%
of the bytes and carry no power, wind or availability; they are not in
CORE_FAMILIES and should not be loaded without a specific reason.

Timestamps are UTC with no DST, and TimeStamp labels the interval END.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qc import flags as F                                    # noqa: E402
from qc.loaders import (CORE_FAMILIES, drop_counters, farm_series,  # noqa: E402
                        join_families, list_columns, load_family,
                        pivot_stations)
from qc.pipeline import QCConfig, run_qc                      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None,
                    help="defaults to paths.json['hot']")
    ap.add_argument("--paths", default="config/paths.json")
    ap.add_argument("--config", default="config/hot_qc.json")
    ap.add_argument("--family", required=True)
    ap.add_argument("--join", nargs="*", default=None, metavar="FAMILY:col,col",
                    help="additional per-turbine families to outer-join on "
                         "(TimeStamp, StationId)")
    ap.add_argument("--list-columns", action="store_true",
                    help="print the family's columns and exit")
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--values", nargs="*", default=None,
                    help="variables to pivot for a long-format turbine table")
    ap.add_argument("--out", default="qc_out_hot")
    ap.add_argument("--float32", action="store_true",
                    help="halve memory; adequate for SCADA at 4-6 significant digits")
    ap.add_argument("--no-data", action="store_true",
                    help="write flags and report but not data.csv (large sweeps)")
    args = ap.parse_args()

    root = args.root
    if root is None:
        with open(args.paths, encoding="utf-8") as fh:
            root = json.load(fh)["hot"]
    os.makedirs(args.out, exist_ok=True)
    cfg = QCConfig.from_json(args.config)

    # Read only the columns needed. tblSCTurGrid has 52 columns and
    # tblSCTurbine 96; over 124 monthly files that is several GB of parsing to
    # discard most of it. usecols is the difference between a sweep that fits
    # in memory and one that does not.
    usecols = None
    if args.values:
        usecols = [cfg.time_column] + list(args.values)

    print(f"loading {args.family} from {root}"
          + (f" years={args.years}" if args.years else " (all years)")
          + (f", {len(args.values)} value columns" if args.values else ""),
          flush=True)
    if args.list_columns:
        for c in list_columns(root, args.family, args.years):
            print(" ", c)
        return 0

    if args.join:
        spec = {args.family: list(args.values or [])}
        for item in args.join:
            fam, _, cols = item.partition(":")
            spec[fam] = [c for c in cols.split(",") if c]
        if not all(spec.values()):
            print("ERROR: --join requires --values for every family "
                  f"(got {spec})", file=sys.stderr)
            return 2
        print(f"joining {len(spec)} families on (TimeStamp, StationId)", flush=True)
        df, load_report = join_families(root, spec, args.years,
                                        time_col=cfg.time_column)
        print(f"  {load_report['rows_after_join']:,} rows, "
              f"{load_report['n_stations']} stations, "
              f"{load_report['n_timestamps']:,} timestamps")
        for c, v in load_report["column_completeness"].items():
            print(f"    {c[:44]:<44} complete={v:.4f}")
        args.values = [c for cols in spec.values() for c in cols]
        usecols = None
    else:
        df = None
    if df is None and usecols:
        base = [c for c in usecols if c not in ("StationId",)]
        # tblSCTur* key on StationId, tblGrid on Station; try each, then neither
        for key in (["StationId"], ["Station"], []):
            try:
                trial = base[:1] + key + base[1:]
                df, load_report = load_family(root, args.family, args.years,
                                              usecols=trial, time_col=cfg.time_column)
                usecols = trial
                break
            except ValueError:
                continue
    if df is None:
        df, load_report = load_family(root, args.family, args.years,
                                      usecols=None if not usecols else usecols,
                                      time_col=cfg.time_column)
    if not args.join:
        print(f"  {load_report['n_rows']:,} rows from {load_report['n_files']} "
              f"files, {load_report['n_boundary_timestamps_dropped']} boundary "
              f"timestamps dropped")
        if "overlap_warning" in load_report:
            print(f"  WARNING: {load_report['overlap_warning']}")
    load_report["usecols"] = usecols
    if "StationId" in df.columns:
        values = args.values
        if not values:
            values = [c for c in df.columns
                      if c not in (cfg.time_column, "StationId")
                      and pd.api.types.is_numeric_dtype(df[c])]
            print(f"  no --values given; pivoting all {len(values)} numeric columns")
        df, pivot_report = pivot_stations(df, values, time_col=cfg.time_column)
        load_report["pivot"] = pivot_report
        print(f"  pivoted: {pivot_report['n_stations']} stations -> "
              f"{pivot_report['n_columns']} columns")
    else:
        df, station_report = farm_series(df, time_col=cfg.time_column)
        load_report["station"] = station_report
        print(f"  farm meter: station {station_report.get('station')}")

    if args.float32:
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].astype(np.float32)

    df, counters = drop_counters(df, cfg.time_column)
    load_report["counters_dropped"] = counters
    if counters:
        print(f"  cumulative counters dropped: {counters}")

    data, fl, report, extra = run_qc(df, cfg)
    report["load"] = load_report
    report["provenance"] = {
        "root": root, "family": args.family, "years": args.years,
        "config": os.path.abspath(args.config),
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "pandas": pd.__version__,
    }

    if not args.no_data:
        data.to_csv(os.path.join(args.out, "data.csv"))
    fl.to_csv(os.path.join(args.out, "flags.csv"))
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    print(f"\nUTC span      {report['utc_span'][0]} -> {report['utc_span'][1]}")
    print(f"duplicate ts  {report['n_duplicate_timestamps']}")
    if report["constant_columns"]:
        n = len(report["constant_columns"])
        print(f"constant cols {n}: {report['constant_columns'][:4]}"
              + (" ..." if n > 4 else ""))
    print("\nflag counts (cells):")
    for name, n in sorted(report["flag_counts"].items(), key=lambda x: -x[1]):
        if n:
            print(f"  {name:<16} {n:>12,}")
    print(f"\ndead columns  {len(report['dead_columns'])}: "
          f"{report['dead_columns'][:6]}")
    print(f"usable as target: {report['usable_as_target_fraction']:.4f} overall, "
          f"{report['usable_as_target_fraction_live_columns']:.4f} over the "
          f"{report['n_live_columns']} live columns")

    print("\nper-column flags (live columns only):")
    for c, v in report["per_column"].items():
        if c in report["dead_columns"] or not v["flags"]:
            continue
        detail = "  ".join(f"{k}={n:,}" for k, n in sorted(v["flags"].items()))
        print(f"  {c[:40]:<40} usable={v['usable_frac']:.4f}  {detail}")

    worst = sorted(report["gaps"].items(),
                   key=lambda kv: -kv[1]["longest_run_hours"])[:5]
    print("\nlongest gaps:")
    for col, g in worst:
        print(f"  {col[:48]:<48} {g['longest_run_hours']:>8.1f} h")
    print(f"\nwrote {args.out}/"
          + ("flags.csv, report.json" if args.no_data
             else "data.csv, flags.csv, report.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
