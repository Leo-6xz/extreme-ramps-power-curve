#!/usr/bin/env python3
"""Build wind physics features on real Hill of Towie data and check them.

Synthetic tests confirm the maths; only real data can say whether the
resulting Cp, tip-speed ratio and shear exponent are physically credible for
this machine. The checks below are the ones that would expose a wrong swept
area, a wrong density, or the dead primary anemometer sneaking back in.

Work is done in LONG form, one row per (timestamp, turbine). Features are
per-turbine quantities and computing them row-wise is natural; the pivot to
wide belongs later, at model-input assembly.

    python run_features_hot.py --years 2016
    python run_features_hot.py --years 2016 2017 --out features_hot
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from features import wind as W                      # noqa: E402
from qc.loaders import join_families                # noqa: E402

SPEC = {
    "tblSCTurGrid": ["wtc_ActPower_mean", "wtc_ActPower_stddev"],
    "tblSCTurbine": ["wtc_AcWindSp_mean", "wtc_PrWindSp_stddev",
                     "wtc_MainSRpm_mean", "wtc_PitcPosA_mean",
                     "wtc_NacelPos_mean", "wtc_TwrHumid_mean"],
    "tblSCTurTemp": ["wtc_AmbieTmp_mean"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--meta", default=None,
                    help="Hill_of_Towie_turbine_metadata.csv")
    ap.add_argument("--aeroup", default=None,
                    help="Hill_of_Towie_AeroUp_install_dates.csv")
    ap.add_argument("--years", nargs="*", type=int, default=[2016])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)
    root = paths["hot"]

    print(f"loading {len(SPEC)} families, years={args.years}")
    df, rep = join_families(root, SPEC, args.years)
    print(f"  {rep['rows_after_join']:,} rows, {rep['n_stations']} turbines, "
          f"{rep['n_timestamps']:,} timestamps")
    for c, v in rep["column_completeness"].items():
        if v < 0.999:
            print(f"    {c:<28} complete={v:.4f}")

    df["TimeStamp"] = pd.to_datetime(df["TimeStamp"])
    if df["TimeStamp"].dt.tz is None:
        df["TimeStamp"] = df["TimeStamp"].dt.tz_localize("UTC")

    # -------------------------------------------------------- features -----
    out = []
    for st, g in df.groupby("StationId", sort=True):
        g = g.set_index("TimeStamp").sort_index()
        f = W.build_wind_features(
            g, power_col="wtc_ActPower_mean", wind_col="wtc_AcWindSp_mean",
            temp_col="wtc_AmbieTmp_mean", wind_std_col="wtc_PrWindSp_stddev",
            rotor_rpm_col="wtc_MainSRpm_mean", pitch_col="wtc_PitcPosA_mean",
            humidity_col="wtc_TwrHumid_mean")
        f["StationId"] = st
        f["wind"] = g["wtc_AcWindSp_mean"].to_numpy()
        f["power_kw"] = g["wtc_ActPower_mean"].to_numpy()
        f["rotor_rpm"] = g["wtc_MainSRpm_mean"].to_numpy()
        out.append(f)
    feat = pd.concat(out).sort_index()
    print(f"\nbuilt {feat.shape[1]} features over {len(feat):,} rows")

    # --------------------------------------------------------- checks ------
    print("\n--- air density ---")
    rho = feat["air_density"]
    print(f"  min {rho.min():.4f}  median {rho.median():.4f}  "
          f"max {rho.max():.4f} kg/m3   (expect ~1.15-1.35 at 185 m)")
    ok_rho = bool(1.10 < rho.median() < 1.35)
    print(f"  plausible: {ok_rho}")

    print("\n--- power coefficient ---")
    part = feat[feat["regime"] == "partial_load"]
    cp = part["cp"].dropna()
    print(f"  partial-load rows: {len(part):,}")
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        print(f"    Cp p{int(q*100):<3} {cp.quantile(q):.4f}")
    n_def = max(int(feat["cp"].notna().sum()), 1)
    viol = int(feat["cp_above_betz"].sum())
    viol0 = int((feat["cp_nocorr"] > W.BETZ_LIMIT).sum())
    print(f"  Betz violations: {viol:,} of {n_def:,} defined ({viol/n_def:.3%})")
    print(f"    without the turbulence correction: {viol0:,} ({viol0/n_def:.3%})")
    print(f"    median Cp uncorrected {feat['cp_nocorr'].median():.4f} -> "
          f"corrected {feat['cp'].median():.4f}")
    print("  peak-Cp band expected 0.40-0.50 for a pitch-regulated machine")

    print("\n--- Cp by wind speed bin (partial load) ---")
    bins = pd.cut(part["wind"], [3, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25])
    tbl = part.groupby(bins, observed=True).agg(
        cp_corr=("cp", "median"), cp_raw=("cp_nocorr", "median"),
        n=("cp", "count"))
    print(tbl.round(4).to_string())

    print("\n--- tip speed ratio (partial load) ---")
    lam = part["tip_speed_ratio"].dropna()
    print(f"  p25 {lam.quantile(.25):.2f}  median {lam.median():.2f}  "
          f"p75 {lam.quantile(.75):.2f}   (expect ~6-9 at optimal Cp)")

    print("\n--- turbulence intensity ---")
    ti = feat["turbulence_intensity"].dropna()
    print(f"  p25 {ti.quantile(.25):.3f}  median {ti.median():.3f}  "
          f"p75 {ti.quantile(.75):.3f}   (expect ~0.08-0.20 onshore)")

    print("\n--- operating regime shares ---")
    print((feat["regime"].value_counts(normalize=True) * 100
           ).round(2).to_string())

    print("\n--- rated-power plateau ---")
    rated = feat[feat["regime"] == "rated"]["power_kw"]
    if len(rated):
        print(f"  n={len(rated):,}  median {rated.median():.1f} kW  "
              f"max {rated.max():.1f} kW   (nameplate {W.RATED_POWER_KW:.0f})")

    if args.meta and args.aeroup:
        meta = pd.read_csv(args.meta, encoding="latin-1")
        aero = pd.read_csv(args.aeroup, encoding="latin-1")
        m = dict(zip(meta["Station ID"], meta["Turbine Name"]))
        print("\n--- AeroUp coverage ---")
        idx = pd.DatetimeIndex(sorted(feat.index.unique()))
        for st in sorted(feat["StationId"].unique())[:3]:
            a = W.aeroup_indicator(idx, m[st], aero)
            print(f"  {m[st]} (station {st}): pre {int((a == 0).sum()):,}  "
                  f"works {int(a.isna().sum()):,}  post {int((a == 1).sum()):,}")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        feat.to_parquet(os.path.join(args.out, "wind_features.parquet"))
        print(f"\nwrote {args.out}/wind_features.parquet")

    print("\nVerdict guide:")
    print("  Cp peaking near 0.45 in the 7-9 m/s band, falling above rated,")
    print("  with a Betz violation rate under ~0.1%, means density, swept")
    print("  area and the wind channel are all consistent. A Cp that never")
    print("  exceeds ~0.3 would suggest the wind channel is over-reading or")
    print("  the swept area is wrong; widespread Betz violations mean the")
    print("  opposite.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
