#!/usr/bin/env python3
"""Is the PV performance ratio stationary over the record?

The baseline run fits a per-channel loss fraction on the first 70% and scores
on the last 30%. Every fitted loss came out positive while every held-out bias
came out negative, which means the fraction fitted early does not hold late.
That is a property of the data, not of the model, and it decides whether a
chronological split is defensible.

Three signatures, three different consequences:

  MONOTONIC decline in performance      -> soiling or degradation. The loss
                                           term must be time-varying, or the
                                           split blocked rather than
                                           chronological.
  STEP at 2025-07-21 (Wipha)            -> something changed at the outage.
                                           Pre- and post- are different
                                           regimes and must not be pooled.
  SEASONAL cycle                        -> the model is missing a physical
                                           term (spectral, angular, soiling
                                           washed by the wet season), and a
                                           chronological split that puts one
                                           season in test is biased.

Only measured-POA channels are used. Scaled and modelled channels would
confound irradiance error with performance ratio.

    python diagnostics/loss_drift.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features import solar as S            # noqa: E402
from qc.solar import solar_position        # noqa: E402

WIPHA = pd.Timestamp("2025-07-21", tz=S.SITE_TZ)
GRID = "15min"


def main() -> int:
    with open(os.environ.get("PINN_PATHS", os.path.join(ROOT, "config", "paths.json")), encoding="utf-8") as fh:
        paths = json.load(fh)
    merged = paths["hkust_merged"]
    extracted = os.path.join(os.path.dirname(merged), "extracted")

    def rd(*parts, cols=None):
        d = pd.read_csv(os.path.join(*parts), usecols=cols)
        d["DateTime"] = pd.to_datetime(d["DateTime"])
        return d.set_index("DateTime").resample(GRID).mean()

    pv = rd(extracted, "power", "PV_Power.csv")
    rad = rd(extracted, "microclimate", "PVIGR_Rad.csv")
    wx = rd(extracted, "weather", "USTAWS_Weather.csv")

    f = os.path.join(merged, "microclimate", "dev9010F240100001.csv")
    head = pd.read_csv(f, nrows=0).columns
    tc = rd(f, cols=["DateTime"] + [c for c in head if c.startswith("TC2")])
    tc.columns = ["TC2"]
    tc["TC2"] = tc["TC2"].where(tc["TC2"].between(0.0, 80.0))

    df = pd.concat([pv, rad, wx, tc], axis=1)
    df.index = df.index.tz_localize(S.SITE_TZ, ambiguous="NaT", nonexistent="NaT")
    df = df[df.index.notna()]
    el = solar_position(df.index.tz_convert("UTC"), S.SITE_LAT,
                        S.SITE_LON)["elevation"].to_numpy()

    # measured-POA channels only, so irradiance error cannot masquerade as loss
    chans = []
    for c in pv.columns:
        g = S.parse_channel_geometry(c)
        if g and g["tilt"] == 22 and "Rad_22deg" in df.columns:
            chans.append(c)
    print(f"{len(chans)} channels on the measured 22-degree plane")

    poa = df["Rad_22deg"].to_numpy(dtype=float)
    tcell = df["TC2"].to_numpy(dtype=float)
    sel = (el > 15) & (poa > 300) & np.isfinite(tcell)
    print(f"{int(sel.sum()):,} usable bins "
          f"({df.index[sel].min().date()} to {df.index[sel].max().date()})")

    ideal = S.dc_power_w(poa, tcell, system_losses=0.0)
    month = df.index.to_period("M")

    rows = []
    for c in chans:
        meas = df[c].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            pr = np.where((ideal > 50) & sel, meas / ideal, np.nan)
        s = pd.Series(pr, index=month)
        rows.append(s.groupby(level=0).median().rename(c[:30]))
    tbl = pd.concat(rows, axis=1)
    tbl["median_PR"] = tbl.median(axis=1)
    tbl["n_channels"] = tbl.iloc[:, :-1].notna().sum(axis=1)

    print("\nmonthly performance ratio (measured / ideal), per channel:")
    print(tbl.round(3).to_string())

    pr = tbl["median_PR"].dropna()
    if len(pr) >= 6:
        x = np.arange(len(pr), dtype=float)
        slope, intercept = np.polyfit(x, pr.to_numpy(), 1)
        r = float(np.corrcoef(x, pr.to_numpy())[0, 1])
        print(f"\nlinear trend: {slope:+.5f} per month "
              f"({slope * 12:+.4f}/year), r = {r:+.3f}")
        stamps = pr.index.to_timestamp().tz_localize(S.SITE_TZ)
        pre = pr[stamps < WIPHA]
        post = pr[stamps >= WIPHA]
        if len(pre) and len(post):
            print(f"pre-Wipha  median PR {pre.median():.4f} (n={len(pre)} months)")
            print(f"post-Wipha median PR {post.median():.4f} (n={len(post)} months)")
            print(f"step at the outage: {post.median() - pre.median():+.4f}")
        by_season = pr.groupby(pr.index.month).median()
        print("\nPR by calendar month (seasonality):")
        print(by_season.round(4).to_string())
        print(f"seasonal range {by_season.max() - by_season.min():.4f}")

        print("\nreading:")
        print("  a trend of ~-0.005/month with high |r| is soiling/degradation")
        print("  a large step at Wipha means pre- and post- are separate regimes")
        print("  a seasonal range wider than the trend means the split must")
        print("  cover whole years, not a chronological cut")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
