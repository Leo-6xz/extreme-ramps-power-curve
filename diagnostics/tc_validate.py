#!/usr/bin/env python3
"""Validate the HKUST thermocouple channels as PV back-surface temperature.

Chen et al., Renew. Energy 268 (2026) 125805 publish two regressions measured
on this exact array. Reproducing them from the distributed data is an
independent check that TC1-TC4 are module temperature (TPV) and are usable
after screening:

    Test A   TPV = 0.034 * G + 22.90   (r = 0.92, 0.9 m separation)
             TPV = 0.035 * G + 22.34   (0.6 m separation)
    Test B   eta = -0.038 * TPV + 21.09  (r = -0.27), eta ~ 20.14% at 25 C

Test A needs only a thermocouple and the co-located pyranometer, so it does
not depend on knowing which thermocouple sits on which panel - a mapping the
authors' extraction config never published. Test B does need that pairing, so
it is run against every 22-degree channel and the results reported side by
side rather than assuming one.

Screening rationale (see HOT/HKUST audit): the sensor's own range is
-189 to 660 C, so a fault puts a reading anywhere in that span rather than at
a clean sentinel value. A physical bound is the only workable screen; the
observed -536.25 is outside even the hardware range and is provably invalid.

Usage:
    python diagnostics/tc_validate.py
    python diagnostics/tc_validate.py --grid 5min --bound 0 80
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
from qc.solar import solar_position  # noqa: E402

# 415 Wp module at 21.74% STC efficiency -> 415 / (1000 * 0.2174) m^2.
# Derived, not from the datasheet: check against the JINKO sheet before use.
MODULE_AREA_M2 = 415.0 / (1000.0 * 0.2174)
MODULES_PER_OPTIMIZER = 2
LAT, LON = 22.337, 114.263
TZ = "Asia/Hong_Kong"

PUBLISHED_TPV = {"0.9 m": (0.034, 22.90), "0.6 m": (0.035, 22.34)}
PUBLISHED_ETA = (-0.038, 21.09)


def ols(x, y):
    """Slope, intercept, r, n for finite pairs."""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 30:
        return np.nan, np.nan, np.nan, int(m.sum())
    x, y = x[m], y[m]
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    return float(slope), float(intercept), r, int(m.sum())


def load(paths, grid):
    micro_dir = os.path.join(paths["hkust_merged"], "microclimate")
    power_csv = os.path.join(paths["hkust_merged"], "power", "power_merged.csv")

    frames = {}
    for dev in ("dev9010F240100001", "dev9010F240100002"):
        f = os.path.join(micro_dir, f"{dev}.csv")
        head = pd.read_csv(f, nrows=0).columns
        want = ["DateTime"] + [c for c in head
                               if c.startswith(("TC", "Pyranometer1_Sensor"))]
        d = pd.read_csv(f, usecols=want)
        d["DateTime"] = pd.to_datetime(d["DateTime"])
        d = d.set_index("DateTime").resample(grid).mean()
        d.columns = [f"{dev[-4:]}_{c.split(' ')[0]}" for c in d.columns]
        frames[dev] = d
        print(f"  {dev}: {len(d):,} bins, {d.shape[1]} channels")

    p = pd.read_csv(power_csv)
    p["DateTime"] = pd.to_datetime(p["DateTime"])
    p = p.set_index("DateTime").resample(grid).mean()
    print(f"  power: {len(p):,} bins, {p.shape[1]} channels")

    df = pd.concat(list(frames.values()) + [p], axis=1)
    df.index = df.index.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    df = df[df.index.notna()]
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--grid", default="15min")
    ap.add_argument("--bound", nargs=2, type=float, default=[0.0, 80.0],
                    metavar=("LO", "HI"))
    ap.add_argument("--min-irr", type=float, default=100.0,
                    help="W/m2 floor for the regressions")
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    print(f"loading at {args.grid} resolution")
    df = load(paths, args.grid)

    elev = solar_position(df.index.tz_convert("UTC"), LAT, LON)["elevation"]
    df["elevation"] = elev.to_numpy()

    tc_cols = [c for c in df.columns if "TC" in c and "Temp" in c]
    pyr_cols = [c for c in df.columns if "Pyranometer" in c]
    print(f"\nthermocouple channels: {len(tc_cols)}")
    print(f"pyranometer channels:  {pyr_cols}")

    # ---------------------------------------------------------- screening ---
    lo, hi = args.bound
    print(f"\nscreening to [{lo}, {hi}] C:")
    rows = []
    for c in tc_cols:
        v = df[c]
        n = int(v.notna().sum())
        if not n:
            continue
        beyond_hw = int((v.abs() > 660).sum())
        out_phys = int((~v.between(lo, hi) & v.notna()).sum())
        kept = v.where(v.between(lo, hi))
        rows.append({"channel": c, "n": n,
                     "beyond_hardware_range": beyond_hw,
                     "outside_physical_bound": out_phys,
                     "survival": round(1 - out_phys / n, 4),
                     "median_C": round(float(kept.median()), 2),
                     "p99_C": round(float(kept.quantile(0.99)), 2)})
        df[c] = kept
    scr = pd.DataFrame(rows).sort_values("survival", ascending=False)
    print(scr.to_string(index=False))

    # ------------------------------------------------- Test A: TPV vs G -----
    print("\n=== Test A: TPV = a*G + b   (published 0.034*G+22.90 / 0.035*G+22.34) ===")
    day = (df["elevation"] > 10) & (df.index.hour >= 12) & (df.index.hour < 15)
    out = []
    for pyr in pyr_cols:
        g = df.loc[day, pyr].to_numpy()
        for c in tc_cols:
            if c[:4] != pyr[:4]:          # same logger only
                continue
            a, b, r, n = ols(g, df.loc[day, c].to_numpy())
            out.append({"pyranometer": pyr, "thermocouple": c,
                        "slope": round(a, 4), "intercept": round(b, 2),
                        "r": round(r, 3), "n": n})
    ta = pd.DataFrame(out)
    if len(ta):
        ta["slope_vs_published"] = (ta["slope"] / 0.0345).round(2)
        print(ta.sort_values("r", ascending=False).to_string(index=False))
    else:
        print("  no co-located pyranometer/thermocouple pairs found")

    # --------------------------------------------- Test B: eta vs TPV -------
    print("\n=== Test B: eta = m*TPV + c   (published -0.038*TPV + 21.09) ===")
    area = MODULE_AREA_M2 * MODULES_PER_OPTIMIZER
    print(f"  optimizer aperture area = {area:.3f} m^2 "
          f"({MODULES_PER_OPTIMIZER} x {MODULE_AREA_M2:.3f} m^2, derived from "
          f"415 Wp / 21.74%)")

    pv22 = [c for c in df.columns if "PVTilt22" in c]
    if not pv22:
        pv22 = [c for c in df.columns if "Production - Power" in c][:4]
        print(f"  no PVTilt22 columns; falling back to {len(pv22)} power columns")

    pyr22 = [c for c in pyr_cols if c.startswith("0001")] or pyr_cols[:1]
    sel = day & (df[pyr22[0]] > args.min_irr)
    out = []
    for pv in pv22:
        eta = 100.0 * df.loc[sel, pv] / (df.loc[sel, pyr22[0]] * area)
        eta = eta.where(eta.between(0, 30))
        for c in tc_cols:
            m, k, r, n = ols(df.loc[sel, c].to_numpy(), eta.to_numpy())
            if n < 200:
                continue
            out.append({"power": pv[:34], "thermocouple": c,
                        "slope": round(m, 4), "intercept": round(k, 2),
                        "r": round(r, 3), "n": n,
                        "eta_at_25C": round(m * 25 + k, 2)})
    tb = pd.DataFrame(out)
    if len(tb):
        tb["dist_to_published"] = (
            ((tb["slope"] - PUBLISHED_ETA[0]) / 0.038).abs()
            + ((tb["intercept"] - PUBLISHED_ETA[1]) / 21.09).abs()).round(3)
        print(tb.sort_values("dist_to_published").head(15).to_string(index=False))
        print("\n  published: slope -0.038, intercept 21.09, eta(25 C) = 20.14%")
    else:
        print("  insufficient overlapping data")

    print("\nInterpretation:")
    print("  Test A slope near 0.034-0.035 and intercept near 22-23 means the")
    print("  channel behaves as a back-surface temperature. A slope far below")
    print("  that suggests an air temperature; far above, a poorly coupled or")
    print("  faulty junction.")
    print("  Test B is the stronger claim but depends on the thermocouple ->")
    print("  optimizer pairing, which the authors never published; read the")
    print("  ranking as evidence for a pairing, not as a fitted constant.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
