#!/usr/bin/env python3
"""Thermocouple validation, refined. Supersedes tc_validate.py.

Three changes after the first run returned no match:

1. CROSS-PLANE. v1 regressed each thermocouple only on its own logger's
   pyranometer. But a thermocouple on a 3-degree or 12-degree panel compared
   against a 22-degree plane-of-array sensor gives a systematically SHALLOW
   slope - which is exactly the pattern v1 produced (every slope 31-82% of
   published, none above). Each channel is now tested against both
   pyranometers and the better fit reported.

2. AIR-TEMPERATURE CONTROL, and the decisive test. A back-surface
   thermocouple must run far hotter than ambient under load: the paper reports
   TPV to 64 C against under-panel air peaking near 32-38 C. So TPV - Ta
   should reach roughly 20-30 C at high irradiance. A channel that tracks air
   temperature instead is an air sensor, not a panel sensor, and no regression
   is needed to see it.

3. CORRECT POWER CHANNELS. v1 filtered for "PVTilt22" against
   merged/power_merged.csv, which uses raw `Optimizer X.Y.Z` names - the
   filter matched nothing and silently fell back to four PVR-site channels at
   10-degree tilt, not co-located with either pyranometer. Test B now reads
   extracted/power/PV_Power.csv, where the geometry is in the column names,
   and pairs 22-degree channels with Rad_22deg.

Default aggregation is hourly, matching the authors' stated processing
("aggregated to hourly averages"), rather than the 15-minute grid.

Usage:
    python diagnostics/tc_validate2.py
    python diagnostics/tc_validate2.py --grid 15min --hours 11 16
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

MODULE_AREA_M2 = 415.0 / (1000.0 * 0.2174)   # derived; check the JINKO sheet
MODULES_PER_OPTIMIZER = 2
LAT, LON, TZ = 22.337, 114.263, "Asia/Hong_Kong"
PUB_TPV_SLOPE = 0.0345          # mean of 0.034 (0.9 m) and 0.035 (0.6 m)
PUB_ETA = (-0.038, 21.09)


def ols(x, y, min_n=100):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_n:
        return np.nan, np.nan, np.nan, int(m.sum())
    a, b = np.polyfit(x[m], y[m], 1)
    return float(a), float(b), float(np.corrcoef(x[m], y[m])[0, 1]), int(m.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--grid", default="1h")
    ap.add_argument("--bound", nargs=2, type=float, default=[0.0, 80.0])
    ap.add_argument("--hours", nargs=2, type=int, default=[12, 15],
                    metavar=("START", "END"))
    ap.add_argument("--min-irr", type=float, default=100.0)
    ap.add_argument("--hot-irr", type=float, default=700.0,
                    help="irradiance floor for the TPV-minus-air test")
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)
    merged = paths["hkust_merged"]
    extracted = os.path.join(os.path.dirname(merged), "extracted")

    lo, hi = args.bound
    print(f"grid={args.grid}  bound=[{lo},{hi}] C  hours={args.hours}")

    # ---- thermocouples and under-panel air, from the two pyranometer loggers
    parts = []
    for dev in ("dev9010F240100001", "dev9010F240100002"):
        f = os.path.join(merged, "microclimate", f"{dev}.csv")
        head = pd.read_csv(f, nrows=0).columns
        want = ["DateTime"] + [c for c in head
                               if c.startswith(("TC", "Temp_", "Pyranometer1_Sensor"))]
        d = pd.read_csv(f, usecols=want)
        d["DateTime"] = pd.to_datetime(d["DateTime"])
        d = d.set_index("DateTime").resample(args.grid).mean()
        d.columns = [f"{dev[-4:]}_{c.split(' ')[0]}" for c in d.columns]
        parts.append(d)
        print(f"  {dev}: {len(d):,} bins")

    # ---- power with geometry in the names
    pv_csv = os.path.join(extracted, "power", "PV_Power.csv")
    pv = pd.read_csv(pv_csv)
    pv["DateTime"] = pd.to_datetime(pv["DateTime"])
    pv = pv.set_index("DateTime").resample(args.grid).mean()
    print(f"  PV_Power: {len(pv):,} bins, {pv.shape[1]} channels")

    # ---- tilted irradiance, already named
    rad_csv = os.path.join(extracted, "microclimate", "PVIGR_Rad.csv")
    rad = pd.read_csv(rad_csv)
    rad["DateTime"] = pd.to_datetime(rad["DateTime"])
    rad = rad.set_index("DateTime").resample(args.grid).mean()
    print(f"  PVIGR_Rad: {len(rad):,} bins, columns {list(rad.columns)}")

    df = pd.concat(parts + [pv, rad], axis=1)
    df.index = df.index.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    df = df[df.index.notna()]
    df["elevation"] = solar_position(df.index.tz_convert("UTC"),
                                     LAT, LON)["elevation"].to_numpy()

    tc = [c for c in df.columns if "TC" in c and "Temp" in c]
    air = [c for c in df.columns if c.split("_", 1)[-1].startswith("Temp_")]
    pyr = [c for c in df.columns if "Pyranometer" in c]
    rad_cols = [c for c in rad.columns]
    for c in tc + air:
        df[c] = df[c].where(df[c].between(lo, hi))

    h0, h1 = args.hours
    win = (df["elevation"] > 10) & (df.index.hour >= h0) & (df.index.hour < h1)
    print(f"\nchannels: {len(tc)} thermocouple, {len(air)} air, "
          f"{len(pyr)} pyranometer, {len(rad_cols)} tilted irradiance")

    # ================================================= Test A: cross-plane ==
    print("\n=== Test A: TPV = a*G + b, each thermocouple vs EVERY irradiance "
          "plane (published a ~ 0.0345) ===")
    planes = pyr + rad_cols
    rows = []
    for c in tc:
        best = None
        for g in planes:
            a, b, r, n = ols(df.loc[win, g].to_numpy(), df.loc[win, c].to_numpy())
            if np.isfinite(r) and (best is None or r > best["r"]):
                best = {"thermocouple": c, "best_plane": g, "slope": round(a, 4),
                        "intercept": round(b, 2), "r": round(r, 3), "n": n,
                        "frac_of_published": round(a / PUB_TPV_SLOPE, 2)}
        if best:
            rows.append(best)
    ta = pd.DataFrame(rows).sort_values("r", ascending=False)
    print(ta.to_string(index=False))

    # ============================== Test A2: TPV minus air (decisive) =======
    print(f"\n=== Test A2: TPV - air temperature at G > {args.hot_irr} W/m2 ===")
    print("    a back-surface sensor should exceed under-panel air by ~20-30 C;")
    print("    a channel sitting near 0 is measuring air, not the panel.")
    gcol = max(planes, key=lambda g: df.loc[win, g].notna().sum())
    hot = win & (df[gcol] > args.hot_irr)
    print(f"    reference plane: {gcol}   n_hot = {int(hot.sum())}")
    rows = []
    for c in tc:
        rec = {"thermocouple": c,
               "median_TPV": round(float(df.loc[hot, c].median()), 1)}
        # Compare against the SAME logger's air sensors first, then the other
        # logger's. Keeping the full channel name matters: stripping the
        # logger prefix collapses 0001_Temp_1 and 0002_Temp_1 onto one key and
        # silently drops half the references.
        same = [a_ for a_ in air if a_[:4] == c[:4]]
        for a_ in same + [a_ for a_ in air if a_ not in same]:
            d = (df.loc[hot, c] - df.loc[hot, a_]).median()
            rec[f"-{a_}"] = round(float(d), 1)
        rows.append(rec)
    t2 = pd.DataFrame(rows)
    # Rank on the co-located logger only; the other logger is context.
    t2["max_excess_same_logger"] = [
        max((r[k] for k in t2.columns
             if k.startswith("-") and k[1:5] == r["thermocouple"][:4]),
            default=float("nan"))
        for _, r in t2.iterrows()]
    print(t2.sort_values("max_excess_same_logger", ascending=False)
            .to_string(index=False))

    # ================================================= Test B: eta vs TPV ===
    print("\n=== Test B: eta = m*TPV + c on 22-degree channels vs Rad_22deg "
          "(published -0.038*TPV + 21.09) ===")
    area = MODULE_AREA_M2 * MODULES_PER_OPTIMIZER
    pv22 = [c for c in pv.columns if "PVTilt22" in c]
    g22 = "Rad_22deg" if "Rad_22deg" in df.columns else (rad_cols[0] if rad_cols else None)
    print(f"    aperture {area:.3f} m2 | {len(pv22)} channels at 22 deg | "
          f"plane {g22}")
    if pv22 and g22:
        sel = win & (df[g22] > args.min_irr)
        rows = []
        for p in pv22:
            eta = 100.0 * df.loc[sel, p] / (df.loc[sel, g22] * area)
            eta = eta.where(eta.between(0, 30))
            for c in tc:
                m, k, r, n = ols(df.loc[sel, c].to_numpy(), eta.to_numpy(), 200)
                if not np.isfinite(r):
                    continue
                rows.append({"power": p[:36], "thermocouple": c,
                             "slope": round(m, 4), "intercept": round(k, 2),
                             "r": round(r, 3), "n": n,
                             "eta_25C": round(m * 25 + k, 2)})
        tb = pd.DataFrame(rows)
        if len(tb):
            # rank by correlation strength, not by closeness to the target:
            # ranking 50+ combinations by distance to -0.038 finds a match by
            # chance. Only a channel with real explanatory power is evidence.
            print(tb.reindex(tb["r"].abs().sort_values(ascending=False).index)
                    .head(12).to_string(index=False))
            print("\n    published: slope -0.038, intercept 21.09, "
                  "eta(25 C) = 20.14%")
            print("    r near -0.27 (the published value) is the signal; "
                  "|r| < 0.15 means no relationship regardless of slope.")
        else:
            print("    insufficient overlap")
    else:
        print("    no 22-degree channels or no tilted irradiance available")

    print("\nVerdict guide:")
    print("  Test A2 is decisive and assumption-free. If no channel exceeds")
    print("  air by ~15 C at high irradiance, none of them is a back-surface")
    print("  sensor and the modelled cell-temperature route is the answer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
