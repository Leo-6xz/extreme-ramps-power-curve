#!/usr/bin/env python3
"""Run the PV physics chain on real HKUST data and score its three claims.

The module's tests confirm the maths. This asks whether the chain works on the
array it was built for, and it scores three things that are separable:

1. TRANSPOSITION. Modelled plane-of-array against the two measured planes
   (`Rad_22deg`, `Rad_3deg`). Isotropic transposition should underestimate
   under clear skies; the size of that bias is what we need to know.

2. CELL TEMPERATURE. Faiman against the validated `0001_TC2`. This also
   settles the TPV-to-panel pairing left open by the thermocouple work: the
   pairing that minimises the residual is the evidence, computed on the
   physics rather than on another standalone regression.

3. THE PHYSICAL BASELINE. Predicted power against measured optimizer output,
   per channel. This is PART XIX's "physical baseline / power curve" entry and
   the number the learned model has to beat.

    python run_features_hkust.py
    python run_features_hkust.py --grid 1h --channels 8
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

from features import solar as S            # noqa: E402
from qc.solar import solar_position        # noqa: E402


def skill(pred, obs):
    """MAE, RMSE and their normalisations by the optimizer rating."""
    m = np.isfinite(pred) & np.isfinite(obs)
    if m.sum() < 50:
        return dict(n=int(m.sum()))
    e = pred[m] - obs[m]
    return dict(n=int(m.sum()), bias=float(e.mean()),
                mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                nmae=float(np.abs(e).mean() / S.OPTIMIZER_WP),
                nrmse=float(np.sqrt((e ** 2).mean()) / S.OPTIMIZER_WP),
                r=float(np.corrcoef(pred[m], obs[m])[0, 1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--grid", default="15min")
    ap.add_argument("--channels", type=int, default=None,
                    help="limit the number of PV channels scored")
    ap.add_argument("--min-elev", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--station-ghi", action="store_true",
                    help="drive from the hourly USTAWS station instead of "
                         "deriving GHI from the rooftop pyranometer")
    ap.add_argument("--fit-losses", action="store_true",
                    help="fit the per-channel system-loss fraction on the "
                         "first 70%% of the record and score on the rest")
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)
    merged = paths["hkust_merged"]
    extracted = os.path.join(os.path.dirname(merged), "extracted")

    def rd(*parts, cols=None):
        f = os.path.join(*parts)
        d = pd.read_csv(f, usecols=cols)
        d["DateTime"] = pd.to_datetime(d["DateTime"])
        return d.set_index("DateTime").resample(args.grid).mean()

    print(f"loading at {args.grid}")
    pv = rd(extracted, "power", "PV_Power.csv")
    rad = rd(extracted, "microclimate", "PVIGR_Rad.csv")
    wx = rd(extracted, "weather", "USTAWS_Weather.csv")
    print(f"  PV_Power {pv.shape}  PVIGR_Rad {list(rad.columns)}  "
          f"weather {list(wx.columns)}")

    tc = []
    for dev in ("dev9010F240100001", "dev9010F240100002"):
        f = os.path.join(merged, "microclimate", f"{dev}.csv")
        head = pd.read_csv(f, nrows=0).columns
        want = ["DateTime"] + [c for c in head if c.startswith("TC")]
        d = rd(f, cols=want) if False else None
        d = pd.read_csv(f, usecols=want)
        d["DateTime"] = pd.to_datetime(d["DateTime"])
        d = d.set_index("DateTime").resample(args.grid).mean()
        d.columns = [f"{dev[-4:]}_{c.split(' ')[0]}" for c in d.columns]
        tc.append(d)
    tcf = pd.concat(tc, axis=1)
    for c in tcf.columns:                      # screen to the physical bound
        tcf[c] = tcf[c].where(tcf[c].between(0.0, 80.0))
    print(f"  thermocouples {tcf.shape[1]} channels, screened to 0-80 C")

    df = pd.concat([pv, rad, wx, tcf], axis=1)
    df.index = df.index.tz_localize(S.SITE_TZ, ambiguous="NaT", nonexistent="NaT")
    df = df[df.index.notna()]
    sp = solar_position(df.index.tz_convert("UTC"), S.SITE_LAT, S.SITE_LON)
    df["elev"] = sp["elevation"].to_numpy()
    df["azim"] = sp["azimuth"].to_numpy()

    ghi_col = next((c for c in df.columns if "GHI" in c), None)
    ta_col = next((c for c in df.columns if "Air_Temp" in c), None)
    ws_col = next((c for c in df.columns if c.startswith("WS_")), None)
    print(f"  irradiance={ghi_col}  air={ta_col}  wind={ws_col}")
    if not all((ghi_col, ta_col)):
        print("ERROR: weather columns not found", file=sys.stderr)
        return 2

    day = df["elev"] > args.min_elev

    # Derive GHI from the rooftop pyranometer by inverting the isotropic+Erbs
    # chain. This removes the hourly station from the geometry entirely: the
    # rooftop sensor is 5-minute and on the array, so every channel ends up on
    # one irradiance scale at full resolution instead of three bins in four
    # being empty.
    doy = pd.DatetimeIndex(df.index).dayofyear.to_numpy()
    if not args.station_ghi and "Rad_3deg" in df.columns:
        df["GHI_roof"] = S.ghi_from_tilted(
            df["Rad_3deg"].to_numpy(dtype=float), df["elev"].to_numpy(),
            df["azim"].to_numpy(), 3.0, 180.0, doy)
        drive_col = "GHI_roof"
        n_st = int(df.loc[day, ghi_col].notna().sum())
        n_rf = int(df.loc[day, drive_col].gt(0).sum())
        print(f"  driving from Rad_3deg-derived GHI: {n_rf:,} daylight bins "
              f"vs {n_st:,} from the hourly station "
              f"({n_rf / max(n_st, 1):.1f}x)")
    else:
        drive_col = ghi_col
        print(f"  driving from the station column {ghi_col}")

    # ------------------------------------------------ 1. transposition -----
    print("\n=== 1. Transposition: modelled POA vs measured planes ===")
    for tilt, col in ((22.0, "Rad_22deg"), (3.0, "Rad_3deg")):
        if col not in df.columns:
            continue
        f = S.build_solar_features(
            df, ghi_col=drive_col, air_temp_col=ta_col,
            wind_col=ws_col, solar_elevation_col="elev",
            solar_azimuth_col="azim", surface_tilt_deg=tilt,
            surface_azimuth_deg=180.0)
        s = skill(f.loc[day, "poa_modelled"].to_numpy(),
                  df.loc[day, col].to_numpy())
        if "rmse" in s:
            print(f"  {col:<10} n={s['n']:>7,}  bias={s['bias']:+8.1f}  "
                  f"MAE={s['mae']:7.1f}  RMSE={s['rmse']:7.1f} W/m2  "
                  f"r={s['r']:.3f}")
            mm = float(df.loc[day, col].mean())
            mmod = float(f.loc[day, "poa_modelled"].mean())
            print(f"             measured mean {mm:.1f}  modelled mean "
                  f"{mmod:.1f} W/m2 -> relative bias {s['bias'] / mm:+.1%}")

    # --------------------------------------------- 2. cell temperature -----
    print("\n=== 2. Cell temperature: Faiman vs measured thermocouples ===")
    poa22 = df["Rad_22deg"] if "Rad_22deg" in df else None
    if poa22 is not None and ws_col:
        t_model = S.cell_temperature_faiman(poa22, df[ta_col], df[ws_col])
        rows = []
        for c in [c for c in tcf.columns]:
            s = skill(np.asarray(t_model)[day.to_numpy()],
                      df.loc[day, c].to_numpy())
            if "rmse" in s:
                rows.append({"thermocouple": c, "n": s["n"],
                             "bias_C": round(s["bias"], 2),
                             "MAE_C": round(s["mae"], 2),
                             "RMSE_C": round(s["rmse"], 2),
                             "r": round(s["r"], 3)})
        t = pd.DataFrame(rows).sort_values("RMSE_C")
        print(t.to_string(index=False))
        print("  the lowest-RMSE channel is the best-paired thermocouple;")
        print("  `0001_TC2` was independently validated against the paper.")

    # ------------------------------------------- 3. physical baseline ------
    print("\n=== 3. Physical baseline: predicted vs measured optimizer power ===")
    chans = [c for c in pv.columns if S.parse_channel_geometry(c)]
    if args.channels:
        chans = chans[:args.channels]
    print(f"  {len(chans)} channels with parseable geometry")

    tc_best = "0001_TC2_Temp" if "0001_TC2_Temp" in df.columns else None
    rows = []
    for c in chans:
        g = S.parse_channel_geometry(c)
        poa_col = ("Rad_22deg" if g["tilt"] == 22 and "Rad_22deg" in df
                   else ("Rad_3deg" if g["tilt"] == 3 and "Rad_3deg" in df
                         else None))
        # Everything not on a measured plane is scaled from Rad_22deg using
        # only the modelled geometric ratio, so all 44 channels sit on the
        # rooftop irradiance scale rather than mixing it with the station's.
        ref_col = "Rad_22deg" if (poa_col is None and "Rad_22deg" in df) else None
        f = S.build_solar_features(
            df, ghi_col=drive_col, air_temp_col=ta_col, wind_col=ws_col,
            solar_elevation_col="elev", solar_azimuth_col="azim",
            surface_tilt_deg=float(g["tilt"]),
            surface_azimuth_deg=float(g["azimuth"]),
            poa_measured_col=poa_col, cell_temp_col=tc_best,
            reference_poa_col=ref_col,
            reference_tilt_deg=22.0 if ref_col else None)
        loss = 0.0
        if args.fit_losses:
            cut = int(0.7 * len(df))
            tr = np.zeros(len(df), bool); tr[:cut] = True
            fit = tr & day.to_numpy()
            loss = S.estimate_system_losses(
                df.loc[fit, c].to_numpy(), f.loc[fit, "poa"].to_numpy(),
                f.loc[fit, "cell_temp"].to_numpy())
            loss = 0.0 if not np.isfinite(loss) else float(np.clip(loss, 0, 0.5))
            f["power_physical_w"] = S.apply_physical_limits(
                S.dc_power_w(f["poa"], f["cell_temp"], system_losses=loss),
                df["elev"])
            score = day.to_numpy() & ~tr        # held-out only
        else:
            score = day.to_numpy()
        s = skill(f.loc[score, "power_physical_w"].to_numpy(),
                  df.loc[score, c].to_numpy())
        if "rmse" in s:
            rows.append({"channel": c[:38], "tilt": g["tilt"],
                         "az": g["azimuth"],
                         "sep": (round(float(S.plane_separation_deg(
                             g["tilt"], g["azimuth"], 22.0, 180.0)), 1)
                             if poa_col is None else 0.0),
                         "poa": (poa_col or
                                 str(f[f"poa_source"].iloc[0]
                                     if "poa_source" in f else "modelled")),
                         "loss": round(loss, 3), "n": s["n"],
                         "bias_W": round(s["bias"], 1),
                         "nMAE": round(s["nmae"], 4),
                         "nRMSE": round(s["nrmse"], 4), "r": round(s["r"], 3)})
    b = pd.DataFrame(rows)
    if len(b):
        print(b.sort_values("nRMSE").to_string(index=False))
        print(f"\n  median nRMSE {b['nRMSE'].median():.4f}, "
              f"median r {b['r'].median():.3f} across {len(b)} channels")
        print("  This is the physical baseline (PART XIX). A learned model")
        print("  must beat it, and the margin is the evidence for RQ1.")
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            b.to_csv(os.path.join(args.out, "physical_baseline.csv"), index=False)
            print(f"  wrote {args.out}/physical_baseline.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
