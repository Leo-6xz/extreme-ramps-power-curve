#!/usr/bin/env python3
"""Do the weather regimes contain enough ramp events to evaluate on?

PART XXIII claims performance under extreme weather. That claim needs held-out
events IN those conditions, and a regime containing three events cannot
support it however interesting the regime is. This crosses the ramp events
already written by `run_ramps.py` against the meteorological regimes and
reports both occupancy (how much of the record) and event counts.

Two numbers per regime matter and they are different:

  occupancy   how often the condition occurs. A rare regime is not a problem
              in itself.
  events      how many extreme ramps happened in it. This is what bounds the
              evaluation, and a regime can be common yet produce few ramps
              (steady overcast) or rare yet produce many (storm).

    python run_regimes.py --site hot --events ramps_hot_all/ramp_events.csv
    python run_regimes.py --site hkust --events ramps_hkust/ramp_events.csv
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

from features import regimes as RG                # noqa: E402
from features import solar as S                   # noqa: E402
from features import wind as W                    # noqa: E402
from qc.loaders import join_families, pivot_stations  # noqa: E402
from qc.solar import solar_position               # noqa: E402

HKUST_LAT, HKUST_LON, HKUST_TZ = 22.338, 114.264, "Asia/Hong_Kong"

# Documented events, from outside the dataset. Sources belong in the manifest.
HKUST_EVENTS = [
    {"name": "typhoon_wipha", "start": "2025-07-19", "end": "2025-07-22",
     "source": "HKO T10 signal"},
    {"name": "black_rain_20250729", "start": "2025-07-29", "end": "2025-07-29",
     "source": "HKO black rainstorm warning"},
    {"name": "black_rain_20250802", "start": "2025-08-02", "end": "2025-08-02",
     "source": "HKO black rainstorm warning"},
]


def hot_regimes(paths, years):
    # `wtc_TwrHumid_mean` is deliberately absent: it is tower INTERNAL
    # humidity, not ambient RH, and cannot support an icing regime. Icing is
    # detected from a power deficit at low temperature instead, which needs
    # power rather than humidity.
    spec = {"tblSCTurbine": ["wtc_AcWindSp_mean", "wtc_PrWindSp_stddev"],
            "tblSCTurTemp": ["wtc_AmbieTmp_mean"],
            "tblSCTurGrid": ["wtc_ActPower_mean"]}
    df, rep = join_families(paths["hot"], spec, years)
    print(f"  {rep['rows_after_join']:,} rows, {rep['n_stations']} turbines")
    for fam, r in rep.get("families", {}).items():
        gaps = r.get("columns_missing_in_some_files")
        if gaps:
            print(f"    {fam}: schema varies -> {gaps}")

    cols = [c for v in spec.values() for c in v]
    wide, _ = pivot_stations(df, cols)
    idx = pd.DatetimeIndex(wide["TimeStamp"]).tz_localize("UTC")
    wide = wide.set_index(idx).drop(columns=["TimeStamp"])
    wide = wide[~wide.index.duplicated(keep="first")].sort_index()

    def med(pre):
        blk = wide[[c for c in wide.columns if c.startswith(pre)]]
        return blk.median(axis=1, skipna=True) if blk.shape[1] else None

    from features import events as EV

    v = med("wtc_AcWindSp_mean")
    ti = W.turbulence_intensity(med("wtc_PrWindSp_stddev"), v)
    t = med("wtc_AmbieTmp_mean")
    p_farm = wide[[c for c in wide.columns
                   if c.startswith("wtc_ActPower_mean")]].sum(axis=1, skipna=True)
    print(f"  wind median {v.median():.2f} m/s, temp {t.median():.1f} C, "
          f"TI {np.nanmedian(ti):.3f}, farm power median {p_farm.median():,.0f} kW")

    # Curve fitted on the first 70% only; it defines both the icing deficit
    # and, through it, part of the regime labels.
    cut = int(0.7 * len(v))
    curve = EV.fit_power_curve(v.iloc[:cut].to_numpy(),
                               p_farm.iloc[:cut].to_numpy())
    expected = EV.predict_from_curve(curve, v.to_numpy())
    ice = RG.icing_indicator(t.to_numpy(), v.to_numpy(),
                             p_farm.to_numpy(), expected)
    print(f"  power curve: {len(curve)} bins fitted before "
          f"{v.index[cut].date()}; icing flagged on "
          f"{float(ice.mean()):.4f} of the record")

    wind_wide = wide[[c for c in wide.columns
                      if c.startswith("wtc_AcWindSp_mean")]]
    co = RG.farm_cut_out(wind_wide)
    print(f"  cut-out (>= 33% of turbines over 25 m/s): "
          f"{int(co.sum()):,} bins")

    rel_ti = RG.relative_turbulence(ti, v.to_numpy())
    r = RG.wind_weather_regime(v.to_numpy(), t.to_numpy(),
                               icing=ice.to_numpy(),
                               turbulence=np.where(rel_ti.to_numpy(),
                                                   RG.TI_HIGH, 0.0))
    r = pd.Series(r.to_numpy(), index=v.index)
    r[co.reindex(r.index).fillna(False).to_numpy()] = "cut_out"

    # The ramp-relevant axes, reported alongside the condition regime.
    pos = pd.Series(RG.curve_position(v.to_numpy()).to_numpy(), index=v.index)
    dv = RG.wind_change(v, pd.Timedelta("1h"))
    th = RG.wind_dynamics_thresholds(dv.iloc[:cut])
    dyn = pd.Series(RG.wind_dynamics_regime(dv.to_numpy(), th).to_numpy(),
                    index=v.index)
    print(f"  wind-change thresholds (fitted on training): "
          f"p75={th.get(0.75, float('nan')):.2f}, "
          f"p95={th.get(0.95, float('nan')):.2f} m/s per hour")
    combo = pd.Series(pos.astype(str) + " x " + dyn.astype(str), index=v.index)
    # Measured farm power curve for the figures: median normalized power in
    # 0.5 m/s bins of farm-median wind, over the full record.
    pn = p_farm / W.FARM_RATED_KW
    vb = (v // 0.5) * 0.5
    curve_tab = (pd.DataFrame({"wind_bin": vb, "p_norm": pn})
                 .dropna().groupby("wind_bin")["p_norm"]
                 .agg(p_norm_median="median", n="size").reset_index())
    return r, {"curve_position": pos, "wind_dynamics": dyn, "combined": combo,
               "_curve": curve_tab}


def hkust_regimes(paths, grid):
    merged = paths["hkust_merged"]
    extracted = os.path.join(os.path.dirname(merged), "extracted")
    rad = pd.read_csv(os.path.join(extracted, "microclimate", "PVIGR_Rad.csv"))
    rad["DateTime"] = pd.to_datetime(rad["DateTime"])
    rad = rad.set_index("DateTime").resample(grid).mean()
    idx = rad.index.tz_localize(HKUST_TZ, ambiguous="NaT", nonexistent="NaT")
    rad = rad[idx.notna()]
    rad.index = idx[idx.notna()]

    sp = solar_position(rad.index.tz_convert("UTC"), HKUST_LAT, HKUST_LON)
    el, az = sp["elevation"].to_numpy(), sp["azimuth"].to_numpy()
    doy = pd.DatetimeIndex(rad.index).dayofyear.to_numpy()
    cs_ghi = S.clearsky_ghi_haurwitz(el)
    dhi, dni = S.erbs_decomposition(cs_ghi, el, doy)
    cs_poa = S.poa_isotropic(dni, dhi, cs_ghi,
                             S.angle_of_incidence(el, az, 22.0, 180.0), 22.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        kc = np.where(cs_poa > 20.0, rad["Rad_22deg"].to_numpy() / cs_poa,
                      np.nan)
    kc = pd.Series(np.clip(kc, 0, 1.5), index=rad.index)
    # Variability over a rolling hour is what a ramp forecast must anticipate.
    kc_std = kc.rolling(4, min_periods=2).std()
    print(f"  clear-sky index median {kc.median():.3f}, "
          f"rolling-hour sd median {kc_std.median():.3f}")
    r = RG.pv_weather_regime(kc.to_numpy(), kc_std.to_numpy(), el)
    named = RG.named_event_mask(rad.index, HKUST_EVENTS, tz=HKUST_TZ)
    return pd.Series(r.to_numpy(), index=rad.index), named


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--events", default=None)
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--grid", default="15min")
    ap.add_argument("--horizon", default="1h")
    ap.add_argument("--out", default=None,
                    help="write regime_<horizon>.csv (with hours and events "
                         "per 100 h) and farm_curve.csv for make_figures.py")
    ap.add_argument("--min-events", type=int, default=30,
                    help="floor for a regime to support a held-out claim")
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    default_ev = ("ramps_hot_all/ramp_events.csv" if args.site == "hot"
                  else "ramps_hkust/ramp_events.csv")
    ev_path = args.events or os.path.join(ROOT, default_ev)
    if not os.path.exists(ev_path):
        print(f"ERROR: no events file at {ev_path}; run run_ramps.py first",
              file=sys.stderr)
        return 2

    print(f"building {args.site} weather regimes")
    if args.site == "hot":
        regime, extra = hot_regimes(paths, args.years)
        named = None
    else:
        regime, named = hkust_regimes(paths, args.grid)
        extra = None

    occ = regime.value_counts(normalize=True).sort_values(ascending=False)
    print("\nregime occupancy (fraction of the record):")
    for k, v in occ.items():
        print(f"  {k:<18} {v:7.4f}   ({int(occ.index.size and (regime == k).sum()):,} bins)")

    ev = pd.read_csv(ev_path)
    ev["onset"] = pd.to_datetime(ev["onset"], utc=True, format="mixed")
    ev = ev[ev["horizon"] == args.horizon] if "horizon" in ev else ev
    if regime.index.tz is not None:
        ev["onset"] = ev["onset"].dt.tz_convert(regime.index.tz)
    print(f"\n{len(ev):,} events at horizon {args.horizon} from "
          f"{os.path.basename(ev_path)}")

    tab = RG.regime_event_counts(regime, ev)
    if tab.empty:
        print("no events matched the regime index")
        return 0
    step_h = pd.Series(regime.index).diff().dt.total_seconds().median() / 3600
    hours = regime.value_counts() * step_h
    tab["hours"] = hours.reindex(tab.index).round(0)
    tab["per_100h"] = (100 * tab["total"] / tab["hours"]).round(2)
    print("\nramp events by weather regime and cause "
          "(hours = time in regime; per_100h = events per 100 h in it):")
    print(tab.to_string())
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        tab.to_csv(os.path.join(args.out, f"regime_{args.horizon}.csv"))
        if extra is not None and "_curve" in extra:
            extra["_curve"].to_csv(os.path.join(args.out, "farm_curve.csv"),
                                   index=False)
        print(f"  wrote {args.out}/regime_{args.horizon}.csv")

    print(f"\nregimes with >= {args.min_events} events (holdout-capable):")
    ok = tab[tab["total"] >= args.min_events]
    for r_, row in ok.iterrows():
        print(f"  {str(r_):<18} {int(row['total']):>6} events")
    thin = tab[tab["total"] < args.min_events]
    if len(thin):
        print(f"\ntoo thin for a held-out claim "
              f"({', '.join(f'{i}: {int(v)}' for i, v in thin['total'].items())})")
        print("  These regimes can still be REPORTED, but a performance claim")
        print("  conditioned on them would rest on too few events.")

    if extra is not None:
        print("\n=== ramp-relevant axes: curve position x wind dynamics ===")
        print("  Storm-force wind sits in the FLAT part of the curve, so a")
        print("  regime on wind level finds no ramps there. These axes say")
        print("  where ramps are physically possible and how fast wind moved.")
        for key in ("curve_position", "wind_dynamics", "combined"):
            t2 = RG.regime_event_counts(extra[key], ev)
            if t2.empty:
                continue
            print(f"\n  by {key}:")
            print("    " + t2.to_string().replace("\n", "\n    "))

    if named is not None and len(named):
        print("\ndocumented external events:")
        for c in named.columns:
            if c == "any_named_event":
                continue
            n_bins = int(named[c].sum())
            in_ev = int(named[c].reindex(
                pd.DatetimeIndex(ev["onset"])).fillna(False).sum())
            print(f"  {c:<24} {n_bins:>6} bins, {in_ev:>4} ramp events")
        print("  Named events are DOCUMENTED (source in the manifest), unlike")
        print("  the inferred 2022 regime boundary.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
