#!/usr/bin/env python3
"""Ramp targets on real data, with the threshold sensitivity PART VII requires.

The question this answers is not "what do the ramps look like" but "can the
evaluation protocol in PART XX actually be built". An event holdout needs
enough independent events to split; a threshold that yields a handful over the
whole record cannot support one, and that must be known before the protocol is
locked rather than discovered afterwards.

    python run_ramps.py --site hot
    python run_ramps.py --site hot --years 2016 2017 2018
    python run_ramps.py --site hkust --out ramps_hkust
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

from features import events as EV             # noqa: E402
from features import solar as S               # noqa: E402
from features import ramps as RM              # noqa: E402
from qc.loaders import (farm_series, join_families,  # noqa: E402
                        list_columns, load_family, pivot_stations)
from qc.solar import is_night, solar_position  # noqa: E402

HKUST_LAT, HKUST_LON, HKUST_TZ = 22.338, 114.264, "Asia/Hong_Kong"


def check_units(series: pd.Series, rated: float, name: str,
                tolerance: float = 3.0) -> tuple[pd.Series, float]:
    """Detect and correct a kW/MW mismatch instead of silently normalising.

    Hill of Towie reports FARM power in MW (`tblGrid.ActivePower`) and TURBINE
    power in kW (`wtc_ActPower_mean`). Normalising an MW series by a kW rating
    divides every ramp by 1,000, and the result still looks like a valid
    distribution — every percentile simply comes out tiny. It cost a full run
    to notice, so the check is explicit and loud rather than a comment.

    A plant's observed maximum should sit within a factor of a few of its
    nameplate. If it is ~1000x smaller, the series is in MW against a kW
    rating; if ~1000x larger, the reverse.
    """
    peak = float(np.nanmax(np.abs(series.to_numpy(dtype=float))))
    if peak <= 0:
        return series, 1.0
    ratio = rated / peak
    if ratio > 100.0:
        print(f"  UNIT MISMATCH on {name}: peak {peak:,.1f} against rated "
              f"{rated:,.0f} (x{ratio:,.0f}). Series is in MW, rating in kW; "
              f"converting to kW.")
        return series * 1000.0, 1000.0
    if ratio < 0.01:
        print(f"  UNIT MISMATCH on {name}: peak {peak:,.1f} against rated "
              f"{rated:,.0f}. Series appears to be in W; converting to kW.")
        return series / 1000.0, 0.001
    if not (0.5 <= 1.0 / ratio <= tolerance):
        print(f"  NOTE: {name} peak {peak:,.1f} is {1 / ratio:.2f}x rated "
              f"{rated:,.0f} — check this is expected.")
    return series, 1.0


def load_hot(paths, years):
    df, rep = load_family(paths["hot"], "tblGrid", years,
                          usecols=["TimeStamp", "Station", "ActivePower"])
    print(f"  {rep['n_rows']:,} rows from {rep['n_files']} files")
    df, st = farm_series(df, time_col="TimeStamp")
    print(f"  farm meter station {st.get('station')}")
    s = df.set_index(pd.DatetimeIndex(df["TimeStamp"]).tz_localize("UTC"))
    s = s["ActivePower"].sort_index()
    s = s[~s.index.duplicated(keep="first")]
    s, _ = check_units(s, RM.RATED_FARM_KW, "tblGrid.ActivePower")
    return {"farm": s}, RM.RATED_FARM_KW, "kW"


def load_hkust(paths, grid="15min"):
    merged = paths["hkust_merged"]
    extracted = os.path.join(os.path.dirname(merged), "extracted")
    pv = pd.read_csv(os.path.join(extracted, "power", "PV_Power.csv"))
    pv["DateTime"] = pd.to_datetime(pv["DateTime"])
    pv = pv.set_index("DateTime").resample(grid).mean()
    idx = pv.index.tz_localize(HKUST_TZ, ambiguous="NaT", nonexistent="NaT")
    pv = pv[idx.notna()]
    pv.index = idx[idx.notna()]

    # Night is absent at source; impute zero below the horizon so the dawn
    # ramp exists. Without this the largest regular ramp of every day is
    # undefined at both endpoints.
    night = is_night(pv.index.tz_convert("UTC"), HKUST_LAT, HKUST_LON, 0.0)
    n_imp = 0
    for c in pv.columns:
        fill = pv[c].isna().to_numpy() & night
        n_imp += int(fill.sum())
        pv.loc[fill, c] = 0.0
    print(f"  {len(pv):,} bins, {pv.shape[1]} channels, "
          f"{n_imp:,} night cells imputed to zero")
    out = {}
    for c in pv.columns:
        ser, _ = check_units(pv[c].dropna(), RM.RATED_OPTIMIZER_W, c)
        out[c] = ser
    return out, RM.RATED_OPTIMIZER_W, "W"


def load_hot_context(paths, years):
    """Farm-level wind, feathered fraction and availability from the turbines.

    Wind is the MEDIAN across 21 machines: `wtc_PriAnemo` is dead on all of
    them and `wtc_PrWindSp` is stuck on several, so a mean is exposed to
    exactly the faults the audit found.
    """
    # Request only what the family actually contains. The curtailment channels
    # are present in the real archive but a missing one must degrade the
    # verification, not abort the run.
    wanted = {"tblSCTurbine": ["wtc_AcWindSp_mean", "wtc_PitcPosA_mean",
                               "wtc_PowerRef_endvalue",
                               "wtc_PwrRedLowSpeed_mean"],
              "tblSCTurGrid": ["wtc_ActPower_mean", "wtc_RawPower_mean"]}
    # Request everything. `list_columns` reads only the FIRST file, and the
    # archive schema is not constant across the record — `wtc_PwrRedLowSpeed`
    # is present in 2016-01 and absent from later months. load_family now
    # tolerates that per file and reports which columns are patchy, so the
    # right move is to ask for the full set and read the report.
    spec = dict(wanted)
    df, rep = join_families(paths["hot"], spec, years)
    print(f"  context: {rep['rows_after_join']:,} rows, "
          f"{rep['n_stations']} turbines")
    for fam, r in rep.get("families", {}).items():
        gaps = r.get("columns_missing_in_some_files")
        if gaps:
            print(f"    {fam}: schema varies across the record -> {gaps}")
    for c, v in rep.get("column_completeness", {}).items():
        if v < 0.99:
            print(f"    {c:<30} complete={v:.4f}")
    wide, _ = pivot_stations(df, list(spec["tblSCTurbine"])
                             + list(spec["tblSCTurGrid"]))
    idx = pd.DatetimeIndex(wide["TimeStamp"]).tz_localize("UTC")
    wide = wide.set_index(idx).drop(columns=["TimeStamp"])
    wide = wide[~wide.index.duplicated(keep="first")].sort_index()
    def pick(pre):
        """Columns for one channel, or None when the channel is absent.

        Returning None rather than an empty frame matters: `df or None` on a
        DataFrame raises on ambiguous truthiness, and an empty frame passed
        downstream would silently produce an indicator of zero — which reads
        as 'no curtailment' when it means 'no data'.
        """
        blk = wide[[c for c in wide.columns if c.startswith(pre)]]
        return blk if blk.shape[1] else None
    ctx = EV.farm_context(pick("wtc_ActPower_mean"),
                          pick("wtc_AcWindSp_mean"),
                          pick("wtc_PitcPosA_mean"))

    # Characterise the curtailment channels before using them. Their units and
    # semantics are not documented in the field descriptions, so the
    # thresholds must be set against what the data actually contains.
    print("\n  curtailment channel characterisation (per turbine, pooled):")
    for pre, note in (("wtc_PowerRef_endvalue", "setpoint"),
                      ("wtc_RawPower_mean", "available power"),
                      ("wtc_PwrRedLowSpeed_mean", "reduction flag")):
        blk = pick(pre)
        if blk is None:
            print(f"    {pre:<26} ABSENT")
            continue
        v = blk.to_numpy(dtype=float).ravel()
        v = v[np.isfinite(v)]
        if not v.size:
            print(f"    {pre:<26} all null")
            continue
        q = np.percentile(v, [0, 1, 50, 99, 100])
        print(f"    {pre:<26} ({note}) n={v.size:,}  min={q[0]:.1f}  "
              f"p1={q[1]:.1f}  med={q[2]:.1f}  p99={q[3]:.1f}  max={q[4]:.1f}  "
              f"nonzero={np.mean(v != 0):.3f}")

    ctx["indicators"] = EV.curtailment_indicators(
        2300.0,
        power_ref=pick("wtc_PowerRef_endvalue"),
        act_power=pick("wtc_ActPower_mean"),
        raw_power=pick("wtc_RawPower_mean"),
        pwr_red=pick("wtc_PwrRedLowSpeed_mean"))
    if len(ctx["indicators"]):
        ind = ctx["indicators"]
        print("  curtailment indicators (fraction of turbines):")
        for c in ind.columns:
            print(f"    {c:<20} median {ind[c].median():.4f}  "
                  f"p99 {ind[c].quantile(0.99):.4f}  "
                  f"frac>0.2 {float((ind[c] > 0.2).mean()):.4f}")
    return ctx


def hkust_context(index, paths, grid):
    """Measured and clear-sky plane-of-array irradiance for HKUST channels.

    Clear-sky POA isolates the astronomical component of a ramp. Without it
    every sunrise counts as a weather event, and the weather-driven share at a
    PV site becomes a statement about solar geometry.
    """
    merged = paths["hkust_merged"]
    extracted = os.path.join(os.path.dirname(merged), "extracted")
    rad = pd.read_csv(os.path.join(extracted, "microclimate", "PVIGR_Rad.csv"))
    rad["DateTime"] = pd.to_datetime(rad["DateTime"])
    rad = rad.set_index("DateTime").resample(grid).mean()
    ridx = rad.index.tz_localize(HKUST_TZ, ambiguous="NaT", nonexistent="NaT")
    rad = rad[ridx.notna()]
    rad.index = ridx[ridx.notna()]
    rad = rad.reindex(index)

    # Night irradiance is NaN at source, exactly as night power is. Power gets
    # imputed to zero so the dawn ramp exists; irradiance must get the same
    # treatment or a window ending after dark has an undefined expected change
    # and the event cannot be classified. That put `undefined` at 7-37% of
    # 4 h events before this was fixed, entirely from windows crossing dusk.
    night = is_night(index.tz_convert("UTC"), HKUST_LAT, HKUST_LON, 0.0)
    for c in rad.columns:
        rad.loc[night & rad[c].isna(), c] = 0.0

    sp = solar_position(index.tz_convert("UTC"), HKUST_LAT, HKUST_LON)
    el, az = sp["elevation"].to_numpy(), sp["azimuth"].to_numpy()
    doy = pd.DatetimeIndex(index).dayofyear.to_numpy()
    cs_ghi = S.clearsky_ghi_haurwitz(el)
    dhi, dni = S.erbs_decomposition(cs_ghi, el, doy)
    return {"rad": rad, "elev": el, "azim": az, "doy": doy,
            "cs_ghi": cs_ghi, "cs_dhi": dhi, "cs_dni": dni}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--grid", default="15min",
                    help="target grid for the HKUST site")
    ap.add_argument("--channels", type=int, default=6)
    ap.add_argument("--attribute", action="store_true",
                    help="classify each event as meteorological, operational "
                         "or cut_out using per-turbine wind (Hill of Towie)")
    ap.add_argument("--train-frac", type=float, default=0.7,
                    help="fraction of the record used to fit the power curve")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    print(f"loading {args.site}")
    if args.site == "hot":
        series, rated, unit = load_hot(paths, args.years)
        horizons = RM.HORIZONS_HOT
    else:
        series, rated, unit = load_hkust(paths, args.grid)
        horizons = RM.HORIZONS_HKUST
        keep = list(series)[:args.channels]
        series = {k: series[k] for k in keep}
    print(f"  P_rated = {rated:,.0f} {unit}, {len(series)} target series")

    hk = None
    if args.attribute and args.site == "hkust":
        # Build on the UNION of every channel's index, not the first one's.
        # Each channel is dropna'd to its own coverage, so a context indexed
        # on one channel has gaps at another's timestamps — which reindexes to
        # NaN, makes the expected change undefined, and left 10-27% of 4 h
        # events unclassified for reasons that had nothing to do with the data.
        full_idx = next(iter(series.values())).index
        for sr in series.values():
            full_idx = full_idx.union(sr.index)
        hk = hkust_context(full_idx, paths, args.grid)
        print(f"  clear-sky reference built over {len(full_idx):,} bins "
              f"(union of {len(series)} channels)")

    ctx = None
    if args.attribute and args.site == "hot":
        print("loading per-turbine context for attribution")
        ctx = load_hot_context(paths, args.years)
        ctx["power"], _ = check_units(ctx["power"], RM.RATED_FARM_KW,
                                      "turbine-sum power")

    all_ev, summary = [], []
    for name, p in series.items():
        span_years = ((p.index.max() - p.index.min()).total_seconds()
                      / (365.25 * 86400))
        print(f"\n{'=' * 70}\n{name}   {p.index.min().date()} -> "
              f"{p.index.max().date()}  ({span_years:.2f} y, {len(p):,} rows)")

        for h in horizons:
            label = f"{int(h.total_seconds() // 3600)}h"
            r = RM.ramp_magnitude(p, h, rated)
            q = RM.percentile_thresholds(r, (0.90, 0.95, 0.99, 0.999))
            defined = int(r.notna().sum())
            print(f"\n  horizon {label}: {defined:,} defined origins "
                  f"({defined / max(len(r), 1):.1%} of rows)")
            print("    |R| percentiles: " + "  ".join(
                f"p{q_ * 100:g}={v:.4f}" for q_, v in q.items()))
            print(f"    R range {r.min():+.4f} .. {r.max():+.4f}, "
                  f"sd {r.std():.4f}")

            ts = RM.threshold_sensitivity(r)
            ts["events_per_year"] = ((ts["n_up_events"] + ts["n_down_events"])
                                     / max(span_years, 1e-9)).round(1)
            print(ts[["threshold", "n_up_events", "n_down_events",
                      "frac_of_defined", "events_per_year"]]
                  .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

            thr = q.get(0.99, 0.1)
            ev = RM.extract_events(p, r, thr, h, rated)

            if len(ev) and hk is not None:
                g = S.parse_channel_geometry(name)
                tilt = float(g["tilt"]) if g else 22.0
                azm = float(g["azimuth"]) if g else 180.0
                cos_aoi = S.angle_of_incidence(hk["elev"], hk["azim"], tilt, azm)
                cs_poa = pd.Series(
                    S.poa_isotropic(hk["cs_dni"], hk["cs_dhi"], hk["cs_ghi"],
                                    cos_aoi, tilt),
                    index=hk["rad"].index)
                # A structurally shaded channel loses power without the
                # reference pyranometer losing irradiance, so it reads as a
                # fault. It is not one, and `_Shd` events must not feed a
                # fault analysis. Flagged rather than relabelled: the shading
                # is real and its ramps are real.
                shaded = bool(g and g.get("shaded"))
                col = "Rad_22deg" if tilt >= 12 else "Rad_3deg"
                meas = hk["rad"][col] if col in hk["rad"] else cs_poa
                meas = meas.reindex(p.index)
                cs_poa = cs_poa.reindex(p.index)

                cut = p.index[int(args.train_frac * len(p))]
                tr = p.index < cut
                resp = EV.fit_irradiance_response(
                    meas[tr].to_numpy(), p[tr].to_numpy())
                if np.isfinite(resp):
                    ev = EV.attribute_pv_events(ev, p, meas, cs_poa, resp,
                                                rated_w=rated)
                    ev["structurally_shaded"] = shaded
                    vc = ev["cause"].value_counts()
                    print(f"    attribution (response {resp:.4f} W per W/m2, "
                          f"fitted before {cut.date()}, plane {col}):")
                    for cause, n_ in vc.items():
                        print(f"      {cause:<14} {n_:>5}  ({n_ / len(ev):.1%})")
                    if shaded:
                        n_op = int((ev["cause"] == "operational").sum())
                        print(f"      NOTE: channel is structurally shaded; "
                              f"{n_op} 'operational' events are most likely "
                              f"shading, not faults")
                    cl = int((ev["cause"] == "cloud").sum())
                    print(f"      -> {cl} cloud-driven events "
                          f"({cl / max(span_years, 1e-9):.1f}/year); diurnal "
                          f"ramps are solar geometry, not forecasting skill")

            if len(ev) and ctx is not None:
                # Fit the curve on the TRAINING split only. Fitting on the
                # whole record and then labelling test-period events leaks
                # that period's behaviour into the labels.
                cut = p.index[int(args.train_frac * len(p))]
                tr = (ctx["wind"].index < cut)
                curve = EV.fit_power_curve(ctx["wind"][tr].to_numpy(),
                                           ctx["power"][tr].to_numpy())
                ind0 = ctx.get("indicators")
                stopped = (ind0["stopped_frac"]
                           if ind0 is not None and "stopped_frac" in ind0
                           else None)
                ev = EV.attribute_events(ev, ctx["power"], ctx["wind"], curve,
                                         rated, pitch=ctx.get("feathered"),
                                         availability=ctx.get("availability"),
                                         stopped_frac=stopped)
                vc = ev["cause"].value_counts()
                print(f"    attribution (curve fitted before {cut.date()}, "
                      f"{len(curve)} bins):")
                for cause, n in vc.items():
                    print(f"      {cause:<16} {n:>5}  "
                          f"({n / len(ev):.1%})")
                met = ev[ev["cause"] == "meteorological"]
                print(f"      -> {len(met)} weather-driven events "
                      f"({len(met) / max(span_years, 1e-9):.1f}/year)")

                ind = ctx.get("indicators")
                if ind is not None and len(ind):
                    tab = EV.verify_causes(ev, ind)
                    if len(tab):
                        print("    independent check against setpoint / raw "
                              "power / reduction flag:")
                        print("      " + tab.to_string().replace("\n", "\n      "))
                        mrow = tab.loc["meteorological"] if \
                            "meteorological" in tab.index else None
                        if mrow is not None:
                            print(f"      -> {mrow['pct_curtailed']:.1f}% of "
                                  f"'meteorological' events show curtailment "
                                  f"evidence; low means the label is "
                                  f"corroborated independently")

            if len(ev):
                ev["series"], ev["horizon"] = name, label
                all_ev.append(ev)
                dn = ev[ev["direction"] == "down"]
                print(f"    at the p99 threshold {thr:.4f}: {len(ev)} events "
                      f"({len(dn)} down), median duration "
                      f"{ev['duration_h'].median():.2f} h, "
                      f"median |peak R| {ev['peak_R'].abs().median():.4f}")
                rec = ev["recovery_h"].dropna()
                if len(rec):
                    print(f"    recovery within 12 h for {len(rec)}/{len(ev)}, "
                          f"median {rec.median():.2f} h")
                summary.append({"series": name, "horizon": label,
                                "threshold_p99": round(thr, 4),
                                "events": len(ev),
                                "events_per_year": round(len(ev) / span_years, 1)})

    if summary:
        print(f"\n{'=' * 70}\nevent counts at the p99 threshold")
        print(pd.DataFrame(summary).to_string(index=False))
        print("\nPART XX needs whole events held out. Roughly 30+ events per")
        print("split is a workable floor; far fewer means the event holdout")
        print("must use a lower threshold or the claim must be weakened.")

    if args.out and all_ev:
        os.makedirs(args.out, exist_ok=True)
        ev = pd.concat(all_ev, ignore_index=True)
        ev.to_csv(os.path.join(args.out, "ramp_events.csv"), index=False)
        print(f"\nwrote {args.out}/ramp_events.csv ({len(ev):,} events)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
