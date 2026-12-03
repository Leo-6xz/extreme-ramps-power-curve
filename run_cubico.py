#!/usr/bin/env python3
"""Regime replication at Kelmarsh and Penmanshiel (revision analysis A6).

Answers Reviewer 2, comment 3. Runs the Hill of Towie ramp, attribution and
regime pipeline UNCHANGED on the Cubico open archives: the same
`features.ramps`, `features.events` and `features.regimes` calls, in the same
order, as run_ramps.py --attribute and run_regimes.py. Only the loader
differs (revision/cubico.py), and the farm rating comes from the static file.

    python run_cubico.py --farm Kelmarsh    --data D:/cubico/kelmarsh \
        --static D:/cubico/Kelmarsh_WT_static.csv --out a6_kelmarsh
    python run_cubico.py --farm Penmanshiel --data D:/cubico/penmanshiel \
        --static D:/cubico/Penmanshiel_WT_static.csv \
        --meter D:/cubico/Device_Data_Penmanshiel_PMU_2018-01-01_-_2023-01-01_1058.csv \
        --out a6_penmanshiel

Differences from Hill of Towie that the run REPORTS rather than hides:
  * farm power is the turbine sum (Hill of Towie used the farm meter); with
    --meter the sum is compared with the PMU / grid meter over their overlap
  * the pitch channel is empty in at least the 2016 Penmanshiel files, so the
    `feathered` attribution input may be absent; stopped_frac still is not
  * the regime thresholds in features.regimes were set for the SWT-2.3-82;
    the fitted MM82/MM92 curve is printed so they can be checked
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from features import events as EV                 # noqa: E402
from features import ramps as RM                  # noqa: E402
from features import regimes as RG                # noqa: E402
from revision import cubico as CB                 # noqa: E402


def _hardcoded_rating_warning():
    """Hill of Towie constants inside shared feature code would silently
    mis-scale a 2,050 kW turbine. Look for them before trusting a result."""
    hits = []
    for mod in (EV, RM, RG):
        src = inspect.getsource(mod)
        for lit in ("2300", "2.3e3", "48300", "48.3"):
            if lit in src:
                hits.append(f"{mod.__name__}: literal {lit}")
    if hits:
        print("  CHECK: Hill of Towie ratings appear in shared code:")
        for h in hits:
            print(f"    {h}")
        print("  Overridden below: RM.RATED_* are set to this farm and every "
              "function with a rated_turbine_kw argument gets this farm's rating.")


def _with_rating(fn, rated_turb):
    """fn with rated_turbine_kw bound when its signature has that argument."""
    if "rated_turbine_kw" in inspect.signature(fn).parameters:
        return lambda *a, **k: fn(*a, rated_turbine_kw=rated_turb, **k)
    return fn


def _static(path, farm):
    st = pd.read_csv(path).dropna(how="all")
    st = st[st["Wind Farm"].astype(str).str.lower() == farm.lower()]
    kw = st["Rated power (kW)"].astype(float)
    if kw.nunique() != 1:
        raise ValueError(f"mixed turbine ratings in {path}: {sorted(kw.unique())}")
    print(f"  static file: {len(st)} turbines, {st['Model'].iloc[0]}, "
          f"{kw.iloc[0]:,.0f} kW each, farm {kw.sum() / 1000:.2f} MW, hub "
          f"{sorted(st['Hub Height (m)'].unique())} m, rotor "
          f"{sorted(st['Rotor Diameter (m)'].unique())} m")
    return float(kw.iloc[0]), len(st)


def _fitted_rated_speed(curve_v, curve_p, rated):
    p = np.asarray(curve_p, float) / rated
    v = np.asarray(curve_v, float)
    ok = np.where(p >= 0.95)[0]
    return float(v[ok[0]]) if ok.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", required=True, choices=["Kelmarsh", "Penmanshiel"])
    ap.add_argument("--data", required=True, help="folder with Turbine_Data_*.csv")
    ap.add_argument("--static", required=True, help="<farm>_WT_static.csv")
    ap.add_argument("--meter", nargs="*", default=(),
                    help="PMU / grid-meter Device_Data files for a cross-check")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--min-reporting", type=float, default=0.8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print(f"loading {args.farm}")
    # Check meter paths BEFORE the slow turbine load, and skip a missing one
    # rather than failing after minutes of loading: the meter is a cross-check,
    # not an input.
    meters = []
    for mp in args.meter:
        if os.path.exists(mp):
            meters.append(mp)
        else:
            print(f"  WARNING: meter file not found, skipped: {mp}")
    _hardcoded_rating_warning()
    rated_turb, n_static = _static(args.static, args.farm)
    tb = CB.load_farm(args.data, args.farm)
    # features.ramps holds Hill of Towie ratings as module constants and
    # features.events uses 2300 kW as a default argument. Point both at THIS
    # farm, so nothing falls back on the Hill of Towie values.
    RM.RATED_TURBINE_KW = rated_turb
    RM.RATED_FARM_KW = rated_turb * len(tb)
    if len(tb) != n_static:
        print(f"  NOTE: {len(tb)} turbines have data, static file lists "
              f"{n_static}; the farm rating uses the turbines with data")
    farm = CB.farm_series(tb, rated_turb, min_reporting=args.min_reporting)
    rated = rated_turb * len(tb)
    p = farm["p_kw"].dropna()
    span = (p.index.max() - p.index.min()).total_seconds() / (365.25 * 86400)
    print(f"  farm: {len(tb)} turbines, rated {rated:,.0f} kW, "
          f"{p.index.min().date()} -> {p.index.max().date()} ({span:.2f} y), "
          f"{farm['p_kw'].isna().mean():.1%} of bins below "
          f"{args.min_reporting:.0%} reporting")

    for mp in meters:
        m = CB.load_meter(mp).reindex(p.index)
        both = pd.concat([p, m], axis=1).dropna()
        both = both[both["meter_kw"] > 0.02 * rated]
        if len(both) < 1000:
            print(f"  meter {os.path.basename(mp)}: {len(both)} overlapping "
                  f"bins, too few to compare")
            continue
        r = np.corrcoef(both.iloc[:, 0], both["meter_kw"])[0, 1]
        ratio = float((both.iloc[:, 0] / both["meter_kw"]).median())
        print(f"  meter {os.path.basename(mp)}: {len(both):,} bins, r={r:.4f}, "
              f"median turbine-sum / meter = {ratio:.3f}")

    # ------------------------------------------------ ramps + attribution
    for name in ("farm_context", "attribute_events", "icing_indicator"):
        for mod in (EV, RG):
            if hasattr(mod, name):
                setattr(mod, name, _with_rating(getattr(mod, name), rated_turb))
    ctx = EV.farm_context(CB.wide(tb, "p_kw"), CB.wide(tb, "wind_ms"),
                          CB.wide(tb, "pitch_deg"))
    ctx["indicators"] = EV.curtailment_indicators(
        rated_turbine_kw=rated_turb, power_ref=CB.wide(tb, "setpoint_kw"),
        act_power=CB.wide(tb, "p_kw"), raw_power=None, pwr_red=None)
    cut = p.index[int(args.train_frac * len(p))]
    tr = ctx["wind"].index < cut
    curve = EV.fit_power_curve(ctx["wind"][tr].to_numpy(),
                               ctx["power"][tr].to_numpy())
    ind0 = ctx.get("indicators")
    stopped = (ind0["stopped_frac"] if ind0 is not None and len(ind0)
               and "stopped_frac" in ind0 else farm["stopped_frac"])

    all_ev = []
    for h in RM.HORIZONS_HOT:
        label = f"{int(h.total_seconds() // 3600)}h"
        r = RM.ramp_magnitude(p, h, rated)
        q = RM.percentile_thresholds(r, (0.90, 0.95, 0.99, 0.999))
        thr = q.get(0.99, 0.1)
        ev = RM.extract_events(p, r, thr, h, rated)
        if not len(ev):
            continue
        ev = EV.attribute_events(ev, ctx["power"], ctx["wind"], curve, rated,
                                 pitch=ctx.get("feathered"),
                                 availability=ctx.get("availability"),
                                 stopped_frac=stopped)
        vc = ev["cause"].value_counts()
        print(f"\n  {label}: p99 {thr:.4f}, {len(ev)} events; "
              + ", ".join(f"{k} {v}" for k, v in vc.items()))
        ev["series"], ev["horizon"] = args.farm, label
        all_ev.append(ev)
    if not all_ev:
        print("no events")
        return 1
    ev_all = pd.concat(all_ev, ignore_index=True)

    # ------------------------------------------------------------ regimes
    v, t = farm["wind_ms"], farm.get("temp_c")
    if t is None:
        t = pd.Series(np.nan, index=v.index)
    ti = farm["ti"] if "ti" in farm else pd.Series(np.nan, index=v.index)
    p_farm = farm["p_kw"]
    ncut = int(args.train_frac * len(v))
    curve_r = EV.fit_power_curve(v.iloc[:ncut].to_numpy(),
                                 p_farm.iloc[:ncut].to_numpy())
    expected = EV.predict_from_curve(curve_r, v.to_numpy())
    vb = (v // 0.5) * 0.5
    med = farm["p_norm"].groupby(vb).median()
    hit = med[med >= 0.95]
    print(f"\n  measured farm curve (median p_norm by 0.5 m/s bin) first reaches "
          f"95% of rated at {hit.index.min() if len(hit) else float('nan'):.1f} m/s")
    hi = med[(med.index >= 15) & (med.index < 25)]
    print("  above 15 m/s: " + ", ".join(f"{k:.1f}:{x:.2f}" for k, x in hi.items()))
    ice = RG.icing_indicator(t.to_numpy(), v.to_numpy(), p_farm.to_numpy(),
                             expected)
    co = RG.farm_cut_out(CB.wide(tb, "wind_ms"))
    rel_ti = RG.relative_turbulence(ti.to_numpy(), v.to_numpy())
    reg = RG.wind_weather_regime(v.to_numpy(), t.to_numpy(),
                                 icing=np.asarray(ice),
                                 turbulence=np.where(np.asarray(rel_ti),
                                                     RG.TI_HIGH, 0.0))
    reg = pd.Series(np.asarray(reg), index=v.index)
    reg[co.reindex(reg.index).fillna(False).to_numpy()] = "cut_out"
    pos = pd.Series(np.asarray(RG.curve_position(v.to_numpy())), index=v.index)
    dv = RG.wind_change(v, pd.Timedelta("1h"))
    th = RG.wind_dynamics_thresholds(dv.iloc[:ncut])
    print(f"  wind-change thresholds (training): p75={th.get(0.75, np.nan):.2f}, "
          f"p95={th.get(0.95, np.nan):.2f} m/s per hour")

    tables = {}
    for hz in sorted(ev_all["horizon"].unique()):
        e = ev_all[ev_all["horizon"] == hz].copy()
        e["onset"] = pd.to_datetime(e["onset"], utc=True, format="mixed")
        tab = RG.regime_event_counts(reg, e)
        step_h = pd.Series(v.index).diff().dt.total_seconds().median() / 3600
        hours = reg[farm["p_kw"].notna().to_numpy()].value_counts() * step_h
        tab["hours"] = hours.reindex(tab.index).round(0)
        tab["per_100h"] = (100 * tab["total"] / tab["hours"]).round(2)
        print(f"\n  {hz}: ramp events by weather regime and cause "
              f"(hours = time in regime with valid farm power)")
        print("    " + tab.to_string().replace("\n", "\n    "))
        tables[f"regime_{hz}"] = tab
        # Table 6b second column: share of events in each curve position whose
        # hourly wind change was below the training p95
        on = pd.DatetimeIndex(e["onset"])
        e["position"] = pos.reindex(on, method="nearest").to_numpy()
        e["abs_dv"] = dv.abs().reindex(on, method="nearest").to_numpy()
        p95 = th.get(0.95, np.nan)
        sh = (e.groupby("position")
              .agg(events=("abs_dv", "size"),
                   below_p95=("abs_dv", lambda x: float(np.mean(x < p95)))))
        print(f"    share of events with |dv| below p95 ({p95:.2f} m/s/h), "
              f"by curve position:")
        print("    " + sh.round(3).to_string().replace("\n", "\n    "))
        tables[f"position_{hz}"] = sh

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        ev_all.to_csv(os.path.join(args.out, "ramp_events.csv"), index=False)
        farm.to_csv(os.path.join(args.out, "farm_10min.csv"))
        for k, tdf in tables.items():
            tdf.to_csv(os.path.join(args.out, f"{k}.csv"))
        print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
