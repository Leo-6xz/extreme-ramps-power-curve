#!/usr/bin/env python3
"""First causal run (STEP 9, PART IX).

Pipeline: assemble variables -> aggregate to hourly -> remove cycles -> check
assumptions -> run PCMCI+ PER REGIME -> compare graphs.

**Hourly, not 10-minute.** At 10 minutes, tau_max = 6 covers one hour, which
is shorter than any mechanism of interest, and the autocorrelation is so high
that n_eff is a tiny fraction of n. Hourly with tau_max = 6 spans six hours,
which brackets the 1-4 hour horizons the study forecasts.

**Per regime, not pooled.** Hill of Towie's operating regime changes at
2022-09 (HANDOFF 8.6) and a physical model fitted across it collapses on the
boundary-spanning fold (9c.2). A single graph fitted across the change would
mix two mechanisms. Running separately and comparing asks whether the
mechanism changed or only the operating point.

**Power is included, the ramp is not.** R(t,H) contains P(t+H) by
construction, so putting it in a lagged causal graph would hand the algorithm
the future. Power enters and the lags do the work.

    python run_causal.py --site hot
    python run_causal.py --site hkust --tau-max 4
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
from models import causal as C                    # noqa: E402
from qc.loaders import (farm_series, join_families,  # noqa: E402
                        load_family, pivot_stations)
from qc.solar import is_night, solar_position     # noqa: E402

HKUST_LAT, HKUST_LON, HKUST_TZ = 22.338, 114.264, "Asia/Hong_Kong"
REGIME_BOUNDARY = "2022-09-01"


def build_hot(paths, years, grid="1h"):
    df, _ = load_family(paths["hot"], "tblGrid", years,
                        usecols=["TimeStamp", "Station", "ActivePower"])
    df, _ = farm_series(df, time_col="TimeStamp")
    p = df.set_index(pd.DatetimeIndex(df["TimeStamp"]).tz_localize("UTC"))
    p = p["ActivePower"].sort_index()
    p = p[~p.index.duplicated(keep="first")]
    peak = float(np.nanmax(np.abs(p)))
    if peak and W.FARM_RATED_KW / peak > 100:
        print("  converting farm power MW -> kW")
        p = p * 1000.0

    spec = {"tblSCTurbine": ["wtc_AcWindSp_mean", "wtc_PrWindSp_stddev"],
            "tblSCTurTemp": ["wtc_AmbieTmp_mean"]}
    d2, _ = join_families(paths["hot"], spec, years)
    wide, _ = pivot_stations(d2, [c for v in spec.values() for c in v])
    idx = pd.DatetimeIndex(wide["TimeStamp"]).tz_localize("UTC")
    wide = wide.set_index(idx).drop(columns=["TimeStamp"])
    wide = wide[~wide.index.duplicated(keep="first")].sort_index()

    def med(pre):
        blk = wide[[c for c in wide.columns if c.startswith(pre)]]
        return blk.median(axis=1, skipna=True)

    v = med("wtc_AcWindSp_mean")
    t = med("wtc_AmbieTmp_mean")
    ti = pd.Series(W.turbulence_intensity(med("wtc_PrWindSp_stddev"), v),
                   index=v.index)
    rho = pd.Series(W.air_density(t.to_numpy()), index=t.index)

    # NO DERIVED VARIABLES. air_density is computed FROM temperature
    # (rho = p/RT), and wind_change is a difference of wind. Including both
    # members of such a pair gives PCMCI+ a deterministic relation to
    # discover: the first run returned air_density <-> temperature at
    # strength -0.999 and wind <-> wind_change at 0.971, correctly marked
    # `x-x` because there IS no causal direction between a quantity and its
    # own transformation. Those links are arithmetic, and they crowd out the
    # ones that mean something.
    #
    # Temperature is kept over density because it is measured; wind level is
    # kept over its difference because the difference is recoverable from
    # lags, which is what a lagged causal model is for.
    out = pd.DataFrame({"power": p}).join(
        pd.DataFrame({"wind": v, "turbulence": ti, "temperature": t}),
        how="inner")
    return out.resample(grid).mean().dropna(how="all")


def build_hkust(paths, grid="1h", channel=None, use_poa=False):
    merged = paths["hkust_merged"]
    ext = os.path.join(os.path.dirname(merged), "extracted")

    def rd(*parts):
        d = pd.read_csv(os.path.join(*parts))
        d["DateTime"] = pd.to_datetime(d["DateTime"])
        return d.set_index("DateTime")

    pv = rd(ext, "power", "PV_Power.csv")
    rad = rd(ext, "microclimate", "PVIGR_Rad.csv")
    wx = rd(ext, "weather", "USTAWS_Weather.csv")
    both = pv.join([rad, wx], how="outer").resample(grid).mean()
    idx = both.index.tz_localize(HKUST_TZ, ambiguous="NaT", nonexistent="NaT")
    both = both[idx.notna()]
    both.index = idx[idx.notna()]

    chans = [c for c in pv.columns if S.parse_channel_geometry(c)]
    ch = channel or chans[0]
    sp = solar_position(both.index.tz_convert("UTC"), HKUST_LAT, HKUST_LON)
    el = sp["elevation"].to_numpy()
    cs = S.clearsky_ghi_haurwitz(el)
    with np.errstate(divide="ignore", invalid="ignore"):
        kc = np.where(cs > 20, both["Rad_22deg"].to_numpy() / cs, np.nan)

    # `poa` and `clearsky_index` are near-redundant by construction: the index
    # IS poa divided by a deterministic clear-sky curve.
    #
    # Which to keep depends on how geometry is handled. WITHOUT context, keep
    # the INDEX — it has the geometry divided out, which is the point of it.
    # WITH solar_elevation supplied as an exogenous variable, keeping the
    # index reintroduces exactly the derived-variable problem removed at Hill
    # of Towie: the first context run produced `clearsky_index ->
    # solar_elevation`, which is arithmetic, not causation. So keep raw POA
    # and let PCMCI+ condition on elevation itself.
    irr = ({"poa": both["Rad_22deg"]} if use_poa
           else {"clearsky_index": np.clip(kc, 0, 1.5)})
    out = pd.DataFrame({
        "power": both[ch], **irr,
        "air_temp": both.get("Air_Temp_C"),
        "wind": both.get("WindSpeed_ms", both.get("WS_ms")),
    }, index=both.index)
    # Night carries no information about cloud, and its zeros would dominate
    # every correlation. Restrict to daylight.
    out = out[el > 10]
    print(f"  channel {ch}, daylight only: {len(out):,} rows at {grid}")
    return out.dropna(how="all")


def run_one(df, label, tau_max, alpha, min_rows=300, thin=True,
            exogenous=()):
    print(f"\n{'-' * 70}\n{label}: {len(df):,} rows, {df.shape[1]} variables")
    if len(df) < min_rows:
        print(f"  too few rows for a credible graph (<{min_rows}); skipped")
        return None

    if thin:
        # The first run reported p-values of exactly 0 at n_eff ~ 300. Those
        # are computed on n, not n_eff, which is the error
        # `effective_sample_size` exists to warn about — the warning fired and
        # the run proceeded anyway. Thinning to the decorrelation scale makes
        # nominal and effective sample size comparable, so the significance
        # PCMCI+ reports is the significance it has.
        before = len(df)
        df, stride = C.subsample_to_independence(df, target="power")
        print(f"  thinned by {stride}x to {len(df):,} rows "
              f"(from {before:,}) so p-values mean what they say")
    chk = C.check_assumptions(df, tau_max=tau_max,
                              deterministic=exogenous)
    print(chk.to_string(index=False))
    print(f"  {chk.attrs['n_tests']} conditional independence tests at "
          f"tau_max={tau_max}")
    scored = chk[chk["verdict"] != "DETERMINISTIC"]
    if (scored["verdict"] == "INSUFFICIENT").any():
        bad = list(scored[scored["verdict"] == "INSUFFICIENT"]["variable"])
        print(f"  WARNING: {bad} have fewer effective samples than tests.")
        print("  Links involving them are being read out of noise.")
        slow = [v for v in bad
                if float(chk[chk["variable"] == v]["lag1_autocorr"].iloc[0])
                > 0.9]
        if slow and exogenous:
            print(f"  {slow} remain strongly autocorrelated AFTER thinning: "
                  f"with --context the annual cycle is kept, and for a slow "
                  f"variable that cycle IS most of its information.")
            print(f"  Either drop {slow} (solar_elevation already carries the "
                  f"seasonal geometry) or run without --context so the cycle "
                  f"is removed from them.")

    # Thinning cannot create information: it makes n honest, not larger. If
    # the result is still THIN, the lever is the TEST COUNT — which is
    # n_vars^2 * tau_max — not the sample size. Say which tau_max the data
    # actually supports rather than leaving it to be worked out.
    if len(scored) and (scored["verdict"] != "OK").any():
        worst = float(scored["n_eff"].min())
        n_vars = df.shape[1]
        supported = int(worst / (10.0 * n_vars * n_vars))
        print(f"  {int((scored['verdict'] != 'OK').sum())} of {len(scored)} "
              f"non-deterministic variables are below 10 effective samples "
              f"per test.")
        if supported >= 1 and supported < tau_max:
            print(f"  At {worst:.0f} effective samples and {n_vars} variables,"
                  f" the data supports tau_max <= {supported} "
                  f"(currently {tau_max}). Rerun with --tau-max {supported}, "
                  f"or report the graph as exploratory.")
        elif supported < 1:
            print(f"  Even tau_max=1 needs {10 * n_vars * n_vars} effective "
                  f"samples and there are {worst:.0f}. This graph is "
                  f"EXPLORATORY at best; do not report links as established.")

    clean = df.dropna()
    print(f"  {len(clean):,} complete rows after dropping partial ones")
    if len(clean) < min_rows:
        print("  too few complete rows; skipped")
        return None
    la = None
    if exogenous:
        present = [v for v in exogenous if v in clean.columns]
        if present:
            la = C.exogenous_constraints(list(clean.columns), present, tau_max)
            print(f"  {len(present)} exogenous variables constrained: "
                  f"no link may point into {present}")
    res = C.run_pcmci(clean, tau_max=tau_max, alpha=alpha,
                      link_assumptions=la)
    links = C.summarise_links(res, list(clean.columns))

    if getattr(run_one, "_bootstrap", 0):
        nb = run_one._bootstrap
        print(f"\n  block bootstrap, {nb} resamples, block "
              f"{run_one._boot_block}:")
        try:
            st = C.bootstrap_graph_stability(
                clean, n_boot=nb, block=run_one._boot_block,
                tau_max=tau_max, alpha=alpha, link_assumptions=la)
            sm = C.summarise_stability(st)
            print(f"    {sm['n_resamples']} resamples completed, "
                  f"{sm['n_links_seen']} distinct links seen, "
                  f"{sm['n_stable']} stable at >= 80%")
            if sm["stable_links"]:
                print(f"    stable: {sm['stable_links']}")
            print(f"    lagged CROSS-VARIABLE links seen in any resample: "
                  f"{sm['lagged_cross_variable_ever_seen']}"
                  + (f" (max frequency "
                     f"{sm['max_frequency_lagged_cross']:.2f})"
                     if sm["lagged_cross_variable_ever_seen"] else ""))
            if sm["negative_result_robust"]:
                print("    -> the negative result is ROBUST to resampling: "
                      "no lagged cross-variable structure appears reliably")
            else:
                print("    -> a lagged cross-variable link DOES appear across "
                      "resamples; the negative result does not hold")
            links.attrs["stability"] = st
        except (ValueError, ImportError) as e:
            print(f"    bootstrap skipped: {e}")
    print(f"\n  {len(links)} links:")
    if len(links):
        print("    " + links.to_string(index=False).replace("\n", "\n    "))
    return links


def compare(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str):
    """Which links appear in one regime and not the other."""
    if a is None or b is None or a.empty or b.empty:
        print("\ncannot compare: one regime produced no graph")
        return
    key = ["source", "target", "lag"]
    sa = set(map(tuple, a[key].to_numpy()))
    sb = set(map(tuple, b[key].to_numpy()))
    print(f"\n{'=' * 70}\nGRAPH COMPARISON")
    print(f"  {name_a}: {len(sa)} links     {name_b}: {len(sb)} links")
    print(f"  shared: {len(sa & sb)}")
    only_a, only_b = sorted(sa - sb), sorted(sb - sa)
    if only_a:
        print(f"  only in {name_a}:")
        for s_, t_, l_ in only_a:
            print(f"    {s_} -> {t_} (lag {l_})")
    if only_b:
        print(f"  only in {name_b}:")
        for s_, t_, l_ in only_b:
            print(f"    {s_} -> {t_} (lag {l_})")
    jac = len(sa & sb) / max(len(sa | sb), 1)
    print(f"  Jaccard similarity {jac:.3f}")
    print("\n  A low similarity means the MECHANISM differs between regimes,")
    print("  not merely the operating point — a stronger claim than the")
    print("  baseline evidence, which speaks only to predictability.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--grid", default="1h")
    ap.add_argument("--tau-max", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--channel", default=None)
    ap.add_argument("--no-deseason", action="store_true")
    ap.add_argument("--drop", nargs="*", default=(),
                    help="variables to exclude, e.g. slow ones dominated by "
                         "a cycle that solar_elevation already supplies")
    ap.add_argument("--context", action="store_true",
                    help="supply the diurnal/annual cycle as EXOGENOUS "
                         "variables to condition on, instead of removing it")
    ap.add_argument("--nasa", default=None,
                    help="NASA POWER csv for exogenous reanalysis drivers")
    ap.add_argument("--no-thin", action="store_true",
                    help="skip decorrelation thinning (p-values then reflect "
                         "n, not effective n)")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="block-bootstrap resamples for graph stability; the "
                         "negative result needs this more than a positive "
                         "one would")
    ap.add_argument("--boot-block", type=int, default=48)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    print(f"building {args.site} variables at {args.grid}")
    df = (build_hot(paths, args.years, args.grid) if args.site == "hot"
          else build_hkust(paths, args.grid, args.channel,
                           use_poa=args.context))
    if args.drop:
        keep = [c for c in df.columns if c not in set(args.drop)]
        print(f"  dropping {list(args.drop)}")
        df = df[keep]
    print(f"  {len(df):,} rows, variables: {list(df.columns)}")

    exogenous: list[str] = []

    # These are NOT alternatives, and treating them as such cost sample size.
    # Deseasonalising removes the shared periodic component from the
    # ENDOGENOUS variables — which is what stops PCMCI+ finding dense spurious
    # structure, and which also collapses their decorrelation time from days
    # to hours, buying back effective samples. Supplying solar_elevation as an
    # EXOGENOUS variable does something different: it gives the algorithm a
    # fixed point that cannot be an effect, which is what orients
    # contemporaneous links.
    #
    # Measured: with context alone the hourly stride was 78; deseasonalised it
    # was 46. Doing both keeps the short stride AND the orientation anchor.
    if args.context:
        # CONDITION on the cycle rather than removing it. Deseasonalising
        # blinds PCMCI+ to the strongest structure in the data; supplying it
        # as exogenous lets the algorithm condition on it AND use it to orient
        # other links, because a variable that cannot be an effect breaks
        # contemporaneous ties that would otherwise stay `o-o`.
        lat, lon = ((57.4992, -3.0867) if args.site == "hot"
                    else (HKUST_LAT, HKUST_LON))
        ctx = C.cycle_context(df.index, lat, lon)
        df = df.join(ctx, how="left")
        exogenous += list(ctx.columns)
        print(f"  cycle supplied as {len(ctx.columns)} exogenous variables: "
              f"{list(ctx.columns)}")

    if not args.no_deseason:
        # Endogenous variables only: an exogenous cycle variable must keep its
        # cycle, since the cycle IS what it contributes.
        endo = [c for c in df.columns if c not in set(exogenous)]
        resid, cycle = C.deseasonalise(df[endo], diurnal=True, annual=True)
        df = df.assign(**{c: resid[c] for c in endo})
        print(f"  cycles removed from {len(endo)} endogenous variables; "
              f"cycle sd: "
              + ", ".join(f"{c}={cycle[c].std():.3g}" for c in cycle.columns))

    if args.nasa and os.path.exists(args.nasa):
        # Reanalysis is EXOGENOUS by construction: it is a model output, not
        # a plant measurement, so nothing at the farm can cause it. That makes
        # it an ideal orientation anchor — and see HANDOFF 3.2, it is
        # perfect-prognosis, not available at forecast time.
        nasa = pd.read_csv(args.nasa)
        tcol = next((c for c in nasa.columns
                     if c.lower() in ("datetime", "time", "date")), None)
        if tcol:
            nasa[tcol] = pd.to_datetime(nasa[tcol], utc=True)
            nasa = nasa.set_index(tcol).resample(args.grid).mean()
            keep = [c for c in ("PS", "PRECTOTCORR", "T2M", "WS10M")
                    if c in nasa.columns]
            if keep:
                nasa = nasa[keep].add_prefix("nasa_")
                df = df.join(nasa, how="left")
                exogenous += list(nasa.columns)
                print(f"  NASA POWER exogenous drivers: {list(nasa.columns)}")
                print("  NOTE: reanalysis is PERFECT-PROGNOSIS (HANDOFF 3.2) — "
                      "not available at forecast origin.")
        else:
            print("  NASA file has no recognisable time column; skipped")

    if exogenous:
        print(f"  {len(exogenous)} exogenous variables: nothing may point "
              f"into them, which gives PCMCI+ fixed points to orient against")

    run_one._bootstrap = args.bootstrap
    run_one._boot_block = args.boot_block

    results = {}
    if args.site == "hot":
        b = pd.Timestamp(REGIME_BOUNDARY, tz="UTC")
        if df.index[0] < b < df.index[-1]:
            results["pre2022-09"] = run_one(df[df.index < b], "PRE 2022-09",
                                            args.tau_max, args.alpha,
                                            thin=not args.no_thin,
                                            exogenous=exogenous)
            results["post2022-09"] = run_one(df[df.index >= b], "POST 2022-09",
                                             args.tau_max, args.alpha,
                                             thin=not args.no_thin,
                                             exogenous=exogenous)
            compare(results.get("pre2022-09"), results.get("post2022-09"),
                    "pre2022-09", "post2022-09")
        else:
            results["all"] = run_one(df, "ALL", args.tau_max, args.alpha,
                                     thin=not args.no_thin,
                                     exogenous=exogenous)
    else:
        results["all"] = run_one(df, "ALL", args.tau_max, args.alpha,
                                 thin=not args.no_thin,
                                 exogenous=exogenous)

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for k, v in results.items():
            if v is not None and len(v):
                v.to_csv(os.path.join(args.out, f"links_{k}.csv"), index=False)
        print(f"\nwrote {args.out}/links_*.csv")

    print("\nReminders when reading this graph:")
    print("  '-->' is a directed claim; 'o-o' means the direction is")
    print("  UNDETERMINED; '<->' means PCMCI+ is implying a LATENT COMMON")
    print("  CAUSE, which here is most likely synoptic weather — unobserved")
    print("  unless supplied, and a stated limitation either way.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
