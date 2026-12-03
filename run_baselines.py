#!/usr/bin/env python3
"""The baseline table (STEP 8, PART XIX).

Every later result is compared against this. Four references per site, scored
on a held-out period, per horizon and per regime:

    persistence        R = 0. Nothing changes. Hard to beat at short horizons
                       and the honest thing to beat.
    climatology        the training mean by hour of day.
    physics_persist    WIND: correct current power onto the empirical curve,
                       then persist wind. Captures the fact that power sitting
                       off-curve (curtailed, transient) should return to it.
                       PV: clear-sky persistence — the clear-sky index
                       persists, so the sun is handled by construction.

Plain persistence is deliberately NOT the headline reference for PV: it fails
at every sunrise, and the 4 h horizon at HKUST is 25-82% diurnal, so beating
it there would demonstrate only that the model knows the sun rises.

Everything with parameters is fitted on TRAINING data and scored on TEST.
The regime composition of both splits is printed, because Hill of Towie's
event mix changes at 2022-09 and a train/test gap partly reflects composition
rather than skill.

    python run_baselines.py --site hot --years 2016 2017 2018
    python run_baselines.py --site hkust --channels 4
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

from features import events as EV                # noqa: E402
from features import ramps as RM                 # noqa: E402
from features import regimes as RG               # noqa: E402
from features import solar as S                  # noqa: E402
from models import baselines as B                # noqa: E402
from models import metrics as MT                 # noqa: E402
from models import splits as SP                  # noqa: E402
from qc.loaders import (farm_series, join_families,  # noqa: E402
                        load_family, pivot_stations)
from qc.solar import is_night, solar_position    # noqa: E402

HKUST_LAT, HKUST_LON, HKUST_TZ = 22.338, 114.264, "Asia/Hong_Kong"
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
REGIME_BOUNDARY = "2022-09-01"


def check_units(series, rated, name):
    peak = float(np.nanmax(np.abs(series.to_numpy(dtype=float))))
    if peak > 0 and rated / peak > 100.0:
        print(f"  unit mismatch on {name}: converting MW to kW")
        return series * 1000.0
    return series


def load_hot(paths, years):
    df, rep = load_family(paths["hot"], "tblGrid", years,
                          usecols=["TimeStamp", "Station", "ActivePower"])
    df, _ = farm_series(df, time_col="TimeStamp")
    p = df.set_index(pd.DatetimeIndex(df["TimeStamp"]).tz_localize("UTC"))
    p = p["ActivePower"].sort_index()
    p = p[~p.index.duplicated(keep="first")]
    p = check_units(p, RM.RATED_FARM_KW, "tblGrid.ActivePower")

    spec = {"tblSCTurbine": ["wtc_AcWindSp_mean"]}
    d2, _ = join_families(paths["hot"], spec, years)
    wide, _ = pivot_stations(d2, ["wtc_AcWindSp_mean"])
    idx = pd.DatetimeIndex(wide["TimeStamp"]).tz_localize("UTC")
    wide = wide.set_index(idx).drop(columns=["TimeStamp"])
    wide = wide[~wide.index.duplicated(keep="first")].sort_index()
    v = wide.median(axis=1, skipna=True).reindex(p.index)
    print(f"  {len(p):,} origins, wind median {v.median():.2f} m/s")
    return {"farm": p}, {"farm": v}, RM.RATED_FARM_KW


def load_hkust(paths, grid, n_channels):
    merged = paths["hkust_merged"]
    ext = os.path.join(os.path.dirname(merged), "extracted")
    pv = pd.read_csv(os.path.join(ext, "power", "PV_Power.csv"))
    pv["DateTime"] = pd.to_datetime(pv["DateTime"])
    pv = pv.set_index("DateTime").resample(grid).mean()
    idx = pv.index.tz_localize(HKUST_TZ, ambiguous="NaT", nonexistent="NaT")
    pv = pv[idx.notna()]
    pv.index = idx[idx.notna()]

    night = is_night(pv.index.tz_convert("UTC"), HKUST_LAT, HKUST_LON, 0.0)
    for c in pv.columns:
        pv.loc[pv[c].isna().to_numpy() & night, c] = 0.0

    sp = solar_position(pv.index.tz_convert("UTC"), HKUST_LAT, HKUST_LON)
    el, az = sp["elevation"].to_numpy(), sp["azimuth"].to_numpy()
    doy = pd.DatetimeIndex(pv.index).dayofyear.to_numpy()
    cs_ghi = S.clearsky_ghi_haurwitz(el)
    dhi, dni = S.erbs_decomposition(cs_ghi, el, doy)

    chans = [c for c in pv.columns if S.parse_channel_geometry(c)][:n_channels]
    power, clearsky = {}, {}
    for c in chans:
        g = S.parse_channel_geometry(c)
        cos_aoi = S.angle_of_incidence(el, az, float(g["tilt"]),
                                       float(g["azimuth"]))
        poa = S.poa_isotropic(dni, dhi, cs_ghi, cos_aoi, float(g["tilt"]))
        power[c] = pv[c].dropna()
        # clear-sky POWER, in the same units as the channel
        clearsky[c] = pd.Series(poa * S.OPTIMIZER_AREA_M2 * S.MODULE_EFF_STC,
                                index=pv.index).reindex(power[c].index)
    print(f"  {len(chans)} channels, {len(pv):,} bins")
    return power, clearsky, S.OPTIMIZER_W if hasattr(S, "OPTIMIZER_W") \
        else S.OPTIMIZER_WP


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--grid", default="15min")
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=0.7,
                    help="single chronological split (secondary protocol)")
    ap.add_argument("--folds", type=int, default=0,
                    help="rolling-origin folds (PRIMARY protocol). 0 uses the "
                         "single chronological split instead")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    print(f"loading {args.site}")
    if args.site == "hot":
        power, aux, rated = load_hot(paths, args.years)
    else:
        power, aux, rated = load_hkust(paths, args.grid, args.channels)
    print(f"  P_rated = {rated:,.0f}")

    def score_split(name, p, train, test_mask, label, aux_map):
        """Score every baseline on one train/test split. Returns rows."""
        out = []
        if args.site == "hot":
            v = aux_map[name]
            curve = EV.fit_power_curve(v[train].to_numpy(), p[train].to_numpy())
            on_curve = pd.Series(EV.predict_from_curve(curve, v.to_numpy()),
                                 index=p.index)
        else:
            cs = aux_map[name]
        for h in RM.HORIZONS_HOT:
            lab = f"{int(h.total_seconds() // 3600)}h"
            r = RM.ramp_magnitude(p, h, rated)
            elig = r.notna().to_numpy()
            fc = {"persistence": B.persistence_ramp(p.index).to_numpy()}
            clim = B.fit_climatology(r[train & elig], by=("hour",))
            fc["climatology"] = B.apply_climatology(p.index, clim).to_numpy()
            if args.site == "hot":
                fc["physics_persist"] = ((on_curve - p) / rated).to_numpy()
            else:
                fc["physics_persist"] = B.clearsky_persistence_ramp(
                    p, cs, h, rated).to_numpy()
            common = test_mask & elig
            for pred in fc.values():
                common = common & np.isfinite(np.asarray(pred, dtype=float))
            ref = MT.deterministic(r.to_numpy(), fc["persistence"], common)
            for fname, pred in fc.items():
                m = MT.deterministic(r.to_numpy(), pred, common)
                if not m.get("n"):
                    continue
                out.append({"series": name[:30], "split": label,
                            "horizon": lab, "baseline": fname, "n": m["n"],
                            "mae": m["mae"], "rmse": m["rmse"],
                            "bias": m["bias"],
                            "skill_vs_persist": MT.skill_score(m["rmse"],
                                                               ref["rmse"])})
        return out

    rows = []
    for name, p in power.items():
        if args.folds:
            # PRIMARY protocol. Every fold trains strictly on its own past, so
            # each is a valid temporal holdout; across folds the test periods
            # cover both operating regimes, which a single chronological split
            # cannot do.
            reg = None
            if args.site == "hot":
                b = pd.Timestamp(REGIME_BOUNDARY, tz="UTC")
                if p.index[0] < b < p.index[-1]:
                    reg = RG.regime_indicator(
                        p.index, [b], labels=["pre2022-09", "post2022-09"])
            folds = list(SP.rolling_origin(
                p.index, n_folds=args.folds,
                gap=max(RM.HORIZONS_HOT)))
            desc = SP.describe_folds(p.index, folds, reg)
            print(f"\n{'=' * 70}\n{name}: {len(folds)} rolling-origin folds")
            print(desc.to_string(index=False))
            if reg is not None and "spans_boundary" in desc:
                n_span = int(desc["spans_boundary"].sum())
                print(f"  {n_span} fold(s) span the 2022-09 regime boundary — "
                      f"those measure generalisation ACROSS it, which is the "
                      f"hardest case and the one deployment faces.")
            for train, test, info in folds:
                rows += score_split(name, p, train, test,
                                    f"fold{info['fold']}", aux)
            continue

        cut_i = int(args.train_frac * len(p))
        cut = p.index[cut_i]
        train = p.index < cut
        print(f"\n{'=' * 70}\n{name}\n  train {p.index[0].date()} to "
              f"{cut.date()} ({int(train.sum()):,}), test to "
              f"{p.index[-1].date()} ({int((~train).sum()):,})")

        # Hill of Towie changes operating regime at 2022-09 (see HANDOFF 8.6).
        # A chronological split can put train and test on opposite sides of
        # it, and then part of any train/test difference is COMPOSITION rather
        # than difficulty. Report the split rather than leaving it implicit.
        op = None
        if args.site == "hot":
            b = pd.Timestamp(REGIME_BOUNDARY, tz="UTC")
            if p.index[0] < b < p.index[-1]:
                op = RG.regime_indicator(p.index, [b],
                                         labels=["pre2022-09", "post2022-09"])
                tr_mix = op[train].value_counts(normalize=True)
                te_mix = op[~train].value_counts(normalize=True)
                print("  operating regime split (see HANDOFF 8.6):")
                for k in ("pre2022-09", "post2022-09"):
                    print(f"    {k:<14} train {tr_mix.get(k, 0.0):6.1%}   "
                          f"test {te_mix.get(k, 0.0):6.1%}")
                if te_mix.get("pre2022-09", 0.0) < 0.05:
                    print("    WARNING: test is almost entirely ONE regime.")
                    print("    Skill measured here is skill on that regime,")
                    print("    not on the record as a whole.")

        if args.site == "hot":
            v = aux[name]
            curve = EV.fit_power_curve(v[train].to_numpy(),
                                       p[train].to_numpy())
            on_curve = pd.Series(EV.predict_from_curve(curve, v.to_numpy()),
                                 index=p.index)
            reg = pd.Series(
                RG.curve_position(v.to_numpy()).to_numpy(), index=p.index)
            print(f"  power curve: {len(curve)} bins")
        else:
            cs = aux[name]
            reg = None

        for h in RM.HORIZONS_HOT:
            lab = f"{int(h.total_seconds() // 3600)}h"
            r = RM.ramp_magnitude(p, h, rated)
            elig = r.notna().to_numpy()

            fc = {"persistence": B.persistence_ramp(p.index).to_numpy()}

            clim = B.fit_climatology(r[train & elig], by=("hour",))
            fc["climatology"] = B.apply_climatology(p.index, clim).to_numpy()

            if args.site == "hot":
                # correct onto the curve, then persist wind
                fc["physics_persist"] = ((on_curve - p) / rated).to_numpy()
            else:
                fc["physics_persist"] = B.clearsky_persistence_ramp(
                    p, cs, h, rated).to_numpy()

            # EVERY baseline is scored on the SAME samples. Scoring one on a
            # subset of another's population manufactures skill invisibly:
            # clear-sky persistence was undefined at night, so it was
            # previously judged on ~half the samples its references used, and
            # the comparison was meaningless.
            common = (~train) & elig
            for pred in fc.values():
                common = common & np.isfinite(np.asarray(pred, dtype=float))
            dropped = int(((~train) & elig).sum() - common.sum())
            if dropped:
                print(f"  {lab}: {dropped:,} test samples excluded — at least "
                      f"one baseline is undefined there; all are scored on "
                      f"the remaining {int(common.sum()):,}")
            test = common
            ref = MT.deterministic(r.to_numpy(), fc["persistence"], test,
                                   normaliser=1.0)
            for fname, pred in fc.items():
                m = MT.deterministic(r.to_numpy(), pred, test, normaliser=1.0)
                if not m.get("n"):
                    continue
                ev = MT.event_scores(r.to_numpy(), pred,
                                     float(np.nanquantile(
                                         np.abs(r[test]), 0.99)), test)
                rows.append({"series": name[:34], "horizon": lab,
                             "baseline": fname, "n": m["n"],
                             "mae": m["mae"], "rmse": m["rmse"],
                             "bias": m["bias"],
                             "skill_vs_persist": MT.skill_score(
                                 m["rmse"], ref["rmse"]),
                             "POD": ev.get("POD"), "FAR": ev.get("FAR"),
                             "CSI": ev.get("CSI")})

            # probabilistic: residual quantiles of the best deterministic
            best = min((k for k in fc),
                       key=lambda k: MT.deterministic(
                           r.to_numpy(), fc[k], train & elig)["rmse"])
            tab = B.residual_quantiles(r.to_numpy()[train & elig],
                                       fc[best][train & elig], QUANTILES)
            q = B.apply_residual_quantiles(fc[best], tab)
            cov = MT.coverage(r.to_numpy(), q[0.1], q[0.9], test)
            pin = MT.pinball_loss(r.to_numpy(), q, test)
            print(f"  {lab}: probabilistic on '{best}' -> "
                  f"10-90 coverage {cov['coverage']:.3f} "
                  f"(target 0.800), width {cov['mean_width']:.4f}, "
                  f"pinball {pin['mean']:.5f}")

            if reg is not None:
                pr = MT.by_group(r.to_numpy(), fc["persistence"], reg, test)
                if len(pr):
                    print(f"    persistence RMSE by curve position: "
                          + "  ".join(f"{g}={v_:.4f}" for g, v_ in
                                      zip(pr["group"], pr["rmse"])))
            if op is not None:
                po = MT.by_group(r.to_numpy(), fc["persistence"],
                                 op.to_numpy(), test)
                if len(po) > 1:
                    print(f"    persistence RMSE by operating regime: "
                          + "  ".join(f"{g}={v_:.4f}" for g, v_ in
                                      zip(po["group"], po["rmse"])))

    t = pd.DataFrame(rows)
    if t.empty:
        print("no results")
        return 1
    print(f"\n{'=' * 70}\nBASELINE TABLE (test period, PART XIX)")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nmedian RMSE by baseline and horizon:")
    piv = t.pivot_table(index="baseline", columns="horizon", values="rmse",
                        aggfunc="median")
    print(piv.round(4).to_string())

    if args.folds and "split" in t:
        print("\nskill vs persistence ACROSS FOLDS — the spread is the point:")
        print("  a mean skill smaller than its fold-to-fold spread is not")
        print("  evidence of skill, and a single split would have hidden it.")
        for (bl, hz), grp in t.groupby(["baseline", "horizon"]):
            if bl == "persistence":
                continue
            sc = SP.pooled_and_per_fold(
                grp.to_dict("records"), key="skill_vs_persist")
            if sc.get("n_folds", 0) < 2:
                continue
            flag = "consistent" if sc["consistent"] else "NOT consistent"
            ratio = (f", {sc['range_ratio']:.1f}x range"
                     if np.isfinite(sc.get("range_ratio", np.nan)) else "")
            print(f"  {bl:<16} {hz:<3} mean {sc['mean']:+.4f}  "
                  f"sd {sc['sd']:.4f}  range [{sc['min']:+.4f}, "
                  f"{sc['max']:+.4f}]  {flag}{ratio}")
    print("\nEvery later result is compared against this table. Skill is")
    print("reported against PERSISTENCE by name — a model that cannot beat")
    print("'nothing will change' has demonstrated nothing.")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        t.to_csv(os.path.join(args.out, "baselines.csv"), index=False)
        print(f"\nwrote {args.out}/baselines.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
