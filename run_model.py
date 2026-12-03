#!/usr/bin/env python3
"""Train and evaluate the three-head model (STEP 10, PART XV / XIX / XXI).

Under the protocol decided in HANDOFF 9c: rolling-origin folds, a gap of at
least the longest horizon, every forecast scored on the SAME eligibility mask,
and skill reported against a NAMED reference with its fold-to-fold spread.

Three heads because the baselines force it. Every reference has POD near zero
(9c.4), so an RMSE improvement alone would leave a detection contribution
invisible.

**The leakage check runs before any model is fitted.** If it fails, the run
aborts: a leaky feature makes every number downstream meaningless, and the
failure is silent otherwise.

    python run_model.py --site hot --folds 5 --horizon 1h
    python run_model.py --site hkust --folds 3 --horizon 1h --channels 2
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

from features import ramps as RM                 # noqa: E402
from features import regimes as RG               # noqa: E402
from features import solar as S                  # noqa: E402
from features import wind as W                   # noqa: E402
from models import baselines as B                # noqa: E402
from models import calibration as CAL            # noqa: E402
from models import design as D                   # noqa: E402
from models import gbm as G                      # noqa: E402
from models import metrics as MT                 # noqa: E402
from models import splits as SP                  # noqa: E402
from models import stats as ST                   # noqa: E402
from qc.loaders import (farm_series, join_families,  # noqa: E402
                        load_family, pivot_stations)
from qc.solar import is_night, solar_position    # noqa: E402

HKUST_LAT, HKUST_LON, HKUST_TZ = 22.338, 114.264, "Asia/Hong_Kong"
REGIME_BOUNDARY = "2022-09-01"
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def load_hot(paths, years, grid):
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
    exog = pd.DataFrame({
        "wind": v,
        "turbulence": pd.Series(
            W.turbulence_intensity(med("wtc_PrWindSp_stddev"), v),
            index=v.index),
        "temperature": med("wtc_AmbieTmp_mean"),
    })
    p = p.resample(grid).mean()
    exog = exog.resample(grid).mean().reindex(p.index)

    # Regime indicator: a function of the timestamp, so origin-safe. Justified
    # by the fold-3 collapse in HANDOFF 9c.2.
    extra = pd.DataFrame(index=p.index)
    b = pd.Timestamp(REGIME_BOUNDARY, tz="UTC")
    if p.index[0] < b < p.index[-1]:
        extra["post_2022_09"] = (p.index >= b).astype(int)
    return {"farm": p}, {"farm": exog}, {"farm": extra}, W.FARM_RATED_KW


def load_hkust(paths, grid, n_channels):
    merged = paths["hkust_merged"]
    ext = os.path.join(os.path.dirname(merged), "extracted")

    def rd(*parts):
        d = pd.read_csv(os.path.join(*parts))
        d["DateTime"] = pd.to_datetime(d["DateTime"])
        return d.set_index("DateTime")

    pv, rad, wx = (rd(ext, "power", "PV_Power.csv"),
                   rd(ext, "microclimate", "PVIGR_Rad.csv"),
                   rd(ext, "weather", "USTAWS_Weather.csv"))
    both = pv.join([rad, wx], how="outer").resample(grid).mean()
    idx = both.index.tz_localize(HKUST_TZ, ambiguous="NaT", nonexistent="NaT")
    both = both[idx.notna()]
    both.index = idx[idx.notna()]

    night = is_night(both.index.tz_convert("UTC"), HKUST_LAT, HKUST_LON, 0.0)
    sp = solar_position(both.index.tz_convert("UTC"), HKUST_LAT, HKUST_LON)
    el, az = sp["elevation"].to_numpy(), sp["azimuth"].to_numpy()
    doy = pd.DatetimeIndex(both.index).dayofyear.to_numpy()
    cs_ghi = S.clearsky_ghi_haurwitz(el)
    dhi, dni = S.erbs_decomposition(cs_ghi, el, doy)

    chans = [c for c in pv.columns if S.parse_channel_geometry(c)][:n_channels]
    power, exog, extra = {}, {}, {}
    for c in chans:
        g = S.parse_channel_geometry(c)
        cos_aoi = S.angle_of_incidence(el, az, float(g["tilt"]),
                                       float(g["azimuth"]))
        cs_poa = S.poa_isotropic(dni, dhi, cs_ghi, cos_aoi, float(g["tilt"]))
        s = both[c].copy()
        s[night & s.isna()] = 0.0
        power[c] = s

        # Night irradiance is NaN at source, exactly as night power is. Power
        # gets imputed to zero; irradiance must too, or `align_xy` drops every
        # night row and with it most of the record — the first run kept 3,330
        # of 52,609 rows (6%). Slowly-varying weather channels are
        # interpolated across the gap rather than dropped: air temperature at
        # 3am is not missing information, it is simply between readings.
        poa = both["Rad_22deg"].copy()
        poa[night & poa.isna()] = 0.0
        ex = pd.DataFrame({
            "poa": poa,
            "air_temp": both.get("Air_Temp_C"),
            "wind": both.get("WindSpeed_ms", both.get("WS_ms")),
        }, index=both.index)
        for col in ("air_temp", "wind"):
            if col in ex:
                # limit=4 at 15 min = one hour: bridge short gaps, do not
                # invent a day of weather
                ex[col] = ex[col].interpolate(limit=4, limit_direction="both")
        exog[c] = ex
        # Clear-sky power and solar elevation are deterministic functions of
        # the clock: origin-safe, and they carry the geometry the model would
        # otherwise have to learn from scratch.
        extra[c] = pd.DataFrame({
            "solar_elevation": el,
            "clearsky_power": cs_poa * S.OPTIMIZER_AREA_M2 * S.MODULE_EFF_STC,
        }, index=both.index)
    print(f"  {len(chans)} channels at {grid}")
    return power, exog, extra, S.OPTIMIZER_WP


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--horizon", default="1h")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--channels", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=None,
                    help="ramp classification threshold; default is the p99 "
                         "of |R| on the training fold")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of random seeds; >1 separates initialisation "
                         "noise from fold-to-fold difficulty")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    grid = args.grid or ("1h" if args.site == "hot" else "15min")
    horizon = pd.Timedelta(args.horizon)

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    print(f"loading {args.site} at {grid}, horizon {args.horizon}")
    if args.site == "hot":
        power, exog, extra, rated = load_hot(paths, args.years, grid)
    else:
        power, exog, extra, rated = load_hkust(paths, grid, args.channels)

    rows, importances, curves, all_seed_rows = [], [], [], []
    for name, p in power.items():
        ex, ext = exog[name], extra[name]

        def build(idx, _p=p, _ex=ex, _ext=ext):
            return D.build_design_matrix(_p.reindex(idx), _ex.reindex(idx),
                                         extra=_ext.reindex(idx))

        # BEFORE anything is fitted. A leaky feature makes every number
        # downstream meaningless and fails silently otherwise.
        chk = D.assert_no_lookahead(build, p.index)
        if not chk["ok"]:
            print(f"\nLEAKAGE in {name}: {chk['offenders']}")
            for c, why in chk.get("reasons", {}).items():
                print(f"  {c}: {why}")
            print("aborting — fix the features before trusting any result")
            return 2
        print(f"\n{'=' * 70}\n{name}: {chk['n_compared']} features, "
              f"no lookahead")

        X = build(p.index)
        y = RM.ramp_magnitude(p, horizon, rated)
        Xa, ya, idx = D.align_xy(X, y)
        print(f"  {len(Xa):,} usable rows of {len(X):,}")
        if len(Xa) < 1000:
            print("  too few rows; skipped")
            continue

        folds = list(SP.rolling_origin(Xa.index, n_folds=args.folds,
                                       gap=horizon))
        for train, test, info in folds:
            Xtr, ytr = Xa[train], ya[train]
            Xte, yte = Xa[test], ya[test]
            if len(Xtr) < 500 or len(Xte) < 200:
                continue
            thr = args.threshold or float(np.nanquantile(np.abs(ytr), 0.99))

            seed_rows = []
            for seed in range(args.seeds):
                try:
                    m = G.RampForecaster(
                        quantiles=QUANTILES, threshold=thr,
                        params={"random_state": seed}).fit(Xtr, ytr)
                except ValueError as e:
                    print(f"  fold {info['fold']}: {e}")
                    break
                sp_ = MT.deterministic(yte.to_numpy(), m.predict(Xte))
                rf_ = MT.deterministic(yte.to_numpy(), np.zeros(len(Xte)))
                seed_rows.append({"seed": seed, "fold": info["fold"],
                                  "skill": MT.skill_score(sp_["rmse"],
                                                          rf_["rmse"])})
            if not seed_rows:
                continue
            if args.seeds > 1:
                sk = [r["skill"] for r in seed_rows]
                print(f"  fold {info['fold']}: {args.seeds} seeds, skill "
                      f"{np.mean(sk):+.4f} +/- {np.std(sk, ddof=1):.4f} "
                      f"(range {min(sk):+.4f} to {max(sk):+.4f})")
                all_seed_rows.extend(seed_rows)

            pred = m.predict(Xte)
            persist = np.zeros(len(Xte))
            ref = MT.deterministic(yte.to_numpy(), persist)
            det = MT.deterministic(yte.to_numpy(), pred)
            ev_m = MT.event_scores(yte.to_numpy(), pred, thr)
            ev_p = MT.event_scores(yte.to_numpy(), persist, thr)

            q = m.predict_quantiles(Xte)
            levels = {k: v for k, v in q.items() if isinstance(k, float)}
            pin = MT.pinball_loss(yte.to_numpy(), levels)
            cov = MT.coverage(yte.to_numpy(), levels[0.1], levels[0.9])
            crps = CAL.crps_from_quantiles(yte.to_numpy(), levels)
            rel = CAL.reliability(yte.to_numpy(), levels)

            # CONFORMAL CALIBRATION. The quantile heads are fitted on the
            # training fold and carry no coverage guarantee. A calibration
            # slice is held out from the END of training, so it sits closer in
            # time to the test period than the rest of training does, and the
            # model used for conformal is refitted without it.
            n_cal = max(200, int(0.2 * len(Xtr)))
            cal_idx, fit_idx = Xtr.index[-n_cal:], Xtr.index[:-n_cal]
            conf = {}
            if len(fit_idx) >= 500:
                m_cal = G.RampForecaster(quantiles=QUANTILES,
                                         threshold=thr).fit(
                    Xtr.loc[fit_idx], ytr.loc[fit_idx], heads=("point",))
                cal_pred = m_cal.predict(Xtr.loc[cal_idx])
                cal_true = ytr.loc[cal_idx].to_numpy()
                te_pred = m_cal.predict(Xte)
                sp = CAL.split_conformal(cal_true, cal_pred, te_pred, alpha=0.2)
                bl = CAL.block_conformal(cal_true, cal_pred, te_pred,
                                         alpha=0.2, block=24)
                ad = CAL.adaptive_conformal(cal_true, cal_pred,
                                            yte.to_numpy(), te_pred,
                                            alpha=0.2, gamma=0.01)
                for nm, o in (("split", sp), ("block", bl), ("adaptive", ad)):
                    c = MT.coverage(yte.to_numpy(), o["lower"], o["upper"])
                    conf[f"cov_{nm}"] = c["coverage"]
                    conf[f"width_{nm}"] = c["mean_width"]
                print(f"      conformal 80%: split {conf['cov_split']:.3f}"
                      f" (w {conf['width_split']:.3f}), block "
                      f"{conf['cov_block']:.3f} (w {conf['width_block']:.3f}),"
                      f" adaptive {conf['cov_adaptive']:.3f} "
                      f"(w {conf['width_adaptive']:.3f})")

            cls = m.predict_class(Xte)
            # Probability of ANY event, for the threshold sweep.
            proba = m.predict_proba(Xte)
            p_event = (1.0 - proba["none"].to_numpy()
                       if "none" in proba.columns
                       else proba.max(axis=1).to_numpy())
            curve = MT.detection_curve(yte.to_numpy(), p_event, thr)
            best = MT.best_operating_point(curve)
            # The CLASSIFIER's detection scores. The point head's POD is ~0 by
            # construction (squared-error loss predicts the conditional mean,
            # which never crosses a p99 threshold); reporting only that hides
            # the head that actually detects ramps.
            ev_c = MT.class_event_scores(yte.to_numpy(), cls, thr)
            true_cls = m._label(yte.to_numpy())
            hit = float(np.mean(cls == true_cls))
            up_recall = (float(np.mean(cls[true_cls == "up"] == "up"))
                         if (true_cls == "up").any() else np.nan)
            dn_recall = (float(np.mean(cls[true_cls == "down"] == "down"))
                         if (true_cls == "down").any() else np.nan)

            rows.append({
                "series": name[:30], "fold": info["fold"], "n_test": det["n"],
                "threshold": round(thr, 4),
                "rmse": det["rmse"], "rmse_persist": ref["rmse"],
                "skill_vs_persist": MT.skill_score(det["rmse"], ref["rmse"]),
                "n_events": ev_c.get("n_events_observed", 0),
                "POD_point": ev_m["POD"], "CSI_point": ev_m["CSI"],
                "POD": ev_c.get("POD"), "FAR": ev_c.get("FAR"),
                "CSI": ev_c.get("CSI"),
                "direction_acc": ev_c.get("direction_accuracy"),
                "best_cut": best.get("cut"), "POD_at_best": best.get("POD"),
                "FAR_at_best": best.get("FAR"), "CSI_at_best": best.get("CSI"),
                "alarms_per_event": best.get("alarms_per_event"),
                "POD_persist": ev_p["POD"],
                "pinball": pin["mean"], "coverage_10_90": cov["coverage"],
                "interval_width": cov["mean_width"],
                "crps_approx": crps.get("crps_approx"),
                "reliability_mad": rel.attrs.get("mean_abs_deviation"),
                **conf,
                "class_accuracy": hit, "recall_up": up_recall,
                "recall_down": dn_recall,
                "quantile_crossings_fixed": q["_n_crossings_fixed"]})
            n_ev = ev_c.get("n_events_observed", 0)
            if n_ev == 0:
                # Not a silent NaN: a fold with no threshold-exceeding events
                # cannot measure detection, and saying so is the honest
                # report.
                print(f"  fold {info['fold']}: skill "
                      f"{rows[-1]['skill_vs_persist']:+.4f}  "
                      f"NO EVENTS above {thr:.3f} in this fold — detection "
                      f"not measurable here")
            else:
                pod_c = ev_c.get("POD")
                print(f"  fold {info['fold']}: skill "
                      f"{rows[-1]['skill_vs_persist']:+.4f}"
                      f"  POD {pod_c:.3f} FAR {ev_c.get('FAR', float('nan')):.3f}"
                      f" CSI {ev_c.get('CSI', float('nan')):.3f}"
                      f"  ({n_ev} events)")
                if best:
                    print(f"      best cut {best['cut']:.2f}: POD "
                          f"{best['POD']:.3f} FAR {best['FAR']:.3f} CSI "
                          f"{best['CSI']:.3f} — "
                          f"{best['alarms_per_event']:.1f} alarms per event")
                curves.append(curve.assign(series=name[:30],
                                           fold=info["fold"]))

            if info["fold"] == folds[-1][2]["fold"]:
                imp = G.permutation_importance(m, Xte, yte, n_repeats=3)
                imp["series"], imp["fold"] = name[:30], info["fold"]
                importances.append(imp)

    if not rows:
        print("\nno folds produced results")
        return 1

    t = pd.DataFrame(rows)
    print(f"\n{'=' * 70}\nRESULTS ({args.horizon} horizon)")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nacross folds — the spread decides whether a result is real:")
    for key in ("skill_vs_persist", "POD", "CSI", "coverage_10_90"):
        src = (t[t["n_events"] > 0] if key in ("POD", "CSI") else t)
        sc = SP.pooled_and_per_fold(src.to_dict("records"), key=key)
        if sc.get("n_folds", 0) < 2:
            continue
        flag = "consistent" if sc["consistent"] else "NOT consistent"
        ratio = (f", {sc['range_ratio']:.1f}x range"
                 if np.isfinite(sc.get("range_ratio", np.nan)) else "")
        print(f"  {key:<18} mean {sc['mean']:+.4f}  sd {sc['sd']:.4f}  "
              f"range [{sc['min']:+.4f}, {sc['max']:+.4f}]  {flag}{ratio}")

    n_no_ev = int((t["n_events"] == 0).sum())
    if n_no_ev:
        print(f"\n  {n_no_ev} of {len(t)} folds contained NO events above "
              f"threshold; detection is not measurable in those and they are "
              f"excluded from the POD/CSI summary above.")
    if all_seed_rows:
        ss = ST.seed_summary(all_seed_rows, "skill")
        if ss.get("n_seeds", 0) > 1:
            print(f"\nacross {ss['n_seeds']} seeds: skill {ss['mean']:+.4f}, "
                  f"seed sd {ss['seed_sd']:.4f}, fold sd {ss['fold_sd']:.4f}")
            print(f"  seed variation is {ss['seed_over_fold']:.2f}x fold "
                  f"variation")
            if ss["seed_noise_material"]:
                print("  WARNING: seed noise is comparable to fold variation, "
                      "so the reported fold spread partly measures "
                      "initialisation, not data difficulty.")
            else:
                print("  Seed noise is small relative to fold variation, so "
                      "the fold spread reflects data difficulty.")

    # Statistical comparison against persistence, fold level.
    if len(t) >= 3:
        model_rmse = t["rmse"].to_numpy()
        persist_rmse = t["rmse_persist"].to_numpy()
        w = ST.wilcoxon_folds(model_rmse, persist_rmse, alternative="less")
        if "p_value" in w:
            print(f"\nWilcoxon signed-rank, model vs persistence RMSE over "
                  f"{w['n']} folds: p = {w['p_value']:.4f}")
            print(f"  {w['note']}")
        bs = ST.block_bootstrap_ci(t["skill_vs_persist"].to_numpy(),
                                   block=max(1, len(t) // 3), n_boot=2000)
        if "lower" in bs:
            print(f"  block-bootstrap 95% CI for skill: "
                  f"[{bs['lower']:+.4f}, {bs['upper']:+.4f}]"
                  f"{'  excludes zero' if bs['excludes_zero'] else ''}")

    conf_cols = sorted(c for c in t.columns if c.startswith("cov_"))
    if conf_cols:
        print("\nconformal calibration, 80% nominal, mean over folds:")
        for c in conf_cols:
            nm = c.replace("cov_", "")
            print(f"  {nm:<10} coverage {t[c].mean():.4f}  "
                  f"width {t['width_' + nm].mean():.4f}")
        print("  Split conformal assumes exchangeability, which a time series")
        print("  violates. Adaptive conformal updates the level from realised")
        print("  coverage and is the one to report under distribution shift.")
    if "crps_approx" in t:
        print(f"\n  CRPS (quantile approximation, 5 levels): "
              f"{t['crps_approx'].mean():.5f}")

    print(f"\n  POD is the CLASSIFIER's. The point head's POD is "
          f"{t['POD_point'].fillna(0).mean():.3f} — squared-error loss "
          f"predicts the conditional mean, which never crosses a p99 "
          f"threshold, so a point forecast cannot detect extremes.")
    print(f"  Persistence POD is {t['POD_persist'].fillna(0).mean():.3f} by "
          f"construction — it forecasts R = 0.")
    print("  Any POD above zero is skill no baseline has (HANDOFF 9c.4).")
    print("  10-90 coverage should be near 0.800; far below means the")
    print("  intervals are too narrow and the probabilistic claim fails.")

    if curves:
        allc = pd.concat(curves)
        agg = (allc.groupby("cut")[["POD", "FAR", "CSI", "alarms_per_event"]]
               .mean().round(4))
        print("\ndetection curve, averaged over folds:")
        print(agg.to_string())
        print("  POD alone selects the cut that flags everything. CSI is the")
        print("  honest summary — it penalises false alarms AND misses.")
        peak = agg["CSI"].idxmax()
        print(f"  CSI peaks at cut {peak:.2f}: POD {agg.loc[peak, 'POD']:.3f}, "
              f"FAR {agg.loc[peak, 'FAR']:.3f}, "
              f"{agg.loc[peak, 'alarms_per_event']:.1f} alarms per real event.")
        print("  An operator receiving many false warnings per real ramp will")
        print("  stop reading them; that ratio is the usability constraint.")

    if importances:
        imp = pd.concat(importances)
        top = (imp.groupby("feature")["rmse_increase"].mean()
               .sort_values(ascending=False).head(15))
        print("\ntop features by permutation importance (last fold):")
        print(top.round(5).to_string())
        print("  Correlated features share credit — read groups, not rows.")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        t.to_csv(os.path.join(args.out, "model_results.csv"), index=False)
        if curves:
            pd.concat(curves).to_csv(
                os.path.join(args.out, "detection_curve.csv"), index=False)
        if importances:
            pd.concat(importances).to_csv(
                os.path.join(args.out, "importance.csv"), index=False)
        print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
