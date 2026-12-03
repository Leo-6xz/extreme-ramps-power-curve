#!/usr/bin/env python3
"""Revision analyses A1-A5 on the submitted pipeline (NXENER-D-26-02823).

Reuses run_model.py's loaders, design matrix, leakage check, folds and model
UNCHANGED, and adds what the reviewers asked for:

  A1  RMSE and skill against every reference, per fold, at 1/2/4 h, with the
      strongest reference named                      -> skill_summary.csv
  A2  Diebold-Mariano (HLN, Andrews HAC) per fold and reference, Clark-West
      for persistence, Stouffer-pooled               -> skill_summary.csv
  A5  detection with the alarm threshold chosen on the calibration slice
      (out of sample) next to the test-optimal value  -> detection.csv
  A4  rule-based alarms, thresholds chosen the same way (wind)  -> rules.csv
  A3  raw meteorology vs physics-derived features, and a data-efficiency
      curve (wind, --a3)                              -> ablation_physics.csv

    python run_revision.py --site hot   --folds 5 --out rev_hot  --a3
    python run_revision.py --site hkust --folds 3 --channels 2 --out rev_hkust

Per-row predictions are written too (predictions.csv) so every number can be
recomputed without refitting.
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
from models import design as D                   # noqa: E402
from models import gbm as G                      # noqa: E402
from models import splits as SP                  # noqa: E402
import run_model as RMOD                         # noqa: E402
from revision import detection as DET            # noqa: E402
from revision import physics_features as PF      # noqa: E402
from revision import references as REF           # noqa: E402
from revision import skill as SK                 # noqa: E402

QUANTILES = RMOD.QUANTILES
HOT_ROTOR_AREA = np.pi * 41.0 ** 2               # SWT-2.3-82
HOT_TURBINE_W = 2.3e6
EVENT_Q = (0.90, 0.95, 0.99)
RAW_MET = ("wind", "turbulence", "temperature")


def p_event(model, X):
    pr = model.predict_proba(X)
    return (1.0 - pr["none"].to_numpy() if "none" in pr.columns
            else pr.max(axis=1).to_numpy())


def at(series, index):
    return pd.Series(series).reindex(index).to_numpy(dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--horizons", nargs="*", default=["1h", "2h", "4h"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--channels", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cal-frac", type=float, default=0.2,
                    help="end of each training window held out to choose "
                         "decision thresholds (same slice as conformal)")
    ap.add_argument("--no-detection", action="store_true")
    ap.add_argument("--a3", action="store_true",
                    help="physics-feature ablation and data-efficiency (wind)")
    ap.add_argument("--fractions", nargs="*", type=float,
                    default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    grid = args.grid or ("1h" if args.site == "hot" else "15min")
    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)
    print(f"loading {args.site} at {grid}")
    if args.site == "hot":
        power, exog, extra, rated = RMOD.load_hot(paths, args.years, grid)
    else:
        power, exog, extra, rated = RMOD.load_hkust(paths, grid, args.channels)

    preds, det_rows, rule_rows, abl_rows, curve_rows = [], [], [], [], []
    GRID = np.round(np.linspace(0.02, 0.98, 49), 2)   # common theta grid
    for name, p in power.items():
        ex, ext = exog[name], extra[name]

        def build(idx, _p=p, _ex=ex, _ext=ext):
            return D.build_design_matrix(_p.reindex(idx), _ex.reindex(idx),
                                         extra=_ext.reindex(idx))

        chk = D.assert_no_lookahead(build, p.index)
        if not chk["ok"]:
            print(f"LEAKAGE in {name}: {chk['offenders']} - aborting")
            return 2
        X = build(p.index)
        pn = p / rated

        for hz in args.horizons:
            horizon = pd.Timedelta(hz)
            h_steps = max(1, int(horizon / pd.Timedelta(grid)))
            y = RM.ramp_magnitude(p, horizon, rated)
            Xa, ya, _ = D.align_xy(X, y)
            idx = Xa.index
            print(f"\n{'=' * 70}\n{name[:30]} {hz}: {len(Xa):,} rows")
            pn_now = at(pn, idx)
            pn_lag = at(pn.shift(freq=horizon), idx)
            if args.site == "hot":
                w = ex["wind"]
                v = at(w, idx)
                dv = at(w - w.shift(freq=pd.Timedelta("1h")), idx)
                temp = at(ex["temperature"], idx)
                ti = at(ex["turbulence"], idx)
            else:
                cs = ext["clearsky_power"]
                cs_now = at(cs, idx)
                cs_fut = at(cs.shift(freq=-horizon), idx)

            folds = list(SP.rolling_origin(idx, n_folds=args.folds, gap=horizon))
            for train, test, info in folds:
                Xtr, ytr, Xte, yte = Xa[train], ya[train], Xa[test], ya[test]
                if len(Xtr) < 500 or len(Xte) < 200:
                    continue
                tr = np.asarray(idx.isin(Xtr.index))
                te = np.asarray(idx.isin(Xte.index))
                fold = info["fold"]

                # ---------------------------------------------- A1/A2
                thr99 = float(np.nanquantile(np.abs(ytr), 0.99))
                m = G.RampForecaster(quantiles=QUANTILES, threshold=thr99,
                                     params={"random_state": args.seed}
                                     ).fit(Xtr, ytr)
                row = pd.DataFrame({
                    "site": args.site, "series": name[:30], "horizon": hz,
                    "fold": fold, "timestamp": Xte.index,
                    "y": yte.to_numpy(), "model": m.predict(Xte),
                    "persistence": REF.persistence(Xte.index),
                    "climatology": REF.climatology(Xtr.index, ytr.to_numpy(),
                                                   Xte.index)})
                if args.site == "hot":
                    curve = PF.fit_curve(v[tr], pn_now[tr])
                    row["physics_persistence"] = REF.physics_persistence(
                        curve, v[te], pn_now[te])
                else:
                    kc = REF.kc_median(pn_now[tr] * rated, cs_now[tr])
                    row["clearsky_persistence"] = REF.clearsky_persistence(
                        pn_now[te] * rated, cs_now[te], cs_fut[te], rated, kc)
                preds.append(row)
                rm = lambda c: float(np.sqrt(np.nanmean((row["y"] - row[c]) ** 2)))
                print(f"  fold {fold}: RMSE model {rm('model'):.4f}  "
                      + "  ".join(f"{c} {rm(c):.4f}" for c in row.columns[7:]))

                # ---------------------------------------------- A5/A4
                n_cal = max(200, int(args.cal_frac * len(Xtr)))
                fit_i, cal_i = Xtr.index[:-n_cal], Xtr.index[-n_cal:]
                cal = np.asarray(idx.isin(cal_i))
                do_det = not args.no_detection and len(fit_i) >= 500
                for q in (EVENT_Q if do_det else ()):
                    thr = float(np.nanquantile(np.abs(ytr), q))
                    ev_cal = np.abs(ytr.loc[cal_i].to_numpy()) >= thr
                    ev_te = np.abs(yte.to_numpy()) >= thr
                    if ev_te.sum() == 0 or ev_cal.sum() == 0:
                        continue
                    try:
                        mc = G.RampForecaster(threshold=thr, params={
                            "random_state": args.seed}).fit(
                            Xtr.loc[fit_i], ytr.loc[fit_i],
                            heads=("point", "classify"))
                        mf = G.RampForecaster(threshold=thr, params={
                            "random_state": args.seed}).fit(
                            Xtr, ytr, heads=("point", "classify"))
                    except ValueError as e:
                        print(f"    p{q * 100:g}: {e}")
                        continue
                    th, oos, orc = DET.out_of_sample(
                        p_event(mc, Xtr.loc[cal_i]), ev_cal,
                        p_event(mc, Xte), ev_te)
                    full_orc = DET.scores(
                        p_event(mf, Xte) >= DET.best_theta(p_event(mf, Xte), ev_te),
                        ev_te)
                    pe_te = p_event(mc, Xte)
                    for row_ in DET.curve(pe_te, ev_te, GRID):
                        curve_rows.append(dict(
                            series=name[:30], horizon=hz, fold=fold, q=q,
                            thr=thr, theta=row_[0], pod=row_[1], far=row_[2],
                            csi=row_[3], alarms_per_event=row_[4],
                            false_alarms_per_event=row_[5]))
                    for meth, sc, t_ in (("model, threshold from calibration", oos, th),
                                         ("model, test-optimal (upper bound)", orc, np.nan),
                                         ("full-train model, test-optimal (as submitted)",
                                          full_orc, np.nan)):
                        det_rows.append(dict(series=name[:30], horizon=hz,
                                             fold=fold, q=q, thr=thr,
                                             method=meth, theta=t_,
                                             **sc.__dict__))
                    print(f"    p{q * 100:g}: CSI out-of-sample {oos.csi:.3f} "
                          f"(POD {oos.pod:.3f}, {oos.alarms_per_event:.2f} "
                          f"alarms/event), test-optimal {orc.csi:.3f}")
                    if args.site == "hot":
                        mk = lambda mask, ev: dict(v=v[mask], dv_1h=dv[mask],
                                                   p_norm_now=pn_now[mask],
                                                   p_norm_lag=pn_lag[mask],
                                                   event=ev)
                        ok_c = np.isfinite(v[cal]) & np.isfinite(dv[cal]) & np.isfinite(pn_lag[cal])
                        ok_t = np.isfinite(v[te]) & np.isfinite(dv[te]) & np.isfinite(pn_lag[te])
                        cal_d = {k: a[ok_c] for k, a in mk(cal, ev_cal).items()}
                        te_d = {k: a[ok_t] for k, a in mk(te, ev_te).items()}
                        curve_r = PF.fit_curve(v[np.asarray(idx.isin(fit_i))],
                                               pn_now[np.asarray(idx.isin(fit_i))])
                        for rule, (rth, sc) in DET.evaluate_rules(
                                cal_d, te_d, curve_r).items():
                            rule_rows.append(dict(series=name[:30], horizon=hz,
                                                  fold=fold, q=q, rule=rule,
                                                  theta=rth, **sc.__dict__))

                # ---------------------------------------------------- A3
                if not (args.a3 and args.site == "hot"):
                    continue
                curve = PF.fit_curve(v[tr], pn_now[tr])
                phys = pd.DataFrame(PF.build(curve, v, dv, pn_now, temp, ti,
                                             area_m2=HOT_ROTOR_AREA,
                                             p_rated_w=HOT_TURBINE_W),
                                    index=idx).add_prefix("phys_")
                raw = [c for c in Xa.columns
                       if any(c == r or c.startswith(r) for r in RAW_MET)]
                if fold == folds[0][2]["fold"] and hz == args.horizons[0]:
                    print(f"  A3 raw-meteorology columns ({len(raw)}): {raw}")
                arms = {
                    "full (submitted)": Xa,
                    "full + physics": pd.concat([Xa, phys], axis=1),
                    "physics instead of raw meteorology":
                        pd.concat([Xa.drop(columns=raw), phys], axis=1),
                    "no meteorology, no physics": Xa.drop(columns=raw),
                }
                refs_te = row.drop(columns=["site", "series", "horizon",
                                            "fold", "timestamp", "y", "model"])
                rmse_ref = {c: float(np.sqrt(np.nanmean((yte.to_numpy()
                                                         - refs_te[c]) ** 2)))
                            for c in refs_te}
                strongest = min(rmse_ref, key=rmse_ref.get)
                for arm, XX in arms.items():
                    XX = XX.loc[idx]
                    for f in args.fractions:
                        keep = Xtr.index[-max(500, int(f * len(Xtr))):]
                        mm = G.RampForecaster(threshold=thr99, params={
                            "random_state": args.seed}).fit(
                            XX.loc[keep], ytr.loc[keep], heads=("point",))
                        e = yte.to_numpy() - mm.predict(XX.loc[Xte.index])
                        r_ = float(np.sqrt(np.nanmean(e ** 2)))
                        abl_rows.append(dict(
                            horizon=hz, fold=fold, arm=arm, train_frac=f,
                            n_train=len(keep), n_features=XX.shape[1],
                            rmse=r_,
                            skill_vs_persistence=1 - r_ / rmse_ref["persistence"],
                            strongest=strongest,
                            skill_vs_strongest=1 - r_ / rmse_ref[strongest]))

    if not preds:
        print("no results")
        return 1

    # ------------------------------------------------------------ summaries
    pr = pd.concat(preds, ignore_index=True)
    pr.to_csv(os.path.join(args.out, "predictions.csv"), index=False)
    refs = [c for c in ("persistence", "climatology", "clearsky_persistence",
                        "physics_persistence") if c in pr]
    grid_td = pd.Timedelta(grid)
    hsteps = {hz: max(1, int(pd.Timedelta(hz) / grid_td)) for hz in args.horizons}
    pr["site"] = pr["site"] + ":" + pr["series"]
    pf = SK.per_fold(pr, refs, hsteps)
    pf.to_csv(os.path.join(args.out, "skill_per_fold.csv"), index=False)
    sm = SK.summary(pf)
    sm.to_csv(os.path.join(args.out, "skill_summary.csv"), index=False)
    print(f"\n{'=' * 70}\nA1/A2 skill = 1 - RMSE_model/RMSE_ref, mean +/- sd over folds")
    print(sm.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    def agg(rows, keys, fname, title):
        if not rows:
            return
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(args.out, fname.replace(".csv", "_per_fold.csv")),
                 index=False)
        num = ["pod", "far", "csi", "alarms_per_event", "false_alarms_per_event"]
        a = t.groupby(keys)[num].agg(["mean", "std"])
        a.columns = [f"{c}_{s}" for c, s in a.columns]
        a["folds"] = t.groupby(keys).size()
        a.to_csv(os.path.join(args.out, fname))
        print(f"\n{title}")
        print(a.round(4).to_string())

    if curve_rows:
        pd.DataFrame(curve_rows).to_csv(
            os.path.join(args.out, "detection_curves.csv"), index=False)
    agg(det_rows, ["horizon", "q", "method"], "detection.csv",
        "A5 detection: CSI = H/(H+M+F); alarms/event counts ALL alarms")
    agg(rule_rows, ["horizon", "q", "rule"], "rules.csv",
        "A4 rule-based alarms, thresholds chosen on the calibration slice")
    if abl_rows:
        t = pd.DataFrame(abl_rows)
        t.to_csv(os.path.join(args.out, "ablation_physics_per_fold.csv"), index=False)
        a = (t.groupby(["horizon", "arm", "train_frac"])
             [["n_features", "skill_vs_persistence", "skill_vs_strongest"]]
             .agg(["mean", "std"]))
        a.columns = [f"{c}_{s}" for c, s in a.columns]
        a.to_csv(os.path.join(args.out, "ablation_physics.csv"))
        print("\nA3 physics vs raw meteorology, by training fraction")
        print(a.round(4).to_string())
    print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
