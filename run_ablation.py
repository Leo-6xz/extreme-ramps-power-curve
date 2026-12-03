#!/usr/bin/env python3
"""Component ablation (PART XXVII, addressing the marginal-contribution gap).

The capacity sweep varies how much model there is. An ablation varies what
the model is given, and only the second establishes whether a feature group
earns its place.

Every arm uses identical folds, identical rows and identical hyperparameters.
Only the feature set changes, so a difference is attributable to the features
and not to anything else. Each ablation is scored on the SAME eligibility mask
as the full model: dropping a feature group can change which rows have
complete data, and allowing that would confound the comparison with sample
selection.

    python run_ablation.py --site hot --folds 5 --horizon 1h
    python run_ablation.py --site hkust --folds 3 --channels 1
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
from models import metrics as MT                 # noqa: E402
from models import splits as SP                  # noqa: E402
import run_model as RMOD                         # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--horizon", default="1h")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    grid = args.grid or ("1h" if args.site == "hot" else "15min")
    horizon = pd.Timedelta(args.horizon)
    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    print(f"loading {args.site} at {grid}, horizon {args.horizon}")
    if args.site == "hot":
        power, exog, extra, rated = RMOD.load_hot(paths, args.years, grid)
    else:
        power, exog, extra, rated = RMOD.load_hkust(paths, grid, args.channels)

    rows = []
    for name, p in power.items():
        ex, ext = exog[name], extra[name]

        def build(idx, _p=p, _ex=ex, _ext=ext):
            return D.build_design_matrix(_p.reindex(idx), _ex.reindex(idx),
                                         extra=_ext.reindex(idx))

        chk = D.assert_no_lookahead(build, p.index)
        if not chk["ok"]:
            print(f"LEAKAGE in {name}: {chk['offenders']} — aborting")
            return 2

        X = build(p.index)
        y = RM.ramp_magnitude(p, horizon, rated)
        # Alignment on the FULL feature set, once. Every ablation then uses
        # this same row set, so no arm is judged on a different population.
        Xa, ya, _ = D.align_xy(X, y)
        groups = D.feature_groups(Xa.columns, exog_names=list(ex.columns))
        print(f"\n{'=' * 70}\n{name}: {len(Xa):,} rows, {Xa.shape[1]} features")
        for g, cols in groups.items():
            print(f"  {g:<22} {len(cols):>3} columns")
        if groups.get("other"):
            print(f"  NOTE: {len(groups['other'])} unclassified: "
                  f"{groups['other'][:5]}")

        folds = list(SP.rolling_origin(Xa.index, n_folds=args.folds,
                                       gap=horizon))
        for tag, (remove, question) in D.ABLATIONS.items():
            # A named group that does not exist at this site is a no-op, not
            # a reason to skip: `power_only` names `geometry`, which exists
            # only at the PV site, and skipping it there would silently drop
            # the univariate baseline from the wind results.
            present = [g for g in remove if g in groups]
            absent = [g for g in remove if g not in groups]
            if remove and not present:
                print(f"\n  {tag}: no-op here (no {absent}); identical to "
                      f"'full', skipped to avoid a duplicate row")
                continue
            remove = tuple(present)
            try:
                Xab = D.apply_ablation(Xa, groups, remove)
            except ValueError as e:
                print(f"\n  {tag}: {e}")
                continue

            per = []
            for train, test, info in folds:
                Xtr, ytr = Xab[train], ya[train]
                Xte, yte = Xab[test], ya[test]
                if len(Xtr) < 500 or len(Xte) < 200:
                    continue
                thr = args.threshold or float(
                    np.nanquantile(np.abs(ytr), 0.90))
                try:
                    m = G.RampForecaster(threshold=thr).fit(
                        Xtr, ytr, heads=("point", "classify"))
                except ValueError as e:
                    print(f"    fold {info['fold']}: {e}")
                    continue
                pred = m.predict(Xte)
                ref = MT.deterministic(yte.to_numpy(), np.zeros(len(Xte)))
                det = MT.deterministic(yte.to_numpy(), pred)
                ev = MT.class_event_scores(yte.to_numpy(),
                                           m.predict_class(Xte), thr)
                per.append({"ablation": tag, "series": name[:30],
                            "fold": info["fold"], "n_features": Xab.shape[1],
                            "rmse": det["rmse"],
                            "skill_vs_persist": MT.skill_score(det["rmse"],
                                                               ref["rmse"]),
                            "CSI": ev.get("CSI"), "POD": ev.get("POD")})
            if not per:
                continue
            rows += per
            t = pd.DataFrame(per)
            note = f", {absent} absent at this site" if absent else ""
            print(f"\n  {tag} ({Xab.shape[1]} features{note})")
            print(f"    {question}")
            print(f"    skill {t['skill_vs_persist'].mean():+.4f} "
                  f"+/- {t['skill_vs_persist'].std(ddof=1):.4f}   "
                  f"CSI {t['CSI'].mean():.4f}")

    if not rows:
        print("no results")
        return 1
    t = pd.DataFrame(rows)

    print(f"\n{'=' * 70}\nABLATION SUMMARY ({args.horizon})")
    agg = (t.groupby("ablation")
           .agg(n_features=("n_features", "first"),
                skill=("skill_vs_persist", "mean"),
                skill_sd=("skill_vs_persist", "std"),
                CSI=("CSI", "mean"), folds=("fold", "count"))
           .sort_values("skill", ascending=False))
    full = agg.loc["full"] if "full" in agg.index else None
    if full is not None:
        agg["delta_skill"] = agg["skill"] - full["skill"]
        agg["delta_CSI"] = agg["CSI"] - full["CSI"]
    print(agg.round(5).to_string())

    if full is not None:
        print("\n  delta is relative to the full feature set. A NEGATIVE")
        print("  delta means removing that group HURT, so the group earns its")
        print("  place. A delta near zero means the group contributes")
        print("  nothing measurable and could be dropped.")
        hurt = agg[agg["delta_skill"] < -0.005].index.tolist()
        idle = agg[(agg["delta_skill"].abs() <= 0.005)
                   & (agg.index != "full")].index.tolist()
        if hurt:
            print(f"\n  groups that earn their place: {hurt}")
        if idle:
            print(f"  ablations with no measurable effect: {idle}")
            print("  Report these: a feature group that changes nothing is a")
            print("  finding, not an omission.")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        t.to_csv(os.path.join(args.out, "ablation.csv"), index=False)
        agg.to_csv(os.path.join(args.out, "ablation_summary.csv"))
        print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
