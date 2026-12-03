#!/usr/bin/env python3
"""Cross-unit transfer (PART XXIV, addressing the generalization gap).

**Transfer between the two sites is not attempted, and the reason is not
practical.** Hill of Towie is a 48.3 MW pitch-regulated wind farm in Moray;
HKUST PVIGR is an 830 W photovoltaic channel in Hong Kong. The technologies
differ, the rated capacities differ by four orders of magnitude, the physical
drivers are different variables, and the feature sets share only calendar
terms. A model trained on one and applied to the other would fail for reasons
that say nothing about generalization, and a positive result would be more
suspicious than a negative one.

What IS a meaningful transfer question at this scale: **does a model trained
on some photovoltaic channels forecast a channel it has never seen?** The
array has 44 optimizer channels at three tilts and a range of azimuths, some
structurally shaded. A deployed system would be fitted once and applied to new
strings, so this is the operationally relevant test.

Three arms per target channel, all on identical folds and rows:

    within      trained on the target channel's own history (the ceiling)
    transfer    trained on OTHER channels only, never the target
    persistence the reference

The quantity of interest is the TRANSFER GAP: how much is lost by never
having seen the target. A small gap means the learned relation is a property
of the array rather than of a string.

    python run_transfer.py --channels 8 --folds 3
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
from features import solar as S                  # noqa: E402
from models import design as D                   # noqa: E402
from models import gbm as G                      # noqa: E402
from models import metrics as MT                 # noqa: E402
from models import splits as SP                  # noqa: E402
import run_model as RMOD                         # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--grid", default="15min")
    ap.add_argument("--horizon", default="1h")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    horizon = pd.Timedelta(args.horizon)
    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    print(f"loading hkust at {args.grid}, {args.channels} channels")
    power, exog, extra, rated = RMOD.load_hkust(paths, args.grid,
                                                args.channels)
    names = list(power)
    if len(names) < 3:
        print("need at least three channels for a transfer experiment")
        return 1

    # Geometry per channel, so the transfer gap can be read against how
    # different the source and target orientations are.
    geom = {}
    for n in names:
        g = S.parse_channel_geometry(n)
        geom[n] = (float(g["tilt"]), float(g["azimuth"])) if g else (np.nan,
                                                                     np.nan)
        print(f"  {n[:44]:<46} tilt {geom[n][0]:>5.1f}  az {geom[n][1]:>6.1f}"
              + ("  SHADED" if g and g.get("shaded") else ""))

    built = {}
    for n in names:
        p, ex, ext = power[n], exog[n], extra[n]

        def build(idx, _p=p, _ex=ex, _ext=ext):
            return D.build_design_matrix(_p.reindex(idx), _ex.reindex(idx),
                                         extra=_ext.reindex(idx))

        chk = D.assert_no_lookahead(build, p.index)
        if not chk["ok"]:
            print(f"LEAKAGE in {n}: {chk['offenders']} — aborting")
            return 2
        X = build(p.index)
        y = RM.ramp_magnitude(p, horizon, rated)
        Xa, ya, _ = D.align_xy(X, y)
        if len(Xa) > 1000:
            built[n] = (Xa, ya)

    print(f"\n{len(built)} channels usable")
    rows = []
    for target in built:
        Xt, yt = built[target]
        sources = [n for n in built if n != target]
        folds = list(SP.rolling_origin(Xt.index, n_folds=args.folds,
                                       gap=horizon))
        print(f"\n{'=' * 70}\ntarget {target[:52]}")
        print(f"  {len(sources)} source channels, {len(Xt):,} rows")

        for train, test, info in folds:
            Xte, yte = Xt[test], yt[test]
            if int(train.sum()) < 500 or len(Xte) < 200:
                continue
            ref = MT.deterministic(yte.to_numpy(), np.zeros(len(Xte)))

            # SOURCE data is restricted to the SAME TRAINING PERIOD as the
            # within arm. Using the source channels' full history would give
            # the transfer arm access to the target's future through
            # contemporaneous correlation between channels.
            lo, hi = Xt.index[train][0], Xt.index[train][-1]
            src_X, src_y = [], []
            for sname in sources:
                Xs, ys = built[sname]
                m = (Xs.index >= lo) & (Xs.index <= hi)
                if m.sum() > 100:
                    src_X.append(Xs[m])
                    src_y.append(ys[m])
            if not src_X:
                continue
            Xsrc = pd.concat(src_X)
            ysrc = pd.concat(src_y)

            for arm, (Xtr, ytr) in (("within", (Xt[train], yt[train])),
                                    ("transfer", (Xsrc, ysrc))):
                skills = []
                for seed in range(args.seeds):
                    try:
                        m_ = G.RampForecaster(
                            threshold=float(np.nanquantile(np.abs(ytr), 0.90)),
                            params={"random_state": seed}).fit(
                            Xtr, ytr, heads=("point",))
                    except ValueError:
                        continue
                    d = MT.deterministic(yte.to_numpy(), m_.predict(Xte))
                    skills.append(MT.skill_score(d["rmse"], ref["rmse"]))
                if not skills:
                    continue
                rows.append({"target": target[:34], "arm": arm,
                             "fold": info["fold"], "n_train": len(Xtr),
                             "skill": float(np.mean(skills)),
                             "skill_sd": float(np.std(skills, ddof=1))
                             if len(skills) > 1 else 0.0,
                             "tilt": geom[target][0],
                             "azimuth": geom[target][1]})
            w = [r for r in rows if r["target"] == target[:34]
                 and r["fold"] == info["fold"] and r["arm"] == "within"]
            tr = [r for r in rows if r["target"] == target[:34]
                  and r["fold"] == info["fold"] and r["arm"] == "transfer"]
            if w and tr:
                print(f"  fold {info['fold']}: within {w[0]['skill']:+.4f}, "
                      f"transfer {tr[0]['skill']:+.4f}, gap "
                      f"{tr[0]['skill'] - w[0]['skill']:+.4f}")

    if not rows:
        print("no results")
        return 1
    t = pd.DataFrame(rows)

    print(f"\n{'=' * 70}\nTRANSFER SUMMARY ({args.horizon})")
    piv = t.pivot_table(index="target", columns="arm", values="skill",
                        aggfunc="mean")
    if {"within", "transfer"} <= set(piv.columns):
        piv["gap"] = piv["transfer"] - piv["within"]
        piv["retained"] = piv["transfer"] / piv["within"]
    print(piv.round(4).to_string())

    if "gap" in piv:
        print(f"\n  mean transfer gap {piv['gap'].mean():+.4f} "
              f"({piv['retained'].mean():.1%} of within-channel skill "
              f"retained)")
        print("  A small gap means the learned relation is a property of the")
        print("  array rather than of an individual string, so a deployed")
        print("  model would not need refitting per channel.")
        worst = piv["retained"].idxmin()
        print(f"  worst target: {worst} at {piv.loc[worst, 'retained']:.1%} "
              f"retained")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        t.to_csv(os.path.join(args.out, "transfer.csv"), index=False)
        piv.to_csv(os.path.join(args.out, "transfer_summary.csv"))
        print(f"\nwrote {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
