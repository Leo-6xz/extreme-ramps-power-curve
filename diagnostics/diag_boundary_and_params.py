"""Explain two discrepancies between the measured claims and HANDOFF 9k.

  1. C12b measures 5.8% -> 28.4% (4.9x) at the 2022-09 boundary.
     HANDOFF 9k.4 records 5.7% -> 26.4% (4.6x).
  2. C9e measures a smallest arm of 348 parameters.
     HANDOFF 9k.5 and the manuscript say 349.

Reads only. Prints every candidate computation and marks which, if any,
reproduces the recorded figure. A candidate that matches is an explanation;
none matching means the recorded figure came from something not tried here,
which is itself the answer.
"""
import sys, itertools
import numpy as np
import pandas as pd

TARGET_PRE, TARGET_POST, TOL = 5.7, 26.4, 0.25
CUT = pd.Timestamp("2022-09-01", tz="UTC")


def tcol(d):
    return next((c for c in ("timestamp", "start", "onset", "time", "t_start")
                 if c in d.columns), None)


def shares(d, tsname):
    t = pd.to_datetime(d[tsname], errors="coerce", utc=True, format="mixed")
    nm = d["cause"].astype(str) != "meteorological"
    pre, post = t < CUT, t >= CUT
    if pre.sum() < 30 or post.sum() < 30:
        return None
    return (nm[pre].mean() * 100, nm[post].mean() * 100,
            int(pre.sum()), int(post.sum()))


def boundary(path):
    d = pd.read_csv(path)
    ts = tcol(d)
    print(f"file: {path}")
    print(f"rows {len(d):,} | columns {list(d.columns)}")
    if ts is None:
        print("no timestamp column; cannot locate the boundary"); return
    print(f"horizons present: {sorted(d['horizon'].astype(str).unique())}\n")

    print(f"{'candidate':34} {'pre %':>8} {'post %':>8} {'ratio':>7} "
          f"{'n pre':>7} {'n post':>7}   matches 5.7/26.4?")
    cands = [("horizon == 1h  (what C12b does)", d[d["horizon"].astype(str) == "1h"]),
             ("all horizons pooled", d)]
    for h in sorted(d["horizon"].astype(str).unique()):
        if h != "1h":
            cands.append((f"horizon == {h}", d[d["horizon"].astype(str) == h]))
    # a plausible alternative: 'cause' grouped differently
    sub = d[d["horizon"].astype(str) == "1h"]
    cands.append(("1h, 'mixed' counted as met.",
                  sub.assign(cause=sub["cause"].replace("mixed", "meteorological"))))
    cands.append(("1h, 'negligible' dropped",
                  sub[sub["cause"].astype(str) != "negligible"]))
    cands.append(("1h, boundary at 2022-01 instead", sub))

    for name, frame in cands:
        global CUT
        old = CUT
        if "2022-01" in name:
            CUT = pd.Timestamp("2022-01-01", tz="UTC")
        r = shares(frame, ts)
        CUT = old
        if r is None:
            print(f"{name:34} {'too few events either side':>40}"); continue
        a, b, na, nb = r
        hit = (abs(a - TARGET_PRE) <= TOL) and (abs(b - TARGET_POST) <= TOL)
        print(f"{name:34} {a:8.1f} {b:8.1f} {b/a:7.1f} {na:7,} {nb:7,}"
              f"   {'<== MATCHES' if hit else ''}")


def params(path):
    d = pd.read_csv(path)
    print(f"\n\nfile: {path}\nrows {len(d):,}")
    n = pd.to_numeric(d["n_parameters"], errors="coerce")
    print(f"\noverall minimum across all rows: {int(n.min())}")
    if "fold" in d.columns:
        print("\nsmallest parameter count per fold:")
        for f, g in d.groupby("fold"):
            gn = pd.to_numeric(g["n_parameters"], errors="coerce")
            i = gn.idxmin()
            print(f"  fold {f}: {int(gn.min())}  ({g.loc[i, 'family']} "
                  f"{g.loc[i, 'config']})")
    if {"family", "config"} <= set(d.columns):
        key = d["family"].astype(str) + " " + d["config"].astype(str)
        per = d.assign(_a=key).groupby("_a")["n_parameters"].agg(
            ["min", "max", "mean", "nunique"])
        sm = per.sort_values("mean").head(3)
        print("\nthree smallest arms, by MEAN parameter count over folds:")
        print(sm.to_string(float_format=lambda x: f"{x:.2f}"))
        print("\n349 vs 348: a fold-MEAN of 349.33 for the smallest arm would")
        print("explain the recorded 349, and is the same fold-averaging that")
        print("patch_fig15.py removed from the Fig. 15 annotation.")
        varying = per[per["nunique"] > 1]
        print(f"\narms whose parameter count VARIES between folds: "
              f"{len(varying)} of {len(per)}")
        if len(varying):
            print(varying.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    boundary(sys.argv[1] if len(sys.argv) > 1
             else "ramps_hot_all/ramp_events.csv")
    params(sys.argv[2] if len(sys.argv) > 2
           else "capacity_hot_all/capacity.csv")
