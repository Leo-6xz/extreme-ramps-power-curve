"""Tests for rolling-origin evaluation splits.

The properties that make a split valid: train strictly before test in every
fold, no overlap, a gap at least the forecast horizon, and honest reporting of
which folds span a regime boundary.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import splits as SP  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def idx_of(n, freq="10min"):
    return pd.date_range("2016-01-01", periods=n, freq=freq, tz="UTC")


def test_temporal_validity():
    print("\nevery fold trains strictly on its own past")
    idx = idx_of(10000)
    folds = list(SP.rolling_origin(idx, n_folds=5))
    check("five folds produced", len(folds) == 5, str(len(folds)))

    for train, test, info in folds:
        last_train = idx[train][-1]
        first_test = idx[test][0]
        if last_train >= first_test:
            check(f"fold {info['fold']}: train precedes test", False,
                  f"{last_train} >= {first_test}")
            return
        if (train & test).any():
            check(f"fold {info['fold']}: no overlap", False)
            return
    check("train precedes test in every fold", True)
    check("no fold overlaps train and test", True)

    sizes = [int(t.sum()) for t, _, _ in folds]
    check("the expanding window grows monotonically",
          all(a < b for a, b in zip(sizes, sizes[1:])), str(sizes))

    tests = [set(np.flatnonzero(te)) for _, te, _ in folds]
    check("test sets are disjoint",
          all(not (a & b) for i, a in enumerate(tests) for b in tests[i + 1:]))
    covered = set().union(*tests)
    check("test sets together cover the later record",
          len(covered) > 0.6 * len(idx), f"{len(covered)} of {len(idx)}")


def test_gap():
    print("\na gap prevents the last train target leaking into test")
    idx = idx_of(5000)
    h = pd.Timedelta("4h")
    for train, test, info in SP.rolling_origin(idx, n_folds=3, gap=h):
        last_train = idx[train][-1]
        first_test = idx[test][0]
        check(f"fold {info['fold']}: gap at least the horizon",
              first_test - last_train > h,
              f"{first_test - last_train} > {h}")

    no_gap = list(SP.rolling_origin(idx, n_folds=3))
    gapped = list(SP.rolling_origin(idx, n_folds=3, gap=h))
    check("a gap costs some test samples, as it must",
          int(gapped[0][1].sum()) < int(no_gap[0][1].sum()),
          f"{int(gapped[0][1].sum())} vs {int(no_gap[0][1].sum())}")


def test_sliding_window():
    print("\nsliding window keeps train length fixed")
    idx = idx_of(10000)
    sizes = [int(t.sum()) for t, _, _ in
             SP.rolling_origin(idx, n_folds=4, expanding=False)]
    spread = max(sizes) - min(sizes)
    check("train sizes are near constant", spread <= max(sizes) * 0.05,
          f"{sizes}")
    exp = [int(t.sum()) for t, _, _ in
           SP.rolling_origin(idx, n_folds=4, expanding=True)]
    check("expanding grows where sliding does not", exp[-1] > sizes[-1],
          f"{exp[-1]} vs {sizes[-1]}")


def test_regime_composition():
    print("\nfolds report which regime they test")
    n = 10000
    idx = idx_of(n)
    boundary = idx[int(0.75 * n)]
    reg = pd.Series(np.where(idx < boundary, "pre", "post"), index=idx)

    folds = list(SP.rolling_origin(idx, n_folds=5))
    t = SP.describe_folds(idx, folds, reg)
    check("one row per fold", len(t) == 5, str(len(t)))
    check("composition columns present",
          {"test_pre", "test_post"} <= set(t.columns), str(list(t.columns)))
    check("early folds test only the earlier regime",
          float(t.iloc[0].get("test_pre", 0)) == 1.0)
    check("late folds test only the later regime",
          float(t.iloc[-1].get("test_post", 0)) == 1.0)
    check("exactly one fold spans the boundary",
          int(t["spans_boundary"].sum()) == 1,
          f"{int(t['spans_boundary'].sum())} folds")
    check("that fold is the informative one for generalisation",
          bool(t[t["spans_boundary"]].iloc[0]["fold"] in (3, 4)),
          f"fold {t[t['spans_boundary']].iloc[0]['fold']}")


def test_pooling():
    print("\npooling reports spread, not just a mean")
    tight = [{"rmse": 0.10}, {"rmse": 0.11}, {"rmse": 0.09}]
    wide = [{"rmse": 0.02}, {"rmse": 0.30}, {"rmse": 0.05}]
    a, b = SP.pooled_and_per_fold(tight), SP.pooled_and_per_fold(wide)
    check("mean reported", abs(a["mean"] - 0.10) < 1e-9)
    check("spread reported", a["sd"] < 0.02 and b["sd"] > 0.10,
          f"{a['sd']:.4f} vs {b['sd']:.4f}")
    check("a consistent result is marked consistent", a["consistent"])
    check("a result whose spread exceeds its mean is NOT",
          not b["consistent"],
          f"mean {b['mean']:.3f}, sd {b['sd']:.3f}")

    # The case the first version got wrong: measured POD across three HKUST
    # folds was 0.15, 0.56, 0.80 — sd 0.26 below mean 0.52, so `sd < |mean|`
    # called it consistent despite a FIVEFOLD range.
    pod = [{"POD": 0.1538}, {"POD": 0.5625}, {"POD": 0.8049}]
    c = SP.pooled_and_per_fold(pod, key="POD")
    check("a fivefold range is NOT consistent, though sd < mean",
          not c["consistent"],
          f"mean {c['mean']:.3f}, sd {c['sd']:.3f}, "
          f"ratio {c['range_ratio']:.1f}x, cv {c['cv']:.2f}")
    check("the range ratio is reported so the reader can see why",
          abs(c["range_ratio"] - 0.8049 / 0.1538) < 0.01)
    check("coefficient of variation reported too",
          abs(c["cv"] - c["sd"] / abs(c["mean"])) < 1e-9)

    steady = [{"POD": 0.50}, {"POD": 0.55}, {"POD": 0.52}]
    d = SP.pooled_and_per_fold(steady, key="POD")
    check("a genuinely steady metric still passes", d["consistent"],
          f"ratio {d['range_ratio']:.2f}x, cv {d['cv']:.3f}")
    check("min and max reported so the range is visible",
          abs(b["min"] - 0.02) < 1e-9 and abs(b["max"] - 0.30) < 1e-9)
    check("no folds gives no result", SP.pooled_and_per_fold([])["n_folds"] == 0)


def test_guards():
    print("\ninvalid configurations are refused")
    idx = idx_of(1000)
    for bad, why in ((dict(n_folds=0), "zero folds"),
                     (dict(min_train_frac=1.5), "no test data")):
        try:
            list(SP.rolling_origin(idx, **bad))
            check(f"{why} raises", False)
        except ValueError:
            check(f"{why} raises", True)


if __name__ == "__main__":
    for t in (test_temporal_validity, test_gap, test_sliding_window,
              test_regime_composition, test_pooling, test_guards):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
