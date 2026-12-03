"""Tests for the design matrix and the three-head model.

The most important test here is the LOOKAHEAD test: features built on a
truncated series must equal features built on the full one. Leakage is silent
and makes everything downstream meaningless, and reading the code is not a
reliable way to catch it.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import design as D, gbm as G, metrics as M  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def series(n=3000, freq="1h", seed=0):
    idx = pd.date_range("2016-01-01", periods=n, freq=freq, tz="UTC")
    rng = np.random.default_rng(seed)
    v = np.abs(np.cumsum(rng.normal(0, 0.3, n)) * 0.1 + 9)
    p = np.clip(v ** 3 * 20, 0, 48300) + rng.normal(0, 500, n)
    return (pd.Series(p, index=idx), pd.DataFrame({"wind": v}, index=idx))


def test_lags_by_time():
    print("\nlags are taken by TIME, not by row")
    p, _ = series(200)
    holed = p.drop(p.index[10])
    L = D.lag_features(holed, [pd.Timedelta("1h")], "power")
    t = holed.index[10]                       # its 1h-ago value was dropped
    check("a missing past value gives NaN, not the wrong instant",
          bool(np.isnan(L.loc[t].iloc[0])), f"{L.loc[t].iloc[0]}")
    ok_t = holed.index[50]
    check("where the past exists the lag is exact",
          abs(float(L.loc[ok_t].iloc[0]) - float(p.loc[ok_t - pd.Timedelta("1h")]))
          < 1e-9)


def test_no_lookahead():
    print("\nTHE leakage test: truncation must not change any feature")
    p, ex = series(2000)

    def build(idx):
        return D.build_design_matrix(p.reindex(idx), ex.reindex(idx))

    r = D.assert_no_lookahead(build, p.index)
    check("no feature depends on the future",
          r["ok"], f"{r['n_compared']} features over {r['n_rows']} rows; "
          f"offenders={r['offenders']}")

    # a deliberately leaky feature MUST be caught, or the test proves nothing
    def leaky(idx):
        X = D.build_design_matrix(p.reindex(idx), ex.reindex(idx))
        s = p.reindex(idx)
        X["future_power"] = s.shift(-1)       # peeks one step ahead
        X["centred_mean"] = s.rolling(5, center=True).mean()
        return X

    r2 = D.assert_no_lookahead(leaky, p.index)
    check("and a planted leak IS caught", not r2["ok"],
          f"offenders={r2['offenders']}")
    for c, why in r2.get("reasons", {}).items():
        print(f"        {c}: {why}")
    check("both leaky columns named",
          {"future_power", "centred_mean"} <= set(r2["offenders"]),
          str(r2["offenders"]))


def test_calendar_is_origin_safe():
    print("\ncalendar features are computable for any origin")
    future = pd.date_range("2035-01-01", periods=5, freq="1h", tz="UTC")
    c = D.calendar_features(future)
    check("computable far beyond the record", c.notna().all().all())
    check("bounded to [-1, 1]", float(c.abs().max().max()) <= 1.0)


def test_align_once():
    print("\nalignment happens once, so every model sees the same rows")
    p, ex = series(500)
    X = D.build_design_matrix(p, ex)
    y = pd.Series(np.r_[np.nan, np.diff(p.to_numpy())] / 48300.0, index=p.index)
    Xa, ya, idx = D.align_xy(X, y)
    check("no missing values survive",
          bool(Xa.notna().all().all() and ya.notna().all()))
    check("X and y have identical index", Xa.index.equals(ya.index))
    elig = pd.Series(False, index=p.index)
    elig.iloc[:300] = True
    Xb, yb, _ = D.align_xy(X, y, eligible=elig.reindex(X.index))
    check("an eligibility mask restricts further", len(Xb) < len(Xa),
          f"{len(Xb)} vs {len(Xa)}")


def test_three_heads():
    print("\nthree heads, fitted on training rows only")
    p, ex = series(4000)
    X = D.build_design_matrix(p, ex)
    fwd = p.reindex(p.index + pd.Timedelta("2h"))
    fwd.index = p.index
    y = (fwd - p) / 48300.0
    Xa, ya, idx = D.align_xy(X, y)
    cut = int(0.7 * len(Xa))
    Xtr, ytr, Xte, yte = Xa.iloc[:cut], ya.iloc[:cut], Xa.iloc[cut:], ya.iloc[cut:]

    m = G.RampForecaster(threshold=0.02).fit(Xtr, ytr)
    check("point head predicts one value per row",
          m.predict(Xte).shape == (len(Xte),))

    q = m.predict_quantiles(Xte)
    levels = [k for k in q if isinstance(k, float)]
    check("one forecast per quantile level", len(levels) == 5)
    arr = np.column_stack([q[k] for k in sorted(levels)])
    check("quantiles do not cross after sorting",
          bool((np.diff(arr, axis=1) >= -1e-12).all()),
          f"{q['_n_crossings_fixed']} crossings were fixed")

    cls = m.predict_class(Xte)
    check("classifier emits known labels",
          set(np.unique(cls)) <= {"up", "down", "none"}, str(set(np.unique(cls))))
    pr = m.predict_proba(Xte)
    check("probabilities sum to one",
          bool(np.allclose(pr.sum(axis=1).to_numpy(), 1.0)))

    rmse = M.deterministic(yte.to_numpy(), m.predict(Xte))["rmse"]
    persist = M.deterministic(yte.to_numpy(), np.zeros(len(yte)))["rmse"]
    check("beats persistence on a series with real structure",
          rmse < persist, f"{rmse:.5f} vs {persist:.5f}")


def test_guards():
    print("\nguards")
    p, ex = series(4000)
    X = D.build_design_matrix(p, ex)
    y = pd.Series(np.zeros(len(p)), index=p.index)
    Xa, ya, _ = D.align_xy(X, y)

    try:
        G.RampForecaster().fit(Xa.iloc[:50], ya.iloc[:50])
        check("too little training data is refused", False)
    except ValueError as e:
        check("too little training data is refused", "fit noise" in str(e))

    try:
        G.RampForecaster(threshold=0.5).fit(Xa, ya)
        check("a target with only one class is refused", False)
    except ValueError as e:
        check("a target with only one class is refused",
              "nothing to classify" in str(e))

    fwd = p.reindex(p.index + pd.Timedelta("2h"))
    fwd.index = p.index
    y2 = (fwd - p) / 48300.0
    Xb, yb, _ = D.align_xy(X, y2)
    m = G.RampForecaster(threshold=0.02).fit(Xb.iloc[:2000], yb.iloc[:2000],
                                             heads=("point",))
    try:
        m.predict(Xb.iloc[2000:].drop(columns=[Xb.columns[0]]))
        check("a feature mismatch is refused", False)
    except ValueError as e:
        check("a feature mismatch is refused", "feature mismatch" in str(e))


def test_classifier_scores_vs_point_scores():
    print("\nthe classifier is scored separately from the point head")
    # a point forecast near the conditional mean, and a classifier that flags
    # the extremes it belongs to
    y = np.array([0.5, -0.5, 0.01, 0.02, 0.6, -0.7, 0.0, 0.03])
    point = np.full(8, 0.02)                     # never crosses 0.3
    cls = np.array(["up", "down", "none", "none", "up", "down", "none",
                    "none"], dtype=object)

    ev_point = M.event_scores(y, point, 0.3)
    ev_cls = M.class_event_scores(y, cls, 0.3)
    check("the point head detects nothing, as squared-error loss implies",
          ev_point["POD"] == 0.0, f"POD {ev_point['POD']}")
    check("the classifier detects every event", ev_cls["POD"] == 1.0,
          f"POD {ev_cls['POD']} on {ev_cls['n_events_observed']} events")
    check("and it is reporting on the same events",
          ev_cls["n_events_observed"] == 4)
    check("direction accuracy reported separately from detection",
          ev_cls["direction_accuracy"] == 1.0)

    # a hit with the WRONG sign is not a useful forecast
    wrong = np.array(["down", "up", "none", "none", "down", "up", "none",
                      "none"], dtype=object)
    ev_w = M.class_event_scores(y, wrong, 0.3)
    check("flagging the wrong direction still counts as detection",
          ev_w["POD"] == 1.0)
    check("but direction accuracy exposes it", ev_w["direction_accuracy"] == 0.0,
          f"{ev_w['direction_accuracy']}")

    quiet = M.class_event_scores(np.zeros(50), np.full(50, "none", dtype=object),
                                 0.3)
    check("a window with no events reports zero, not a misleading NaN POD",
          quiet["n_events_observed"] == 0)


def test_feature_groups_and_ablation():
    print("\nfeature groups partition the design matrix")
    p, ex = series(600)
    X = D.build_design_matrix(p, ex)
    X["solar_elevation"] = 1.0
    X["post_2022_09"] = 0
    g = D.feature_groups(X.columns, exog_names=["wind"])

    allocated = sum(len(v) for v in g.values())
    check("every column lands in exactly one group",
          allocated == X.shape[1], f"{allocated} of {X.shape[1]}")
    check("nothing is left unclassified", "other" not in g,
          str(g.get("other", [])))
    check("power_now is separated from power history",
          g["power_now"] == ["power_now"] and len(g["power_history"]) > 1)
    check("exogenous history is recognised by prefix",
          all(c.startswith("wind_") for c in g["exog_history"]))
    check("clock, geometry and regime are their own groups",
          {"clock", "geometry", "regime"} <= set(g))

    small = D.apply_ablation(X, g, ("exog_now", "exog_history"))
    check("an ablation drops exactly the named groups",
          small.shape[1] == X.shape[1] - len(g["exog_now"])
          - len(g["exog_history"]),
          f"{X.shape[1]} -> {small.shape[1]}")
    check("and leaves the row index untouched", small.index.equals(X.index))
    try:
        D.apply_ablation(X, g, tuple(g.keys()))
        check("removing every group is refused", False)
    except ValueError as e:
        check("removing every group is refused", "every feature" in str(e))

    check("each ablation states the question it answers",
          all(isinstance(v[1], str) and len(v[1]) > 20
              for v in D.ABLATIONS.values()))
    check("'full' removes nothing", D.ABLATIONS["full"][0] == ())


def test_detection_curve():
    print("\ndetection curve across decision thresholds")
    rng = np.random.default_rng(6)
    n = 4000
    y = rng.normal(0, 0.1, n)
    y[rng.choice(n, 60, replace=False)] = rng.normal(0, 0.6, 60)
    thr = 0.3
    obs = np.abs(y) >= thr
    # a probability that is informative but far from perfect
    p = np.clip(0.15 + 0.55 * obs + rng.normal(0, 0.2, n), 0, 1)

    c = M.detection_curve(y, p, thr)
    check("one row per operating point", len(c) == 19, str(len(c)))
    check("POD falls as the cut rises",
          bool((c["POD"].diff().dropna() <= 1e-9).all()),
          "a stricter cut can only flag fewer")
    check("alarms per event falls with the cut",
          bool((c["alarms_per_event"].diff().dropna() <= 1e-9).all()))
    check("the event count is recorded", c.attrs["n_events"] == int(obs.sum()))

    best = M.best_operating_point(c)
    check("a best operating point is chosen by CSI",
          best["selected_by"] == "CSI"
          and abs(best["CSI"] - c["CSI"].max()) < 1e-12,
          f"cut {best['cut']}, CSI {best['CSI']:.3f}")
    pod_max = M.best_operating_point(c, by="POD")
    check("maximising POD instead picks a MORE liberal cut",
          pod_max["cut"] <= best["cut"],
          f"POD-optimal cut {pod_max['cut']} vs CSI-optimal {best['cut']}")
    check("and it costs far more false alarms",
          pod_max["alarms_per_event"] >= best["alarms_per_event"],
          f"{pod_max['alarms_per_event']:.1f} vs "
          f"{best['alarms_per_event']:.1f} alarms per event")

    check("an empty window returns an empty curve",
          M.detection_curve(np.array([]), np.array([]), thr).empty)


def test_permutation_importance():
    print("\npermutation importance")
    n = 3000
    idx = pd.date_range("2016-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(4)
    signal = rng.normal(0, 1, n)
    X = pd.DataFrame({"useful": signal, "noise": rng.normal(0, 1, n)},
                     index=idx)
    y = pd.Series(2.0 * signal + rng.normal(0, 0.2, n), index=idx)
    m = G.RampForecaster(threshold=1.0).fit(X, y, heads=("point",))
    imp = G.permutation_importance(m, X, y, n_repeats=3)
    check("the informative feature ranks first",
          imp.iloc[0]["feature"] == "useful",
          f"{imp.iloc[0]['feature']} ({imp.iloc[0]['rmse_increase']:.4f})")
    check("noise contributes almost nothing",
          float(imp[imp["feature"] == "noise"]["rmse_increase"].iloc[0]) < 0.1)


if __name__ == "__main__":
    for t in (test_lags_by_time, test_no_lookahead, test_calendar_is_origin_safe,
              test_align_once, test_three_heads, test_guards,
              test_classifier_scores_vs_point_scores,
              test_feature_groups_and_ablation,
              test_detection_curve,
              test_permutation_importance):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
