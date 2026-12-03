"""Tests for the revision analyses. Each plants the condition it checks.

Run:  python tests/test_revision.py      (or pytest)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revision import stats_tests as st
from revision import detection as det
from revision import physics_features as pf
from revision import skill as sk
from revision import pcmci_power as pw
from revision import cubico as cb


def test_dm_size_and_power():
    r = st.selftest(n_sim=200, T=1500, seed=11, verbose=False)
    assert 0.02 <= r["dm_null"] <= 0.10, r          # HAC holds size
    assert r["naive_null"] >= 0.25, r               # i.i.d. variance does not
    assert r["dm_alt"] >= 0.30, r


def test_clark_west_nested():
    r = st.selftest(n_sim=200, T=1500, seed=12, verbose=False)
    assert 0.02 <= r["cw_nested_null"] <= 0.11, r
    assert r["cw_nested_alt"] >= 0.95, r
    # plain DM is CONSERVATIVE against a nested reference, not liberal
    assert r["dm_nested_null"] <= 0.06, r


def test_hac_lag_respects_overlap():
    x = np.random.default_rng(0).standard_normal(5000)
    assert st.andrews_lag(x, h=6) >= 5


def test_detection_definitions_reconcile_table14():
    # p90 row: POD 0.478, ALL alarms per event 2.5 -> FAR 0.81, CSI 0.158
    E = 10000; H = 4780; A = 25000; F = A - H
    alarm = np.r_[np.ones(H), np.ones(F), np.zeros(E - H)].astype(bool)
    event = np.r_[np.ones(H), np.zeros(F), np.ones(E - H)].astype(bool)
    s = det.scores(alarm, event)
    assert abs(s.far - 0.809) < 0.002 and abs(s.csi - 0.158) < 0.002
    assert abs(s.alarms_per_event - 2.5) < 1e-9
    assert abs(s.false_alarms_per_event - 2.022) < 1e-3


def test_out_of_sample_threshold_is_not_oracle():
    rng = np.random.default_rng(1)
    def fold(n):
        ev = rng.random(n) < 0.1
        sc = rng.normal(0, 1, n) + 1.2 * ev
        return sc, ev
    sc_c, ev_c = fold(5000); sc_t, ev_t = fold(5000)
    th, oos, oracle = det.out_of_sample(sc_c, ev_c, sc_t, ev_t)
    assert np.isfinite(th)
    assert oracle.csi >= oos.csi - 1e-12           # oracle is an upper bound


def test_rules_rank_as_the_mechanism_predicts():
    """Plant ramps that follow curve sensitivity, not wind level."""
    rng = np.random.default_rng(2)
    n = 40000
    v = rng.uniform(2, 24, n)
    dv = rng.normal(0, 1.5, n)
    curve = lambda x: np.clip((np.asarray(x) - 3.5) / 8.5, 0, 1)
    dp = np.abs(curve(v + dv) - curve(v))
    event = dp + rng.normal(0, 0.03, n) > np.quantile(dp, 0.9)
    pn = curve(v); lag = curve(v - dv)
    half = n // 2
    mk = lambda sl: dict(v=v[sl], dv_1h=dv[sl], p_norm_now=pn[sl],
                         p_norm_lag=lag[sl], event=event[sl])
    res = det.evaluate_rules(mk(slice(0, half)), mk(slice(half, n)), curve)
    csi = {k: s.csi for k, (th, s) in res.items()}
    assert csi["sensitivity"] > csi["rapid_change"] > csi["high_wind (20 m/s)"]
    assert csi["high_wind (20 m/s)"] < 0.05


def test_physics_features_follow_the_mechanism():
    r = pf.selftest(verbose=False)
    assert r["max_abs_curve_error"] < 0.02
    assert r["slope_at_8"] > 0.15 and r["slope_at_18"] < 0.01
    assert r["trend_3ms_at_7"] > 0.3 and r["trend_3ms_at_20"] < 0.01
    assert 1.18 < r["rho_15C"] < 1.22


def test_curve_fitted_on_training_only_is_enforced_by_caller():
    # A curve is an object fitted once; applying it never refits.
    rng = np.random.default_rng(4)
    v = rng.uniform(0, 25, 5000); p = np.clip((v - 3.5) / 8.5, 0, 1)
    c = pf.fit_curve(v, p)
    before = c.p.copy()
    _ = pf.build(c, v[:10], np.zeros(10), p[:10], np.full(10, 10.0),
                 np.full(10, 0.1), area_m2=5281.02, p_rated_w=2.3e6)
    assert np.array_equal(before, c.p)


def test_skill_names_the_strongest_reference():
    s = sk.selftest(verbose=False)
    best = s.sort_values("rmse_ref_median").iloc[0]
    assert best["reference"] == "clearsky_persistence"
    pers = s.set_index("reference").loc["persistence", "skill_mean"]
    assert pers > 0.25 and best["skill_mean"] < 0.12
    assert s.set_index("reference").loc["persistence", "test"] == "Clark-West"


def test_min_detectable_r_matches_simulation():
    rng = np.random.default_rng(0)
    n, k = 40, 3
    rc = pw.min_detectable_r(n, k)
    rej = 0
    for _ in range(3000):
        Z = rng.standard_normal((n, k))
        x, y = rng.standard_normal(n), rng.standard_normal(n)
        rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        rej += abs(np.corrcoef(rx, ry)[0, 1]) > rc
    assert 0.035 <= rej / 3000 <= 0.065


def test_cubico_loader_round_trip():
    r = cb.selftest(verbose=False)
    assert r["rows"] == 500
    assert abs(r["stopped_peak"] - 0.5) < 1e-9     # one of two turbines
    assert 0.8 < r["p_norm_max"] <= 1.0
    assert r["wind_col"] == "Wind speed (m/s)"     # not the std-dev column


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    bad = 0
    for f in fns:
        try:
            f(); print(f"  pass  {f.__name__}")
        except AssertionError as e:
            bad += 1; print(f"  FAIL  {f.__name__}: {e}")
    print(f"\n{len(fns) - bad} of {len(fns)} passed")
    sys.exit(1 if bad else 0)
