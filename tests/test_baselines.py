"""Tests for baselines and metrics.

The emphasis is on the properties that make a comparison honest: the same
eligibility mask everywhere, a named reference for skill, and clear-sky
persistence rather than plain persistence at a solar site.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import baselines as B, metrics as M  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_deterministic():
    print("\ndeterministic metrics")
    y = np.array([0.0, 1.0, 2.0, 3.0])
    p = np.array([0.0, 1.0, 2.0, 3.0])
    r = M.deterministic(y, p)
    check("a perfect forecast has zero error", r["rmse"] == 0.0 and r["mae"] == 0.0)
    r2 = M.deterministic(y, p + 1.0)
    check("a constant offset is all bias", abs(r2["bias"] - 1.0) < 1e-12
          and abs(r2["mae"] - 1.0) < 1e-12)
    check("normaliser divides through",
          abs(M.deterministic(y, p + 1.0, normaliser=2.0)["nmae"] - 0.5) < 1e-12)

    r3 = M.deterministic(y, p, mask=np.array([True, True, False, False]))
    check("the mask restricts the sample", r3["n"] == 2, str(r3["n"]))
    check("NaN is excluded without being counted",
          M.deterministic([1.0, np.nan], [1.0, 5.0])["n"] == 1)
    try:
        M.deterministic(y, p[:2])
        check("a shape mismatch raises", False)
    except ValueError:
        check("a shape mismatch raises", True)


def test_skill_score():
    print("\nskill against a named reference")
    check("half the reference error is 0.5 skill",
          abs(M.skill_score(0.5, 1.0) - 0.5) < 1e-12)
    check("matching the reference is zero skill",
          abs(M.skill_score(1.0, 1.0)) < 1e-12)
    check("worse than the reference is negative", M.skill_score(2.0, 1.0) < 0)
    check("a zero reference gives NaN, not infinity",
          bool(np.isnan(M.skill_score(1.0, 0.0))))


def test_persistence():
    print("\npersistence: the honest reference")
    idx = pd.date_range("2016-01-01", periods=10, freq="10min", tz="UTC")
    r = B.persistence_ramp(idx)
    check("the persistence RAMP forecast is exactly zero",
          bool((r == 0.0).all()) and len(r) == 10)

    p = pd.Series(np.arange(10, dtype=float), index=idx)
    pp = B.persistence_power(p, pd.Timedelta("1h"))
    check("persistence power repeats the origin value",
          bool((pp.to_numpy() == p.to_numpy()).all()))


def test_clearsky_persistence():
    print("\nclear-sky persistence: the RIGHT reference for PV")
    idx = pd.date_range("2024-06-01", periods=48, freq="15min", tz="UTC")
    cs = pd.Series(np.clip(np.sin(np.linspace(0, np.pi, 48)), 0, None) * 800.0,
                   index=idx)
    clear_day = cs * 0.9                      # kc = 0.9 all day
    h = pd.Timedelta("1h")

    fc = B.clearsky_persistence_power(clear_day, cs, h)
    truth = clear_day.reindex(idx + h)
    truth.index = idx
    ok = (np.isfinite(fc) & np.isfinite(truth)).to_numpy().copy()
    # The first origin has clear-sky power at zero with no prior index to
    # carry, so kc = 1 is the only available fallback there. Everywhere an
    # index exists the forecast must be exact.
    ok[0] = False
    err = float(np.abs(fc.to_numpy()[ok] - truth.to_numpy()[ok]).max())
    check("exact on a constant-kc day, once an index exists", err < 1e-9,
          f"max err {err:.2e}")

    plain = B.persistence_power(clear_day, h)
    e_plain = float(np.abs(plain.to_numpy()[ok] - truth.to_numpy()[ok]).mean())
    e_cs = float(np.abs(fc.to_numpy()[ok] - truth.to_numpy()[ok]).mean())
    check("plain persistence is much worse on the same day",
          e_plain > 10 * max(e_cs, 1e-9),
          f"plain MAE {e_plain:.2f} vs clear-sky {e_cs:.2e}")
    check("that gap is the sunrise a model must NOT be credited for",
          e_plain > 50, f"{e_plain:.1f} W")

    r = B.clearsky_persistence_ramp(clear_day, cs, h, 830.0)
    check("the implied ramp is finite where both endpoints exist",
          int(np.isfinite(r).sum()) > 30, str(int(np.isfinite(r).sum())))

    # --- two days, so a SECOND dawn has a prior index to carry -------------
    n = 192                                    # 2 days at 15 min
    ni = pd.date_range("2024-06-01", periods=n, freq="15min", tz="UTC")
    hh = np.arange(n) % 96
    lit = (hh > 24) & (hh < 72)
    cs2 = pd.Series(np.where(lit, 600.0, 0.0), index=ni)
    p2 = cs2 * 0.8                             # kc = 0.8 whenever measurable
    fc2 = B.clearsky_persistence_power(p2, cs2, pd.Timedelta("1h"))
    v = fc2.to_numpy()

    dark = ~lit
    dark_both = dark.copy()
    dark_both[:-4] &= dark[4:]
    dark_both[-4:] = False                     # no future inside the series
    n_bad = int(np.isnan(v[dark_both]).sum())
    check("night-to-night is forecast ZERO, not NaN", n_bad == 0,
          f"{n_bad} NaN of {int(dark_both.sum())} night-to-night origins")
    check("and those forecasts are exactly zero",
          float(np.nanmax(np.abs(v[dark_both]))) == 0.0)
    check("only the unavoidable tail is undefined",
          int(np.isnan(v).sum()) == 4, f"{int(np.isnan(v).sum())} NaN")

    dawns = np.flatnonzero(dark[:-4] & lit[4:])
    check("two dawns in a two-day series", len(dawns) >= 2, str(len(dawns)))
    second = int(dawns[-1])
    check("at a dawn WITH a prior index, that index is carried forward",
          abs(float(v[second]) - 0.8 * 600.0) < 1e-6,
          f"{float(v[second]):.1f} W, expected {0.8 * 600.0:.1f} "
          "(kc=0.8 carried, not kc=1)")
    first = int(dawns[0])
    check("at the FIRST dawn there is no prior index, so kc=1 is the fallback",
          abs(float(v[first]) - 600.0) < 1e-6, f"{float(v[first]):.1f} W")


def test_climatology():
    print("\nclimatology, fitted on training only")
    idx = pd.date_range("2016-01-01", periods=24 * 30, freq="1h", tz="UTC")
    y = pd.Series(np.sin(2 * np.pi * idx.hour / 24) + 1.0, index=idx)
    tab = B.fit_climatology(y, by=("hour",))
    check("one row per hour", len(tab) == 24, str(len(tab)))
    got = B.apply_climatology(idx, tab)
    check("it reproduces a pure diurnal signal",
          float(np.abs(got.to_numpy() - y.to_numpy()).max()) < 1e-9)
    check("an unconditional climatology is a single value",
          len(B.fit_climatology(y, by=())) == 1)


def test_probabilistic():
    print("\nprobabilistic baseline from training residuals")
    rng = np.random.default_rng(4)
    n = 20000
    y = rng.normal(0, 1, n)
    pred = np.zeros(n)
    tab = B.residual_quantiles(y, pred, (0.1, 0.5, 0.9))
    check("the median residual is near zero",
          abs(tab["_global"][0.5]) < 0.05, f"{tab['_global'][0.5]:.4f}")
    check("the 10-90 spread matches N(0,1)",
          abs(tab["_global"][0.9] - 1.2816) < 0.05
          and abs(tab["_global"][0.1] + 1.2816) < 0.05,
          f"{tab['_global'][0.1]:.3f} to {tab['_global'][0.9]:.3f}")

    q = B.apply_residual_quantiles(pred, tab)
    cov = M.coverage(y, q[0.1], q[0.9])
    check("the 10-90 interval covers about 80%",
          0.78 < cov["coverage"] < 0.82, f"{cov['coverage']:.4f}")
    check("width is reported alongside coverage", cov["mean_width"] > 2.0)

    pl = M.pinball_loss(y, q)
    check("pinball loss reported per quantile and averaged",
          set(pl) >= {0.1, 0.5, 0.9, "mean"} and pl["mean"] > 0)

    # conditioning on a group with heteroscedastic error should help
    g = np.where(np.arange(n) % 2 == 0, "calm", "windy")
    y2 = np.where(g == "calm", rng.normal(0, 0.5, n), rng.normal(0, 2.0, n))
    tabg = B.residual_quantiles(y2, pred, (0.1, 0.9), groups=g)
    check("per-group spreads differ when the error does",
          abs(tabg["windy"][0.9]) > 2 * abs(tabg["calm"][0.9]),
          f"calm {tabg['calm'][0.9]:.2f} vs windy {tabg['windy'][0.9]:.2f}")


def test_event_scores():
    print("\nramp detection scores")
    y = np.array([0.5, 0.5, 0.0, 0.0, 0.5, 0.0])
    p = np.array([0.5, 0.0, 0.5, 0.0, 0.0, 0.0])
    s = M.event_scores(y, p, 0.3)
    check("hits, misses and false alarms counted",
          s["hits"] == 1 and s["misses"] == 2 and s["false_alarms"] == 1,
          f"H{s['hits']} M{s['misses']} F{s['false_alarms']}")
    check("POD is hits over observed", abs(s["POD"] - 1 / 3) < 1e-12)
    check("FAR is false alarms over forecast", abs(s["FAR"] - 0.5) < 1e-12)
    check("the base rate is reported, so accuracy cannot mislead",
          abs(s["base_rate"] - 0.5) < 1e-12)

    rare = M.event_scores(np.zeros(1000), np.zeros(1000), 0.3)
    check("a never-observed event gives NaN POD, not zero",
          bool(np.isnan(rare["POD"])))


def test_by_group():
    print("\nper-group metrics")
    n = 600
    idx = pd.date_range("2016-01-01", periods=n, freq="10min", tz="UTC")
    g = np.array(["steep"] * 300 + ["saturated"] * 300)
    y = np.concatenate([np.ones(300), np.ones(300) * 2])
    p = np.concatenate([np.ones(300), np.ones(300) * 4])
    t = M.by_group(y, p, g)
    check("one row per group", len(t) == 2, str(len(t)))
    steep = t[t["group"] == "steep"].iloc[0]
    sat = t[t["group"] == "saturated"].iloc[0]
    check("the group with larger error is identified",
          sat["mae"] > steep["mae"], f"{sat['mae']} vs {steep['mae']}")
    check("an aggregate would have hidden that",
          abs(M.deterministic(y, p)["mae"] - 1.0) < 1e-12,
          "aggregate MAE 1.0 sits between 0.0 and 2.0")


if __name__ == "__main__":
    for t in (test_deterministic, test_skill_score, test_persistence,
              test_clearsky_persistence, test_climatology, test_probabilistic,
              test_event_scores, test_by_group):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
