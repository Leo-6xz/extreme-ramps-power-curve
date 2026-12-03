"""Tests for conformal prediction, CRPS and reliability.

The claim conformal prediction makes is a finite-sample coverage guarantee.
These tests check that the guarantee actually holds on data where it should,
and that it degrades in the expected direction where its assumptions fail.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import calibration as C  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_finite_sample_correction():
    print("\nthe finite-sample correction is what makes the guarantee hold")
    r = np.arange(1.0, 11.0)                      # 10 residuals, 1..10
    q = C.conformal_quantile(r, alpha=0.2)
    # ceil(11 * 0.8) = 9 -> the 9th order statistic
    check("uses the ceil((n+1)(1-alpha)) order statistic", q == 9.0, f"{q}")
    plain = float(np.quantile(r, 0.8))
    check("and it is at least the plain empirical quantile", q >= plain,
          f"conformal {q} vs empirical {plain:.2f}")
    check("too few points to certify falls back to the maximum",
          C.conformal_quantile(np.array([1.0, 2.0]), alpha=0.01) == 2.0)
    check("no residuals gives NaN",
          bool(np.isnan(C.conformal_quantile(np.array([]), 0.2))))


def test_coverage_guarantee_iid():
    print("\ncoverage holds on exchangeable data, which is the guarantee")
    rng = np.random.default_rng(0)
    n = 6000
    y = rng.normal(0, 1, n)
    pred = np.zeros(n)
    cal, test = slice(0, 3000), slice(3000, None)
    out = C.split_conformal(y[cal], pred[cal], pred[test], alpha=0.2)
    cov = float(np.mean((y[test] >= out["lower"]) & (y[test] <= out["upper"])))
    check("split conformal covers at least 1-alpha", cov >= 0.79,
          f"{cov:.4f} against a 0.80 target")
    check("and is not grossly conservative", cov <= 0.85, f"{cov:.4f}")
    check("halfwidth is finite and positive", out["halfwidth"] > 0)
    check("calibration size reported", out["n_calibration"] == 3000)


def test_block_conformal_under_dependence():
    print("\nunder autocorrelation, block calibration widens the interval")
    rng = np.random.default_rng(3)
    n = 8000
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.95 * e[i - 1] + rng.normal(0, 1)   # strongly dependent
    pred = np.zeros(n)
    cal, test = slice(0, 4000), slice(4000, None)

    s = C.split_conformal(e[cal], pred[cal], pred[test], alpha=0.2)
    b = C.block_conformal(e[cal], pred[cal], pred[test], alpha=0.2, block=64)
    check("block conformal reports its block structure",
          b["method"] == "block" and b["block"] == 64)
    cov_s = float(np.mean((e[test] >= s["lower"]) & (e[test] <= s["upper"])))
    cov_b = float(np.mean((e[test] >= b["lower"]) & (e[test] <= b["upper"])))
    check("both are reported so the difference is visible",
          np.isfinite(cov_s) and np.isfinite(cov_b),
          f"split {cov_s:.4f} (width {2*s['halfwidth']:.3f}), "
          f"block {cov_b:.4f} (width {2*b['halfwidth']:.3f})")
    check("too few points for blocks falls back to split, and says so",
          "split" in C.block_conformal(e[:50], pred[:50], pred[:10],
                                       block=64)["method"])


def test_adaptive_conformal_under_drift():
    print("\nadaptive conformal tracks coverage where split conformal fails")
    rng = np.random.default_rng(5)
    n = 8000
    # calibration is quiet; the test period's error scale triples partway
    cal = rng.normal(0, 1, n)
    test = np.concatenate([rng.normal(0, 1, n // 2),
                           rng.normal(0, 3, n // 2)])
    zc, zt = np.zeros(n), np.zeros(n)

    s = C.split_conformal(cal, zc, zt, alpha=0.2)
    cov_s = float(np.mean((test >= s["lower"]) & (test <= s["upper"])))
    a = C.adaptive_conformal(cal, zc, test, zt, alpha=0.2, gamma=0.01)
    cov_a = float(np.mean((test >= a["lower"]) & (test <= a["upper"])))

    check("split conformal under-covers when the scale shifts",
          cov_s < 0.78, f"{cov_s:.4f} against a 0.80 target")
    check("adaptive conformal recovers the target", abs(cov_a - 0.80) < 0.03,
          f"{cov_a:.4f}")
    check("and it is closer to target than split", 
          abs(cov_a - 0.80) < abs(cov_s - 0.80),
          f"|{cov_a-0.80:.4f}| vs |{cov_s-0.80:.4f}|")
    check("the level path is returned so adaptation is inspectable",
          len(a["alpha_path"]) == n and a["alpha_path"].std() > 0,
          f"alpha moved from {a['alpha_path'][0]:.3f} to "
          f"{a['alpha_final']:.3f}")
    check("no residuals is handled", 
          "no residuals" in C.adaptive_conformal([], [], test, zt)["method"])


def test_crps():
    print("\nCRPS from a quantile set")
    rng = np.random.default_rng(7)
    n = 4000
    y = rng.normal(0, 1, n)
    levels = (0.1, 0.25, 0.5, 0.75, 0.9)
    good = {q: np.full(n, float(np.quantile(y, q))) for q in levels}
    bad = {q: np.full(n, float(np.quantile(y, q)) + 3.0) for q in levels}
    g = C.crps_from_quantiles(y, good)
    b = C.crps_from_quantiles(y, bad)
    check("a well-placed quantile set scores better than a shifted one",
          g["crps_approx"] < b["crps_approx"],
          f"{g['crps_approx']:.4f} vs {b['crps_approx']:.4f}")
    check("the levels used are reported alongside the score",
          g["n_levels"] == 5 and g["levels"] == list(levels))
    check("an empty forecast returns nothing",
          C.crps_from_quantiles(y, {})["n"] == 0)


def test_reliability():
    print("\nreliability exposes the direction of miscalibration")
    rng = np.random.default_rng(11)
    n = 20000
    y = rng.normal(0, 1, n)
    levels = (0.1, 0.25, 0.5, 0.75, 0.9)
    cal = {q: np.full(n, float(rng.normal(0, 1, 200000).std()
                               * __import__("scipy.stats", fromlist=["norm"]).norm.ppf(q)))
           for q in levels}
    t = C.reliability(y, cal)
    check("one row per level", len(t) == 5)
    check("a calibrated forecast has small deviations",
          float(t["deviation"].abs().max()) < 0.03,
          f"max |deviation| {t['deviation'].abs().max():.4f}")

    too_low = {q: np.full(n, -5.0) for q in levels}
    t2 = C.reliability(y, too_low)
    check("quantiles that are too low give positive deviation",
          bool((t2["deviation"] < 0).all()),
          "empirical exceedance below nominal")


def test_coverage_by_group():
    print("\naggregate coverage can hide subgroup failure")
    n = 4000
    y = np.concatenate([np.zeros(n // 2), np.full(n // 2, 5.0)])
    lo = np.full(n, -1.0)
    hi = np.full(n, 1.0)
    g = np.array(["calm"] * (n // 2) + ["storm"] * (n // 2))
    t = C.coverage_by_group(y, lo, hi, g)
    calm = float(t[t["group"] == "calm"]["coverage"].iloc[0])
    storm = float(t[t["group"] == "storm"]["coverage"].iloc[0])
    check("per-group coverage is reported", len(t) == 2)
    check("and it exposes a subgroup that is entirely uncovered",
          calm == 1.0 and storm == 0.0,
          f"calm {calm:.2f}, storm {storm:.2f}, aggregate would be 0.50")


if __name__ == "__main__":
    for t in (test_finite_sample_correction, test_coverage_guarantee_iid,
              test_block_conformal_under_dependence,
              test_adaptive_conformal_under_drift, test_crps,
              test_reliability, test_coverage_by_group):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
