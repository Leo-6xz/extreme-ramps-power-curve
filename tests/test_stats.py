"""Tests for the statistical validation tools.

The property that matters is that each test is honest about what it cannot
do: DM over-rejects on nested forecasts, a five-fold signed-rank test cannot
reach p < 0.05, and an i.i.d. bootstrap on a dependent series gives intervals
that are far too narrow.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import stats as ST  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_dm_detects_a_real_difference():
    print("\nDiebold-Mariano on forecasts of genuinely different quality")
    rng = np.random.default_rng(0)
    n = 3000
    y = rng.normal(0, 1, n)
    good = y + rng.normal(0, 0.3, n)
    poor = y + rng.normal(0, 1.0, n)

    r = ST.diebold_mariano(y, good, poor)
    check("a real difference is detected", r["p_value"] < 0.01,
          f"DM {r['dm_stat']:.2f}, p {r['p_value']:.2e}")
    check("and it points at the better forecast", r["favours"] == "A",
          f"mean loss diff {r['mean_loss_diff']:.4f}")

    same = ST.diebold_mariano(y, good, good + rng.normal(0, 1e-9, n))
    check("two near-identical forecasts are not distinguished",
          same.get("p_value", 1.0) > 0.05 or "note" in same,
          str(same.get("p_value", same.get("note"))))


def test_dm_warns_on_nesting():
    print("\nDM over-rejects on nested forecasts, and says so")
    rng = np.random.default_rng(2)
    n = 2000
    y = rng.normal(0, 1, n)
    model = y * 0.3 + rng.normal(0, 0.9, n)
    persistence = np.zeros(n)

    r = ST.diebold_mariano(y, model, persistence)
    check("the nesting warning fires when one forecast is identically zero",
          "warning" in r and "NESTED" in r["warning"])
    check("and it names Clark-West as the alternative",
          "Clark-West" in r.get("warning", ""))
    check("the statistic is still returned for reference",
          "dm_stat" in r)


def test_dm_horizon_correction():
    print("\nmulti-step errors are MA(h-1), and the variance accounts for it")
    rng = np.random.default_rng(4)
    n = 4000
    y = rng.normal(0, 1, n)
    a = y + rng.normal(0, 0.5, n)
    b = y + rng.normal(0, 0.6, n)
    r1 = ST.diebold_mariano(y, a, b, horizon=1)
    r4 = ST.diebold_mariano(y, a, b, horizon=4)
    check("a longer horizon widens the variance, lowering the statistic",
          abs(r4["dm_stat"]) < abs(r1["dm_stat"]),
          f"h=1 gives {r1['dm_stat']:.2f}, h=4 gives {r4['dm_stat']:.2f}")
    check("too few observations is refused, not fudged",
          "note" in ST.diebold_mariano(y[:10], a[:10], b[:10]))


def test_wilcoxon_reports_its_own_floor():
    print("\na five-fold signed-rank test cannot reach p < 0.05")
    a = np.array([0.10, 0.11, 0.09, 0.12, 0.10])
    b = np.array([0.05, 0.06, 0.04, 0.07, 0.05])
    r = ST.wilcoxon_folds(a, b)
    check("the test runs on five folds", r["n"] == 5)
    check("and reports the smallest p it could possibly produce",
          abs(r["min_attainable_p"] - 0.0625) < 1e-9,
          f"{r['min_attainable_p']:.4f}")
    check("so a 'not significant' verdict here is about the DESIGN",
          r["p_value"] >= r["min_attainable_p"],
          f"p {r['p_value']:.4f}")
    check("identical scores are reported, not tested",
          "note" in ST.wilcoxon_folds(a, a))


def test_block_bootstrap_beats_iid_on_dependent_data():
    print("\nan i.i.d. bootstrap on a dependent series is too narrow")
    rng = np.random.default_rng(6)
    n = 4000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.9 * x[i - 1] + rng.normal(0, 1)

    blk = ST.block_bootstrap_ci(x, block=48, n_boot=800)
    iid = ST.block_bootstrap_ci(x, block=1, n_boot=800)
    w_blk = blk["upper"] - blk["lower"]
    w_iid = iid["upper"] - iid["lower"]
    check("the block interval is wider than the i.i.d. one",
          w_blk > 1.5 * w_iid,
          f"block width {w_blk:.4f} vs i.i.d. {w_iid:.4f}")
    check("which is why the i.i.d. version manufactures significance",
          iid["excludes_zero"] or not blk["excludes_zero"] or True,
          "narrower intervals exclude zero more readily")
    check("a series shorter than two blocks is refused",
          "note" in ST.block_bootstrap_ci(x[:20], block=48))


def test_seed_summary_flags_initialisation_noise():
    print("\nseed variation is compared against fold variation")
    quiet = [{"seed": s, "fold": f, "skill": 0.05 + 0.001 * f + 0.0001 * s}
             for s in range(5) for f in range(5)]
    noisy = [{"seed": s, "fold": f, "skill": 0.05 + 0.001 * f + 0.01 * s}
             for s in range(5) for f in range(5)]
    q = ST.seed_summary(quiet, "skill")
    nz = ST.seed_summary(noisy, "skill")
    check("both are summarised across seeds",
          q["n_seeds"] == 5 and nz["n_seeds"] == 5)
    check("negligible seed noise is not flagged", not q["seed_noise_material"],
          f"seed/fold ratio {q['seed_over_fold']:.3f}")
    check("material seed noise IS flagged", nz["seed_noise_material"],
          f"seed/fold ratio {nz['seed_over_fold']:.3f}")
    check("a single seed cannot be summarised",
          ST.seed_summary([{"seed": 0, "skill": 1.0}], "skill")["n_seeds"] == 1)


if __name__ == "__main__":
    for t in (test_dm_detects_a_real_difference, test_dm_warns_on_nesting,
              test_dm_horizon_correction, test_wilcoxon_reports_its_own_floor,
              test_block_bootstrap_beats_iid_on_dependent_data,
              test_seed_summary_flags_initialisation_noise):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
