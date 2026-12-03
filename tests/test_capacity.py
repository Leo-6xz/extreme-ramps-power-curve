"""Tests for the capacity sweep.

The scientific claim is that test error stops improving — and then worsens —
once capacity outruns what the data supports. These tests verify the machinery
detects that, on data where the answer is known by construction.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import capacity as C  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_parameter_count_grows():
    print("\nparameter count grows with depth")
    rng = np.random.default_rng(1)
    n = 2000
    X = rng.normal(0, 1, (n, 6))
    y = X[:, 0] * 2 + X[:, 1] + rng.normal(0, 0.3, n)
    t = C.capacity_sweep(X[:1500], y[:1500], X[1500:], y[1500:],
                         gbm_depths=(2, 4, 8), mlp_hidden=(), verbose=False)
    check("one row per configuration", len(t) == 3, str(len(t)))
    check("parameters increase with depth",
          bool((t["n_parameters"].diff().dropna() > 0).all()),
          str(list(t["n_parameters"])))
    check("train and test error both reported",
          {"train_rmse", "test_rmse", "overfit_gap"} <= set(t.columns))
    check("the sweep is sorted by capacity",
          t["n_parameters"].is_monotonic_increasing)
    check("the rungs genuinely differ in capacity",
          t["n_parameters"].max() >= 2 * t["n_parameters"].min(),
          f"{t['n_parameters'].min():,} to {t['n_parameters'].max():,}")

    # a sweep that does not vary capacity must SAY so, not report a flat curve
    flat = C.capacity_sweep(X[:1500], y[:1500], X[1500:], y[1500:],
                            gbm_rungs=[{"max_depth": 2, "max_iter": 20,
                                        "min_samples_leaf": 200}] * 3,
                            mlp_hidden=(), verbose=False)
    check("identical rungs are flagged as measuring nothing",
          any("measures nothing" in w
              for w in flat.attrs.get("warnings", [])),
          str(flat.attrs.get("warnings")))


def test_detects_overfitting():
    print("\noverfitting is detected where it is planted")
    rng = np.random.default_rng(3)
    # Tiny sample, many noise features: capacity WILL outrun the data.
    n, p = 320, 40
    X = rng.normal(0, 1, (n, p))
    y = X[:, 0] * 1.5 + rng.normal(0, 1.0, n)
    t = C.capacity_sweep(X[:220], y[:220], X[220:], y[220:],
                         gbm_depths=(1, 4, 10), mlp_hidden=(), verbose=False)
    check("training error falls as capacity grows",
          t["train_rmse"].iloc[-1] <= t["train_rmse"].iloc[0] + 1e-9,
          f"{t['train_rmse'].iloc[0]:.4f} -> {t['train_rmse'].iloc[-1]:.4f}")
    check("the train/test gap widens with capacity",
          t["overfit_gap"].iloc[-1] > t["overfit_gap"].iloc[0],
          f"{t['overfit_gap'].iloc[0]:.4f} -> {t['overfit_gap'].iloc[-1]:.4f}")

    s = C.summarise_sweep(t, n_eff=220)
    check("the best configuration is identified",
          s["best_test_rmse"] == t["test_rmse"].min())
    check("parameters per effective sample reported",
          "params_per_effective_sample" in s,
          f"{s.get('params_per_effective_sample')}")


def test_ample_data_does_not_degrade():
    print("\nwith ample data, capacity does NOT hurt")
    rng = np.random.default_rng(5)
    n = 20000
    X = rng.normal(0, 1, (n, 4))
    y = np.sin(X[:, 0] * 2) + X[:, 1] ** 2 + rng.normal(0, 0.2, n)
    t = C.capacity_sweep(X[:16000], y[:16000], X[16000:], y[16000:],
                         gbm_depths=(2, 6), mlp_hidden=(), verbose=False)
    s = C.summarise_sweep(t)
    check("more capacity helps on a nonlinear signal with many samples",
          t["test_rmse"].iloc[-1] < t["test_rmse"].iloc[0],
          f"{t['test_rmse'].iloc[0]:.4f} -> {t['test_rmse'].iloc[-1]:.4f}")
    check("and the best model is not the smallest",
          int(s["best_parameters"]) > int(t["n_parameters"].iloc[0]),
          f"best {s['best_parameters']:,} vs smallest "
          f"{t['n_parameters'].iloc[0]:,}")


def test_degradation_needs_a_trend_not_an_ordering():
    """The largest arm scoring below the best is NOT degradation.

    With many arms from several families the largest is not necessarily the
    most capable. Judging degradation by comparing the best against whichever
    arm sorts last produced a false verdict on real data when an inverted
    transformer happened to be biggest.
    """
    print("\ndegradation requires a trend, not an ordering accident")
    flat = pd.DataFrame({
        "family": ["a"] * 6, "config": list("abcdef"),
        "n_parameters": [300, 1500, 5000, 20000, 50000, 71000],
        "train_rmse": [0.102] * 6,
        # essentially flat, but the LARGEST happens to be slightly worst
        "test_rmse": [0.1025, 0.1024, 0.1025, 0.1032, 0.1024, 0.1036],
    })
    s_flat = C.summarise_sweep(flat, n_eff=70000)
    check("a flat curve is not called degradation",
          not s_flat["degrades_with_capacity"],
          f"spread {s_flat['test_rmse_spread']:.2%}, "
          f"slope {s_flat['slope_per_decade']:+.5f}")
    check("and it IS reported as flat", s_flat["flat_curve"])

    rising = flat.copy()
    rising["test_rmse"] = [0.100, 0.104, 0.109, 0.116, 0.124, 0.133]
    s_rise = C.summarise_sweep(rising, n_eff=70000)
    check("a genuinely rising curve IS called degradation",
          s_rise["degrades_with_capacity"],
          f"spread {s_rise['test_rmse_spread']:.2%}, "
          f"slope {s_rise['slope_per_decade']:+.5f}")
    check("and it is not reported as flat", not s_rise["flat_curve"])


def test_torch_optional():
    print("\ntorch is optional, and its absence is explicit")
    if C.have_torch():
        rng = np.random.default_rng(7)
        n = 1200
        X = rng.normal(0, 1, (n, 5))
        y = X[:, 0] * 2 + rng.normal(0, 0.3, n)
        m = C.TorchMLP(hidden=(16,)).fit(X[:900], y[:900])
        pred = m.predict(X[900:])
        check("the MLP fits and predicts", pred.shape == (300,))
        check("parameters counted", m.n_parameters() > 0,
              f"{m.n_parameters()} parameters")
        rmse = float(np.sqrt(np.mean((pred - y[900:]) ** 2)))
        check("and it learns a linear signal", rmse < 0.6,
              f"RMSE {rmse:.4f} after {m.epochs_run_} epochs")
        check("validation history recorded", len(m.history_) > 0)
        check("convergence is reported", m.converged_ is True,
              f"converged={m.converged_} after {m.epochs_run_} epochs")

        # An undertrained fit must SAY it is undertrained, or a capacity
        # comparison silently becomes a training-budget comparison.
        short = C.TorchMLP(hidden=(16,), epochs=3).fit(X[:900], y[:900])
        check("a fit stopped by the epoch cap is NOT marked converged",
              short.converged_ is False,
              f"converged={short.converged_} after {short.epochs_run_}")
    else:
        try:
            C.TorchMLP()
            check("a clear install instruction is raised", False)
        except ImportError as e:
            check("a clear install instruction is raised",
                  "pip install torch" in str(e))
            check("and it explains why the CPU build is right",
                  "GPU" in str(e))
        t = C.capacity_sweep(np.random.default_rng(0).normal(0, 1, (600, 4)),
                             np.random.default_rng(1).normal(0, 1, 600),
                             np.random.default_rng(2).normal(0, 1, (200, 4)),
                             np.random.default_rng(3).normal(0, 1, 200),
                             gbm_depths=(2,), verbose=False)
        check("the sweep still runs without torch", len(t) == 1)
        check("and reports only the gbm arm", set(t["family"]) == {"gbm"})


def test_empty():
    print("\nedge cases")
    check("an empty sweep summarises to nothing",
          C.summarise_sweep(pd.DataFrame()) == {})


if __name__ == "__main__":
    for t in (test_parameter_count_grows, test_detects_overfitting,
              test_ample_data_does_not_degrade,
              test_degradation_needs_a_trend_not_an_ordering,
              test_torch_optional,
              test_empty):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
