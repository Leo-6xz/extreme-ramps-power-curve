#!/usr/bin/env python3
"""Build RESULTS.md — every claim tested against the measurement behind it.

**A claim is not evidenced by a column average.** The first version of this
script took the mean of whatever column a claim named, with no filter, so:

  - "persistence is the binding baseline" was evidenced by the mean RMSE of
    persistence, climatology AND physics_persist mixed together;
  - "the TFT underperforms" reported +0.031, the mean skill across every arm
    including the MLPs, when the TFT's own figure is -0.022;
  - "no lagged causal structure" was evidenced by a mean LAG of 0.375;
  - "most ramps are meteorological" pooled three horizons into 82.1% when the
    handoff says explicitly that the share cannot be quoted as one number.

It reported 13 of 13 supported. **A green inventory that certifies
unsupported claims is worse than no inventory.**

So each claim now carries three things:

    where      which ROWS in the file (a filter, not the whole column)
    what       the statistic to compute on them
    test       a predicate that must hold, stated as a comparison

A claim passes only when its own predicate is true of its own rows. Anything
else is reported as FAILING or AMBIGUOUS, never as support.
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))


def mean_of(col):
    def f(df):
        v = pd.to_numeric(df[col], errors="coerce").dropna()
        return (float(v.mean()), f"{v.mean():.5f} ± "
                f"{v.std(ddof=1) if len(v) > 1 else 0:.5f} over {len(v)} rows")
    return f


def share_of(col, value):
    def f(df):
        s = df[col].astype(str)
        p = float((s == value).mean())
        return p, f"{value} {p:.1%} of {len(s):,}"
    return f


def count_where(fn, label):
    def f(df):
        n = int(fn(df).sum())
        return float(n), f"{n:,} of {len(df):,} rows {label}"
    return f


def gt(x):
    return (lambda v: v > x, f"> {x}")


def lt(x):
    return (lambda v: v < x, f"< {x}")


def within(target, tol):
    return (lambda v: abs(v - target) <= tol,
            f"within {tol} of {target}")


def eq(x):
    return (lambda v: v == x, f"== {x}")


# Each claim: which rows, which statistic, and what must be true of it.
CLAIMS = [
    {"id": "C1", "part": "XIX", "handoff": "9f.3",
     "claim": "Model beats persistence on RMSE at the wind site",
     "source": "model_hot_1h/model_results.csv",
     "where": None, "what": mean_of("skill_vs_persist"), "test": gt(0.0)},
    {"id": "C2", "part": "XIX", "handoff": "9f.3",
     "claim": "Model beats persistence on RMSE at the PV site",
     "source": "model_hkust_1h/model_results.csv",
     "where": None, "what": mean_of("skill_vs_persist"), "test": gt(0.0)},
    {"id": "C3", "part": "XXI", "handoff": "9f.3",
     "claim": "Prediction intervals are calibrated at the wind site",
     "source": "model_hot_1h/model_results.csv",
     "where": None, "what": mean_of("coverage_10_90"),
     "test": within(0.80, 0.03)},
    # NARROWED. The original claim ("intervals are calibrated at the PV site")
    # FAILS: coverage is 0.862 ± 0.020 against a 0.800 target, systematically
    # too wide. That is a real negative result and is reported as one. What
    # the data does support is the weaker, directional statement below.
    {"id": "C4", "part": "XXI", "handoff": "9f.3",
     "claim": "RAW PV quantiles are miscalibrated (motivates conformal)",
     "source": "model_hkust_1h/model_results.csv",
     "where": None, "what": mean_of("coverage_10_90"),
     "test": (lambda v: abs(v - 0.80) > 0.03,
              "off target by more than 0.03, which conformal then fixes")},
    {"id": "C4b", "part": "XXI", "handoff": "9f.3",
     "claim": "Adaptive conformal attains nominal coverage at the PV site",
     "source": "model_hkust_1h/model_results.csv",
     "where": None, "what": mean_of("cov_adaptive"),
     "test": within(0.80, 0.01)},
    {"id": "C4c", "part": "XXI", "handoff": "9f.3",
     "claim": "Adaptive conformal attains nominal coverage at the wind site",
     "source": "model_hot_p90/model_results.csv",
     "where": None, "what": mean_of("cov_adaptive"),
     "test": within(0.80, 0.01)},
    {"id": "C4d", "part": "XXI", "handoff": "9f.3",
     "claim": "Adaptive conformal is stable fold to fold where split is not",
     "source": "model_hkust_1h/model_results.csv",
     "where": None, "what": lambda d: _conformal_stability(d),
     "test": lt(0.25)},
    {"id": "C5b", "part": "XX", "handoff": "9f.4",
     "claim": "PV detection is NOT consistent across folds (provisional)",
     "source": "model_hkust_1h/model_results.csv",
     "where": None, "what": lambda d: _fold_range_ratio(d, "POD"),
     "test": gt(3.0)},
    {"id": "C5", "part": "XX", "handoff": "9f.4",
     "claim": "Ramps are detected at p90 where no baseline detects any",
     "source": "model_hot_p90/model_results.csv",
     "where": None, "what": mean_of("CSI"), "test": gt(0.10)},
    {"id": "C5c", "part": "XX", "handoff": "9f.4",
     "claim": "Detection collapses by ~4x from p90 to p99 (event scarcity)",
     "source": "model_hot_p99/model_results.csv",
     "where": None, "what": mean_of("CSI"), "test": lt(0.05)},
    {"id": "C5d", "part": "XX", "handoff": "9f.4",
     "claim": "Point skill is UNCHANGED across thresholds, so the model is not "
              "what degrades",
     "source": "model_hot_p99/model_results.csv",
     "where": None, "what": mean_of("skill_vs_persist"),
     "test": within(0.0466, 0.005)},
    {"id": "C6", "part": "XX", "handoff": "9f.4",
     "claim": "Direction is accurate when a ramp is flagged",
     "source": "model_hot_p90/model_results.csv",
     "where": None, "what": mean_of("direction_acc"), "test": gt(0.75)},
    {"id": "C7", "part": "XIX", "handoff": "9c.3",
     "claim": "Nothing beats persistence at the wind site",
     "source": "baselines_hot_folds/baselines.csv",
     "where": lambda d: d["baseline"] != "persistence",
     "what": mean_of("skill_vs_persist"), "test": lt(0.01)},
    {"id": "C8", "part": "XIX", "handoff": "9c.3",
     "claim": "Climatology beats persistence at the PV site",
     "source": "baselines_hkust_folds/baselines.csv",
     "where": lambda d: d["baseline"] == "climatology",
     "what": mean_of("skill_vs_persist"), "test": gt(0.10)},
    # SCOPE: the manuscript claims two things separately, that thirteen arms
    # fall within a narrow band AND that the TFT is the exception (C10). The
    # flatness test therefore runs on the arms the flatness claim is about,
    # and the exclusion is named in the output rather than left implicit.
    # Testing all fourteen together would conflate the two claims and give
    # 7.2%, which is the TFT's gap and not a capacity trend.
    {"id": "C9", "part": "XVI", "handoff": "9g.2",
     "claim": "The curve is flat across arms that beat persistence "
              "(TFT excluded, see C10)",
     "source": "capacity_hot_all/capacity.csv",
     "where": lambda d: d["family"] != "tft",
     "what": lambda d: _capacity_spread(d),
     "test": lt(0.05)},
    {"id": "C9b", "part": "XVI", "handoff": "9g.2",
     "claim": "No capacity trend: test error does not rise with model size",
     "source": "capacity_hot_all/capacity.csv",
     "where": lambda d: d["family"] != "tft",
     "what": lambda d: _capacity_slope(d),
     "test": (lambda v: abs(v) < 0.005,
              "|slope| below 0.005 RMSE per decade of parameters")},
    {"id": "C10", "part": "XVI", "handoff": "9g.5",
     "claim": "The TFT alone fails to beat persistence",
     "source": "capacity_hot_all/capacity.csv",
     "where": lambda d: d["family"] == "tft",
     "what": mean_of("skill_vs_persist"), "test": lt(0.0)},
    {"id": "C10b", "part": "XVI", "handoff": "9g.5",
     "claim": "Recurrent and convolutional arms MATCH the feedforward baseline",
     "source": "capacity_hot_all/capacity.csv",
     "where": lambda d: d["family"].isin(["lstm", "tcn", "mlp"]),
     "what": lambda d: _family_spread(d), "test": lt(0.02)},
    {"id": "C10c", "part": "XVI", "handoff": "9g.5",
     "claim": "Every arm converged, so no result reflects training budget",
     "source": "capacity_hot_all/capacity.csv",
     "where": None,
     "what": lambda d: (float((~d["converged"].astype(bool)).sum()),
                        f"{int((~d['converged'].astype(bool)).sum())} of "
                        f"{len(d)} arms did not converge"),
     "test": eq(0.0)},
    {"id": "C11", "part": "IX", "handoff": "9e.1",
     "claim": "No lagged CROSS-VARIABLE causal links are found",
     "source": "causal_hot_v3/links_pre2022-09.csv",
     # NOT a filter to zero rows. A filter that selects nothing cannot
     # distinguish "no such links exist" from "the file is empty" or "the
     # columns are misnamed" — the absence must be proved against a POSITIVE
     # CONTROL in the same file.
     # lambda, not a direct reference: CLAIMS is evaluated at import time,
     # before the helpers below are defined.
     "where": None, "what": lambda d: _lagged_cross_links(d),
     "test": eq(0.0)},
    {"id": "C12", "part": "VI", "handoff": "8.3",
     "claim": "Most 1 h extreme ramps are meteorological",
     "source": "ramps_hot_all/ramp_events.csv",
     "where": lambda d: d["horizon"] == "1h",
     "what": share_of("cause", "meteorological"), "test": gt(0.80)},
    {"id": "C14", "part": "XXVII", "handoff": "ablation",
     "claim": "Physical drivers supply about half the wind-site skill",
     "source": "ablation_hot/ablation_summary.csv",
     "where": lambda d: d["ablation"] == "no_physics",
     "what": mean_of("delta_skill"), "test": lt(-0.015)},
    {"id": "C15", "part": "XXVII", "handoff": "ablation",
     "claim": "Physical drivers contribute nothing measurable at the PV site",
     "source": "ablation_hkust/ablation_summary.csv",
     "where": lambda d: d["ablation"] == "no_physics",
     "what": mean_of("delta_skill"),
     "test": (lambda v: v > -0.01, "not a material loss (> -0.01)")},
    {"id": "C16", "part": "XXVII", "handoff": "ablation",
     "claim": "Lagged features add little, corroborating the causal result",
     "source": "ablation_hot/ablation_summary.csv",
     "where": lambda d: d["ablation"] == "no_history",
     "what": mean_of("delta_skill"),
     "test": (lambda v: v > -0.01, "costs less than 0.01 skill to remove")},
    {"id": "C17", "part": "XXVII", "handoff": "ablation",
     "claim": "The regime indicator confers NO measurable robustness",
     "source": "ablation_hot/ablation_summary.csv",
     "where": lambda d: d["ablation"] == "no_regime",
     "what": mean_of("delta_skill"),
     "test": (lambda v: v > -0.005,
              "removing it does not hurt, so no claim is made for it")},
    {"id": "C13", "part": "XXIII", "handoff": "9.1",
     "claim": "The 1 h horizon supplies enough events to hold out",
     "source": "ramps_hot_all/ramp_events.csv",
     "where": lambda d: d["horizon"] == "1h",
     "what": count_where(lambda d: pd.Series(True, index=d.index),
                         "are 1 h events"),
     "test": gt(500)},

    # ---- STEP 15 ---------------------------------------------------------
    # Added after four wrong numbers reached the manuscript THROUGH a green
    # inventory. None of them was a failure of measurement. Each was a claim
    # testing a quantity ADJACENT to the one the prose named:
    #
    #   C10b measured the spread BETWEEN FAMILIES and passed at 1.22%, while
    #   the sentence it appeared to certify described the spread ACROSS ARMS,
    #   which is 1.78%. Two different populations, values close enough that
    #   nothing looked wrong for months.
    #
    # A claim certifies its own predicate over its own rows. It says nothing
    # about the prose that cites it. These test the quantities the manuscript
    # actually names.
    {"id": "C9c", "part": "XVI", "handoff": "9k.5",
     "claim": "Spread ACROSS ARMS is under 2% (the figure the prose quotes)",
     "source": "capacity_hot_all/capacity.csv",
     "where": lambda d: d["family"] != "tft",
     "what": lambda d: _arm_spread(d),
     "test": lt(0.02)},
    {"id": "C9e", "part": "XVI", "handoff": "9k.5",
     "claim": "Parameter counts span more than two orders of magnitude",
     "source": "capacity_hot_all/capacity.csv",
     "where": None, "what": lambda d: _param_range(d),
     "test": gt(100.0)},
    {"id": "C12b", "part": "VIII", "handoff": "9k.4",
     "claim": "Non-meteorological share steps up sharply at the 2022-09 "
              "boundary",
     "source": "ramps_hot_all/ramp_events.csv",
     "where": lambda d: d["horizon"] == "1h",
     "what": lambda d: _boundary_step(d),
     "test": gt(3.0)},
    {"id": "C12c", "part": "VIII", "handoff": "9k.4",
     "claim": "Non-meteorological share is the complement of Table III",
     "source": "ramps_hot_all/ramp_events.csv",
     "where": lambda d: d["horizon"] == "1h",
     "what": lambda d: _non_met_share(d),
     "test": within(0.148, 0.005)},
]

# NOT YET ADDED, and deliberately so. Two further claims belong here and
# cannot be written until the runs emit a file to test:
#
#   C18/C18b  the steep-region JOINT distribution of curve position against
#             wind-change band (1,080 / 650 / 420), which is the evidence for
#             Section VII-D. `run_regimes.py` currently PRINTS the
#             cross-tabulation and writes no CSV, so the manuscript's
#             strongest single argument rests on a stdout capture
#             (diagnostics/regime_check.txt) rather than on a tested claim.
#             Make run_regimes.py write curve_x_dynamics.csv, then add them.
#
#   C19/C19b  that every detection threshold shares one protocol, and that
#             p99 is rejected on MAGNITUDE rather than instability. Needs a
#             detection summary carrying n_seeds per threshold; the current
#             detection_curve.csv does not record it, which is precisely how
#             Table XIV came to mix seed counts across its rows.
#
# Writing them against files that do not exist would report NO DATA, which is
# honest but useless. Writing them against the wrong file would be worse.

KNOWN_OUTPUTS = ("model_*/model_results.csv", "baselines_*/baselines.csv",
                 "capacity_*/capacity.csv", "causal_*/links_*.csv",
                 "ramps_*/ramp_events.csv", "model_*/detection_curve.csv",
                 "model_*/importance.csv")


def _family_spread(d: pd.DataFrame):
    """Relative spread of mean test RMSE ACROSS families.

    The claim is that recurrent, convolutional and feedforward arms perform
    alike, which is a statement about the gap between families, not about any
    one of them. Comparing the best of each is the honest comparison.
    """
    v = d.copy()
    v["test_rmse"] = pd.to_numeric(v["test_rmse"], errors="coerce")
    best = v.dropna(subset=["test_rmse"]).groupby("family")["test_rmse"].min()
    if len(best) < 2:
        return np.nan, "fewer than two families present"
    spread = float((best.max() - best.min()) / best.min())
    return spread, (f"{spread:.2%} between best of each family "
                    + ", ".join(f"{k} {x:.5f}" for k, x in best.items()))


def _conformal_stability(d: pd.DataFrame):
    """Adaptive per-fold spread divided by split's, on the same folds.

    Below 1 means adaptive is tighter. The mean coverages can be similar
    while the fold-to-fold ranges differ by two orders of magnitude, so
    comparing means alone would miss the result entirely.
    """
    need = {"cov_adaptive", "cov_split"}
    if not need <= set(d.columns):
        raise KeyError(f"needs {sorted(need - set(d.columns))}")
    a = pd.to_numeric(d["cov_adaptive"], errors="coerce").dropna()
    sp = pd.to_numeric(d["cov_split"], errors="coerce").dropna()
    if len(a) < 2 or len(sp) < 2:
        return np.nan, "fewer than two folds"
    ra = float(a.max() - a.min())
    rs = float(sp.max() - sp.min())
    ratio = ra / rs if rs > 0 else np.inf
    return ratio, (f"adaptive range {ra:.4f} vs split range {rs:.4f} "
                   f"over {len(a)} folds, ratio {ratio:.3f}")


def _fold_range_ratio(d: pd.DataFrame, col: str):
    """Max/min of a metric across folds, as the consistency criterion uses."""
    v = pd.to_numeric(d[col], errors="coerce").dropna()
    v = v[v > 0]
    if len(v) < 2:
        return np.nan, "fewer than two usable folds"
    r = float(v.max() / v.min())
    return r, (f"{col} ranges {v.min():.4f} to {v.max():.4f} over "
               f"{len(v)} folds, ratio {r:.1f}x")


def _lagged_cross_links(d: pd.DataFrame):
    """Count lagged cross-variable links, with a positive control.

    Proving an absence requires showing the measurement COULD have found
    something. Reports the count of lagged cross-variable links alongside the
    total number of links, so "zero" is distinguishable from "the file did
    not parse".
    """
    need = {"lag", "source", "target"}
    if not need <= set(d.columns):
        raise KeyError(f"needs {sorted(need - set(d.columns))}")
    if d.empty:
        return np.nan, "the links file is EMPTY — absence cannot be shown"
    lag = pd.to_numeric(d["lag"], errors="coerce")
    cross = d["source"].astype(str) != d["target"].astype(str)
    n_lagged_cross = int(((lag > 0) & cross).sum())
    n_cross = int(cross.sum())
    n_lagged = int((lag > 0).sum())
    if n_cross == 0 or n_lagged == 0:
        return np.nan, (f"no positive control: {n_cross} cross-variable and "
                        f"{n_lagged} lagged links in {len(d)} rows, so a zero "
                        f"count proves nothing")
    return float(n_lagged_cross), (
        f"{n_lagged_cross} lagged cross-variable links, against "
        f"{n_cross} contemporaneous cross-variable and {n_lagged} lagged "
        f"self-links in {len(d)} total — the measurement could have found "
        f"them and did not")


def _arm_spread(d: pd.DataFrame):
    """Relative spread of mean test RMSE ACROSS ARMS, not across families.

    This is the quantity the manuscript sentence names. `_family_spread`
    (C10b) measures the gap between the BEST of each family, which is a
    different population: 1.22% where this is 1.78%. The two were close
    enough that C10b passed while the prose was wrong.

    An arm is identified by family and parameter count together, so the claim
    does not depend on a configuration column whose name may change.
    """
    v = d.copy()
    for c in ("test_rmse", "n_parameters"):
        v[c] = pd.to_numeric(v[c], errors="coerce")
    v = v.dropna(subset=["test_rmse", "n_parameters"])
    if v.empty:
        return np.nan, "no usable test_rmse"
    # An arm is family + CONFIG. It is NOT family + parameter count: for the
    # tree arms the fitted parameter count varies between folds (gbm shows 8
    # distinct counts across 4 configurations), so keying on it splits one arm
    # into several, and each fragment's "mean over folds" is really a single
    # fold's value. That inflated the measured spread from 1.78% to 9.73%.
    # Same root cause as the Fig. 15 annotation reading 349.33 for 349.
    cfg = next((c for c in ("config", "configuration", "arm", "name")
                if c in v.columns), None)
    if cfg is None:
        return np.nan, (f"no configuration column to identify an arm; file "
                        f"has {list(v.columns)[:8]}... Parameter count is NOT "
                        f"a usable substitute: it varies between folds.")
    key = v["family"].astype(str) + ":" + v[cfg].astype(str)
    m = v.assign(_arm=key).groupby("_arm")["test_rmse"].mean()
    # A spread over a handful of arms is trivially small and would pass for
    # the wrong reason. The claim is about a populated sweep.
    if len(m) < 10:
        return np.nan, (f"only {len(m)} arms after grouping; a spread over "
                        f"this few is small by construction and proves "
                        f"nothing about capacity")
    s = float((m.max() - m.min()) / m.min())
    return s, (f"{s:.2%} across {len(m)} arms, "
               f"{m.min():.5f} to {m.max():.5f} mean test RMSE over "
               f"{v['fold'].nunique() if 'fold' in v.columns else 1} folds")


def _param_range(d: pd.DataFrame):
    """Ratio of largest to smallest parameter count, over the arms as run.

    Computed, never typed. The Figure 15 annotation previously took this from
    a FOLD-AVERAGED smallest count (349.33 rather than 349) and printed 204x
    where the text said 205x.
    """
    v = pd.to_numeric(d["n_parameters"], errors="coerce").dropna()
    v = v[v > 0]
    if len(v) < 2:
        return np.nan, "fewer than two arms with a parameter count"
    r = float(v.max() / v.min())
    return r, (f"{r:.0f}x, {int(v.min()):,} to {int(v.max()):,} parameters "
               f"over {v.nunique()} distinct counts")


def _non_met_share(d: pd.DataFrame):
    """Share of events NOT labelled meteorological.

    The complement of C12, pinned to a value rather than a bound. The annual
    series in Section VIII was stale for months while the figure was right;
    this is the arithmetic that caught it, since 100 - 85.2 = 14.8 must hold.
    """
    if d.empty:
        return np.nan, "no events after filtering"
    s = d["cause"].astype(str)
    p = float((s != "meteorological").mean())
    return p, (f"{p:.1%} non-meteorological of {len(s):,} events; "
               f"Table III's 85.2% meteorological implies 14.8%")


def _boundary_step(d: pd.DataFrame):
    """Ratio of non-meteorological share after 2022-09 to before.

    Section VIII argues from this step, not from the annual series, so this is
    the quantity to test. Returns AMBIGUOUS rather than a number whenever the
    comparison is not actually available.
    """
    ts = next((c for c in ("timestamp", "start", "onset", "time", "t_start")
               if c in d.columns), None)
    if ts is None:
        return np.nan, (f"no timestamp column; file has "
                        f"{list(d.columns)[:8]}...")
    # pandas infers the format from the FIRST element and coerces everything
    # that does not match to NaT. A column mixing "...:00+00:00" with
    # "...:00.123456+00:00" therefore parses one row and silently discards the
    # rest. format="mixed" parses each element on its own terms.
    try:
        t = pd.to_datetime(d[ts], errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        t = pd.to_datetime(d[ts], errors="coerce", utc=True)
    # Unparsed rows are dropped from BOTH sides of the comparison, so a
    # parsing failure looks exactly like a shortage of events. Say which.
    lost = int(t.isna().sum())
    if lost > 0.02 * len(t):
        return np.nan, (f"{lost:,} of {len(t):,} timestamps did not parse in "
                        f"column '{ts}'; the comparison would silently run on "
                        f"the remainder")
    cut = pd.Timestamp("2022-09-01", tz="UTC")
    nm = (d["cause"].astype(str) != "meteorological")
    pre, post = (t < cut), (t >= cut)
    if int(pre.sum()) < 300 or int(post.sum()) < 300:
        return np.nan, (f"only {int(pre.sum())} events before and "
                        f"{int(post.sum())} after the boundary; a ratio on "
                        f"this few is not evidence")
    a, b = float(nm[pre].mean()), float(nm[post].mean())
    if a <= 0:
        return np.nan, "zero non-meteorological events before the boundary"
    return b / a, (f"{a:.1%} before 2022-09, {b:.1%} after, "
                   f"ratio {b / a:.1f}x")


def _capacity_slope(d: pd.DataFrame):
    """Slope of test RMSE against log10 parameter count, within folds.

    A spread says how much the arms differ; a slope says whether they differ
    SYSTEMATICALLY with capacity. Only the second distinguishes "the data
    limits the model" from "these particular arms happen to vary".
    """
    v = d.copy()
    for c in ("test_rmse", "n_parameters"):
        v[c] = pd.to_numeric(v[c], errors="coerce")
    v = v.dropna(subset=["test_rmse", "n_parameters"])
    if len(v) < 4:
        return np.nan, "fewer than four arms"
    slopes = []
    grp = v.groupby("fold") if "fold" in v.columns else [(None, v)]
    for _, g in grp:
        if len(g) < 4:
            continue
        lg = np.log10(g["n_parameters"].to_numpy(dtype=float))
        slopes.append(float(np.polyfit(lg, g["test_rmse"].to_numpy(), 1)[0]))
    if not slopes:
        return np.nan, "no fold had enough arms"
    m = float(np.mean(slopes))
    return m, (f"{m:+.5f} RMSE per decade of parameters, mean over "
               f"{len(slopes)} folds (range {min(slopes):+.5f} to "
               f"{max(slopes):+.5f})")


def _capacity_spread(d: pd.DataFrame):
    """Spread of test RMSE across capacity, measured WITHIN each fold.

    Pooling folds conflates two different things. Fold 3 is harder than fold 1
    for EVERY model, so a pooled spread of 11.4% is mostly between-fold
    variation, not between-model — and the claim is about models. Comparing
    within a fold and averaging isolates the capacity effect, which is what
    §9g.2 reports.
    """
    v = d.copy()
    v["test_rmse"] = pd.to_numeric(v["test_rmse"], errors="coerce")
    v = v.dropna(subset=["test_rmse"])
    if v.empty:
        return np.nan, "no test_rmse"
    if "fold" not in v.columns:
        s = (v["test_rmse"].max() - v["test_rmse"].min()) / v["test_rmse"].min()
        return float(s), f"{s:.1%} spread, POOLED (no fold column)"

    per = []
    for f, g in v.groupby("fold"):
        lo, hi = g["test_rmse"].min(), g["test_rmse"].max()
        per.append((hi - lo) / lo)
    m = float(np.mean(per))
    return m, (f"{m:.1%} mean within-fold spread over {len(per)} folds "
               f"(each {min(per):.1%}-{max(per):.1%}); pooled would be "
               f"{(v['test_rmse'].max() - v['test_rmse'].min()) / v['test_rmse'].min():.1%}, "
               f"mostly between-fold difficulty")


def evaluate(claim: dict, root: str) -> dict:
    path = os.path.join(root, claim["source"])
    out = {k: claim[k] for k in ("id", "part", "claim", "source", "handoff")}
    if not os.path.exists(path):
        return {**out, "status": "NO DATA",
                "detail": f"no file at {claim['source']}"}
    try:
        df = pd.read_csv(path)
    except Exception as e:                          # noqa: BLE001
        return {**out, "status": "UNREADABLE", "detail": str(e)}

    if claim["where"] is not None:
        try:
            df = df[claim["where"](df)]
        except KeyError as e:
            return {**out, "status": "NO COLUMN",
                    "detail": f"filter needs {e}; file has "
                              f"{list(df.columns)[:6]}..."}
        if df.empty:
            return {**out, "status": "NO ROWS",
                    "detail": "the filter selected no rows — the claim cannot "
                              "be tested against this file"}
    try:
        value, detail = claim["what"](df)
    except KeyError as e:
        return {**out, "status": "NO COLUMN", "detail": f"needs {e}"}

    pred, desc = claim["test"]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {**out, "status": "AMBIGUOUS", "detail": detail,
                "requirement": desc}
    passed = bool(pred(value))
    return {**out, "status": "SUPPORTED" if passed else "FAILING",
            "detail": detail, "requirement": desc, "value": value,
            "n_rows": len(df)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "RESULTS.md"))
    args = ap.parse_args()

    rows, used = [], set()
    for c in CLAIMS:
        p = os.path.normpath(os.path.join(args.root, c["source"]))
        if os.path.exists(p):
            used.add(p)
        rows.append(evaluate(c, args.root))
    t = pd.DataFrame(rows)

    ok = t[t["status"] == "SUPPORTED"]
    bad = t[t["status"] != "SUPPORTED"]

    found = set()
    for pat in KNOWN_OUTPUTS:
        for p in glob.glob(os.path.join(args.root, pat)):
            found.add(os.path.normpath(p))
    unused = sorted(found - used)

    L = ["# Results inventory", "",
         "Generated by `make_results.py`. Every number is READ FROM A RUN "
         "OUTPUT, and every claim carries a filter (which rows) and a "
         "predicate (what must be true). A claim passes only when its own "
         "test holds on its own rows — a column average is not evidence.", "",
         f"**{len(ok)} of {len(t)} claims pass their test.**", "",
         "**A passing claim certifies its own predicate over its own rows. "
         "It does not certify the manuscript sentence that cites it.** Four "
         "wrong numbers reached the submitted draft through a green "
         "inventory, each because a claim measured a quantity ADJACENT to "
         "the one the prose named. The clearest was C10b, which measures the "
         "spread between model FAMILIES and passes at 1.22%, next to a "
         "sentence describing the spread across ARMS, which is 1.78%. When "
         "writing a claim, read the sentence it is meant to support and "
         "check that both refer to the same population.", "",
         "## Claims that pass", "",
         "| id | part | claim | measured | required | source | handoff |",
         "|---|---|---|---|---|---|---|"]
    for _, r in ok.iterrows():
        L.append(f"| {r['id']} | {r['part']} | {r['claim']} | {r['detail']} | "
                 f"{r['requirement']} | `{r['source']}` | §{r['handoff']} |")

    if len(bad):
        L += ["", "## NOT ESTABLISHED", "",
              "Each of these is either an unrun measurement, a claim the data "
              "does not support, or a claim pointed at the wrong evidence. "
              "**None may appear in the manuscript as written.**", "",
              "| id | part | claim | status | detail | required |",
              "|---|---|---|---|---|---|"]
        for _, r in bad.iterrows():
            L.append(f"| {r['id']} | {r['part']} | {r['claim']} | "
                     f"**{r['status']}** | {r.get('detail', '')} | "
                     f"{r.get('requirement', '—')} |")

    if unused:
        L += ["", "## Outputs supporting no claim", "",
              "Either a claim is missing, or this was exploratory work that "
              "does not belong in the paper. Superseded runs (earlier "
              "parameter choices, abandoned configurations) are expected "
              "here and are not a problem.", ""]
        L += [f"- `{os.path.relpath(p, args.root)}`" for p in unused]

    L += ["", "## Scope notes that must survive into the manuscript", "",
          "- **A p90 ramp (0.21 of rated) is a routine fluctuation, not an "
          "extreme event.** Detection works at p90 and degrades sharply "
          "above it; the mechanism is event scarcity, not model failure "
          "(§9f.5).",
          "- **Whether the false-alarm rate is usable is an operator's "
          "judgement**, not a modelling result. Present the detection curve; "
          "do not assert usability.",
          "- **The weather-driven share is horizon-dependent** and cannot be "
          "quoted as one number: 85.2 / 81.9 / 77.8% at 1/2/4 h (§8.3), and "
          "45-79% falling to 18-68% at HKUST (§8.8).",
          "- **The causal result is NEGATIVE** and is reported as such "
          "(§9e). The attribution the paper relies on is STEP 6's event "
          "attribution, which is validated (§8.3).",
          "- **Skill is reported against a named reference with its "
          "fold-to-fold spread.** A mean smaller than its own spread is not "
          "evidence (§9f.6).",
          "- **The TFT result is an architecture finding, not a capacity "
          "one** (§9g.5), corroborating §9e from a second direction.",
          "- **Wind change and ramp magnitude relate through the JOINT "
          "distribution** (§9.2). A percentile of one set beside a percentile "
          "of the other is not an observation about any event, and the two "
          "were fitted on different partitions. The steep-region "
          "cross-tabulation is the only structure carrying both quantities "
          "on the same rows: 1,080 events below 1.49 m/s, 650 between, 420 "
          "at or above 3.10. Rapid change is over-represented roughly "
          "fourfold, AND 80% of extreme ramps still occur below the "
          "threshold. Both halves are needed.",
          "- **Three capacity spreads exist and each must be labelled by "
          "what it measures**: 1.78% across arms, 2.61% within folds, 11.39% "
          "pooled (§9k.5). Unlabelled they read as three answers to one "
          "question.",
          "- **p99 detection is CONSISTENT across folds and is rejected on "
          "its VALUE**, CSI 0.032 at 2.8 false alarms per real event (§9j.5). "
          "The instability argument no longer holds at five seeds and must "
          "not be reinstated.",
          "- **Point skill is +0.047 in the five-seed threshold runs and "
          "+0.0463 in the single-seed runs** behind Tables XII and XVI. "
          "Different measurements; do not propagate one into the other.",
          "- **This file is GENERATED.** Edits to it are reverted by the next "
          "run and show up only as a deletion count in a diff. Its prose "
          "lives in `make_results.py`."]

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"{len(ok)} of {len(t)} claims pass their test")
    for _, r in bad.iterrows():
        print(f"  {r['status']:<12} {r['id']}: {r['claim']}")
        print(f"               {r.get('detail', '')}"
              f"  (needed {r.get('requirement', '—')})")
    if unused:
        print(f"\n{len(unused)} output(s) support no claim")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
