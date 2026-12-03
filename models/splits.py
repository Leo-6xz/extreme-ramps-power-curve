"""Evaluation splits (PART XX).

A single chronological split forces a choice between two flawed options at
Hill of Towie, whose operating regime changes at 2022-09:

  70/30 chronological   a valid temporal holdout, but test contains ONE
                        regime, so the regime indicator cannot be tested and
                        the result is skill on that regime only.
  blocked / interleaved both regimes in test, but adjacent blocks are
                        correlated at 10-minute resolution with 1-4 hour
                        horizons, so it leaks and weakens the claim that the
                        model forecasts rather than interpolates.

**Rolling-origin evaluation dissolves the dilemma.** Every fold trains
strictly on its own past, so each is a valid temporal holdout; across folds
the test periods cover both regimes. It also yields fold-to-fold variance,
which is what a confidence interval on a skill claim should rest on rather
than a single number from a single split.

The fold that spans a regime boundary is the informative one: it measures
generalisation ACROSS the change, which is the hardest case and the one a
deployed model would face.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_origin(index, n_folds: int = 5, min_train_frac: float = 0.3,
                   expanding: bool = True, gap: pd.Timedelta | None = None):
    """Yield (train_mask, test_mask, info) for each fold.

    `expanding` keeps all history in train (the usual choice when the process
    is non-stationary and early data still informs); set False for a sliding
    window of fixed length.

    `gap` inserts a dead zone between train and test. It should be at least
    the forecast horizon: without it, the last train origin's TARGET lies
    inside the test period, which is a genuine if small leak.
    """
    idx = pd.DatetimeIndex(index)
    n = len(idx)
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    start = int(min_train_frac * n)
    if start >= n:
        raise ValueError("min_train_frac leaves no test data")
    edges = np.linspace(start, n, n_folds + 1).astype(int)

    for k in range(n_folds):
        tr_end, te_end = edges[k], edges[k + 1]
        if te_end <= tr_end:
            continue
        train = np.zeros(n, dtype=bool)
        test = np.zeros(n, dtype=bool)
        tr_start = 0 if expanding else max(0, tr_end - (edges[1] - edges[0]))
        train[tr_start:tr_end] = True
        test[tr_end:te_end] = True

        if gap is not None:
            cutoff = idx[tr_end - 1] + gap
            train &= (idx <= idx[tr_end - 1])
            test &= (idx > cutoff)

        info = {"fold": k + 1,
                "train_start": idx[tr_start], "train_end": idx[tr_end - 1],
                "test_start": idx[test][0] if test.any() else None,
                "test_end": idx[test][-1] if test.any() else None,
                "n_train": int(train.sum()), "n_test": int(test.sum())}
        yield train, test, info


def describe_folds(index, folds, regime: pd.Series | None = None
                   ) -> pd.DataFrame:
    """One row per fold: span, sizes, and regime composition of the test set.

    The composition column is the point. A fold whose test set is one regime
    measures skill on that regime; a fold that spans a boundary measures
    generalisation across it. Reporting a pooled number without saying which
    folds were which hides the distinction that matters most.
    """
    rows = []
    for train, test, info in folds:
        row = dict(info)
        if regime is not None and test.any():
            mix = regime[test].value_counts(normalize=True)
            for k, v in mix.items():
                row[f"test_{k}"] = round(float(v), 3)
            row["spans_boundary"] = bool((mix > 0.05).sum() > 1)
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_and_per_fold(scores: list[dict], key: str = "rmse",
                        cv_limit: float = 0.30,
                        ratio_limit: float = 3.0) -> dict:
    """Summarise a metric across folds.

    Reports the mean, the standard deviation and the range. The SPREAD is the
    part that matters: a mean skill of 0.05 with a fold-to-fold spread of 0.15
    is not evidence of skill, and a single-split number would have hidden that
    entirely.

    **`consistent` uses a RELATIVE criterion.** The first version asked only
    whether sd < |mean|, which passed a POD of 0.52 +/- 0.26 spanning 0.15 to
    0.80 — a fivefold range across folds, called consistent. Two conditions
    now, both required:

      coefficient of variation   sd / |mean| below `cv_limit`
      max/min ratio              below `ratio_limit`, for same-signed values

    The ratio test is what catches a metric that varies by a factor of five
    while its standard deviation stays nominally below its mean.
    """
    v = np.array([s[key] for s in scores if np.isfinite(s.get(key, np.nan))])
    if not v.size:
        return {"n_folds": 0}
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    cv = sd / abs(mean) if mean else np.inf
    lo, hi = float(v.min()), float(v.max())
    same_sign = lo > 0 or hi < 0
    ratio = (abs(hi) / abs(lo) if same_sign and lo != 0 else np.inf)
    consistent = bool(v.size > 1 and cv <= cv_limit and ratio <= ratio_limit)
    return {"n_folds": int(v.size), "mean": mean, "sd": sd,
            "min": lo, "max": hi, "cv": float(cv),
            "range_ratio": float(ratio) if np.isfinite(ratio) else np.nan,
            "consistent": consistent}
