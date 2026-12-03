"""Statistical validation of forecast comparisons (PART XXX, Reviewer 5).

The manuscript currently reports fold-to-fold spread and a consistency
criterion. That is honest but informal, and a reviewer is entitled to ask
whether a skill difference of 0.046 is distinguishable from zero.

Three tools, each appropriate to a different comparison:

    diebold_mariano     two forecasts, same targets, serially correlated
                        errors. The standard test for forecast accuracy.
    wilcoxon_folds      paired fold-level scores, few folds, no distributional
                        assumption.
    block_bootstrap_ci  a confidence interval for any statistic of a
                        dependent series.

**A warning that applies throughout.** The Diebold-Mariano test assumes the
two forecasts are non-nested. Persistence forecasts R = 0, and any model able
to output 0 nests it, so a DM test of model against persistence is on shaky
ground: under the null the loss differential is degenerate and the test
over-rejects. `diebold_mariano` detects the nesting case it can see and warns.
Where nesting is a concern the Clark-West adjustment is the appropriate
alternative, and it is not implemented here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _loss(e, kind):
    e = np.asarray(e, dtype=float)
    if kind == "squared":
        return e ** 2
    if kind == "absolute":
        return np.abs(e)
    raise ValueError(f"unknown loss {kind!r}")


def diebold_mariano(y_true, pred_a, pred_b, horizon: int = 1,
                    loss: str = "squared", hln: bool = True) -> dict:
    """Test equal predictive accuracy of two forecasts.

    Returns the statistic, p-value and mean loss differential. A negative
    differential means `pred_a` has lower loss, so a significant negative
    result favours A.

    The variance uses a Newey-West estimator truncated at `horizon - 1` lags,
    because h-step forecast errors are MA(h-1) by construction. The
    Harvey-Leybourne-Newbold small-sample correction is applied by default and
    the test is referred to a t distribution rather than a normal, since the
    normal over-rejects at the sample sizes typical of fold-level comparison.
    """
    a = np.asarray(y_true, dtype=float)
    pa = np.asarray(pred_a, dtype=float)
    pb = np.asarray(pred_b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(pa) & np.isfinite(pb)
    a, pa, pb = a[ok], pa[ok], pb[ok]
    n = a.size
    if n < 30:
        return {"n": int(n), "note": "too few observations for a DM test"}

    d = _loss(a - pa, loss) - _loss(a - pb, loss)
    dbar = float(d.mean())

    # Newey-West long-run variance, truncation at h-1
    dc = d - dbar
    gamma0 = float(np.dot(dc, dc) / n)
    lrv = gamma0
    for k in range(1, max(horizon, 1)):
        if k >= n:
            break
        gk = float(np.dot(dc[:-k], dc[k:]) / n)
        lrv += 2.0 * (1.0 - k / horizon) * gk
    if lrv <= 0:
        return {"n": int(n), "note": "non-positive long-run variance; the "
                                     "loss differential is degenerate, which "
                                     "usually means the forecasts are nested"}

    dm = dbar / np.sqrt(lrv / n)
    if hln:
        corr = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
        dm *= corr
    p = float(2 * (1 - stats.t.cdf(abs(dm), df=n - 1)))

    # Detect the nesting case we can see: one forecast constant at zero.
    nested = bool(np.allclose(pb, 0.0) or np.allclose(pa, 0.0))
    out = {"n": int(n), "dm_stat": float(dm), "p_value": p,
           "mean_loss_diff": dbar, "loss": loss, "horizon": horizon,
           "favours": "A" if dbar < 0 else "B"}
    if nested:
        out["warning"] = (
            "one forecast is identically zero, so the pair is NESTED. A DM "
            "test over-rejects here; treat the p-value as indicative and use "
            "Clark-West for a formal comparison against persistence.")
    return out


def wilcoxon_folds(scores_a, scores_b, alternative: str = "two-sided") -> dict:
    """Paired signed-rank test on fold-level scores.

    Appropriate when the unit of comparison is the fold rather than the
    observation, which is the case for rolling-origin evaluation. Makes no
    distributional assumption, but with five folds the minimum attainable
    two-sided p-value is 0.0625, so a five-fold design cannot reach the
    conventional 0.05 threshold however large the effect. That is a property
    of the design and is reported rather than worked around.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = a.size
    if n < 3:
        return {"n": int(n), "note": "too few folds for a signed-rank test"}
    if np.allclose(a, b):
        return {"n": int(n), "note": "scores are identical"}
    try:
        stat, p = stats.wilcoxon(a, b, alternative=alternative)
    except ValueError as e:
        return {"n": int(n), "note": str(e)}
    min_p = 2.0 ** (-n + 1)
    return {"n": int(n), "statistic": float(stat), "p_value": float(p),
            "min_attainable_p": float(min_p),
            "median_difference": float(np.median(a - b)),
            "note": (f"with {n} folds the smallest two-sided p attainable is "
                     f"{min_p:.4f}")}


def block_bootstrap_ci(x, statistic=np.mean, block: int = 24,
                       n_boot: int = 2000, alpha: float = 0.05,
                       random_state: int = 0) -> dict:
    """Confidence interval for a statistic of a dependent series.

    Resamples contiguous blocks so that within-block dependence is preserved.
    An i.i.d. bootstrap on an autocorrelated series produces intervals that
    are far too narrow, which is the usual way a spurious significance claim
    enters a time-series paper.
    """
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    if n < block * 2:
        return {"n": int(n), "note": "series too short for the block length"}
    rng = np.random.default_rng(random_state)
    k = int(np.ceil(n / block))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block, size=k)
        sample = np.concatenate([v[s:s + block] for s in starts])[:n]
        boots[i] = statistic(sample)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"n": int(n), "point": float(statistic(v)),
            "lower": float(lo), "upper": float(hi),
            "block": block, "n_boot": n_boot,
            "excludes_zero": bool(lo > 0 or hi < 0)}


def seed_summary(rows, key: str, seed_col: str = "seed") -> dict:
    """Summarise a metric across random seeds.

    Reports mean, standard deviation and range across seeds, and the ratio of
    seed variation to fold variation. **If seed variation is comparable to
    fold variation, the reported fold spread is measuring initialisation
    noise as much as data difficulty**, and neither number means what it
    appears to.
    """
    t = pd.DataFrame(rows)
    if seed_col not in t or key not in t:
        return {}
    per_seed = t.groupby(seed_col)[key].mean()
    if len(per_seed) < 2:
        return {"n_seeds": int(len(per_seed))}
    seed_sd = float(per_seed.std(ddof=1))
    fold_sd = float(t.groupby(seed_col)[key].std(ddof=1).mean())
    ratio = seed_sd / fold_sd if fold_sd > 0 else np.inf
    return {"n_seeds": int(len(per_seed)), "mean": float(per_seed.mean()),
            "seed_sd": seed_sd, "fold_sd": fold_sd,
            "seed_over_fold": float(ratio),
            "min": float(per_seed.min()), "max": float(per_seed.max()),
            "seed_noise_material": bool(ratio > 0.5)}
