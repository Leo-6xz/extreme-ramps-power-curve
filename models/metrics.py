"""Forecast evaluation metrics (STEP 8, PART XIX and PART XXI).

Deterministic, probabilistic and event-detection metrics, all sharing one
convention: **every metric takes an explicit eligibility mask** and is computed
on exactly the samples the mask admits. Comparing a model scored on all
samples against a baseline scored on eligible ones is the easiest way to
manufacture a skill improvement, and it is invisible in the result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _align(y_true, y_pred, mask=None):
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_pred, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: truth {a.shape}, forecast {b.shape}")
    ok = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        m = np.asarray(mask)
        if m.shape != a.shape:
            raise ValueError(f"mask shape {m.shape} != data {a.shape}")
        ok &= m.astype(bool)
    return a[ok], b[ok], int(ok.sum())


def deterministic(y_true, y_pred, mask=None, normaliser: float = 1.0) -> dict:
    """MAE, RMSE, bias and their normalised forms."""
    a, b, n = _align(y_true, y_pred, mask)
    if n == 0:
        return {"n": 0}
    e = b - a
    return {"n": n, "bias": float(e.mean()), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())),
            "nmae": float(np.abs(e).mean() / normaliser),
            "nrmse": float(np.sqrt((e ** 2).mean()) / normaliser),
            "r": (float(np.corrcoef(a, b)[0, 1]) if n > 2 and a.std() > 0
                  and b.std() > 0 else np.nan)}


def skill_score(score: float, reference: float) -> float:
    """1 - score/reference. Positive means better than the reference.

    Reported against a NAMED reference, always. "Skill" without one is
    meaningless, and the reference for a ramp forecast should be persistence —
    the honest thing to beat — not a deliberately weak model.
    """
    if not np.isfinite(reference) or reference == 0:
        return np.nan
    return 1.0 - score / reference


def pinball_loss(y_true, quantile_forecasts: dict, mask=None) -> dict:
    """Pinball (quantile) loss per quantile and averaged.

    `quantile_forecasts` maps a quantile level in (0, 1) to a forecast array.
    The average over a set of levels approximates CRPS, which is why the
    levels used must be reported alongside the number.
    """
    out, losses = {}, []
    for q, pred in sorted(quantile_forecasts.items()):
        a, b, n = _align(y_true, pred, mask)
        if n == 0:
            out[q] = np.nan
            continue
        d = a - b
        loss = float(np.mean(np.maximum(q * d, (q - 1.0) * d)))
        out[q] = loss
        losses.append(loss)
    out["mean"] = float(np.mean(losses)) if losses else np.nan
    return out


def coverage(y_true, lower, upper, mask=None) -> dict:
    """Empirical coverage of a prediction interval, and its mean width.

    Coverage alone is not enough: an interval spanning the full range of the
    target covers 100% and says nothing. Width has to be reported with it.
    """
    a, lo, n = _align(y_true, lower, mask)
    _, hi, _ = _align(y_true, upper, mask)
    if n == 0:
        return {"n": 0}
    inside = (a >= lo) & (a <= hi)
    return {"n": n, "coverage": float(inside.mean()),
            "mean_width": float(np.mean(hi - lo)),
            "below": float((a < lo).mean()), "above": float((a > hi).mean())}


def event_scores(y_true, y_pred, threshold: float, mask=None) -> dict:
    """Detection scores for ramps exceeding a threshold in magnitude.

    POD, FAR and CSI on |R| >= threshold. Reported alongside the base rate,
    because a rare event makes accuracy meaningless: predicting "no ramp"
    always scores 99% accuracy on a 1% base rate.
    """
    a, b, n = _align(y_true, y_pred, mask)
    if n == 0:
        return {"n": 0}
    obs = np.abs(a) >= threshold
    fc = np.abs(b) >= threshold
    hits = int((obs & fc).sum())
    misses = int((obs & ~fc).sum())
    false_alarms = int((~obs & fc).sum())
    correct_neg = int((~obs & ~fc).sum())
    pod = hits / (hits + misses) if (hits + misses) else np.nan
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) else np.nan
    csi = (hits / (hits + misses + false_alarms)
           if (hits + misses + false_alarms) else np.nan)
    return {"n": n, "base_rate": float(obs.mean()), "hits": hits,
            "misses": misses, "false_alarms": false_alarms,
            "correct_negatives": correct_neg, "POD": pod, "FAR": far,
            "CSI": csi,
            "bias_score": ((hits + false_alarms) / (hits + misses)
                           if (hits + misses) else np.nan)}


def by_group(y_true, y_pred, groups, mask=None, normaliser: float = 1.0
             ) -> pd.DataFrame:
    """Deterministic metrics per group — regime, horizon, cause.

    A single aggregate number hides exactly what the extreme-weather claim is
    about. PART XXIII needs per-regime scores, not one average.
    """
    g = pd.Series(np.asarray(groups))
    rows = []
    for key in sorted(pd.unique(g.dropna())):
        # copy(): `.to_numpy()` on a pandas comparison can return a
        # read-only view, and `&=` writes in place.
        sel = (g == key).to_numpy().copy()
        if mask is not None:
            sel = sel & np.asarray(mask).astype(bool)
        r = deterministic(y_true, y_pred, sel, normaliser)
        if r.get("n", 0):
            rows.append({"group": key, **r})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def class_event_scores(y_true, y_pred_class, threshold: float,
                       mask=None) -> dict:
    """Detection scores for a CLASSIFIER's labels, not a point forecast.

    `event_scores` thresholds a numeric forecast, which is the right test for
    a point head — but a point head minimising squared error predicts near the
    conditional mean, and the conditional mean essentially never crosses a p99
    threshold. Scoring the classifier that way reports POD = 0 for a head that
    is detecting ramps, which is exactly the contribution the paper is about.

    An event here is any non-"none" label. Direction accuracy is reported
    separately: predicting a ramp of the wrong sign is not a hit.
    """
    a = np.asarray(y_true, dtype=float)
    c = np.asarray(y_pred_class, dtype=object)
    ok = np.isfinite(a)
    if mask is not None:
        ok &= np.asarray(mask).astype(bool)
    if ok.sum() == 0:
        return {"n": 0}
    a, c = a[ok], c[ok]

    obs = np.abs(a) >= threshold
    fc = c != "none"
    hits = int((obs & fc).sum())
    misses = int((obs & ~fc).sum())
    fa = int((~obs & fc).sum())

    # A hit with the wrong sign is not a useful forecast.
    obs_dir = np.where(a >= threshold, "up",
                       np.where(a <= -threshold, "down", "none"))
    right_dir = int(((obs & fc) & (c == obs_dir)).sum())

    return {"n": int(ok.sum()), "base_rate": float(obs.mean()),
            "hits": hits, "misses": misses, "false_alarms": fa,
            "POD": hits / (hits + misses) if (hits + misses) else np.nan,
            "FAR": fa / (hits + fa) if (hits + fa) else np.nan,
            "CSI": (hits / (hits + misses + fa)
                    if (hits + misses + fa) else np.nan),
            "direction_accuracy": (right_dir / hits if hits else np.nan),
            "n_events_observed": int(obs.sum())}


def detection_curve(y_true, prob_event, threshold: float,
                    operating_points=None, mask=None) -> pd.DataFrame:
    """POD / FAR / CSI across the classifier's decision threshold.

    A single operating point is not a usable result. `class_weight="balanced"`
    on a p99 target produces a liberal classifier: measured here, POD 0.62 at
    FAR 0.97 and CSI 0.031 — it catches most real ramps by flagging roughly 40
    times more than occur. An operator receiving 30 false warnings per real
    ramp stops reading them.

    Sweeping the decision threshold turns that single point into a curve the
    operator can choose on, and exposes the trade-off the headline number
    hides. **CSI is the honest summary**: it penalises false alarms, which POD
    alone does not.

    `prob_event` is the model's probability that an event occurs — for a
    three-class head, 1 - P(none).
    """
    a = np.asarray(y_true, dtype=float)
    p = np.asarray(prob_event, dtype=float)
    ok = np.isfinite(a) & np.isfinite(p)
    if mask is not None:
        ok &= np.asarray(mask).astype(bool)
    if ok.sum() == 0:
        return pd.DataFrame()
    a, p = a[ok], p[ok]
    obs = np.abs(a) >= threshold
    n_events = int(obs.sum())

    if operating_points is None:
        operating_points = np.round(np.arange(0.05, 1.0, 0.05), 2)

    rows = []
    for cut in operating_points:
        fc = p >= cut
        hits = int((obs & fc).sum())
        misses = int((obs & ~fc).sum())
        fa = int((~obs & fc).sum())
        pod = hits / (hits + misses) if (hits + misses) else np.nan
        far = fa / (hits + fa) if (hits + fa) else np.nan
        csi = (hits / (hits + misses + fa)
               if (hits + misses + fa) else np.nan)
        rows.append({"cut": float(cut), "hits": hits, "misses": misses,
                     "false_alarms": fa, "POD": pod, "FAR": far, "CSI": csi,
                     "alarms_per_event": ((hits + fa) / n_events
                                          if n_events else np.nan)})
    out = pd.DataFrame(rows)
    out.attrs["n_events"] = n_events
    out.attrs["base_rate"] = float(obs.mean())
    return out


def best_operating_point(curve: pd.DataFrame, by: str = "CSI") -> dict:
    """The cut maximising CSI (or another column), with its trade-offs.

    CSI by default because it is the only one of the three that penalises
    false alarms and misses together. Maximising POD alone selects a cut that
    flags everything.
    """
    if curve.empty or curve[by].isna().all():
        return {}
    row = curve.loc[curve[by].idxmax()]
    return {"cut": float(row["cut"]), "POD": float(row["POD"]),
            "FAR": float(row["FAR"]), "CSI": float(row["CSI"]),
            "alarms_per_event": float(row["alarms_per_event"]),
            "selected_by": by}
