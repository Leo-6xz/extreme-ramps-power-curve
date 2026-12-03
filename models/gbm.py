"""Gradient-boosted forecast with three heads (STEP 10, PART XV).

Three heads because the baselines make it necessary. Every reference forecast
has POD near zero — persistence predicts R = 0 and can never detect a ramp,
climatology's hourly mean never reaches the threshold (HANDOFF 9c.4). So an
RMSE improvement alone would miss the paper's point entirely, and a genuine
detection contribution would be invisible.

    point        deterministic R(t,H). Compared on RMSE against persistence.
    quantile     one model per level, for the probabilistic claim. Compared
                 on pinball loss and interval coverage.
    classify     up / down / none. Compared on POD, FAR, CSI — where the bar
                 is essentially zero and any real skill is a contribution.

sklearn's HistGradientBoosting is used rather than a hand-rolled booster: it
is validated, handles NaN natively, and PART XLIV applies to boosting as much
as to PCMCI+.

**Every head is fitted on training rows only.** The caller supplies the split;
nothing here looks at the test set, and `fit` refuses a target it was not
given a matching X for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)

DEFAULT_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)

# Deliberately modest. The effective sample size at these sites is on the
# order of 1,000 independent observations per regime (HANDOFF 9e.2); a deep
# forest on 500k autocorrelated rows would fit the autocorrelation, not the
# signal. Depth and leaf count are the parameters that matter most here.
DEFAULT_PARAMS = dict(max_depth=6, max_iter=300, learning_rate=0.05,
                      min_samples_leaf=100, l2_regularization=1.0,
                      early_stopping=True, validation_fraction=0.15,
                      random_state=0)


class RampForecaster:
    """Three heads over one design matrix."""

    def __init__(self, quantiles=DEFAULT_QUANTILES, threshold: float = 0.2,
                 params: dict | None = None):
        self.quantiles = tuple(quantiles)
        self.threshold = float(threshold)
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.point_ = None
        self.quantile_ = {}
        self.classifier_ = None
        self.classes_ = None
        self.feature_names_ = None

    # ---------------------------------------------------------------- fit --
    def fit(self, X: pd.DataFrame, y: pd.Series, heads=("point", "quantile",
                                                        "classify")):
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows, y has {len(y)}")
        if len(X) < 200:
            raise ValueError(
                f"only {len(X)} training rows; a boosted model on this little "
                f"data will fit noise. Widen the training window or reduce "
                f"the feature set.")
        self.feature_names_ = list(X.columns)
        Xv, yv = X.to_numpy(dtype=float), y.to_numpy(dtype=float)

        if "point" in heads:
            self.point_ = HistGradientBoostingRegressor(
                loss="squared_error", **self.params).fit(Xv, yv)

        if "quantile" in heads:
            # One model per level. They are fitted independently, so nothing
            # forces monotonicity — see `predict_quantiles`, which sorts.
            for q in self.quantiles:
                self.quantile_[q] = HistGradientBoostingRegressor(
                    loss="quantile", quantile=q, **self.params).fit(Xv, yv)

        if "classify" in heads:
            labels = self._label(yv)
            uniq = np.unique(labels)
            if len(uniq) < 2:
                raise ValueError(
                    f"the training target has only class {uniq} at threshold "
                    f"{self.threshold}: nothing to classify. Lower the "
                    f"threshold or widen the window.")
            self.classifier_ = HistGradientBoostingClassifier(
                **{**self.params, "class_weight": "balanced"}).fit(Xv, labels)
            self.classes_ = list(self.classifier_.classes_)
        return self

    def _label(self, y):
        out = np.full(np.shape(y), "none", dtype=object)
        out[np.asarray(y) >= self.threshold] = "up"
        out[np.asarray(y) <= -self.threshold] = "down"
        return out

    # ------------------------------------------------------------ predict --
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check(X)
        return self.point_.predict(X.to_numpy(dtype=float))

    def predict_quantiles(self, X: pd.DataFrame) -> dict:
        """Quantile forecasts, sorted so they cannot cross.

        Independently fitted quantile models can cross — a 0.25 forecast above
        the 0.75. Sorting each row is the standard remedy and is honest: it
        changes nothing where the models already agree, and where they cross
        the ordering was the thing that was wrong.
        """
        self._check(X)
        Xv = X.to_numpy(dtype=float)
        preds = np.column_stack([self.quantile_[q].predict(Xv)
                                 for q in self.quantiles])
        crossings = int((np.diff(preds, axis=1) < 0).sum())
        preds = np.sort(preds, axis=1)
        out = {q: preds[:, i] for i, q in enumerate(self.quantiles)}
        out["_n_crossings_fixed"] = crossings
        return out

    def predict_class(self, X: pd.DataFrame) -> np.ndarray:
        self._check(X)
        return self.classifier_.predict(X.to_numpy(dtype=float))

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check(X)
        p = self.classifier_.predict_proba(X.to_numpy(dtype=float))
        return pd.DataFrame(p, columns=self.classes_, index=X.index)

    def _check(self, X):
        if self.feature_names_ is None:
            raise ValueError("model is not fitted")
        if list(X.columns) != self.feature_names_:
            missing = set(self.feature_names_) - set(X.columns)
            extra = set(X.columns) - set(self.feature_names_)
            raise ValueError(
                f"feature mismatch. missing={sorted(missing)} "
                f"extra={sorted(extra)}. Column ORDER matters too: the model "
                f"indexes by position.")


def permutation_importance(model, X: pd.DataFrame, y: pd.Series,
                           n_repeats: int = 5, random_state: int = 0
                           ) -> pd.DataFrame:
    """Rise in RMSE when each feature is shuffled.

    Permutation rather than split-gain importance: gain is computed on the
    TRAINING data and rewards features the model happened to split on, while
    permutation measures what the model actually loses on the data given.

    Correlated features share credit and each looks unimportant alone. With
    lags and rolling means of the same series that is guaranteed, so read
    groups rather than individual rows.
    """
    rng = np.random.default_rng(random_state)
    Xv = X.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    base = float(np.sqrt(np.mean((model.predict(X) - yv) ** 2)))
    rows = []
    for j, name in enumerate(X.columns):
        losses = []
        for _ in range(n_repeats):
            Xp = Xv.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            pred = model.point_.predict(Xp)
            losses.append(float(np.sqrt(np.mean((pred - yv) ** 2))))
        rows.append({"feature": name, "rmse_increase": float(np.mean(losses)) - base,
                     "sd": float(np.std(losses))})
    out = pd.DataFrame(rows).sort_values("rmse_increase", ascending=False)
    out.attrs["baseline_rmse"] = base
    return out.reset_index(drop=True)
