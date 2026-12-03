"""Model input assembly (STEP 10, PART XIV).

Every feature here must be computable at the forecast origin. That is not a
style preference: a single feature that peeks past t makes every downstream
number meaningless, and the failure is silent — the model simply looks good.

**The truncation property is how it is tested.** Features computed on a series
truncated at time T must EQUAL features computed on the full series, at every
timestamp up to T. If a feature looks ahead, truncation changes its value.
`assert_no_lookahead` checks it directly, and it is the single most valuable
test in a forecasting pipeline: it catches leakage that no amount of reading
the code reliably will.

What is legitimate here:
  - lags and rolling statistics over the PAST
  - the timestamp itself, and anything derived from it (hour, regime
    indicator, solar geometry) — known for any future origin
  - physical quantities computed from data at or before t
What is not:
  - the target R(t,H), which contains P(t+H)
  - anything using a future value, however incidentally
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def lag_features(s: pd.Series, lags, prefix: str) -> pd.DataFrame:
    """Values at t - lag, by TIME not by row position.

    Positional shifting is wrong across gaps — both archives have missing
    timestamps, and `.shift(k)` would silently pair the wrong instants.
    """
    idx = pd.DatetimeIndex(s.index)
    out = {}
    for L in lags:
        past = s.reindex(idx - L)
        past.index = idx
        out[f"{prefix}_lag{int(L.total_seconds() // 60)}min"] = past
    return pd.DataFrame(out, index=idx)


def rolling_features(s: pd.Series, windows, prefix: str) -> pd.DataFrame:
    """Backward rolling mean, sd and range. `closed='left'` excludes t itself.

    Including the current sample would not be leakage — t is observable at t —
    but excluding it keeps every rolling column strictly a summary of the
    past, which makes the truncation test unambiguous.
    """
    idx = pd.DatetimeIndex(s.index)
    out = {}
    for w in windows:
        tag = f"{int(w.total_seconds() // 60)}min"
        r = s.rolling(w, closed="left")
        out[f"{prefix}_mean{tag}"] = r.mean()
        out[f"{prefix}_sd{tag}"] = r.std()
        out[f"{prefix}_range{tag}"] = r.max() - r.min()
    return pd.DataFrame(out, index=idx)


def calendar_features(index) -> pd.DataFrame:
    """Time-of-day and season. Known for ANY origin, including future ones."""
    idx = pd.DatetimeIndex(index)
    hod = idx.hour + idx.minute / 60.0
    return pd.DataFrame({
        "tod_sin": np.sin(2 * np.pi * hod / 24.0),
        "tod_cos": np.cos(2 * np.pi * hod / 24.0),
        "doy_sin": np.sin(2 * np.pi * idx.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * idx.dayofyear / 365.25),
    }, index=idx)


def build_design_matrix(power: pd.Series, exog: pd.DataFrame | None = None,
                        lags=None, windows=None,
                        calendar: bool = True,
                        extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Assemble features known at the origin.

    `extra` is for columns already guaranteed origin-safe — a regime
    indicator, solar elevation, a physical baseline forecast. They are joined
    unchanged, so the caller owns their safety; `assert_no_lookahead` will
    catch it if they are not.
    """
    lags = lags or [pd.Timedelta("1h"), pd.Timedelta("2h"), pd.Timedelta("4h")]
    windows = windows or [pd.Timedelta("3h"), pd.Timedelta("24h")]
    idx = pd.DatetimeIndex(power.index)

    parts = [lag_features(power, lags, "power"),
             rolling_features(power, windows, "power")]
    if exog is not None:
        for c in exog.columns:
            parts.append(lag_features(exog[c], lags, c))
            parts.append(rolling_features(exog[c], windows, c))
        parts.append(exog.add_suffix("_now"))
    parts.append(pd.DataFrame({"power_now": power}, index=idx))
    if calendar:
        parts.append(calendar_features(idx))
    if extra is not None:
        parts.append(extra.reindex(idx))
    return pd.concat(parts, axis=1)


def assert_no_lookahead(build_fn, full_index, cut_frac: float = 0.6,
                        tol: float = 1e-9) -> dict:
    """Verify features do not depend on the future.

    Builds features twice — once on the full series, once on the series
    truncated at `cut_frac` — and compares the overlap. Any column whose
    values differ used data from after the cut.

    Returns {"ok": bool, "offenders": [...], "n_compared": int}. A feature
    that peeks is not a subtle bug: it will usually differ by a lot.
    """
    idx = pd.DatetimeIndex(full_index)
    cut = idx[int(cut_frac * len(idx))]
    full = build_fn(idx)
    trunc = build_fn(idx[idx < cut])

    common_rows = trunc.index
    common_cols = [c for c in full.columns if c in trunc.columns]
    offenders, reasons = [], {}
    for c in common_cols:
        a = full.loc[common_rows, c]
        b = trunc[c]

        # NaN PATTERN FIRST. A forward-looking feature usually agrees with the
        # full series everywhere EXCEPT the last rows of the truncated span,
        # where the future it needs has been cut off and it becomes NaN.
        # Comparing only rows where both are non-null discards exactly the
        # evidence — which is how the first version of this check passed a
        # deliberately planted `shift(-1)`.
        newly_nan = int((a.notna() & b.isna()).sum())
        if newly_nan:
            offenders.append(c)
            reasons[c] = (f"{newly_nan} rows became NaN under truncation — "
                          f"the feature needs data from after the cut")
            continue

        both = a.notna() & b.notna()
        if not both.any():
            continue
        if not np.allclose(a[both].to_numpy(dtype=float),
                           b[both].to_numpy(dtype=float),
                           rtol=0, atol=tol, equal_nan=True):
            diff = float(np.max(np.abs(a[both].to_numpy(dtype=float)
                                       - b[both].to_numpy(dtype=float))))
            offenders.append(c)
            reasons[c] = f"values differ by up to {diff:.3g} under truncation"
    return {"ok": not offenders, "offenders": offenders, "reasons": reasons,
            "n_compared": len(common_cols), "n_rows": int(len(common_rows))}


def align_xy(X: pd.DataFrame, y: pd.Series, eligible=None):
    """Drop rows where the target or any feature is missing.

    Returns (X, y, index). Alignment happens ONCE, here, so every model and
    every baseline is fitted and scored on identical rows — the error that
    already appeared twice in this project (HANDOFF 9c.5).
    """
    idx = X.index.intersection(y.index)
    Xa, ya = X.loc[idx], y.loc[idx]
    ok = Xa.notna().all(axis=1) & ya.notna()
    if eligible is not None:
        ok &= pd.Series(np.asarray(eligible), index=idx).fillna(False)
    return Xa[ok], ya[ok], idx[ok]


# ---------------------------------------------------------------------------
# Feature groups, for ablation
#
# An ablation answers a different question from a capacity sweep. The sweep
# varies how much model there is; the ablation varies what the model is given.
# Only the second establishes the marginal contribution of a feature group,
# and the manuscript needs it to say whether the physical priors earn their
# place.
#
# Groups are defined by NAME PATTERN rather than by an explicit list, so a
# feature added later falls into the right group automatically instead of
# being silently excluded from every ablation.
# ---------------------------------------------------------------------------

CLOCK_FEATURES = ("tod_sin", "tod_cos", "doy_sin", "doy_cos")
GEOMETRY_FEATURES = ("solar_elevation", "clearsky_power")
REGIME_FEATURES = ("post_2022_09",)


def feature_groups(columns, exog_names=()) -> dict:
    """Partition design-matrix columns into interpretable groups.

    Returns a dict of group name to column list. Every column belongs to
    exactly one group; a column matching no rule lands in `other`, which is
    reported so that a silently unclassified feature is visible rather than
    dropped.
    """
    cols = list(columns)
    exog = tuple(exog_names)
    g = {"power_now": [], "power_history": [], "exog_now": [],
         "exog_history": [], "clock": [], "geometry": [], "regime": [],
         "other": []}
    for c in cols:
        if c in CLOCK_FEATURES:
            g["clock"].append(c)
        elif c in GEOMETRY_FEATURES:
            g["geometry"].append(c)
        elif c in REGIME_FEATURES:
            g["regime"].append(c)
        elif c == "power_now":
            g["power_now"].append(c)
        elif c.startswith("power_"):
            g["power_history"].append(c)
        elif any(c == f"{e}_now" for e in exog):
            g["exog_now"].append(c)
        elif any(c.startswith(f"{e}_") for e in exog):
            g["exog_history"].append(c)
        else:
            g["other"].append(c)
    return {k: v for k, v in g.items() if v}


# Each ablation names the groups to REMOVE. The question each one answers is
# stated, because an ablation without a question is a table of numbers.
ABLATIONS = {
    "full": ((), "the reference: every feature group retained, against "
             "which each removal is measured"),
    "no_physics": (("exog_now", "exog_history"),
                   "do the physical drivers earn their place, or is power "
                   "history sufficient?"),
    "no_clock": (("clock",),
                 "is the diurnal and seasonal cycle carrying the forecast?"),
    "no_geometry": (("geometry",),
                    "does supplied solar geometry help beyond the clock?"),
    "no_regime": (("regime",),
                  "does the inferred 2022-09 indicator confer robustness?"),
    "no_history": (("power_history", "exog_history"),
                   "is anything gained from lags and rolling windows, given "
                   "that no lagged causal structure was detected?"),
    "contemporaneous_only": (("power_history", "exog_history", "clock"),
                             "how much of the forecast is the instantaneous "
                             "state alone?"),
    "power_only": (("exog_now", "exog_history", "geometry"),
                   "what does a univariate model achieve?"),
}


def apply_ablation(X, groups: dict, remove) -> "pd.DataFrame":
    """Drop the named groups. Raises if that would leave nothing."""
    drop = [c for g in remove for c in groups.get(g, [])]
    keep = [c for c in X.columns if c not in set(drop)]
    if not keep:
        raise ValueError(f"ablation {remove} removes every feature")
    return X[keep]
