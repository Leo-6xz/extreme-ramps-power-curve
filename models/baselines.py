"""Reference forecasts (STEP 8, PART XIX).

A ramp-forecasting claim is only as strong as what it beats. These are the
references, in increasing order of difficulty to beat:

    climatology        the training mean, conditioned on time of day
    persistence        P(t+H) = P(t), i.e. R = 0
    clearsky_persist   for PV: the CLEAR-SKY INDEX persists, not the power
    physical           the physics chain in features/{wind,solar}.py

**Persistence is the honest reference**, and at short horizons it is hard to
beat. Reporting skill against climatology alone would flatter any model.

For PV, plain persistence is the WRONG reference and would flatter a model
badly: it fails trivially at every sunrise, and the 4 h horizon at HKUST is
25-82% diurnal — a model beating plain persistence there has demonstrated only
that it knows the sun rises. Clear-sky persistence removes the astronomical
component and asks the real question.

Every fit here uses training data only. Where a baseline has parameters
(climatology, residual quantiles) that is stated in the function.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Below this the panel is dark and the clear-sky index is not measurable.
MIN_CLEARSKY_W = 1e-6


def persistence_ramp(index) -> pd.Series:
    """R_hat = 0: power is unchanged over the horizon.

    Trivial to state and hard to beat. Any ramp forecast that cannot improve
    on "nothing will change" has demonstrated nothing.
    """
    return pd.Series(0.0, index=pd.DatetimeIndex(index), name="R_persistence")


def persistence_power(power: pd.Series, horizon: pd.Timedelta) -> pd.Series:
    """P_hat(t+H) = P(t), expressed on the ORIGIN's index."""
    return pd.Series(power.to_numpy(dtype=float),
                     index=pd.DatetimeIndex(power.index),
                     name="P_persistence")


def clearsky_persistence_power(power: pd.Series, clearsky_power: pd.Series,
                               horizon: pd.Timedelta) -> pd.Series:
    """PV: the clear-sky INDEX persists, so power follows the sun.

        kc(t)      = P(t) / P_clearsky(t)
        P_hat(t+H) = kc(t) * P_clearsky(t+H)

    This is the standard smart-persistence reference in solar forecasting. It
    gets every sunrise right by construction, so a model that beats it has
    forecast the CLOUD, which is the claim being made.

    `clearsky_power` must be the clear-sky expectation in the same units as
    `power`, from the physics chain.
    """
    idx = pd.DatetimeIndex(power.index)
    cs_now = clearsky_power.to_numpy(dtype=float)
    cs_future = clearsky_power.reindex(idx + horizon)
    cs_future.index = idx
    cs_fut = cs_future.to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        kc = np.where(cs_now > MIN_CLEARSKY_W,
                      power.to_numpy(dtype=float) / cs_now, np.nan)
    kc = np.clip(kc, 0.0, 1.5)
    out = kc * cs_fut

    # NIGHT IS NOT UNDEFINED. Where clear-sky power is zero at BOTH ends, the
    # panel was dark and stays dark: the forecast is zero, and the implied
    # ramp is zero. Returning NaN there drops every night sample, which halves
    # the scored population and — worse — scores this baseline on a DIFFERENT
    # sample than the references it is compared against.
    dark_both = (cs_now <= MIN_CLEARSKY_W) & (cs_fut <= MIN_CLEARSKY_W)
    out = np.where(dark_both, 0.0, out)

    # Dark now, light later (dawn): the index cannot be measured at the
    # origin, so carry forward the LAST measurable one. Assuming kc = 1
    # instead would forecast a clear sunrise every day and over-predict by
    # exactly the site's clear-sky deficit — measured at 10% on a kc = 0.9
    # day. Carrying the last index forward is what "persistence" means.
    kc_carry = pd.Series(kc, index=idx).ffill().to_numpy()
    kc_carry = np.where(np.isfinite(kc_carry), kc_carry, 1.0)
    dawn = (cs_now <= MIN_CLEARSKY_W) & (cs_fut > MIN_CLEARSKY_W)
    out = np.where(dawn, kc_carry * cs_fut, out)

    return pd.Series(out, index=idx, name="P_clearsky_persistence")


def clearsky_persistence_ramp(power, clearsky_power, horizon, rated: float
                              ) -> pd.Series:
    """The ramp implied by clear-sky persistence."""
    p_hat = clearsky_persistence_power(power, clearsky_power, horizon)
    return (p_hat - power) / float(rated)


def fit_climatology(target: pd.Series, by=("hour",)) -> pd.DataFrame:
    """Mean target per time-of-day (and optionally month) bucket.

    FIT ON TRAINING DATA ONLY. A climatology fitted on the full record has
    seen the test period's mean, which is a small but real leak.
    """
    df = pd.DataFrame({"y": target.to_numpy(dtype=float)},
                      index=pd.DatetimeIndex(target.index))
    keys = []
    if "hour" in by:
        df["hour"] = df.index.hour
        keys.append("hour")
    if "month" in by:
        df["month"] = df.index.month
        keys.append("month")
    if not keys:
        return pd.DataFrame({"y": [float(np.nanmean(df["y"]))]})
    return df.groupby(keys)["y"].mean().rename("y").reset_index()


def apply_climatology(index, table: pd.DataFrame) -> pd.Series:
    """Look a fitted climatology up on a new index."""
    idx = pd.DatetimeIndex(index)
    if list(table.columns) == ["y"]:
        return pd.Series(float(table["y"].iloc[0]), index=idx)
    q = pd.DataFrame(index=idx)
    keys = [c for c in table.columns if c != "y"]
    if "hour" in keys:
        q["hour"] = idx.hour
    if "month" in keys:
        q["month"] = idx.month
    merged = q.merge(table, on=keys, how="left")
    return pd.Series(merged["y"].to_numpy(), index=idx, name="climatology")


def residual_quantiles(y_true, y_pred, quantiles=(0.1, 0.25, 0.5, 0.75, 0.9),
                       groups=None) -> dict:
    """Empirical quantiles of TRAINING residuals — a probabilistic baseline.

    Turns any deterministic forecast into a probabilistic one by adding the
    empirical spread of its own past errors. Optionally conditioned on a
    grouping (regime, hour), which is usually much better than a single
    unconditional spread because forecast error is not homoscedastic.

    FIT ON TRAINING RESIDUALS ONLY.
    """
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    resid = a[ok] - b[ok]
    if groups is None:
        return {"_global": {q: float(np.quantile(resid, q))
                            for q in quantiles}}
    g = np.asarray(groups)[ok]
    out = {"_global": {q: float(np.quantile(resid, q)) for q in quantiles}}
    for key in pd.unique(g):
        sel = g == key
        if sel.sum() >= 100:
            out[key] = {q: float(np.quantile(resid[sel], q))
                        for q in quantiles}
    return out


def apply_residual_quantiles(y_pred, table: dict, groups=None) -> dict:
    """Add fitted residual quantiles to a deterministic forecast.

    Falls back to the global spread for a group with too few training
    residuals, rather than reporting an interval fitted on a handful of
    samples.
    """
    b = np.asarray(y_pred, dtype=float)
    levels = sorted(table["_global"])
    out = {}
    for q in levels:
        if groups is None:
            out[q] = b + table["_global"][q]
        else:
            g = np.asarray(groups)
            offs = np.array([table.get(k, table["_global"])[q] for k in g])
            out[q] = b + offs
    return out
