"""Reference forecasts of the ramp target R(t, H), fitted on training rows only.

R(t, H) = (P(t+H) - P(t)) / P_rated, issued at origin t. Every reference here
uses only quantities known at t, or deterministic functions of the clock
(clear-sky power at t+H), so all are origin-safe.

  persistence            R = 0                       (nested in the model)
  climatology            training mean of R by time-of-day slot
  clearsky_persistence   P(t+H) = kc(t) * Pcs(t+H): persists the clear-sky
                         index, so the diurnal cycle is carried forward (PV)
  physics_persistence    P(t+H) = curve(v(t)): projects power through the
                         training-fold power curve at current wind (wind)

If models/baselines.py defines these differently, Table 11 will not be
reproduced exactly: compare the RMSEs this prints with Table 11 first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def persistence(index) -> np.ndarray:
    return np.zeros(len(index))


def _slot(index: pd.DatetimeIndex) -> np.ndarray:
    return index.hour * 60 + index.minute


def climatology(train_index, y_train, test_index) -> np.ndarray:
    """Mean R by time-of-day slot over the training rows (local clock of the
    index; for the PV site the index is Asia/Hong_Kong)."""
    s = pd.Series(np.asarray(y_train, float), index=_slot(pd.DatetimeIndex(train_index)))
    m = s.groupby(level=0).mean()
    out = m.reindex(_slot(pd.DatetimeIndex(test_index))).to_numpy()
    return np.where(np.isfinite(out), out, float(np.nanmean(y_train)))


def clearsky_persistence(p_now, cs_now, cs_future, rated, kc_fallback,
                         cs_min_frac: float = 0.05) -> np.ndarray:
    """R from persisting the clear-sky index kc = P / Pcs.

    Near sunrise and sunset Pcs is tiny and kc is noise; there the training
    median kc (kc_fallback) is used. kc is clipped to [0, 1.5].
    """
    p_now, cs_now, cs_future = (np.asarray(a, float) for a in (p_now, cs_now, cs_future))
    big = cs_now > cs_min_frac * np.nanmax(cs_now)
    with np.errstate(divide="ignore", invalid="ignore"):
        kc = np.where(big, p_now / cs_now, kc_fallback)
    kc = np.clip(np.where(np.isfinite(kc), kc, kc_fallback), 0, 1.5)
    return (kc * cs_future - p_now) / rated


def kc_median(p, cs, cs_min_frac: float = 0.05) -> float:
    p, cs = np.asarray(p, float), np.asarray(cs, float)
    big = cs > cs_min_frac * np.nanmax(cs)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = p[big] / cs[big]
    k = k[np.isfinite(k)]
    return float(np.clip(np.median(k), 0, 1.5)) if k.size else 1.0


def physics_persistence(curve_fn, v_now, p_norm_now) -> np.ndarray:
    """R = curve(v(t)) - P(t)/P_rated, in normalized units."""
    return curve_fn(np.asarray(v_now, float)) - np.asarray(p_norm_now, float)


def selftest(verbose: bool = True) -> dict:
    idx = pd.date_range("2025-01-01", periods=96 * 30, freq="15min")
    hour = idx.hour + idx.minute / 60
    cs = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * 1000
    kc = 0.7
    p = kc * cs
    H = 4
    y = (np.r_[p[H:], np.full(H, np.nan)] - p) / 1000
    cs_f = np.r_[cs[H:], np.full(H, np.nan)]
    r_cs = clearsky_persistence(p, cs, cs_f, 1000, kc_median(p, cs))
    err_cs = float(np.nanmax(np.abs(r_cs - y)))
    clim = climatology(idx[:96 * 20], y[:96 * 20], idx[96 * 20:])
    err_cl = float(np.nanmax(np.abs(clim - y[96 * 20:])))
    out = dict(clearsky_exact_on_constant_kc=err_cs, climatology_exact_on_periodic=err_cl)
    if verbose:
        print(out)
    return out


if __name__ == "__main__":
    selftest()
