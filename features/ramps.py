"""Ramp target definition and event extraction (STEP 6, PART VII).

    R(t,H) = (P(t+H) - P(t)) / P_rated

`P_rated` is the documented nameplate, never `max(observed)`: 2,300 kW per
turbine and 48,300 kW at farm level for Hill of Towie, 830 Wp per optimizer
channel at HKUST. PART VII prohibits the observed-maximum substitute and both
sites have a documented figure, so the prohibition costs nothing.

Three correctness properties this module exists to guarantee:

1. **R is forward-looking and is a TARGET, never a feature.** It reads P(t+H).
   Nothing derived from it may enter the model's inputs. The last H steps of
   any series are undefined and returned as NaN rather than silently dropped.

2. **Shifts are by TIME, not by position.** `Series.shift(-H)` moves H ROWS,
   which is only equivalent to H steps when the index has no missing
   timestamps. Hill of Towie is missing 98 timestamps over 10.3 years and
   HKUST far more, so a positional shift would quietly pair P(t) with a value
   from the wrong instant across every gap. Every shift here reindexes on
   `index + horizon`.

3. **Both endpoints must be usable.** A ramp is only defined when P(t) and
   P(t+H) are both eligible under the QC flags. `NIGHT_IMPUTED` is
   deliberately eligible — without it every dawn ramp at HKUST, the largest
   and most regular of the day, would be discarded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Documented ratings. Sources: Hill_of_Towie_turbine_metadata.csv;
# Chen et al., Renew. Energy 268 (2026) 125805.
RATED_TURBINE_KW = 2300.0
RATED_FARM_KW = 48300.0
RATED_OPTIMIZER_W = 830.0

# Horizons giving 1, 2 and 4 hours at each site's target grid.
HORIZONS_HOT = (pd.Timedelta("1h"), pd.Timedelta("2h"), pd.Timedelta("4h"))
HORIZONS_HKUST = HORIZONS_HOT


def ramp_magnitude(power: pd.Series, horizon: pd.Timedelta,
                   p_rated: float) -> pd.Series:
    """R(t,H) = (P(t+H) - P(t)) / P_rated, aligned to t.

    Reindexing on `index + horizon` rather than shifting by rows is what makes
    this correct across gaps: a timestamp absent from the index yields NaN
    instead of pairing P(t) with whatever value happens to sit H rows away.
    """
    if not isinstance(power.index, pd.DatetimeIndex):
        raise TypeError("power must be indexed by a DatetimeIndex")
    future = power.reindex(power.index + horizon)
    future.index = power.index
    return (future - power) / float(p_rated)


def ramp_eligible(usable: pd.Series, horizon: pd.Timedelta) -> pd.Series:
    """True where BOTH endpoints of the horizon are usable.

    `usable` is the boolean from `qc.flags.usable_as_target`, indexed like the
    power series.
    """
    future = usable.reindex(usable.index + horizon)
    future.index = usable.index
    return usable.fillna(False) & future.fillna(False)


def percentile_thresholds(ramp: pd.Series, quantiles=(0.90, 0.95, 0.99)) -> dict:
    """Symmetric thresholds from the |R| distribution.

    Percentile thresholds adapt to a site's own variability, which a fixed
    fraction of rated capacity does not: 0.2 of rated is a routine hour at one
    farm and a once-a-year event at another. PART VII requires reporting both,
    so both are provided and neither is privileged.
    """
    a = ramp.abs().dropna()
    return {q: float(a.quantile(q)) for q in quantiles} if len(a) else {}


def classify_ramp(ramp: pd.Series, threshold: float) -> pd.Series:
    """Label each origin up / down / none against a symmetric threshold."""
    out = pd.Series("none", index=ramp.index, dtype=object)
    out[ramp >= threshold] = "up"
    out[ramp <= -threshold] = "down"
    out[ramp.isna()] = "undefined"
    return out


def _runs(mask: np.ndarray):
    """Yield (start, stop) index pairs for each maximal True run."""
    if not mask.any():
        return
    d = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(d == 1) + 1)
    stops = list(np.flatnonzero(d == -1) + 1)
    if mask[0]:
        starts = [0] + starts
    if mask[-1]:
        stops = stops + [len(mask)]
    yield from zip(starts, stops)


def extract_events(power: pd.Series, ramp: pd.Series, threshold: float,
                   horizon: pd.Timedelta, p_rated: float,
                   eligible: pd.Series | None = None,
                   recovery_frac: float = 0.5,
                   max_recovery: pd.Timedelta = pd.Timedelta("12h")
                   ) -> pd.DataFrame:
    """Extract ramp events as maximal same-sign runs above `threshold`.

    Per event, the attributes PART VII asks for: direction, magnitude,
    duration, onset, peak change, timing and recovery.

    `duration` is the span of consecutive qualifying ORIGINS, which is not the
    same as the span of the power change — an event of one origin still moves
    the plant over a full horizon. Both are reported: `duration` and
    `span_to_horizon_end`.

    Recovery is the time from the END of the ramp for power to return within
    `recovery_frac` of the onset level, searched up to `max_recovery`; NaN when
    it does not, which is itself informative for a storm shutdown.
    """
    r = ramp.copy()
    if eligible is not None:
        r = r.where(eligible.reindex(r.index).fillna(False))

    rows = []
    for sign, name in ((+1, "up"), (-1, "down")):
        mask = ((r * sign) >= threshold).fillna(False).to_numpy()
        for a, b in _runs(mask):
            seg = r.iloc[a:b]
            onset = seg.index[0]
            peak_at = (seg.idxmax() if sign > 0 else seg.idxmin())
            p0 = power.get(onset, np.nan)
            # The ramp ends a full horizon after its LAST qualifying origin,
            # not one horizon after the first. Anchoring recovery to
            # onset + horizon measures from part-way down a multi-hour
            # collapse and puts the real recovery outside any sane window.
            end_t = seg.index[-1] + horizon
            p_end = power.reindex([end_t]).iloc[0]

            rec = np.nan
            if np.isfinite(p0) and np.isfinite(p_end):
                target = p0 - recovery_frac * (p0 - p_end)
                after = power.loc[(power.index > end_t)
                                  & (power.index <= end_t + max_recovery)]
                back = (after >= target) if sign < 0 else (after <= target)
                if back.any():
                    rec = (back.idxmax() - end_t).total_seconds() / 3600.0

            rows.append({
                "direction": name,
                "onset": onset,
                "n_origins": int(b - a),
                "duration_h": (seg.index[-1] - onset).total_seconds() / 3600.0,
                "span_to_horizon_end_h":
                    (seg.index[-1] + horizon - onset).total_seconds() / 3600.0,
                "peak_R": float(seg.loc[peak_at]),
                "peak_at": peak_at,
                "lead_time_h": (peak_at - onset).total_seconds() / 3600.0,
                "power_start": float(p0) if np.isfinite(p0) else np.nan,
                "power_end": float(p_end) if np.isfinite(p_end) else np.nan,
                "ramp_end": end_t,
                "recovery_h": rec,
            })
    if not rows:
        return pd.DataFrame(columns=["direction", "onset", "n_origins",
                                     "duration_h", "span_to_horizon_end_h",
                                     "peak_R", "peak_at", "lead_time_h",
                                     "power_start", "power_end", "ramp_end",
                                     "recovery_h"])
    return pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)


def threshold_sensitivity(ramp: pd.Series, thresholds=None,
                          eligible: pd.Series | None = None) -> pd.DataFrame:
    """Event and origin counts across a grid of thresholds.

    PART VII requires this rather than a single chosen value. A threshold that
    yields three events in eleven years cannot support an event holdout, and
    that has to be visible before the evaluation protocol is locked, not after.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.55, 0.05), 2)
    r = ramp if eligible is None else ramp.where(
        eligible.reindex(ramp.index).fillna(False))
    n_def = int(r.notna().sum())
    rows = []
    for t in thresholds:
        up = (r >= t).fillna(False)
        dn = (r <= -t).fillna(False)
        rows.append({
            "threshold": float(t),
            "n_up_origins": int(up.sum()),
            "n_down_origins": int(dn.sum()),
            "frac_of_defined": (int(up.sum()) + int(dn.sum())) / max(n_def, 1),
            "n_up_events": sum(1 for _ in _runs(up.to_numpy())),
            "n_down_events": sum(1 for _ in _runs(dn.to_numpy())),
        })
    return pd.DataFrame(rows)


def build_ramp_targets(power: pd.Series, p_rated: float, horizons,
                       usable: pd.Series | None = None,
                       thresholds: dict | None = None) -> pd.DataFrame:
    """Multi-horizon ramp targets, one column group per horizon.

    Returns `R_<label>`, `eligible_<label>` and, where a threshold is given,
    `class_<label>`. The classification is a three-way up/down/none plus
    `undefined`, matching the model's Head 3.
    """
    out = pd.DataFrame(index=power.index)
    for h in horizons:
        label = f"{int(h.total_seconds() // 60)}min"
        r = ramp_magnitude(power, h, p_rated)
        out[f"R_{label}"] = r
        if usable is not None:
            out[f"eligible_{label}"] = ramp_eligible(usable, h)
        if thresholds and label in thresholds:
            out[f"class_{label}"] = classify_ramp(r, thresholds[label])
    return out
