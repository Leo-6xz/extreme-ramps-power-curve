"""Individual quality-control checks (PART V).

Contract for every check: it takes a DataFrame and a flags DataFrame of the
same shape and dtype uint16, and returns the flags with additional bits set.
No check modifies the data. The single exception is `impute_night_zero`, which
returns (data, flags) and is documented as writing values.

Every check is pure and independently testable. The pipeline decides the order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import flags as F
from .solar import is_night

# Sentinels observed in the audited sources. Each was found by measurement, not
# assumed: NASA POWER declares -999 in its header; ARENA irradiance carries -999
# and its power channels 9999; the HKUST thermocouples emit +/-999.99; the HKUST
# pyranometer emits 9999.9 (its Sensor1 mean of 1774.7 against a median of 137
# is the signature).
#
# Exact float equality is unreliable after a CSV round-trip, so `flag_sentinels`
# also applies a magnitude test: any value whose absolute size is at or above
# SENTINEL_MAGNITUDE is treated as a sentinel for columns listed in
# `sentinel_magnitude_columns`. That catches the whole 999/9999 family without
# enumerating every decimal variant.
DEFAULT_SENTINELS = (-999.0, -999.9, -999.99, -9999.0, -9999.9, -99999.0,
                     999.99, 9999.0, 9999.9, 99999.0)
SENTINEL_MAGNITUDE = 999.0


def empty_flags(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.zeros(df.shape, dtype=np.uint16),
                        index=df.index, columns=df.columns)


def _set(flags: pd.DataFrame, mask: pd.DataFrame, bit: np.uint16) -> pd.DataFrame:
    return flags | (mask.astype(np.uint16) * np.uint16(bit))


# --------------------------------------------------------------------------
def flag_missing(df, flags):
    return _set(flags, df.isna(), F.MISSING)


def flag_sentinels(df, flags, sentinels=DEFAULT_SENTINELS,
                   magnitude_columns=(), magnitude=SENTINEL_MAGNITUDE):
    """Flag documented missing-data sentinels.

    `magnitude_columns` names substring patterns for columns where any value of
    absolute size >= `magnitude` is a sentinel regardless of its exact decimals.
    Use it only where the physical range makes that safe - a temperature or
    irradiance channel can never legitimately reach 999.
    """
    hit = pd.DataFrame(False, index=df.index, columns=df.columns)
    for s in sentinels:
        hit |= df.eq(s)
    if magnitude_columns:
        cols = [c for c in df.columns
                if any(p in c for p in magnitude_columns)]
        if cols:
            hit[cols] = hit[cols] | df[cols].abs().ge(magnitude)
    return _set(flags, hit.fillna(False), F.SENTINEL)


def flag_constant_columns(df, flags, min_non_null=1000):
    """ARENA pads unequipped sensor slots with constant zeros rather than NA.
    A constant column is not data; flag the whole column so nothing downstream
    can consume it, and return the names for the manifest."""
    const = []
    for c in df.columns:
        s = df[c].dropna()
        if len(s) >= min_non_null and s.nunique() == 1:
            const.append(c)
    if const:
        m = pd.DataFrame(False, index=df.index, columns=df.columns)
        m[const] = True
        flags = _set(flags, m, F.CONSTANT_COLUMN)
    return flags, const


def flag_range(df, flags, bounds: dict[str, tuple[float, float]]):
    """`bounds` maps a column-name substring to (lower, upper), inclusive.

    Bounds must be physical, not statistical. The HKUST source pipeline's
    daytime lower bound of 1 W deleted the extreme down-ramps this study
    targets, and its 1000 W upper bound deleted real peaks; neither belongs
    here.
    """
    m = pd.DataFrame(False, index=df.index, columns=df.columns)
    for pattern, (lo, hi) in bounds.items():
        cols = [c for c in df.columns if pattern in c]
        if not cols:
            continue
        sub = df[cols]
        m[cols] = (sub < lo) | (sub > hi)
    return _set(flags, m.fillna(False), F.OUT_OF_RANGE)


def _run_ids(a: np.ndarray) -> np.ndarray:
    """Integer id per run of equal consecutive values, NaN-aware."""
    changed = np.ones(a.shape, dtype=bool)
    changed[1:] = ~((a[1:] == a[:-1]) | (np.isnan(a[1:]) & np.isnan(a[:-1])))
    return np.cumsum(changed)


def flag_flatline(df, flags, min_run: int, exempt: tuple[str, ...] = (),
                  skip=None):
    """Flag runs of identical values at least `min_run` long.

    `skip` is a cell-level boolean mask of samples that may not start or extend
    a run - in practice the night-imputed zeros, which are a legitimate long
    constant stretch. Cell-level skipping matters: exempting whole COLUMNS
    instead disables the check for every channel whose name matches, so a
    stuck optimizer holding a constant non-zero value through a daylight period
    would never be caught.

    `exempt` remains available for columns where a long constant run is
    physical throughout, such as a rain gauge reading zero for weeks.
    """
    m = pd.DataFrame(False, index=df.index, columns=df.columns)
    skip_arr = None if skip is None else np.asarray(skip)
    for j, c in enumerate(df.columns):
        if any(e in c for e in exempt):
            continue
        a = df[c].to_numpy(dtype=float).copy()
        if skip_arr is not None:
            col_skip = skip_arr[:, j] if skip_arr.ndim == 2 else skip_arr
            a[col_skip] = np.nan          # breaks runs, and NaN is never flagged
        ids = _run_ids(a)
        counts = pd.Series(ids).groupby(ids).transform("size").to_numpy()
        m[c] = (counts >= min_run) & ~np.isnan(a)
    return _set(flags, m, F.FLATLINE)


def circular_diff(a: np.ndarray, period: float = 360.0) -> np.ndarray:
    """Signed difference on a circle, wrapped into (-period/2, period/2].

    A yaw position going 359 -> 1 degrees moved +2 degrees, not -358. Plain
    differencing on a circular variable produces a spurious excursion of nearly
    a full period at every wrap, which a difference-based detector reads as a
    spike and any downstream model reads as a violent slew that never happened.
    """
    d = np.diff(a)
    return (d + period / 2.0) % period - period / 2.0


def decompose_circular(df: pd.DataFrame, columns, period: float = 360.0):
    """Replace each circular column with its sine and cosine components.

    Feature construction, not QC: a model cannot use degrees directly for the
    same reason differencing fails. Returns a new frame with `<col>__sin` and
    `<col>__cos` in place of `<col>`.
    """
    out = df.copy()
    made = []
    for c in [c for c in df.columns if any(p in c for p in columns)]:
        rad = np.radians(out[c].to_numpy(dtype=float) * (360.0 / period))
        out[f"{c}__sin"] = np.sin(rad)
        out[f"{c}__cos"] = np.cos(rad)
        out = out.drop(columns=[c])
        made += [f"{c}__sin", f"{c}__cos"]
    return out, made


def flag_spikes(df, flags, k: float = 12.0, min_scale: float = 1e-9,
                exempt: tuple[str, ...] = (), min_iqr_frac: float = 0.25):
    """Flag a sample that jumps away from BOTH neighbours in the same direction.

    Scale is the MAD of first differences, not the IQR of the level. A series
    that steps between regimes - 2 MW down to 50 kW during a storm - has a huge
    level IQR, which would hide a genuine spike behind it; the step-size
    distribution is unaffected by where the level sits.

    Requiring both neighbours AND matching signs is what protects ramps: a ramp
    moves in one direction, so its back-difference and forward-difference have
    opposite signs and it can never be flagged here. That property is tested.

    Two scales are required, because one is not enough. A quantized channel -
    ambient temperature recorded to 0.1 C - has most consecutive differences at
    zero or one increment, so the MAD of differences collapses to about the
    quantization step and k times that is a threshold ordinary weather clears
    many times a day. `min_iqr_frac` adds the second condition: the jump must
    also be a meaningful fraction of the column's own interquartile range. A
    real spike is large on both scales; a quantization artifact is large only
    on the first.

    `exempt` skips columns where a difference-based test is meaningless:
    circular variables such as nacelle position, where 359 -> 1 degrees is not a
    358-degree jump, and discrete state variables such as blade pitch, which
    steps between an operating angle near 0 and a feathered 97 degrees.
    """
    m = pd.DataFrame(False, index=df.index, columns=df.columns)
    for c in df.columns:
        if any(e in c for e in exempt):
            continue
        s = df[c]
        d = s.diff()
        scale = 1.4826 * d.abs().median()
        if not np.isfinite(scale) or scale < min_scale:
            continue
        iqr = float(s.quantile(0.75) - s.quantile(0.25))
        floor = min_iqr_frac * iqr if np.isfinite(iqr) else 0.0
        back, fwd = d, s.diff(-1)
        m[c] = ((back.abs() > k * scale) & (fwd.abs() > k * scale)
                & (back.abs() > floor) & (fwd.abs() > floor)
                & (np.sign(back) == np.sign(fwd)))
    return _set(flags, m.fillna(False), F.SPIKE)


def flag_known_faults(df, flags, spans, index=None, tz="UTC"):
    """`spans` is a list of {columns: [patterns], start: ts, end: ts}.

    Span endpoints written in a config are naive dates and mean local time at
    the site, while the working index is UTC. Naive endpoints are therefore
    localised to `tz` before comparison; endpoints that already carry an offset
    are used as given. Getting this wrong silently shifts a fault window by the
    UTC offset - eight hours at HKUST.
    """
    idx = pd.DatetimeIndex(index if index is not None else df.index)

    def _as_utc(v):
        t = pd.Timestamp(v)
        return (t.tz_localize(tz) if t.tz is None else t).tz_convert("UTC")

    m = pd.DataFrame(False, index=df.index, columns=df.columns)
    for sp in spans:
        rows = (idx >= _as_utc(sp["start"])) & (idx <= _as_utc(sp["end"]))
        cols = [c for c in df.columns
                if any(p in c for p in sp["columns"])]
        if cols:
            m.loc[rows, cols] = True
    return _set(flags, m, F.KNOWN_FAULT)


def flag_duplicate_timestamps(index: pd.DatetimeIndex, df, flags):
    dup = pd.Series(index.duplicated(keep="first"), index=df.index)
    m = pd.DataFrame(np.tile(dup.to_numpy()[:, None], (1, df.shape[1])),
                     index=df.index, columns=df.columns)
    return _set(flags, m, F.DUPLICATE_TIME)


def gap_taxonomy(df, flags, step_s: float, index=None, night=None,
                 medium_steps=6, long_steps=144):
    """Classify runs of missing VALUES, not gaps in the index.

    HKUST has a complete 5-minute index with 60%+ of values null, so a taxonomy
    computed on the index alone reports no gaps at all.

    When `night` is supplied, night samples are transparent: they neither start
    nor break a run. Without this the accounting is wrong in both directions -
    if night is treated as missing, every ordinary night inflates the outage
    statistics; if night has already been imputed to zero, a real multi-day
    outage is chopped into single-day daylight fragments. Bridging gives the
    true wall-clock extent of an outage alongside the count of daylight samples
    actually lost.
    """
    idx = pd.DatetimeIndex(index) if index is not None else pd.DatetimeIndex(df.index)
    consider = np.ones(len(df), dtype=bool) if night is None else ~np.asarray(night)
    sel = np.flatnonzero(consider)
    report, m = {}, pd.DataFrame(False, index=df.index, columns=df.columns)

    for c in df.columns:
        na_full = df[c].isna().to_numpy()
        na = na_full[sel]
        if na.size == 0:
            report[c] = {"n_short_2_to_6": 0, "n_medium": 0, "n_long_outage": 0,
                         "longest_run_steps": 0, "longest_run_hours": 0.0}
            continue
        ids = _run_ids(na.astype(float))
        sizes = pd.Series(ids).groupby(ids).transform("size").to_numpy()

        longest_steps, longest_hours = 0, 0.0
        for rid in np.unique(ids[na]):
            where = np.flatnonzero(ids == rid)
            n = where.size
            if n > longest_steps:
                longest_steps = int(n)
            span_h = (idx[sel[where[-1]]] - idx[sel[where[0]]]).total_seconds() / 3600.0
            # a single missing sample still costs one step of wall clock
            span_h = max(span_h, n * step_s / 3600.0)
            if n > long_steps:
                lo, hi = idx[sel[where[0]]], idx[sel[where[-1]]]
                m.loc[(idx >= lo) & (idx <= hi), c] = True
                longest_hours = max(longest_hours, span_h)
            longest_hours = max(longest_hours, span_h) if n == longest_steps else longest_hours

        report[c] = {
            "n_short_2_to_6": int(np.sum(na & (sizes > 1) & (sizes <= medium_steps))),
            "n_medium": int(np.sum(na & (sizes > medium_steps) & (sizes <= long_steps))),
            "n_long_outage_samples": int(np.sum(na & (sizes > long_steps))),
            "longest_run_steps": longest_steps,
            "longest_run_hours": float(longest_hours),
            "night_bridged": night is not None,
        }
    return _set(flags, m, F.LONG_OUTAGE), report


def impute_night_zero(df, flags, power_cols, lat, lon, threshold_deg=-1.0,
                      index=None):
    """Write 0 where a power channel is null and the sun is below the horizon.

    `power_cols` entries are matched as substrings of the column name, so one
    pattern such as "Production - Power" covers a whole optimizer fleet.

    Without this, R(t,H) = (P(t+H) - P(t)) / P_rated is undefined across every
    dawn transition, so the largest regular ramp of the day cannot be formed.
    The imputation is declared in the flags and must be applied identically to
    every baseline. MISSING is cleared for the imputed cells; NIGHT_IMPUTED
    records what happened.
    """
    idx = index if index is not None else df.index
    night = is_night(idx, lat, lon, threshold_deg)
    df = df.copy()
    cols = [c for c in df.columns
            if any(pat in c for pat in power_cols)]
    for c in cols:
        target = df[c].isna().to_numpy() & night
        df.loc[target, c] = 0.0
        flags[c] = np.where(target,
                            (flags[c].to_numpy() & ~np.uint16(F.MISSING)) | F.NIGHT_IMPUTED,
                            flags[c].to_numpy()).astype(np.uint16)
    return df, flags


def interchannel_consistency(df, flags, pairs, window="7D", threshold=0.8,
                             quantile=0.99, index=None):
    """Flag a channel whose rolling ratio to a reference twin sits below
    `threshold`.

    Calibrated on the HKUST pair PV_Lift2_PVAz319 / PVAz320: the faulty period
    holds 0.489-0.513 for sixteen months while the healthy period varies
    0.772-1.082 day to day. A single-day test would false-positive constantly,
    so the comparison uses a rolling daily-quantile ratio.

    Only valid for pairs whose geometric factor is ~1. For channels at
    different orientations the reference must be a clear-sky plane-of-array
    expectation instead - see the STEP 3 spec.
    """
    idx = index if index is not None else df.index
    report = {}
    for target, reference in pairs:
        if target not in df.columns or reference not in df.columns:
            continue
        daily = (pd.DataFrame({"t": df[target].to_numpy(),
                               "r": df[reference].to_numpy()}, index=idx)
                 .resample("D").quantile(quantile))
        ratio = (daily["t"] / daily["r"]).rolling(window, min_periods=3).median()
        bad_days = ratio[(ratio < threshold)].index
        if len(bad_days):
            bad = pd.Series(idx.normalize().isin(bad_days), index=df.index)
            flags[target] = (flags[target].to_numpy()
                             | (bad.to_numpy().astype(np.uint16) * np.uint16(F.INCONSISTENT))
                             ).astype(np.uint16)
        report[target] = {
            "reference": reference,
            "n_days_flagged": int(len(bad_days)),
            "min_ratio": float(ratio.min()) if ratio.notna().any() else float("nan"),
            "median_ratio": float(ratio.median()) if ratio.notna().any() else float("nan"),
            "first_flagged": str(bad_days.min()) if len(bad_days) else None,
            "last_flagged": str(bad_days.max()) if len(bad_days) else None,
        }
    return flags, report
