"""Config-driven QC pipeline (PART V, PART XXVI).

Runs the checks in a fixed, documented order and returns the data, the flag
frame, and a machine-readable report for the experiment manifest.

Order matters and is deliberate:

 1. duplicate timestamps   - before anything indexed by time
 2. constant columns       - unequipped slots are not data; find them first
 3. sentinels              - so they are not later mistaken for real extremes
 4. missing                - after sentinels, so sentinel cells carry both bits
 5. range                  - physical bounds only
 6. known faults           - config-declared spans
 7. inter-channel          - needs raw values, so before night imputation
 8. gap taxonomy           - on the value mask, with night samples treated as
                             transparent so a run bridges them. Night must be
                             neither counted as missing (inflates every gap)
                             nor already imputed (fragments real outages into
                             daylight pieces)
 9. night imputation       - after the taxonomy has measured the true gaps
10. spikes, flatline       - power columns exempt from flatline, since imputed
                             night zeros are a legitimate long constant run
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import checks, flags as F
from .resample import cadence_report, resample_grid, screen_to_nan
from .solar import estimate_night_threshold, is_night, solar_position


@dataclass
class QCConfig:
    time_column: str = "DateTime"
    step_seconds: float = 300.0
    latitude: float | None = None
    longitude: float | None = None
    source_timezone: str = "UTC"
    sentinels: tuple[float, ...] = checks.DEFAULT_SENTINELS
    sentinel_magnitude_columns: tuple[str, ...] = ()
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    power_columns: tuple[str, ...] = ()
    night_threshold_deg: float | None = None  # None -> estimate from the data
    flatline_min_run: int = 60
    flatline_exempt: tuple[str, ...] = ()
    spike_k: float = 12.0
    spike_min_iqr_frac: float = 0.25   # second scale, guards quantized channels
    spike_exempt: tuple[str, ...] = ()   # circular or discrete-state columns
    circular_columns: tuple[str, ...] = ()  # reported; decomposed at feature stage
    known_faults: list[dict[str, Any]] = field(default_factory=list)
    consistency_pairs: list[tuple[str, str]] = field(default_factory=list)
    consistency_window: str = "7D"
    consistency_threshold: float = 0.8
    long_gap_steps: int = 144
    constant_min_non_null: int = 1000   # guard: don't call a short file constant
    resample_grid: str | None = None      # e.g. "15min"; None keeps the raw grid
    resample_with_stats: bool = False     # within-bin std/min/max/range
    drop_columns: tuple[str, ...] = ()    # substring patterns removed at load

    @classmethod
    def from_json(cls, path: str) -> "QCConfig":
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        raw["bounds"] = {k: tuple(v) for k, v in raw.get("bounds", {}).items()}
        raw["consistency_pairs"] = [tuple(p) for p in raw.get("consistency_pairs", [])]
        for k in ("sentinels", "power_columns", "flatline_exempt",
                  "drop_columns", "sentinel_magnitude_columns",
                  "spike_exempt", "circular_columns"):
            if k in raw:
                raw[k] = tuple(raw[k])
        return cls(**raw)


def _validate(df: pd.DataFrame, cfg: QCConfig) -> pd.DatetimeIndex:
    if cfg.time_column not in df.columns:
        raise ValueError(f"time column {cfg.time_column!r} not in frame")
    idx = pd.to_datetime(df[cfg.time_column])
    if idx.isna().any():
        raise ValueError(f"{int(idx.isna().sum())} unparseable timestamps")
    idx = pd.DatetimeIndex(idx)
    idx = (idx.tz_localize(cfg.source_timezone).tz_convert("UTC")
           if idx.tz is None else idx.tz_convert("UTC"))
    if cfg.power_columns and (cfg.latitude is None or cfg.longitude is None):
        raise ValueError("night imputation needs latitude and longitude")
    return idx


def run_qc(df: pd.DataFrame, cfg: QCConfig):
    """Return (data, flags, report). `data` differs from the input only in
    night-imputed cells; every other finding is recorded in `flags`."""
    idx = _validate(df, cfg)
    data = df.drop(columns=[cfg.time_column])
    if cfg.drop_columns:
        drop = [c for c in data.columns
                if any(p in c for p in cfg.drop_columns)]
        data = data.drop(columns=drop)
    # Columns that are not numeric cannot be QC'd as measurements. Hill of
    # Towie's tblGrid carries TimestampStation, a second datetime axis; other
    # families carry text status fields. Drop them by behaviour rather than by
    # name and record what went, so nothing disappears silently.
    non_numeric = []
    for c in data.columns:
        if pd.api.types.is_numeric_dtype(data[c]):
            continue
        n_non_null = int(data[c].notna().sum())
        coerced = pd.to_numeric(data[c], errors="coerce")
        if n_non_null and coerced.notna().sum() / n_non_null >= 0.5:
            data[c] = coerced
        else:
            non_numeric.append(c)
    if non_numeric:
        data = data.drop(columns=non_numeric)
    data = data.astype(float)
    fl = checks.empty_flags(data)
    report: dict[str, Any] = {
        "dropped_columns": drop if cfg.drop_columns else [],
        "non_numeric_columns_dropped": non_numeric,
        "n_rows": int(len(data)),
        "n_columns": int(data.shape[1]),
        "utc_span": [str(idx.min()), str(idx.max())],
        "source_timezone": cfg.source_timezone,
    }

    fl = checks.flag_duplicate_timestamps(idx, data, fl)
    report["n_duplicate_timestamps"] = int(idx.duplicated().sum())
    report["monotonic_increasing"] = bool(idx.is_monotonic_increasing)

    fl, const = checks.flag_constant_columns(
        data, fl, min_non_null=cfg.constant_min_non_null)
    report["constant_columns"] = const

    fl = checks.flag_sentinels(data, fl, cfg.sentinels,
                               cfg.sentinel_magnitude_columns)
    fl = checks.flag_missing(data, fl)
    fl = checks.flag_range(data, fl, cfg.bounds)
    fl = checks.flag_known_faults(data, fl, cfg.known_faults, index=idx,
                                  tz=cfg.source_timezone)

    if cfg.consistency_pairs:
        fl, cons = checks.interchannel_consistency(
            data, fl, cfg.consistency_pairs, cfg.consistency_window,
            cfg.consistency_threshold, index=idx)
        report["consistency"] = cons

    report["cadence"] = cadence_report(idx, data)

    if cfg.resample_grid:
        # Screen first: a sentinel averaged into a bin is invisible afterwards.
        screened = screen_to_nan(data, fl)
        data, fl, counts, stats = resample_grid(
            screened, fl, idx, cfg.resample_grid,
            with_stats=cfg.resample_with_stats)
        idx = pd.DatetimeIndex(data.index)
        report["resample"] = {
            "grid": cfg.resample_grid,
            "n_bins": int(len(data)),
            "mean_samples_per_bin": float(
                counts.to_numpy()[counts.to_numpy() > 0].mean()),
            "frac_bins_single_sample": float(
                (counts.to_numpy() == 1).sum() / max(counts.size, 1)),
            "frac_bins_empty": float(
                (counts.to_numpy() == 0).sum() / max(counts.size, 1)),
            "n_stat_columns": 0 if stats is None else int(stats.shape[1]),
        }
        report["resample_counts"] = counts
        report["resample_stats"] = stats

    night, thr = None, cfg.night_threshold_deg
    if cfg.latitude is not None and cfg.longitude is not None:
        elev = solar_position(idx, cfg.latitude, cfg.longitude)["elevation"].to_numpy()
        if thr is None:
            pats = list(cfg.power_columns)
            ref = [c for c in data.columns
                   if c not in const and (not pats or any(p in c for p in pats))]
            if not ref:
                raise ValueError(
                    "cannot estimate the night threshold: every candidate column "
                    "is constant. Set night_threshold_deg explicitly.")
            present = data[ref].notna().any(axis=1)
            thr = estimate_night_threshold(elev, present.to_numpy())
            report["night_threshold_reference_columns"] = ref
        night = elev <= thr
        report["night_threshold_deg"] = float(thr)
        report["night_threshold_source"] = (
            "estimated from data" if cfg.night_threshold_deg is None else "configured")
        report["night_fraction"] = float(night.mean())

    fl, gaps = checks.gap_taxonomy(data, fl, cfg.step_seconds, index=idx,
                                   night=night, long_steps=cfg.long_gap_steps)
    report["gaps"] = gaps

    if cfg.power_columns:
        data, fl = checks.impute_night_zero(
            data, fl, cfg.power_columns, cfg.latitude, cfg.longitude,
            thr if thr is not None else -1.0, index=idx)

    spike_exempt = tuple(cfg.spike_exempt) + tuple(cfg.circular_columns)
    fl = checks.flag_spikes(data, fl, cfg.spike_k, exempt=spike_exempt,
                            min_iqr_frac=cfg.spike_min_iqr_frac)
    report['spike_exempt_columns'] = [
        c for c in data.columns if any(e in c for e in spike_exempt)]
    imputed = (fl.to_numpy() & int(F.NIGHT_IMPUTED)) != 0
    # Circular columns are exempt from SPIKE but NOT from FLATLINE. Circularity
    # invalidates differencing (359 -> 1 is not a 358-degree slew) but equality
    # is perfectly well defined on a circle, and a yaw encoder stuck at one
    # bearing for hours is exactly what the flatline test exists to catch.
    fl = checks.flag_flatline(data, fl, cfg.flatline_min_run, cfg.flatline_exempt,
                              skip=imputed)

    counts = {}
    for bit, name in F.NAMES.items():
        counts[name] = int(((fl.to_numpy() & int(bit)) != 0).sum())
    report["flag_counts"] = counts

    # Per-column breakdown. A total is uninterpretable on its own: 210,752
    # MISSING cells at Hill of Towie 2016 is four dead columns, not a data
    # problem spread across the record.
    per_col = {}
    for c in fl.columns:
        a = fl[c].to_numpy()
        hits = {n: int(((a & int(b)) != 0).sum())
                for b, n in F.NAMES.items() if ((a & int(b)) != 0).any()}
        per_col[c] = {"usable_frac": float(F.usable_as_target(a).mean()),
                      "flags": hits}
    report["per_column"] = per_col

    # Columns that are entirely dead - all-null or constant - say nothing about
    # the quality of the live ones, so report the headline both ways.
    dead = [c for c, v in per_col.items()
            if v["usable_frac"] == 0.0
            or "CONSTANT_COLUMN" in v["flags"]]
    report["dead_columns"] = dead
    live = [c for c in fl.columns if c not in dead]
    report["usable_as_target_fraction"] = float(
        F.usable_as_target(fl.to_numpy()).mean())
    report["usable_as_target_fraction_live_columns"] = (
        float(F.usable_as_target(fl[live].to_numpy()).mean()) if live else 0.0)
    report["n_live_columns"] = len(live)

    data.index = idx
    fl.index = idx
    extra = {k: report.pop(k) for k in ("resample_counts", "resample_stats")
             if k in report}
    report["extra_frames"] = sorted(extra)
    return data, fl, report, extra
