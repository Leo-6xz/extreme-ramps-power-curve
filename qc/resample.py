"""Resampling onto a common grid (STEP 3, PART IV).

Why this exists: the HKUST power stream is not 5-minute data. Its native
cadence is ~6 minutes, snapped onto a 5-minute grid by the source merge stage
without resampling, so each channel occupies whichever slots its readings
happened to fall in and ~28% of cells are empty by construction rather than by
failure. Three independent measurements agree on that reading - the gap
distribution is 78% one-step and 20% two-step where independent loss would be
geometric, the mean cadence is 6.24 min, and there are 2.53 samples per
15-minute bin against 2.5 predicted.

The honest treatment is to resample onto a grid coarser than the true cadence,
not to interpolate onto the fine grid. At 15 minutes per-channel presence is
0.974 and all-31-channel presence is 0.870, against 0.754 and 0.0007 raw.

Two things this module does that a bare `.resample().mean()` does not:

- carries a per-bin sample COUNT, because a bin holding one raw sample and a
  bin holding three have noise floors differing by ~70%, and near a ramp
  threshold that changes detection rates. The count is a feature and an
  observation weight, not diagnostics.
- computes within-bin statistics for streams fine enough to support them. The
  microclimate is genuine 1-minute data (cadence 1.002, 99.8% of gaps exactly
  one minute), so a 15-minute bin holds 15 samples and its standard deviation
  and range are real signals - sub-panel temperature variability indicates
  convective mixing, irradiance variability indicates cloud transitions. Both
  are ramp drivers that do not exist as columns until computed here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import flags as F

# Aggregating a flag over a bin: these mean "something is wrong with the
# samples behind this bin" and must survive to the coarse grid. MISSING is
# recomputed from the count instead, and NIGHT_IMPUTED is applied after
# resampling, so neither is propagated.
PROPAGATE = (F.SENTINEL | F.OUT_OF_RANGE | F.KNOWN_FAULT | F.INCONSISTENT
             | F.CONSTANT_COLUMN | F.DUPLICATE_TIME)


def screen_to_nan(data: pd.DataFrame, fl: pd.DataFrame,
                  bits=F.SENTINEL | F.OUT_OF_RANGE) -> pd.DataFrame:
    """Set flagged cells to NaN BEFORE aggregation.

    Averaging a -999.99 into a 15-sample bin shifts it by about 67 degrees.
    The bin then looks catastrophically cold while remaining inside any
    plausible physical bound, so no downstream range check can catch it. The
    flags are untouched; only the values used for aggregation change.
    """
    out = data.copy()
    bad = (fl.to_numpy() & int(bits)) != 0
    out[bad] = np.nan
    return out


def resample_grid(data: pd.DataFrame, fl: pd.DataFrame, index: pd.DatetimeIndex,
                  grid: str, with_stats: bool = False,
                  stats_min_count: int = 5):
    """Bin `data` onto `grid`, returning (values, flags, counts, stats).

    values  bin means over the raw samples present in each bin
    counts  raw samples behind each bin, one column per input column
    flags   PROPAGATE bits OR-ed over the bin, plus MISSING where count == 0
    stats   optional within-bin std / min / max / range, only for columns whose
            median bin count reaches `stats_min_count`

    Bins with no data anywhere are dropped, so night bins created by the
    resample do not enter the denominator of any later statistic.
    """
    d = data.set_axis(pd.DatetimeIndex(index))
    f = fl.set_axis(pd.DatetimeIndex(index))

    r = d.resample(grid)
    values = r.mean()
    counts = r.count()

    keep = counts.sum(axis=1) > 0
    values, counts = values[keep], counts[keep]

    agg = (f.astype(np.int64).resample(grid)
           .max().reindex(values.index).fillna(0).astype(np.uint16))
    out_flags = pd.DataFrame(
        (agg.to_numpy() & int(PROPAGATE)).astype(np.uint16),
        index=values.index, columns=values.columns)
    out_flags = pd.DataFrame(
        out_flags.to_numpy() | ((counts.to_numpy() == 0).astype(np.uint16)
                                * np.uint16(F.MISSING)),
        index=values.index, columns=values.columns).astype(np.uint16)

    stats = None
    if with_stats:
        eligible = [c for c in values.columns
                    if counts[c][counts[c] > 0].median() >= stats_min_count]
        if eligible:
            sub = d[eligible].resample(grid)
            lo, hi = sub.min()[keep], sub.max()[keep]
            stats = pd.concat(
                {"std": sub.std()[keep], "min": lo, "max": hi, "range": hi - lo},
                axis=1)
            stats.columns = [f"{c}__{s}" for s, c in stats.columns]

    counts.columns = [f"{c}__n" for c in counts.columns]
    return values, out_flags, counts, stats


def cadence_report(index: pd.DatetimeIndex, data: pd.DataFrame) -> dict:
    """Measure each column's native cadence from its own present samples.

    Reported per column so an aliasing artifact is visible rather than assumed:
    a stream whose modal gap equals the index step is genuinely sampled at that
    step, while one whose modal gap is a small multiple has been snapped onto a
    finer grid than it was recorded on.
    """
    idx = pd.DatetimeIndex(index)
    out = {}
    for c in data.columns:
        t = idx[data[c].notna().to_numpy()]
        if len(t) < 3:
            out[c] = {"n_present": int(len(t))}
            continue
        g = pd.Series(np.diff(t).astype("timedelta64[s]").astype(float) / 60.0)
        g = g[g < 60]
        if g.empty:
            out[c] = {"n_present": int(len(t))}
            continue
        vc = g.value_counts(normalize=True)
        out[c] = {
            "n_present": int(len(t)),
            "mean_gap_min": round(float(g.mean()), 3),
            "modal_gap_min": float(vc.index[0]),
            "modal_gap_frac": round(float(vc.iloc[0]), 4),
        }
    return out
