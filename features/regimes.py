"""Operating-regime indicators (PART VIII support).

Hill of Towie changes behaviour partway through the record: turbines start
being commanded OFF roughly 100x more often, while partial curtailment does
not change at all, and the setpoint channel's granularity jumps from ~300 to
~2,100 distinct values at the same time. Pre- and post- are different
operating regimes.

Keeping all eleven years with an explicit indicator is preferred over
restricting to the later regime: eleven years of weather variability is worth
more than four homogeneous ones, and an indicator states the change openly
rather than hiding it by exclusion.

**These are legitimate features, not leakage.** A regime indicator is a
function of the timestamp alone, so it is known at forecast time for any
origin, historical or future. What it does NOT do is tell the model anything
about the target it could not have known — unlike, say, the ramp itself.

**Provenance matters and must be stated.** Two kinds of boundary appear here:

- DOCUMENTED, from the operator: the AeroUp blade upgrades, dated per turbine
  in `Hill_of_Towie_AeroUp_install_dates.csv`.
- INFERRED, detected from the data: the 2022 setpoint regime change. Nobody
  told us this happened; it was found by looking. That is still usable, but
  the manuscript must say the boundary was inferred rather than supplied, and
  the detection must be reproducible from `diagnostics/regime_boundary.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regime_indicator(index, boundaries, labels=None) -> pd.Series:
    """Ordinal regime label from a timestamp index and a list of boundaries.

    `boundaries` is a list of timestamps; a sample belongs to regime i when it
    falls between boundary i-1 and boundary i. With one boundary the result is
    0 before and 1 after.

    Boundaries must be timezone-aware and match the index's zone; a naive
    boundary against a tz-aware index is a silent off-by-hours error, so it is
    rejected rather than coerced.
    """
    idx = pd.DatetimeIndex(index)
    b = [pd.Timestamp(x) for x in boundaries]
    for x in b:
        if (x.tzinfo is None) != (idx.tz is None):
            raise ValueError(
                f"boundary {x} and index tz-awareness differ; pass a boundary "
                f"in the index's zone ({idx.tz}) rather than relying on "
                f"coercion")
    out = np.zeros(len(idx), dtype=int)
    for x in sorted(b):
        out += (idx >= x).astype(int)
    if labels is not None:
        if len(labels) != len(b) + 1:
            raise ValueError(f"{len(labels)} labels for {len(b) + 1} regimes")
        return pd.Series([labels[i] for i in out], index=idx, name="regime")
    return pd.Series(out, index=idx, name="regime")


def time_since_boundary(index, boundary, units: str = "D") -> pd.Series:
    """Signed time since a boundary — negative before, positive after.

    Lets a model represent a gradual transition rather than a hard switch,
    which matters when a change is phased in. Reported in days by default.
    """
    idx = pd.DatetimeIndex(index)
    b = pd.Timestamp(boundary)
    if (b.tzinfo is None) != (idx.tz is None):
        raise ValueError("boundary and index tz-awareness differ")
    delta = (idx - b).to_numpy()
    return pd.Series(delta / np.timedelta64(1, units), index=idx,
                     name=f"time_since_boundary_{units}")


def add_regime_features(df: pd.DataFrame, boundaries, labels=None,
                        include_elapsed: bool = True,
                        one_hot: bool = False, prefix: str = "") -> pd.DataFrame:
    """Attach regime features to a frame indexed by time.

    `one_hot` produces an indicator column per regime, which suits linear and
    tree models; the ordinal form suits anything that can learn a split. The
    ordinal encoding implies an ORDER, which is correct here (regimes are
    chronological) but would be wrong for unordered categories.
    """
    out = df.copy()
    r = regime_indicator(df.index, boundaries, labels)
    out[prefix + "regime"] = r.to_numpy()
    if one_hot:
        for v in sorted(pd.unique(r)):
            out[f"{prefix}regime_{v}"] = (r == v).astype(int).to_numpy()
    if include_elapsed:
        for i, b in enumerate(sorted(pd.Timestamp(x) for x in boundaries)):
            out[f"{prefix}days_since_b{i}"] = time_since_boundary(
                df.index, b).to_numpy()
    return out


def aeroup_boundaries(install_dates: pd.DataFrame, turbine: str,
                      tz: str = "UTC"):
    """Per-turbine AeroUp works window as a (start, end) boundary pair.

    DOCUMENTED, unlike the 2022 setpoint change. Samples inside the window
    belong to neither regime and should be excluded rather than labelled — see
    `features.wind.aeroup_indicator`, which returns NaN there.
    """
    row = install_dates.loc[install_dates["Turbine"] == turbine]
    if row.empty:
        raise KeyError(f"no AeroUp dates for {turbine}")
    return (pd.Timestamp(row.iloc[0]["First date of AeroUp works"], tz=tz),
            pd.Timestamp(row.iloc[0]["Last date of AeroUp works"], tz=tz))


# ---------------------------------------------------------------------------
# Meteorological regimes (STEP 7, PART VIII)
#
# Operating regimes above describe the PLANT. These describe the WEATHER, and
# they are what the extreme-weather evaluation in PART XXIII conditions on.
#
# Every threshold below is derived from a documented machine limit or a
# standard definition, not fitted. A regime boundary tuned on the data would
# make the extreme-weather split partly a function of the model's own errors.
# ---------------------------------------------------------------------------

# Siemens SWT-2.3-VS-82: cut-in 3.5, rated ~12, cut-out 25 m/s.
WIND_CUT_IN_MS = 3.5
WIND_RATED_MS = 12.0
WIND_STORM_MS = 20.0          # below cut-out but where down-ramp risk is real
WIND_CUT_OUT_MS = 25.0
# IEC 61400-1 class A reference turbulence intensity at 15 m/s.
TI_HIGH = 0.16
# Icing. `wtc_TwrHumid_mean` CANNOT be used: measured over two years, all 21
# turbines agree within 12.5 points, the median sits at 45%, the monthly cycle
# is flat with a slight SUMMER peak, and it never reaches 95%. That is tower
# INTERNAL humidity — warmed by the equipment, hence drier and aseasonal — not
# ambient RH. The name says so; the numbers confirm it.
#
# The workable alternative uses only channels we trust: at low temperature,
# accreted ice degrades the blade profile and output falls below what the
# power curve predicts for the measured wind. This is the standard SCADA
# icing signature and it reuses the empirical curve already fitted for event
# attribution.
ICING_TEMP_C = 2.0
ICING_POWER_DEFICIT = 0.25     # fraction below curve-expected output
ICING_MIN_WIND_MS = 4.0        # below this the curve is too flat to test

# Cut-out. Measured at Hill of Towie: 78 bins in two years where ANY turbine
# exceeds 25 m/s, at most 4 machines at once, and ZERO bins with a third of
# the farm over. Partly real - Moray hub-height wind rarely reaches 25 - and
# partly the nacelle anemometer under-reading in rotor wake. A wind-threshold
# cut-out regime is not viable here; use alarm code 8000 or the feathered
# pitch marker instead.
CUT_OUT_FRACTION = 0.33        # share of turbines needed, if wind is used

# Clear-sky index bands. 0.7 and 0.3 are the conventional clear / overcast
# cuts in the solar-forecasting literature.
KC_CLEAR = 0.70
KC_OVERCAST = 0.30
# Variability over the window, as the standard deviation of the clear-sky
# index — the quantity a ramp forecast actually has to anticipate.
KC_VARIABLE_STD = 0.15


def curve_position(wind_ms) -> pd.Series:
    """Where the machine sits on its power curve — the ramp-relevant axis.

    Measured over eleven years at Hill of Towie, the STORM regime (20-25 m/s)
    contains 25 extreme ramps of which exactly ONE is meteorological. High
    wind does not produce power ramps, because above rated the curve is flat:
    wind can swing wildly with no change in output. Ramps happen where dP/dv
    is steep.

    So a regime defined on wind LEVEL will always find that the extreme level
    has no ramps. This axis says how sensitive power is to wind right now:

        below_cut_in   dP/dv = 0, no output
        steep          cut-in to rated, dP/dv ~ v^2 — where ramps live
        saturated      rated to cut-out, dP/dv ~ 0
        cut_out        stopped
    """
    v = np.asarray(wind_ms, dtype=float)
    out = np.full(v.shape, "unknown", dtype=object)
    k = np.isfinite(v)
    out[k & (v < WIND_CUT_IN_MS)] = "below_cut_in"
    out[k & (v >= WIND_CUT_IN_MS) & (v < WIND_RATED_MS)] = "steep"
    out[k & (v >= WIND_RATED_MS) & (v < WIND_CUT_OUT_MS)] = "saturated"
    out[k & (v >= WIND_CUT_OUT_MS)] = "cut_out"
    return pd.Series(out)


def wind_change(wind: pd.Series, window: pd.Timedelta) -> pd.Series:
    """Signed wind change over the PRECEDING window.

    Backward-looking on purpose: this describes conditions AT the forecast
    origin and is a legitimate feature. A forward-looking version would be a
    target and must never enter model inputs.

    Reindexed on `index - window` rather than shifted by rows, for the same
    reason ramp magnitudes are: a positional shift is wrong across gaps.
    """
    idx = pd.DatetimeIndex(wind.index)
    past = wind.reindex(idx - window)
    past.index = idx
    return wind - past


def wind_dynamics_thresholds(dv: pd.Series,
                             quantiles=(0.75, 0.95)) -> dict:
    """Site-relative cuts for steady / moderate / rapid wind change.

    Percentile-based because "rapid" is a property of a site, not a universal
    number: the 95th percentile of |dv| at an exposed upland site is routine
    on a sheltered one. **Fit on the TRAINING split only** — thresholds fitted
    on the whole record leak the test period's variability into the regime
    labels, and the regimes condition the evaluation.
    """
    a = dv.abs().dropna()
    return {q: float(a.quantile(q)) for q in quantiles} if len(a) else {}


def wind_dynamics_regime(dv, thresholds: dict) -> pd.Series:
    """Classify wind change: steady, moderate, rapid, using fitted cuts."""
    a = np.abs(np.asarray(dv, dtype=float))
    qs = sorted(thresholds)
    lo, hi = thresholds[qs[0]], thresholds[qs[-1]]
    out = np.full(a.shape, "unknown", dtype=object)
    k = np.isfinite(a)
    out[k & (a < lo)] = "steady"
    out[k & (a >= lo) & (a < hi)] = "moderate"
    out[k & (a >= hi)] = "rapid"
    return pd.Series(out)


def relative_turbulence(turbulence, wind_ms, edges=None,
                        quantile: float = 0.90) -> pd.Series:
    """Flag turbulence high RELATIVE to other samples at the same wind speed.

    A flat TI threshold does not work. IEC's 0.16 is a reference AT 15 m/s,
    but TI rises steeply as wind falls, so a flat cut labels most of a record
    as turbulent — measured at Hill of Towie it put 51.7% of eleven years in
    `high_turbulence`, which is a description of the normal state, not an
    extreme.

    Binning by wind speed and taking a within-bin quantile gives a threshold
    that means the same thing at 5 m/s and 15 m/s. Bins with too few samples
    fall back to the global quantile rather than reporting on thin evidence.
    """
    ti = np.asarray(turbulence, dtype=float)
    v = np.asarray(wind_ms, dtype=float)
    if edges is None:
        edges = np.arange(0.0, 30.0, 2.0)
    out = np.zeros(ti.shape, dtype=bool)
    ok = np.isfinite(ti) & np.isfinite(v)
    if ok.sum() < 100:
        return pd.Series(out)
    global_cut = float(np.nanquantile(ti[ok], quantile))
    idx = np.digitize(v, edges) - 1
    for b in range(len(edges)):
        sel = ok & (idx == b)
        if sel.sum() >= 50:
            cut = float(np.nanquantile(ti[sel], quantile))
        else:
            cut = global_cut
        out[sel] = ti[sel] >= cut
    return pd.Series(out)


def icing_indicator(temp_c, wind_ms, power_kw, expected_power_kw,
                    temp_max_c: float = ICING_TEMP_C,
                    deficit: float = ICING_POWER_DEFICIT,
                    min_wind_ms: float = ICING_MIN_WIND_MS) -> pd.Series:
    """Icing from a power deficit at low temperature.

    Ice on the blades degrades the aerofoil, so output falls below what the
    power curve predicts for the measured wind while the wind itself is
    unremarkable. Requires BOTH conditions: a cold day with normal output is
    not icing, and a warm-weather deficit is a fault or a curtailment.

    `expected_power_kw` comes from `features.events.predict_from_curve`, so
    the curve must be fitted on the TRAINING split only.

    Below `min_wind_ms` the curve is too flat for a deficit to mean anything,
    and those samples are excluded rather than counted as clear.
    """
    t = np.asarray(temp_c, dtype=float)
    v = np.asarray(wind_ms, dtype=float)
    p = np.asarray(power_kw, dtype=float)
    e = np.asarray(expected_power_kw, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        shortfall = np.where(e > 0, 1.0 - p / e, np.nan)
    ok = np.isfinite(t) & np.isfinite(v) & np.isfinite(shortfall)
    return pd.Series(ok & (t <= temp_max_c) & (v >= min_wind_ms)
                     & (shortfall >= deficit))


def farm_cut_out(wind_wide: pd.DataFrame,
                 threshold_ms: float = WIND_CUT_OUT_MS,
                 fraction: float = CUT_OUT_FRACTION) -> pd.Series:
    """Cut-out from the FRACTION of turbines over threshold, not the median.

    A median across 21 machines hides cut-outs by construction: a storm that
    stops four turbines leaves the median untouched. Measured at Hill of Towie
    the median gave 0 cut-out bins in two years while `any turbine` gave 78.
    """
    over = (wind_wide >= threshold_ms).sum(axis=1)
    return over / max(wind_wide.shape[1], 1) >= fraction


def wind_weather_regime(wind_ms, temp_c=None, icing=None,
                        turbulence=None) -> pd.Series:
    """Classify wind conditions: calm, sub_rated, rated, storm, cut_out,
    icing, high_turbulence.

    Order matters. Icing and cut-out are checked last because they OVERRIDE:
    a machine iced at 8 m/s is in an icing regime whatever the wind says, and
    above cut-out nothing else is relevant.

    `icing` is a boolean series from `icing_indicator`, NOT a humidity
    channel: see the note on `ICING_TEMP_C` for why `wtc_TwrHumid_mean` cannot
    be used. Without it the icing regime simply never fires rather than being
    guessed at.
    """
    v = np.asarray(wind_ms, dtype=float)
    out = np.full(v.shape, "unknown", dtype=object)
    known = np.isfinite(v)
    out[known & (v < WIND_CUT_IN_MS)] = "calm"
    out[known & (v >= WIND_CUT_IN_MS) & (v < WIND_RATED_MS)] = "sub_rated"
    out[known & (v >= WIND_RATED_MS) & (v < WIND_STORM_MS)] = "rated"
    out[known & (v >= WIND_STORM_MS) & (v < WIND_CUT_OUT_MS)] = "storm"

    if turbulence is not None:
        ti = np.asarray(turbulence, dtype=float)
        out[known & np.isfinite(ti) & (ti >= TI_HIGH)
            & (v >= WIND_CUT_IN_MS) & (v < WIND_STORM_MS)] = "high_turbulence"

    if icing is not None:
        iced = np.asarray(icing, dtype=bool)
        out[known & iced] = "icing"

    out[known & (v >= WIND_CUT_OUT_MS)] = "cut_out"
    return pd.Series(out)


def pv_weather_regime(clearsky_index, kc_std=None, solar_elevation_deg=None,
                      min_elev_deg: float = 5.0) -> pd.Series:
    """Classify sky conditions: night, clear, variable, partly_cloudy,
    overcast.

    `variable` outranks the mean-based bands: a window averaging kc = 0.5
    could be steady haze or broken cloud racing across the array, and only the
    second produces ramps. That distinction is the whole point of the class.
    """
    kc = np.asarray(clearsky_index, dtype=float)
    out = np.full(kc.shape, "unknown", dtype=object)
    known = np.isfinite(kc)
    out[known & (kc >= KC_CLEAR)] = "clear"
    out[known & (kc < KC_CLEAR) & (kc >= KC_OVERCAST)] = "partly_cloudy"
    out[known & (kc < KC_OVERCAST)] = "overcast"

    if kc_std is not None:
        sd = np.asarray(kc_std, dtype=float)
        out[known & np.isfinite(sd) & (sd >= KC_VARIABLE_STD)] = "variable"

    if solar_elevation_deg is not None:
        el = np.asarray(solar_elevation_deg, dtype=float)
        out[np.isfinite(el) & (el < min_elev_deg)] = "night"
    return pd.Series(out)


def named_event_mask(index, events, tz: str = "UTC") -> pd.DataFrame:
    """Mark externally documented events — named storms, warning signals.

    `events` is a list of dicts with `name`, `start`, `end`. These come from
    outside the dataset (an operator log, a weather service), so they are
    DOCUMENTED rather than inferred, and they belong in the manifest with
    their source.

    Returns one boolean column per event plus `any_named_event`.
    """
    idx = pd.DatetimeIndex(index)
    out = pd.DataFrame(index=idx)
    for e in events:
        a = pd.Timestamp(e["start"], tz=tz) if pd.Timestamp(
            e["start"]).tzinfo is None else pd.Timestamp(e["start"])
        b = pd.Timestamp(e["end"], tz=tz) if pd.Timestamp(
            e["end"]).tzinfo is None else pd.Timestamp(e["end"])
        out[e["name"]] = (idx >= a) & (idx <= b)
    out["any_named_event"] = (out.any(axis=1) if out.shape[1]
                              else pd.Series(False, index=idx))
    return out


def regime_event_counts(regime: pd.Series, events: pd.DataFrame,
                        onset_col: str = "onset") -> pd.DataFrame:
    """How many ramp events fall in each weather regime.

    This is the number that decides whether PART XXIII's extreme-weather
    evaluation is possible: a regime containing three events cannot support a
    held-out claim about performance under it, however interesting it is.
    """
    if events.empty:
        return pd.DataFrame()
    # Nearest match with a tolerance, not exact. An exact reindex returns NaN
    # for every onset not precisely on the regime grid and silently yields an
    # empty table — which looks like "no events in any regime" rather than
    # "the indices do not align".
    onsets = pd.DatetimeIndex(events[onset_col])
    step = (pd.Series(regime.index).diff().median()
            if len(regime) > 1 else pd.Timedelta("10min"))
    r = regime.reindex(onsets, method="nearest",
                       tolerance=max(step, pd.Timedelta("1min")))
    matched = int(r.notna().sum())
    if matched == 0:
        raise ValueError(
            f"no event onset falls within {step} of the regime index "
            f"({regime.index.min()} to {regime.index.max()}); check that the "
            f"events and the regime cover the same period")
    if matched < len(onsets):
        print(f"  note: {len(onsets) - matched} of {len(onsets)} event onsets "
              f"fall outside the regime index and are excluded")
    t = (pd.DataFrame({"regime": r.to_numpy(),
                       "cause": events.get("cause", "unlabelled")})
         .value_counts().unstack(fill_value=0))
    t["total"] = t.sum(axis=1)
    return t.sort_values("total", ascending=False)
