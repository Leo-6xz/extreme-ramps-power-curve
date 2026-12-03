"""Ramp event attribution (STEP 7, PART VIII).

The ramp detector finds every large change in power. Most of the extreme ones
at Hill of Towie are not weather: R reaches -0.994 to +0.995 at a one-hour
horizon, meaning the whole 48 MW farm going from full output to nothing and
back. Weather does not do that to 21 machines spread over a hillside. Those
are trips, curtailment and storm cut-outs.

That distinction is not cosmetic. PART VIII regimes and the extreme-weather
evaluation in PART XXIII are claims about WEATHER-driven ramps. A model that
excels at anticipating curtailment would score well on an unfiltered event set
and mean nothing, and it is the first thing a power-systems reviewer would
look for.

The discriminator is the physics already built: fit an empirical power curve,
ask how much of the observed power change the wind accounts for, and treat the
residual as evidence of an operational cause.

    explained_fraction = dP_expected(wind) / dP_observed

A wind ramp has power following wind, so the fraction is near 1. A curtailment
or trip has power falling while wind holds, so it is near 0.

The power curve is empirical rather than analytic on purpose. A Cp-based curve
inherits the nacelle-anemometry bias documented in `features/wind.py`; a curve
fitted to the site's own wind-power pairs absorbs it, which is what is wanted
when the question is "is this change normal for this wind" rather than "how
efficient is this rotor". It MUST be fitted on the training split only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .wind import FARM_RATED_KW, density_normalised_wind

# Siemens SWT-2.3-VS-82. Cut-out is 25 m/s; 24 gives a margin for the
# 10-minute mean understating gusts that actually triggered the stop.
CUT_OUT_MS = 24.0
CUT_IN_MS = 3.5
PITCH_FEATHERED_DEG = 97.0

# Classification bands on the explained fraction. Deliberately wide and
# deliberately leaving a "mixed" gap: an event that is 40% explained by wind
# is genuinely ambiguous and saying so is better than forcing a label.
EXPLAINED_METEOROLOGICAL = 0.60
EXPLAINED_OPERATIONAL = 0.30

# Fraction of turbines commanded to zero for an event to be a farm shutdown
# rather than a curtailment. Measured on 2016-2017: events the explained-
# fraction rule called "operational" have a median stopped fraction of
# 0.86-0.90 and a setpoint fraction of only 0.05-0.10. They are not being
# curtailed, they are being switched off — grid disconnection, protection
# trip or maintenance. Weather ramps over the same period show a stopped
# fraction of exactly 0.000.
SHUTDOWN_STOPPED_FRAC = 0.50


def fit_power_curve(wind_ms, power_kw, edges=None, min_per_bin: int = 30):
    """Empirical power curve: median power per wind-speed bin.

    Median rather than mean so curtailed and tripped intervals — which sit far
    below the curve — do not drag it down. Bins with fewer than `min_per_bin`
    samples are dropped rather than reported on thin evidence.

    Fit on the TRAINING split only. Fitting on the full record and then using
    the curve to classify events in the test split leaks the test period's
    behaviour into the labels.
    """
    if edges is None:
        edges = np.arange(0.0, 30.5, 0.5)
    v = np.asarray(wind_ms, dtype=float)
    p = np.asarray(power_kw, dtype=float)
    m = np.isfinite(v) & np.isfinite(p)
    v, p = v[m], p[m]
    idx = np.digitize(v, edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.sum() >= min_per_bin:
            rows.append({"v_lo": edges[b], "v_hi": edges[b + 1],
                         "v_mid": 0.5 * (edges[b] + edges[b + 1]),
                         "power_kw": float(np.median(p[sel])),
                         "n": int(sel.sum())})
    return pd.DataFrame(rows)


def predict_from_curve(curve: pd.DataFrame, wind_ms):
    """Linear interpolation of the empirical curve, zero outside its support."""
    v = np.asarray(wind_ms, dtype=float)
    if curve.empty:
        return np.full(v.shape, np.nan)
    out = np.interp(v, curve["v_mid"].to_numpy(), curve["power_kw"].to_numpy(),
                    left=0.0, right=float(curve["power_kw"].iloc[-1]))
    return np.where(np.isfinite(v), out, np.nan)


def _window(series: pd.Series, t0, t1):
    if series is None:
        return None
    return series.loc[(series.index >= t0) & (series.index <= t1)]


def attribute_events(events: pd.DataFrame, power: pd.Series, wind: pd.Series,
                     curve: pd.DataFrame, rated_kw: float = FARM_RATED_KW,
                     pitch: pd.Series | None = None,
                     availability: pd.Series | None = None,
                     air_density: pd.Series | None = None,
                     stopped_frac: pd.Series | None = None) -> pd.DataFrame:
    """Attach a cause to each ramp event.

    `events` is the frame from `features.ramps.extract_events`, which must
    carry `onset` and `ramp_end`. `wind` and `power` are farm-level series;
    `pitch` is the fraction of turbines feathered, `availability` the fraction
    reporting, both optional but sharpening the labels where present.

    Labels:
      cut_out            wind reached the machine's stop threshold
      shutdown           most of the farm commanded to zero — grid loss,
                         protection trip or maintenance, NOT curtailment
      meteorological     the wind change accounts for the power change
      operational        power moved with no matching wind change and the
                         farm stayed running: partial curtailment or an
                         unexplained control action
      mixed              partially explained; genuinely ambiguous
      undefined          insufficient data in the window
    """
    if events.empty:
        return events.assign(cause=pd.Series(dtype=object))

    rows = []
    for _, e in events.iterrows():
        t0, t1 = e["onset"], e["ramp_end"]
        w = _window(wind, t0, t1)
        p = _window(power, t0, t1)
        rec = {"cause": "undefined", "stopped_frac_max": np.nan,
               "wind_start": np.nan, "wind_end": np.nan,
               "wind_max": np.nan, "dP_observed_kw": np.nan,
               "dP_expected_kw": np.nan, "explained_fraction": np.nan,
               "feathered_frac_end": np.nan, "availability_end": np.nan}

        if w is None or len(w) < 2 or p is None or len(p) < 2:
            rows.append(rec)
            continue

        v0, v1 = float(w.iloc[0]), float(w.iloc[-1])
        if air_density is not None:
            d = _window(air_density, t0, t1)
            if d is not None and len(d) >= 2:
                v0 = float(density_normalised_wind(v0, d.iloc[0]))
                v1 = float(density_normalised_wind(v1, d.iloc[-1]))
        rec.update(wind_start=v0, wind_end=v1, wind_max=float(w.max()))

        dp_obs = float(p.iloc[-1]) - float(p.iloc[0])
        dp_exp = float(predict_from_curve(curve, v1)
                       - predict_from_curve(curve, v0))
        rec.update(dP_observed_kw=dp_obs, dP_expected_kw=dp_exp)

        if pitch is not None:
            f = _window(pitch, t0, t1)
            if f is not None and len(f):
                rec["feathered_frac_end"] = float(f.iloc[-1])
        if availability is not None:
            a = _window(availability, t0, t1)
            if a is not None and len(a):
                rec["availability_end"] = float(a.iloc[-1])

        # A change too small to matter is not worth attributing.
        if abs(dp_obs) < 0.02 * rated_kw:
            rec["cause"] = "negligible"
            rows.append(rec)
            continue

        frac = dp_exp / dp_obs if dp_obs != 0 else np.nan
        rec["explained_fraction"] = frac

        stopped = np.nan
        if stopped_frac is not None:
            sf = _window(stopped_frac, t0, t1)
            if sf is not None and len(sf):
                stopped = float(sf.max())
        rec["stopped_frac_max"] = stopped

        if float(w.max()) >= CUT_OUT_MS and dp_obs < 0:
            rec["cause"] = "cut_out"
        elif (np.isfinite(stopped) and stopped >= SHUTDOWN_STOPPED_FRAC
              and dp_obs < 0):
            # Most of the farm switched off. Distinguished from curtailment
            # (a partial setpoint on a running machine) and from cut_out
            # (which the wind explains).
            rec["cause"] = "shutdown"
        elif not np.isfinite(frac):
            rec["cause"] = "undefined"
        elif frac >= EXPLAINED_METEOROLOGICAL:
            rec["cause"] = "meteorological"
        elif frac < EXPLAINED_OPERATIONAL:
            rec["cause"] = "operational"
        else:
            rec["cause"] = "mixed"
        rows.append(rec)

    return pd.concat([events.reset_index(drop=True),
                      pd.DataFrame(rows)], axis=1)


def farm_context(turbine_power: pd.DataFrame, turbine_wind: pd.DataFrame,
                 turbine_pitch: pd.DataFrame | None = None,
                 rated_turbine_kw: float = 2300.0):
    """Collapse per-turbine wide frames into the farm-level series needed.

    Wind is the MEDIAN across turbines, not the mean: a single stuck
    anemometer — and `wtc_PrWindSp` has several — would drag a mean and
    silently distort every attribution.
    """
    wind = turbine_wind.median(axis=1, skipna=True)
    power = turbine_power.sum(axis=1, skipna=True)
    reporting = turbine_power.notna().sum(axis=1)
    availability = reporting / max(int(turbine_power.shape[1]), 1)
    feathered = None
    if turbine_pitch is not None:
        near = (turbine_pitch - PITCH_FEATHERED_DEG).abs() <= 1.0
        feathered = near.sum(axis=1) / max(int(turbine_pitch.shape[1]), 1)
    return {"power": power, "wind": wind, "availability": availability,
            "feathered": feathered}


# ---------------------------------------------------------------------------
# Independent curtailment evidence
#
# The explained-fraction rule above is a single test, and its own unit test
# used an easy case: a hard 85% cut with wind held perfectly constant. Real
# curtailment is often partial and coincides with high wind, which would look
# partly explained. So the meteorological share it reports is an UPPER bound
# and the operational share a LOWER bound.
#
# Hill of Towie carries three channels that say directly whether output was
# being held back, none of which the explained-fraction rule uses. Agreement
# between two independent lines of evidence is worth far more than tightening
# either one.
# ---------------------------------------------------------------------------

def curtailment_indicators(rated_turbine_kw: float = 2300.0,
                           power_ref=None, act_power=None, raw_power=None,
                           pwr_red=None,
                           setpoint_below: float = 0.95,
                           setpoint_above: float = 0.02,
                           raw_excess_frac: float = 0.10,
                           min_output_frac: float = 0.02) -> pd.DataFrame:
    """Per-timestamp farm-level curtailment evidence from three channels.

    Each input is a WIDE per-turbine frame (rows = time, columns = turbines);
    any may be omitted and the corresponding indicator is then absent rather
    than assumed false.

      setpoint_frac   turbines whose `wtc_PowerRef_endvalue` sits BETWEEN
                      `setpoint_above` and `setpoint_below` of rated — a
                      dispatch instruction to produce less while still running
      stopped_frac    turbines whose setpoint is at or below `setpoint_above`
                      of rated, i.e. commanded off. Reported for context,
                      EXCLUDED from the verdict: a stopped machine is usually
                      the ramp's effect rather than its cause
      raw_excess_frac turbines where `wtc_RawPower_mean` exceeds
                      `wtc_ActPower_mean` by more than `raw_excess_frac` of
                      rated. ASSUMPTION-BASED: the field descriptions do not
                      say what `RawPower` is. If it is available (pre-
                      curtailment) power the indicator is sound; if it is
                      pre-filter or uncorrected power it will fire on ordinary
                      part-load operation. Treat `setpoint_frac` and
                      `pwrred_frac` as the trustworthy pair and use this one
                      only where it AGREES with them.
      pwrred_frac     turbines with `wtc_PwrRedLowSpeed` active

    `min_output_frac` suppresses the raw-excess test when the machine is
    essentially stopped: a parked turbine has raw power above actual for
    reasons that are not curtailment.

    NOTE: `wtc_RawPower_mean` is missing ~204 days on turbines 2304513 and
    2304521, ~90% of it in 2016, so `raw_excess_frac` is thin for those two in
    that year. The other two indicators are unaffected.
    """
    out = {}
    if power_ref is not None and len(power_ref):
        # Curtailment is a setpoint held BETWEEN zero and rated. A setpoint of
        # zero is a STOP, not a curtailment, and counting it as one inverts the
        # causality: during a large down-ramp machines stop, their setpoints go
        # to zero, and the indicator rises as a CONSEQUENCE of the ramp being
        # tested. Measured on the real archive, `wtc_PowerRef_endvalue` has
        # min 0 and p1 1820, and the naive test put setpoint_frac at 3x its
        # baseline during weather ramps for exactly this reason.
        below = ((power_ref < setpoint_below * rated_turbine_kw)
                 & (power_ref > setpoint_above * rated_turbine_kw))
        out["setpoint_frac"] = below.sum(axis=1) / max(power_ref.shape[1], 1)
        stopped = power_ref <= setpoint_above * rated_turbine_kw
        out["stopped_frac"] = stopped.sum(axis=1) / max(power_ref.shape[1], 1)
    if raw_power is not None and act_power is not None:
        # Align on the STATION suffix, not the full column name. After
        # pivoting, the same turbine appears as `wtc_RawPower_mean__st2304510`
        # and `wtc_ActPower_mean__st2304510`; intersecting full names gives an
        # empty set and the indicator disappears without any error.
        def _by_station(frame):
            return {c.split("__")[-1]: c for c in frame.columns}
        rmap, amap = _by_station(raw_power), _by_station(act_power)
        stations = sorted(set(rmap) & set(amap))
        if stations:
            excess = pd.DataFrame(
                {st: raw_power[rmap[st]] - act_power[amap[st]]
                 for st in stations})
            live = pd.DataFrame(
                {st: act_power[amap[st]] > min_output_frac * rated_turbine_kw
                 for st in stations})
            hit = (excess > raw_excess_frac * rated_turbine_kw) & live
            out["raw_excess_frac"] = hit.sum(axis=1) / len(stations)
        else:
            raise ValueError(
                "raw and actual power share no station keys; check the "
                "column naming before trusting the other indicators")
    if pwr_red is not None and len(pwr_red):
        # `wtc_PwrRedLowSpeed_mean` is a POWER LIMIT in kW, not a boolean.
        # Measured on the real archive: min 2063, p1 2130, median 2300,
        # max 2300, nonzero 1.000. Testing `!= 0` marks it active at every
        # timestamp the channel exists, which put the indicator at 27.9% of
        # the record and inflated the verification.
        #
        # Detect which it is rather than assuming: a limit sits near rated, a
        # flag sits at 0/1. Reduction is active when the limit falls below
        # rated, the same test the setpoint uses.
        vals = pwr_red.to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        looks_like_limit = (vals.size > 0
                            and float(np.nanmedian(vals))
                            > 0.5 * rated_turbine_kw)
        if looks_like_limit:
            active = pwr_red < setpoint_below * rated_turbine_kw
        else:
            active = pwr_red.abs() > 0
        out["pwrred_frac"] = active.sum(axis=1) / max(pwr_red.shape[1], 1)
        out.setdefault("_pwrred_mode",
                       "limit" if looks_like_limit else "flag")
    mode = out.pop("_pwrred_mode", None)
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out)
    if mode:
        df.attrs["pwrred_mode"] = mode
    # The pooled maximum uses only the documented indicators. RawPower's
    # semantics are unverified, so it is reported but not allowed to drive the
    # verdict on its own.
    # `stopped_frac` is reported for context but excluded from the verdict:
    # a stopped machine is usually the ramp's effect, not its cause.
    trusted = [c for c in ("setpoint_frac", "pwrred_frac") if c in df]
    df["any_frac"] = df[trusted].max(axis=1) if trusted else df.max(axis=1)
    return df


def verify_causes(events: pd.DataFrame, indicators: pd.DataFrame,
                  threshold: float = 0.20) -> pd.DataFrame:
    """Cross-tabulate assigned cause against independent curtailment evidence.

    For each event, the maximum curtailment fraction over its window. An event
    labelled meteorological that shows a strong signal here is a
    misclassification; one that shows none is corroborated.

    `threshold` is the fraction of turbines that must show evidence before the
    event counts as curtailed — a single machine on a setpoint is routine and
    does not explain a farm-level ramp.
    """
    if events.empty or indicators.empty:
        return pd.DataFrame()
    rows = []
    for _, e in events.iterrows():
        w = indicators.loc[(indicators.index >= e["onset"])
                           & (indicators.index <= e["ramp_end"])]
        rec = {"cause": e.get("cause", "unlabelled")}
        for c in indicators.columns:
            rec[c] = float(w[c].max()) if len(w) else np.nan
        rec["curtailed"] = bool(rec.get("any_frac", 0) >= threshold) \
            if np.isfinite(rec.get("any_frac", np.nan)) else False
        rows.append(rec)
    ev = pd.DataFrame(rows)
    agg = {"n": ("curtailed", "size"), "n_curtailed": ("curtailed", "sum")}
    # Report each indicator separately. Pooling them hides the case that
    # matters: one channel firing alone is weak evidence, three agreeing is
    # strong, and the difference is invisible in a single number.
    for c in indicators.columns:
        agg[f"med_{c}"] = (c, "median")
    tab = (ev.groupby("cause").agg(**agg)
             .assign(pct_curtailed=lambda d: (d["n_curtailed"] / d["n"] * 100
                                              ).round(1)))
    return tab.round(4)


# ---------------------------------------------------------------------------
# PV event attribution
#
# The wind decomposition does not transfer. At a solar site the largest and
# most regular ramps of every day are sunrise and sunset, and those are
# ASTRONOMICAL, not meteorological: a model that scores well on them is doing
# solar geometry, which is a solved problem and not what this study claims.
#
# So the observed change is split three ways:
#
#   diurnal        clear-sky irradiance alone accounts for it — the sun moved
#   cloud          actual irradiance departed from clear-sky — weather
#   operational    power moved while irradiance did not — fault, outage,
#                  inverter clipping or a curtailment
#
# Separating diurnal from cloud is the point. Reporting a single
# "meteorological" share at a PV site would be dominated by sunrise.
# ---------------------------------------------------------------------------

def fit_irradiance_response(poa, power, min_poa: float = 200.0):
    """Median power per unit plane-of-array irradiance, W per W/m^2.

    Median, and restricted to reasonable irradiance, so that clipped,
    shaded and faulted intervals do not drag the slope. Fit on the TRAINING
    split only.
    """
    g = np.asarray(poa, dtype=float)
    p = np.asarray(power, dtype=float)
    m = np.isfinite(g) & np.isfinite(p) & (g > min_poa) & (p > 0)
    if m.sum() < 100:
        return np.nan
    return float(np.median(p[m] / g[m]))


def attribute_pv_events(events: pd.DataFrame, power: pd.Series,
                        poa: pd.Series, clearsky_poa: pd.Series,
                        response: float, rated_w: float = 830.0,
                        diurnal_share: float = 0.70,
                        explained_min: float = 0.30) -> pd.DataFrame:
    """Attach a cause to each PV ramp event.

    `response` is W per W/m^2 from `fit_irradiance_response`. `clearsky_poa`
    is the plane-of-array irradiance a cloudless sky would deliver, which
    isolates the astronomical component.

    Labels: diurnal, cloud, operational, mixed, negligible, undefined.
    """
    if events.empty:
        return events.assign(cause=pd.Series(dtype=object))
    rows = []
    for _, e in events.iterrows():
        t0, t1 = e["onset"], e["ramp_end"]
        p = _window(power, t0, t1)
        g = _window(poa, t0, t1)
        c = _window(clearsky_poa, t0, t1)
        rec = {"cause": "undefined", "dP_observed_w": np.nan,
               "dP_expected_w": np.nan, "dP_clearsky_w": np.nan,
               "explained_fraction": np.nan, "clearsky_share": np.nan}
        if any(x is None or len(x) < 2 for x in (p, g, c)):
            rows.append(rec)
            continue

        dp_obs = float(p.iloc[-1]) - float(p.iloc[0])
        dg = float(g.iloc[-1]) - float(g.iloc[0])
        dc = float(c.iloc[-1]) - float(c.iloc[0])
        dp_exp, dp_cs = response * dg, response * dc
        rec.update(dP_observed_w=dp_obs, dP_expected_w=dp_exp,
                   dP_clearsky_w=dp_cs)

        if abs(dp_obs) < 0.02 * rated_w:
            rec["cause"] = "negligible"
            rows.append(rec)
            continue

        expl = dp_exp / dp_obs if dp_obs else np.nan
        share = dp_cs / dp_exp if dp_exp else np.nan
        rec.update(explained_fraction=expl, clearsky_share=share)

        if not np.isfinite(expl):
            rec["cause"] = "undefined"
        elif expl < explained_min:
            # irradiance did not move but power did
            rec["cause"] = "operational"
        elif np.isfinite(share) and abs(share) >= diurnal_share:
            rec["cause"] = "diurnal"
        elif expl >= EXPLAINED_METEOROLOGICAL:
            rec["cause"] = "cloud"
        else:
            rec["cause"] = "mixed"
        rows.append(rec)
    return pd.concat([events.reset_index(drop=True), pd.DataFrame(rows)],
                     axis=1)
