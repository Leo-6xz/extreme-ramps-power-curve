"""Physical feature construction for wind (STEP 5, PART VI).

Every constant here is documented, not assumed. Turbine specification comes
from `Hill_of_Towie_turbine_metadata.csv`: Siemens SWT-2.3-VS-82, 2,300 kW
rated, 59 m hub height, 82 m rotor diameter, all 21 machines identical,
commercial operation 2012-05-12. The measured p99 of `wtc_ActPower_mean` is
2,299 kW against that 2,300 kW nameplate.

Two things the SCADA does NOT provide, and how they are handled:

- **Barometric pressure.** `tblSCTurPress` contains only machine hydraulics.
  Pressure comes from NASA POWER `PS` in the perfect-prognosis configuration
  and from the barometric formula at the 185.45 m MERRA-2 grid elevation in
  the operational one. Over a year pressure varies ~±3.5% against
  temperature's ~±5%, so the measured quantity dominates the density estimate
  either way, and the gap between configurations is reportable.

- **Wind direction at the turbine.** No direction channel exists in
  `tblSCTurbine`. Yaw misalignment therefore uses nacelle position against
  NASA POWER `WD10M`, which is a 10 m reanalysis direction — a much weaker
  measurement than the rest of this module and labelled as such.

The power coefficient is computed but Betz is used ONLY as an upper bound
check, never as a prediction. A farm-level Cp above 16/27 indicates an error
in density, swept area or the wind channel, not a physical impossibility
being observed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ------------------------------------------------------------- constants ---
RATED_POWER_KW = 2300.0
HUB_HEIGHT_M = 59.0
ROTOR_DIAMETER_M = 82.0
ROTOR_RADIUS_M = ROTOR_DIAMETER_M / 2.0
SWEPT_AREA_M2 = np.pi * ROTOR_RADIUS_M ** 2          # 5281.02 m^2
N_TURBINES = 21
FARM_RATED_KW = RATED_POWER_KW * N_TURBINES          # 48,300 kW

SITE_ELEVATION_M = 185.45        # MERRA-2 grid elevation at 57.4992N, 3.0867W
R_DRY = 287.058                  # J/(kg K)
R_VAPOUR = 461.495               # J/(kg K)
RHO_STANDARD = 1.225             # kg/m^3, IEC 61400-12 reference
BETZ_LIMIT = 16.0 / 27.0         # 0.5926 — an upper bound, never a prediction

P0_PA = 101325.0
LAPSE_K_PER_M = 0.0065
G0 = 9.80665
M_AIR = 0.0289644

# Pitch saturates at exactly 97 deg when feathered; this is a discrete parked
# state marker, not a continuous angle.
PITCH_FEATHERED_DEG = 97.0


def barometric_pressure(temp_c, elevation_m: float = SITE_ELEVATION_M):
    """Station pressure from the barometric formula, sea-level referenced.

    Used only where measured pressure is unavailable. The temperature
    dependence is retained because it is the term that actually varies here;
    at 185 m the altitude correction is a near-constant −2.2 kPa.
    """
    t0 = np.asarray(temp_c, dtype=float) + 273.15 + LAPSE_K_PER_M * elevation_m
    return P0_PA * (1.0 - LAPSE_K_PER_M * elevation_m / t0) ** (
        G0 * M_AIR / (8.31446 * LAPSE_K_PER_M))


def saturation_vapour_pressure(temp_c):
    """Magnus formula, Pa. Valid roughly −40 to +50 C."""
    t = np.asarray(temp_c, dtype=float)
    return 610.94 * np.exp(17.625 * t / (t + 243.04))


def air_density(temp_c, pressure_pa=None, relative_humidity_pct=None,
                elevation_m: float = SITE_ELEVATION_M):
    """Moist-air density in kg/m^3.

    Humidity is optional and its effect is small — saturated air at 20 C is
    about 1% less dense than dry air — but `wtc_TwrHumid_mean` exists at this
    site, so it costs nothing to use it and removes a systematic bias in warm
    weather.
    """
    t = np.asarray(temp_c, dtype=float)
    tk = t + 273.15
    p = (barometric_pressure(t, elevation_m) if pressure_pa is None
         else np.asarray(pressure_pa, dtype=float))
    if relative_humidity_pct is None:
        return p / (R_DRY * tk)
    rh = np.clip(np.asarray(relative_humidity_pct, dtype=float), 0.0, 100.0)
    pv = rh / 100.0 * saturation_vapour_pressure(t)
    pd_ = p - pv
    return pd_ / (R_DRY * tk) + pv / (R_VAPOUR * tk)


def density_normalised_wind(wind_ms, rho):
    """IEC 61400-12 density normalisation: v_n = v * (rho / 1.225)^(1/3).

    This is the single most useful physical transform for cross-site work.
    It maps wind speed onto the speed that would produce the same available
    power at standard density, so a power curve fitted in v_n transfers
    between sites at different altitude and climate — which is exactly what
    hypothesis H5 claims.
    """
    return np.asarray(wind_ms, dtype=float) * (
        np.asarray(rho, dtype=float) / RHO_STANDARD) ** (1.0 / 3.0)


def available_power_kw(wind_ms, rho, area_m2: float = SWEPT_AREA_M2,
                       turbulence_intensity=None):
    """P_avail = 0.5 * rho * A * E[v^3], in kW. The denominator of Cp.

    The wind term is the MEAN OF THE CUBE, not the cube of the mean. Over a
    10-minute averaging interval those differ by Jensen's inequality:

        E[v^3] = v_bar^3 * (1 + 3 * TI^2)   to second order

    At Hill of Towie's measured TI of 0.178 that is a factor of 1.095, so
    using v_bar^3 understates available power by ~10% and inflates every Cp by
    the same amount — enough to push the upper tail past the Betz limit. Pass
    `turbulence_intensity` to apply the correction; it is available directly
    from the `_stddev` companion channels.

    NACELLE ANEMOMETRY CAVEAT. `wtc_AcWindSp_mean` is measured on the nacelle,
    behind the rotor, in decelerated flow. It under-reads the free stream, so
    Cp computed from it is biased high even after the turbulence correction.
    Removing that bias needs a nacelle transfer function fitted against a met
    mast, and no mast exists at this site. Treat Cp as a diagnostic and a
    physics-loss term, not as a calibrated quantity.
    """
    v = np.asarray(wind_ms, dtype=float)
    cube = v ** 3
    if turbulence_intensity is not None:
        ti = np.asarray(turbulence_intensity, dtype=float)
        cube = cube * (1.0 + 3.0 * np.where(np.isfinite(ti), ti, 0.0) ** 2)
    return 0.5 * np.asarray(rho, dtype=float) * area_m2 * cube / 1000.0


def power_coefficient(power_kw, wind_ms, rho, area_m2: float = SWEPT_AREA_M2,
                      min_wind_ms: float = 3.0, turbulence_intensity=None):
    """Cp = P / (0.5 rho A v^3), NaN below `min_wind_ms`.

    The cube in the denominator makes Cp explode as v goes to zero, so it is
    undefined below cut-in rather than misleadingly large. Values above the
    Betz limit are returned as computed — flagging them is the caller's job,
    and they diagnose an error in density, area or wind channel.
    """
    v = np.asarray(wind_ms, dtype=float)
    avail = available_power_kw(v, rho, area_m2, turbulence_intensity)
    with np.errstate(divide="ignore", invalid="ignore"):
        cp = np.asarray(power_kw, dtype=float) / np.where(avail > 0, avail, np.nan)
    return np.where(v >= min_wind_ms, cp, np.nan)


def tip_speed_ratio(rotor_rpm, wind_ms, radius_m: float = ROTOR_RADIUS_M):
    """lambda = omega R / v, using ROTOR speed.

    Use `wtc_MainSRpm_mean` (main shaft), not `wtc_GenRpm_mean`: the generator
    runs through a gearbox whose ratio is not documented for this machine, so
    generator rpm would need an UNVERIFIED constant to become rotor speed.
    """
    omega = 2.0 * np.pi * np.asarray(rotor_rpm, dtype=float) / 60.0
    v = np.asarray(wind_ms, dtype=float)
    safe = np.where(v > 0, v, np.nan)      # divide first, then select
    return np.where(v > 0, omega * radius_m / safe, np.nan)


def shear_extrapolate(wind_ms, z_from: float, z_to: float, alpha: float = 0.14):
    """Power-law shear: v(z2) = v(z1) * (z2/z1)^alpha.

    Needed because NASA POWER supplies `WS10M` at 10 m while the hub is at
    59 m — a factor of (5.9)^alpha, about 1.27 at alpha = 0.14. The default is
    the open-terrain conventional value; prefer `estimate_shear_exponent` on
    training data, since Hill of Towie is upland forest edge and 0.14 is
    unlikely to be right.
    """
    return np.asarray(wind_ms, dtype=float) * (z_to / z_from) ** alpha


def estimate_shear_exponent(v_hub, v_ref, z_hub: float = HUB_HEIGHT_M,
                            z_ref: float = 10.0, min_ms: float = 4.0):
    """Fit alpha from paired hub and reference wind speeds.

    alpha = ln(v_hub / v_ref) / ln(z_hub / z_ref), taken as a median over
    samples above `min_ms` so that near-calm ratios do not dominate. Must be
    fitted on the TRAINING split only.
    """
    a = np.asarray(v_hub, dtype=float)
    b = np.asarray(v_ref, dtype=float)
    m = np.isfinite(a) & np.isfinite(b) & (a > min_ms) & (b > min_ms)
    if m.sum() < 100:
        return np.nan
    return float(np.median(np.log(a[m] / b[m]) / np.log(z_hub / z_ref)))


def turbulence_intensity(wind_std, wind_mean, min_ms: float = 3.0):
    """TI = sigma_v / v_bar, undefined below `min_ms`.

    Available directly at this site because every SCADA channel carries a
    `_stddev` companion: `wtc_PrWindSp_stddev` over `wtc_AcWindSp_mean` is a
    within-interval turbulence measure, not a reconstruction.
    """
    v = np.asarray(wind_mean, dtype=float)
    safe = np.where(v > 0, v, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v >= min_ms,
                        np.asarray(wind_std, dtype=float) / safe, np.nan)


def yaw_misalignment(nacelle_deg, wind_direction_deg):
    """Signed angle between nacelle heading and wind, wrapped to (−180, 180].

    Both inputs are circular, so a plain difference is wrong at the wrap: a
    nacelle at 355 deg in a 5 deg wind is misaligned by +10, not −350.

    WEAK MEASUREMENT. No wind-direction channel exists in the SCADA, so the
    reference is NASA POWER `WD10M` — a 10 m reanalysis direction, hourly,
    from a grid cell. Treat the result as a coarse indicator, not a measured
    misalignment, and say so in the manuscript.
    """
    d = (np.asarray(wind_direction_deg, dtype=float)
         - np.asarray(nacelle_deg, dtype=float))
    return (d + 180.0) % 360.0 - 180.0


def operating_regime(power_kw, wind_ms, pitch_deg=None,
                     rated_kw: float = RATED_POWER_KW,
                     cut_in_ms: float = 3.5, cut_out_ms: float = 25.0,
                     rated_frac: float = 0.98):
    """Classify the turbine's operating regime.

    Returns one of: below_cut_in, partial_load, rated, cut_out, parked,
    unknown. The regimes have genuinely different physics — Cp is roughly
    constant in partial load and falls sharply once pitch regulation begins at
    rated — so a model given the regime is being told something a power curve
    alone does not convey.

    `parked` is detected from the 97 deg feathered pitch marker where pitch is
    supplied, which separates a stopped machine from a becalmed one.
    """
    p = np.asarray(power_kw, dtype=float)
    v = np.asarray(wind_ms, dtype=float)
    out = np.full(p.shape, "unknown", dtype=object)

    feathered = (np.isclose(np.asarray(pitch_deg, dtype=float),
                            PITCH_FEATHERED_DEG, atol=1.0)
                 if pitch_deg is not None else np.zeros(p.shape, bool))

    known = np.isfinite(p) & np.isfinite(v)
    out[known & (v < cut_in_ms)] = "below_cut_in"
    out[known & (v >= cut_in_ms) & (v <= cut_out_ms)] = "partial_load"
    out[known & (p >= rated_frac * rated_kw)] = "rated"
    out[known & (v > cut_out_ms)] = "cut_out"
    out[known & feathered & (p < 0.01 * rated_kw)] = "parked"
    return pd.Series(out)


def aeroup_indicator(index: pd.DatetimeIndex, turbine: str,
                     install_dates: pd.DataFrame, tz: str = "UTC"):
    """Per-turbine blade-upgrade state: 0 before, 1 after, NaN during works.

    All 21 turbines received AeroUp blade upgrades between 2021-09-23 (T13)
    and 2023-05-26 (T15), so the power curve is not the same either side. This
    is a distribution shift inside the training data, and eight turbines have
    works windows spanning 8–10 months during which the machine state is
    ambiguous — those return NaN and must be excluded, not assigned.

    `install_dates` is `Hill_of_Towie_AeroUp_install_dates.csv` with columns
    Turbine, First date of AeroUp works, Last date of AeroUp works.
    """
    row = install_dates.loc[install_dates["Turbine"] == turbine]
    if row.empty:
        raise KeyError(f"no AeroUp dates for {turbine}")
    first = pd.Timestamp(row.iloc[0]["First date of AeroUp works"], tz=tz)
    last = pd.Timestamp(row.iloc[0]["Last date of AeroUp works"], tz=tz)
    idx = pd.DatetimeIndex(index)
    out = np.full(len(idx), np.nan)
    out[idx < first] = 0.0
    out[idx > last] = 1.0
    return pd.Series(out, index=idx, name="post_aeroup")


def build_wind_features(df: pd.DataFrame, *, power_col: str, wind_col: str,
                        temp_col: str, wind_std_col: str | None = None,
                        rotor_rpm_col: str | None = None,
                        pitch_col: str | None = None,
                        nacelle_col: str | None = None,
                        humidity_col: str | None = None,
                        pressure_col: str | None = None,
                        wind_dir_col: str | None = None,
                        prefix: str = "") -> pd.DataFrame:
    """Assemble the physical features that are available from what is passed.

    Only features whose inputs are present are produced; nothing is imputed to
    fill a gap. Returns a frame indexed like `df`.
    """
    f = pd.DataFrame(index=df.index)
    rho = air_density(
        df[temp_col],
        pressure_pa=df[pressure_col] if pressure_col else None,
        relative_humidity_pct=df[humidity_col] if humidity_col else None)
    v = df[wind_col].to_numpy(dtype=float)

    ti = (turbulence_intensity(df[wind_std_col], df[wind_col])
          if wind_std_col else None)

    f[prefix + "air_density"] = rho
    f[prefix + "wind_density_norm"] = density_normalised_wind(v, rho)
    f[prefix + "power_available_kw"] = available_power_kw(v, rho,
                                                          turbulence_intensity=ti)
    f[prefix + "power_available_kw_nocorr"] = available_power_kw(v, rho)
    f[prefix + "cp"] = power_coefficient(df[power_col].to_numpy(float), v, rho,
                                         turbulence_intensity=ti)
    f[prefix + "cp_nocorr"] = power_coefficient(df[power_col].to_numpy(float),
                                                v, rho)
    f[prefix + "cp_above_betz"] = f[prefix + "cp"] > BETZ_LIMIT
    f[prefix + "power_norm"] = df[power_col].to_numpy(float) / RATED_POWER_KW

    if ti is not None:
        f[prefix + "turbulence_intensity"] = ti
    if rotor_rpm_col:
        f[prefix + "tip_speed_ratio"] = tip_speed_ratio(df[rotor_rpm_col], v)
    if nacelle_col and wind_dir_col:
        f[prefix + "yaw_misalignment"] = yaw_misalignment(
            df[nacelle_col], df[wind_dir_col])
        f[prefix + "yaw_cos"] = np.cos(np.radians(f[prefix + "yaw_misalignment"]))
    f[prefix + "regime"] = operating_regime(
        df[power_col], df[wind_col],
        df[pitch_col] if pitch_col else None).to_numpy()
    return f
