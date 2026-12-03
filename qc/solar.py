"""Solar position (NOAA algorithm), vectorised over a UTC DatetimeIndex.

Implemented here rather than taken from pvlib so the QC layer has no optional
dependency and so the algorithm used for night imputation is auditable in one
place. Accuracy is around 0.01 degrees for the years of interest, far tighter
than needed to decide whether the sun is above the horizon.

No atmospheric refraction correction is applied. Refraction raises the apparent
disc by roughly 0.57 deg at the horizon, so `elevation <= 0` marks true
geometric sunset. `is_night` therefore takes an explicit threshold, and the
pipeline default of -1.0 deg is below the refraction bound: it will not call a
sample "night" while the sun is still visibly up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _julian_century(times: pd.DatetimeIndex) -> np.ndarray:
    if times.tz is None:
        raise ValueError("solar position requires tz-aware UTC timestamps")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    days = (times - epoch).total_seconds().to_numpy() / 86400.0
    jd = days + 2440587.5
    return (jd - 2451545.0) / 36525.0


def solar_position(times: pd.DatetimeIndex, lat: float, lon: float) -> pd.DataFrame:
    """Return apparent solar elevation and azimuth in degrees.

    lat is positive north, lon positive east.
    """
    jc = _julian_century(times)
    rad, deg = np.radians, np.degrees

    l0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)

    ctr = (np.sin(rad(m)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
           + np.sin(rad(2 * m)) * (0.019993 - 0.000101 * jc)
           + np.sin(rad(3 * m)) * 0.000289)
    true_long = l0 + ctr
    app_long = true_long - 0.00569 - 0.00478 * np.sin(rad(125.04 - 1934.136 * jc))

    mean_obliq = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    obliq = mean_obliq + 0.00256 * np.cos(rad(125.04 - 1934.136 * jc))

    decl = deg(np.arcsin(np.sin(rad(obliq)) * np.sin(rad(app_long))))

    vary = np.tan(rad(obliq / 2.0)) ** 2
    eq_time = 4.0 * deg(
        vary * np.sin(2 * rad(l0))
        - 2 * ecc * np.sin(rad(m))
        + 4 * ecc * vary * np.sin(rad(m)) * np.cos(2 * rad(l0))
        - 0.5 * vary * vary * np.sin(4 * rad(l0))
        - 1.25 * ecc * ecc * np.sin(2 * rad(m))
    )

    minutes = (times.hour * 60 + times.minute + times.second / 60.0).to_numpy(dtype=float)
    true_solar_time = (minutes + eq_time + 4.0 * lon) % 1440.0
    hour_angle = np.where(true_solar_time / 4.0 < 0,
                          true_solar_time / 4.0 + 180.0,
                          true_solar_time / 4.0 - 180.0)

    cos_zen = (np.sin(rad(lat)) * np.sin(rad(decl))
               + np.cos(rad(lat)) * np.cos(rad(decl)) * np.cos(rad(hour_angle)))
    cos_zen = np.clip(cos_zen, -1.0, 1.0)
    zenith = deg(np.arccos(cos_zen))
    elevation = 90.0 - zenith

    sin_az = -np.sin(rad(hour_angle)) * np.cos(rad(decl))
    cos_az = (np.sin(rad(decl)) - np.sin(rad(lat)) * cos_zen) / np.cos(rad(lat))
    azimuth = (deg(np.arctan2(sin_az, cos_az)) + 180.0) % 360.0

    return pd.DataFrame({"elevation": elevation, "declination": decl,
                         "azimuth": azimuth}, index=times)


def is_night(times: pd.DatetimeIndex, lat: float, lon: float,
             threshold_deg: float = -1.0) -> np.ndarray:
    """True where the sun is below `threshold_deg` elevation.

    The default is below the geometric horizon, so a sample is only called
    night when the sun is unambiguously down even allowing for refraction.
    """
    return solar_position(times, lat, lon)["elevation"].to_numpy() <= threshold_deg


def estimate_night_threshold(elevation: np.ndarray, present: np.ndarray,
                             q: float = 0.5, lo: float = -8.0,
                             hi: float = 5.0) -> float:
    """Estimate the solar elevation below which a logger stops reporting.

    The cutoff is a property of the hardware, not of geometry: SolarEdge
    optimizers stop reporting when the inverter shuts down, and that happens at
    some site-specific irradiance, not exactly at the geometric horizon. If the
    assumed threshold sits below the true one, the band between them is read as
    missing DAYLIGHT data at every dawn and dusk, which both inflates the gap
    statistics and lets unrelated outages bridge into one another.

    Returns the q-th percentile of elevation over samples that are present,
    clipped to [lo, hi]. Using a low percentile rather than the minimum keeps a
    single stray reading from setting the threshold.
    """
    present = np.asarray(present, dtype=bool)
    if not present.any():
        return lo
    return float(np.clip(np.percentile(np.asarray(elevation)[present], q), lo, hi))
