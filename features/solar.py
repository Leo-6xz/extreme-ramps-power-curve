"""Physical feature construction for PV (STEP 5, PART VI).

Constants come from Chen et al., Renew. Energy 268 (2026) 125805, the source
paper for this dataset: JINKO Solar modules at 415 Wp, 21.74% STC efficiency,
temperature coefficient −0.34%/°C, one optimizer per module pair. Module area
is derived as 415 / (1000 × 0.2174) = 1.909 m² and should be checked against
the datasheet, since it scales every efficiency directly.

The chain is the one PART VI specifies:

    solar geometry -> irradiance decomposition -> plane-of-array transposition
    -> cell temperature -> temperature-corrected efficiency -> DC power
    -> optimizer conversion -> AC power, with clipping and night constraints

Two deliberate choices about model selection:

- **No fitted parameters anywhere.** Erbs decomposition and Haurwitz clear-sky
  are both published closed forms with no site tuning. A fitted decomposition
  would be more accurate and much harder to defend as a physics prior, since
  the fit would absorb exactly the behaviour the model is supposed to explain.

- **Measured cell temperature is preferred over modelled.** `0001_TC2` was
  validated against the paper's own TPV-vs-irradiance regression (slope 0.0329
  against a published 0.0345, r = 0.827, running ~22.5 °C above under-panel
  air). Faiman and NOCT are provided as fallbacks for channels and periods the
  thermocouples do not cover.

The site has measured plane-of-array irradiance at two tilts only
(`Rad_22deg`, `Rad_3deg`), so transposition is needed for every other channel.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# ------------------------------------------------------------- constants ---
MODULE_WP = 415.0
MODULE_EFF_STC = 0.2174
MODULE_AREA_M2 = MODULE_WP / (1000.0 * MODULE_EFF_STC)     # 1.909 m^2
MODULES_PER_OPTIMIZER = 2
OPTIMIZER_WP = MODULE_WP * MODULES_PER_OPTIMIZER           # 830 Wp
OPTIMIZER_AREA_M2 = MODULE_AREA_M2 * MODULES_PER_OPTIMIZER  # 3.818 m^2
TEMP_COEFF_PER_C = -0.0034                                 # −0.34%/°C
T_STC_C = 25.0

SITE_LAT, SITE_LON = 22.338, 114.264       # Chen et al., Clear Water Bay
SITE_TZ = "Asia/Hong_Kong"

SOLAR_CONSTANT = 1361.0                    # W/m^2
GROUND_ALBEDO = 0.20                       # vegetation/concrete rooftop

# Faiman (IEC 61853-2) coefficients for a free-standing rack.
FAIMAN_U0, FAIMAN_U1 = 25.0, 6.84
NOCT_C = 45.0

# System losses between the module's DC output and the optimizer's reported
# power: soiling, module mismatch, wiring, and optimizer conversion. The PV
# literature calls the complement the performance ratio, typically 0.80-0.85.
# Left at zero the physical chain over-predicts by exactly this much, which is
# what the first real-data run showed on all 44 channels. Declare the value
# used; do not fit it on the test split.
DEFAULT_SYSTEM_LOSSES = 0.0

CHANNEL_RE = re.compile(
    r"PVAz(?P<azimuth>\d+)_PVTilt(?P<tilt>\d+)_Hgt(?P<height_cm>\d+)")


def parse_channel_geometry(name: str) -> dict | None:
    """Pull azimuth, tilt and mounting height out of a channel name.

    `PV_nrSed_PVAz179_PVTilt22_Hgt092_Land_Shd` ->
    {azimuth: 179, tilt: 22, height_cm: 92, shaded: True, ...}

    The geometry is in the names because the dataset authors put it there;
    this is the only place it exists, so parsing it is not a convenience but
    the sole route to a per-channel transposition.
    """
    m = CHANNEL_RE.search(name)
    if not m:
        return None
    g = {k: int(v) for k, v in m.groupdict().items()}
    g["height_m"] = g["height_cm"] / 100.0
    g["shaded"] = "_Shd" in name
    g["vertical"] = "_Vert" in name
    g["landscape"] = "_Land" in name
    g["vegetation"] = next((v for v in ("WT", "Sed", "Zoy") if name.startswith(v)),
                           None)
    return g


# ------------------------------------------------------------- geometry ---
def extraterrestrial_normal(doy):
    """Solar constant with the Earth-Sun eccentricity correction, W/m^2."""
    b = 2.0 * np.pi * (np.asarray(doy, dtype=float) - 1.0) / 365.0
    return SOLAR_CONSTANT * (1.00011 + 0.034221 * np.cos(b)
                             + 0.00128 * np.sin(b) + 0.000719 * np.cos(2 * b)
                             + 0.000077 * np.sin(2 * b))


def angle_of_incidence(solar_elevation_deg, solar_azimuth_deg,
                       surface_tilt_deg, surface_azimuth_deg):
    """cos(AOI) between the beam and a tilted surface normal, clipped at 0.

    cos(AOI) = cos(z)cos(b) + sin(z)sin(b)cos(gamma_s - gamma_p)

    Negative values mean the sun is behind the panel; they are clipped to zero
    rather than allowed to subtract from the beam term.
    """
    z = np.radians(90.0 - np.asarray(solar_elevation_deg, dtype=float))
    b = np.radians(np.asarray(surface_tilt_deg, dtype=float))
    gs = np.radians(np.asarray(solar_azimuth_deg, dtype=float))
    gp = np.radians(np.asarray(surface_azimuth_deg, dtype=float))
    cos_aoi = np.cos(z) * np.cos(b) + np.sin(z) * np.sin(b) * np.cos(gs - gp)
    return np.clip(cos_aoi, 0.0, 1.0)


def clearsky_ghi_haurwitz(solar_elevation_deg):
    """Haurwitz (1945) clear-sky GHI, W/m^2. No fitted parameters.

    GHI_cs = 1098 * cos(z) * exp(-0.059 / cos(z))

    Crude next to Ineichen-Perez, but it needs no turbidity climatology and
    cannot be accused of having been tuned to the data it is used on. The
    clear-sky INDEX derived from it is what matters here, and that is
    insensitive to a constant multiplicative bias.
    """
    elev = np.asarray(solar_elevation_deg, dtype=float)
    cosz = np.clip(np.sin(np.radians(elev)), 1e-6, None)
    ghi = 1098.0 * cosz * np.exp(-0.059 / cosz)
    return np.where(elev > 0, ghi, 0.0)


def clearness_index(ghi, solar_elevation_deg, doy):
    """kt = GHI / (I0n * cos z), the fraction of extraterrestrial reaching
    the horizontal surface."""
    elev = np.asarray(solar_elevation_deg, dtype=float)
    cosz = np.clip(np.sin(np.radians(elev)), 1e-6, None)
    top = extraterrestrial_normal(doy) * cosz
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.asarray(ghi, dtype=float) / np.where(top > 0, top, np.nan)
    return np.where(elev > 3.0, np.clip(kt, 0.0, 1.2), np.nan)


def clearsky_index(ghi, solar_elevation_deg):
    """kc = GHI / GHI_clearsky. The cloud-attenuation signal.

    Unlike kt this removes the diurnal and seasonal cycle, so a drop in kc is
    a cloud rather than sunset — which is what a ramp model needs.
    """
    cs = clearsky_ghi_haurwitz(solar_elevation_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        kc = np.asarray(ghi, dtype=float) / np.where(cs > 5.0, cs, np.nan)
    return np.clip(kc, 0.0, 1.5)


def erbs_decomposition(ghi, solar_elevation_deg, doy):
    """Split GHI into diffuse and direct-normal by Erbs et al. (1982).

    A published piecewise correlation in the clearness index, with no site
    tuning. Returns (dhi, dni).
    """
    kt = clearness_index(ghi, solar_elevation_deg, doy)
    k = np.nan_to_num(kt, nan=0.0)
    frac = np.where(
        k <= 0.22, 1.0 - 0.09 * k,
        np.where(k <= 0.80,
                 0.9511 - 0.1604 * k + 4.388 * k ** 2
                 - 16.638 * k ** 3 + 12.336 * k ** 4,
                 0.165))
    frac = np.clip(frac, 0.0, 1.0)
    g = np.asarray(ghi, dtype=float)
    dhi = frac * g
    elev = np.asarray(solar_elevation_deg, dtype=float)
    cosz = np.clip(np.sin(np.radians(elev)), 1e-6, None)
    dni = np.where(elev > 3.0, (g - dhi) / cosz, 0.0)
    return dhi, np.clip(dni, 0.0, 1400.0)


def poa_isotropic(dni, dhi, ghi, cos_aoi, surface_tilt_deg,
                  albedo: float = GROUND_ALBEDO):
    """Liu-Jordan isotropic transposition to a tilted plane, W/m^2.

        POA = DNI*cos(AOI) + DHI*(1+cos b)/2 + GHI*rho*(1-cos b)/2

    Isotropic underestimates POA under clear skies because it ignores
    circumsolar and horizon brightening; Hay-Davies or Perez would be more
    accurate. Isotropic is used because it has no coefficients to fit and its
    bias is a known, one-directional underestimate rather than an unknown.
    """
    b = np.radians(np.asarray(surface_tilt_deg, dtype=float))
    beam = np.asarray(dni, dtype=float) * np.asarray(cos_aoi, dtype=float)
    sky = np.asarray(dhi, dtype=float) * (1.0 + np.cos(b)) / 2.0
    ground = np.asarray(ghi, dtype=float) * albedo * (1.0 - np.cos(b)) / 2.0
    return np.clip(beam + sky + ground, 0.0, None)


# ------------------------------------------------------ cell temperature ---
def cell_temperature_faiman(poa, air_temp_c, wind_ms,
                            u0: float = FAIMAN_U0, u1: float = FAIMAN_U1):
    """Faiman (IEC 61853-2): T_cell = T_air + POA / (u0 + u1 * v).

    Preferred over NOCT because it uses wind speed, and this site measures it
    both above and below the array.
    """
    return (np.asarray(air_temp_c, dtype=float)
            + np.asarray(poa, dtype=float)
            / (u0 + u1 * np.asarray(wind_ms, dtype=float)))


def cell_temperature_noct(poa, air_temp_c, noct_c: float = NOCT_C):
    """T_cell = T_air + (NOCT − 20)/800 * POA. Wind-independent fallback."""
    return (np.asarray(air_temp_c, dtype=float)
            + (noct_c - 20.0) / 800.0 * np.asarray(poa, dtype=float))


def temperature_corrected_efficiency(cell_temp_c,
                                     eff_stc: float = MODULE_EFF_STC,
                                     gamma: float = TEMP_COEFF_PER_C):
    """eta(T) = eta_STC * (1 + gamma * (T_cell − 25)).

    With gamma = −0.0034/°C, a cell at 60 °C runs at 88% of its STC
    efficiency — the loss the whole PVIGR experiment exists to mitigate.
    """
    return eff_stc * (1.0 + gamma * (np.asarray(cell_temp_c, dtype=float)
                                     - T_STC_C))


def dc_power_w(poa, cell_temp_c, area_m2: float = OPTIMIZER_AREA_M2,
               eff_stc: float = MODULE_EFF_STC,
               gamma: float = TEMP_COEFF_PER_C,
               system_losses: float = DEFAULT_SYSTEM_LOSSES):
    """P = eta(T_cell) * A * POA * (1 - system_losses), in watts.

    With `system_losses` at zero this is the ideal module output and it
    over-predicts a real array by the performance-ratio deficit. Pass a
    declared value (0.10-0.20 is the usual range) or fit one on the TRAINING
    split with `estimate_system_losses` and record it in the manifest.
    """
    eta = temperature_corrected_efficiency(cell_temp_c, eff_stc, gamma)
    p = eta * area_m2 * np.asarray(poa, dtype=float) * (1.0 - system_losses)
    return np.clip(p, 0.0, None)


def estimate_system_losses(measured_w, poa, cell_temp_c,
                           area_m2: float = OPTIMIZER_AREA_M2,
                           min_poa: float = 300.0):
    """Fit the loss fraction as 1 − median(measured / ideal).

    A single scalar per channel, fitted on the training split only. It is a
    calibration of a documented physical quantity, not a free parameter added
    to improve fit: the performance ratio exists whether or not it is
    estimated, and leaving it at zero simply asserts it is 1.0.
    """
    ideal = dc_power_w(poa, cell_temp_c, area_m2, system_losses=0.0)
    m = (np.isfinite(measured_w) & np.isfinite(ideal)
         & (np.asarray(poa, dtype=float) > min_poa) & (ideal > 0))
    if m.sum() < 200:
        return np.nan
    return float(1.0 - np.median(np.asarray(measured_w)[m] / ideal[m]))


def apply_physical_limits(power_w, solar_elevation_deg, rated_w=OPTIMIZER_WP,
                          night_elevation_deg: float = 0.0,
                          headroom: float = 1.3):
    """Enforce non-negativity, the night constraint and a clipping ceiling.

    `headroom` above nameplate allows for cloud-edge enhancement, which is
    real: the measured maximum of 1,020.2 W is 1.23x the 830 Wp rating. A hard
    clip at rated would delete genuine peaks, so the ceiling is deliberately
    loose and violations of it are a flag, not a truncation target.
    """
    p = np.clip(np.asarray(power_w, dtype=float), 0.0, None)
    p = np.where(np.asarray(solar_elevation_deg, dtype=float)
                 <= night_elevation_deg, 0.0, p)
    return np.clip(p, 0.0, rated_w * headroom)


def plane_separation_deg(tilt_a, azimuth_a, tilt_b, azimuth_b):
    """Angle between two surface normals, in degrees.

        cos(d) = cos(b_a)cos(b_b) + sin(b_a)sin(b_b)cos(g_a - g_b)

    The single scalar that decides whether reference-plane scaling is safe.
    Tilt and azimuth separately do not: a 12-degree difference in tilt at the
    same azimuth is a much smaller optical change than a 12-degree difference
    in azimuth at a steep tilt.
    """
    ba, bb = np.radians(np.asarray(tilt_a, dtype=float)), np.radians(
        np.asarray(tilt_b, dtype=float))
    ga, gb = np.radians(np.asarray(azimuth_a, dtype=float)), np.radians(
        np.asarray(azimuth_b, dtype=float))
    c = np.cos(ba) * np.cos(bb) + np.sin(ba) * np.sin(bb) * np.cos(ga - gb)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


# Reference-plane scaling was measured to help below ~20 deg separation and to
# HURT above ~28 deg. On the HKUST array, relative to Rad_22deg at 180 deg:
#   tilt 12 az 180  ->  9.9 deg   nRMSE 0.2085 -> 0.1056  (improved)
#   tilt 10 az 243  -> 19.5 deg   nRMSE 0.1392 -> 0.1010  (improved)
#   tilt 10 az  66  -> 27.6 deg   nRMSE 0.1324 -> 0.1437  (degraded)
#   tilt 10 az 351  -> 31.9 deg   nRMSE 0.1175 -> 0.1941  (degraded badly)
# The gate sits between the two groups. Model bias cancels in the ratio only
# while the planes are optically similar; past that the ratio extrapolates the
# isotropic model's weakest region instead of cancelling it.
MAX_REFERENCE_SEPARATION_DEG = 25.0


def ghi_from_tilted(poa, solar_elevation_deg, solar_azimuth_deg,
                    surface_tilt_deg, surface_azimuth_deg, doy,
                    albedo: float = GROUND_ALBEDO, n_iter: int = 12,
                    min_elev_deg: float = 5.0):
    """Invert the isotropic + Erbs chain to recover GHI from a tilted plane.

    Forward, GHI determines the diffuse fraction (Erbs), hence DNI and DHI,
    hence POA. Backward the relation is implicit, so it is solved by a
    multiplicative fixed point: scale the GHI estimate by the ratio of target
    to predicted POA and re-decompose. Converges in a handful of steps because
    POA is very nearly proportional to GHI at fixed clearness.

    This is what removes the station from the chain. The rooftop pyranometers
    are 5-minute and on the array; the USTAWS station is hourly, sits on a
    cliff across campus, and reads ~25% higher for reasons that remain
    unresolved. Deriving GHI from the array's own sensor keeps every channel on
    one irradiance scale at full temporal resolution.
    """
    poa = np.asarray(poa, dtype=float)
    elev = np.asarray(solar_elevation_deg, dtype=float)
    cos_aoi = angle_of_incidence(elev, solar_azimuth_deg, surface_tilt_deg,
                                 surface_azimuth_deg)
    ghi = np.clip(poa, 0.0, None)          # POA ~ GHI is a good starting point
    for _ in range(n_iter):
        dhi, dni = erbs_decomposition(ghi, elev, doy)
        pred = poa_isotropic(dni, dhi, ghi, cos_aoi, surface_tilt_deg, albedo)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(pred > 1.0, poa / pred, 1.0)
        ghi = np.clip(ghi * np.clip(scale, 0.2, 5.0), 0.0, 1600.0)
    return np.where(elev > min_elev_deg, ghi, 0.0)


def poa_from_reference_plane(dni, dhi, ghi, solar_elevation_deg,
                            solar_azimuth_deg, target_tilt_deg,
                            target_azimuth_deg, reference_poa,
                            reference_tilt_deg, reference_azimuth_deg,
                            albedo: float = GROUND_ALBEDO, max_ratio: float = 3.0):
    """Scale a MEASURED plane onto another plane using only the modelled ratio.

        POA(target) = POA_measured(ref) * POA_model(target) / POA_model(ref)

    The absolute scale comes from the pyranometer; the model supplies only the
    geometry between two planes. Systematic transposition bias — isotropic
    ignoring circumsolar and horizon brightening — is largely common to
    numerator and denominator and cancels, and any calibration offset between
    the reference sensor and a separate GHI station never enters at all.

    At HKUST that matters: the two rooftop pyranometers agree with each other
    (r = 0.983) but read ~25% below the USTAWS station, which is on a cliff
    across campus. Driving transposition from the rooftop sensor keeps every
    channel on one irradiance scale — the one the panels actually see.

    The ratio is capped at `max_ratio` because it becomes unstable when the
    reference plane is near-grazing and its modelled POA approaches zero.
    """
    cos_t = angle_of_incidence(solar_elevation_deg, solar_azimuth_deg,
                               target_tilt_deg, target_azimuth_deg)
    cos_r = angle_of_incidence(solar_elevation_deg, solar_azimuth_deg,
                               reference_tilt_deg, reference_azimuth_deg)
    poa_t = poa_isotropic(dni, dhi, ghi, cos_t, target_tilt_deg, albedo)
    poa_r = poa_isotropic(dni, dhi, ghi, cos_r, reference_tilt_deg, albedo)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(poa_r > 5.0, poa_t / poa_r, np.nan)
    ratio = np.clip(ratio, 0.0, max_ratio)
    return np.clip(np.asarray(reference_poa, dtype=float) * ratio, 0.0, None)


def build_solar_features(df: pd.DataFrame, *, ghi_col: str, air_temp_col: str,
                         solar_elevation_col: str, solar_azimuth_col: str,
                         surface_tilt_deg: float, surface_azimuth_deg: float,
                         wind_col: str | None = None,
                         cell_temp_col: str | None = None,
                         poa_measured_col: str | None = None,
                         reference_poa_col: str | None = None,
                         reference_tilt_deg: float | None = None,
                         reference_azimuth_deg: float = 180.0,
                         max_reference_separation_deg: float
                         = MAX_REFERENCE_SEPARATION_DEG,
                         albedo: float = GROUND_ALBEDO,
                         system_losses: float = DEFAULT_SYSTEM_LOSSES,
                         prefix: str = "") -> pd.DataFrame:
    """Assemble the PV physical chain for one channel's geometry.

    `poa_measured_col` takes precedence over the transposed estimate where it
    is available, and both are returned so the transposition can be scored
    against the pyranometers at the two tilts that have them.

    `cell_temp_col` takes precedence over the modelled temperature, and again
    both are kept so the model can be validated against `0001_TC2`.
    """
    f = pd.DataFrame(index=df.index)
    elev = df[solar_elevation_col].to_numpy(dtype=float)
    azim = df[solar_azimuth_col].to_numpy(dtype=float)
    ghi = df[ghi_col].to_numpy(dtype=float)
    doy = pd.DatetimeIndex(df.index).dayofyear.to_numpy()

    cos_aoi = angle_of_incidence(elev, azim, surface_tilt_deg,
                                 surface_azimuth_deg)
    dhi, dni = erbs_decomposition(ghi, elev, doy)
    poa_model = poa_isotropic(dni, dhi, ghi, cos_aoi, surface_tilt_deg, albedo)

    f[prefix + "cos_aoi"] = cos_aoi
    f[prefix + "dhi"] = dhi
    f[prefix + "dni"] = dni
    f[prefix + "poa_modelled"] = poa_model
    f[prefix + "clearsky_index"] = clearsky_index(ghi, elev)
    f[prefix + "clearness_index"] = clearness_index(ghi, elev, doy)

    # Preference order: this plane's own pyranometer, then a measured
    # reference plane scaled by the modelled geometric ratio, then the fully
    # modelled transposition from station GHI.
    poa_ref = None
    sep = np.nan
    if reference_poa_col and reference_tilt_deg is not None:
        sep = float(plane_separation_deg(surface_tilt_deg, surface_azimuth_deg,
                                         reference_tilt_deg,
                                         reference_azimuth_deg))
        f[prefix + "reference_separation_deg"] = sep
    if (reference_poa_col and reference_tilt_deg is not None
            and sep <= max_reference_separation_deg):
        poa_ref = poa_from_reference_plane(
            dni, dhi, ghi, elev, azim, surface_tilt_deg, surface_azimuth_deg,
            df[reference_poa_col].to_numpy(dtype=float),
            reference_tilt_deg, reference_azimuth_deg, albedo)
        f[prefix + "poa_from_reference"] = poa_ref

    if poa_measured_col:
        poa = df[poa_measured_col].to_numpy(dtype=float)
        f[prefix + "poa_measured"] = poa
        f[prefix + "poa_source"] = "measured"
    elif poa_ref is not None:
        poa = poa_ref
        f[prefix + "poa_source"] = "reference_scaled"
    else:
        poa = poa_model
        f[prefix + "poa_source"] = "modelled"
    f[prefix + "poa"] = poa

    if wind_col is not None:
        t_model = cell_temperature_faiman(poa, df[air_temp_col],
                                          df[wind_col])
        f[prefix + "cell_temp_faiman"] = t_model
    else:
        t_model = cell_temperature_noct(poa, df[air_temp_col])
        f[prefix + "cell_temp_noct"] = t_model

    if cell_temp_col:
        t_use = df[cell_temp_col].to_numpy(dtype=float)
        f[prefix + "cell_temp_measured"] = t_use
        f[prefix + "cell_temp_model_error"] = t_model - t_use
    else:
        t_use = t_model
    f[prefix + "cell_temp"] = t_use

    f[prefix + "efficiency_expected"] = temperature_corrected_efficiency(t_use)
    p_dc = dc_power_w(poa, t_use, system_losses=system_losses)
    f[prefix + "power_physical_w"] = apply_physical_limits(p_dc, elev)
    f[prefix + "power_norm"] = f[prefix + "power_physical_w"] / OPTIMIZER_WP
    return f
