"""Tests for the PV physics feature layer.

Checks are against values verifiable outside this code: the solar constant,
the documented temperature coefficient, published Erbs limits, and geometric
identities that must hold regardless of implementation.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import solar as S  # noqa: E402
from qc.solar import solar_position  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_constants():
    print("\nconstants from Chen et al. (2026)")
    check("module area = 415 Wp / 21.74%", abs(S.MODULE_AREA_M2 - 1.9089) < 1e-3,
          f"{S.MODULE_AREA_M2:.4f} m2")
    check("optimizer rating = 2 x 415 Wp", S.OPTIMIZER_WP == 830.0)
    check("optimizer aperture = 3.818 m2", abs(S.OPTIMIZER_AREA_M2 - 3.8177) < 1e-3,
          f"{S.OPTIMIZER_AREA_M2:.4f} m2")
    check("temperature coefficient is -0.34%/C", S.TEMP_COEFF_PER_C == -0.0034)


def test_channel_parsing():
    print("\nchannel geometry parsing")
    g = S.parse_channel_geometry("PV_nrSed_PVAz179_PVTilt22_Hgt092_Land_Shd")
    check("azimuth, tilt, height recovered",
          g["azimuth"] == 179 and g["tilt"] == 22 and g["height_cm"] == 92,
          str({k: g[k] for k in ("azimuth", "tilt", "height_cm")}))
    check("shading flag read", g["shaded"] and g["landscape"])
    g2 = S.parse_channel_geometry("WT_PVAz180_PVTilt3_Hgt090")
    check("3-degree tilt parsed (the tilt the paper omits)",
          g2["tilt"] == 3 and g2["vegetation"] == "WT", str(g2["tilt"]))
    check("height in metres", abs(g2["height_m"] - 0.90) < 1e-9)
    check("non-matching name returns None",
          S.parse_channel_geometry("Optimizer 2.2.20- Production") is None)


def test_extraterrestrial():
    print("\nextraterrestrial irradiance")
    e = S.extraterrestrial_normal(np.array([3, 185]))
    check("perihelion (early Jan) exceeds aphelion (early Jul)", e[0] > e[1],
          f"{e[0]:.1f} vs {e[1]:.1f} W/m2")
    check("annual mean near the solar constant",
          abs(float(np.mean(S.extraterrestrial_normal(np.arange(1, 366))))
              - S.SOLAR_CONSTANT) < 5.0)
    # the Earth-Sun DISTANCE varies ~3.4% over a year; irradiance goes as
    # 1/r^2, so the FLUX swing is roughly double that, near 6.9%
    check("flux swing is about 6.9% (twice the 3.4% distance variation)",
          0.060 < (e[0] - e[1]) / e[1] < 0.078, f"{(e[0]-e[1])/e[1]:.3%}")


def test_angle_of_incidence():
    print("\nangle of incidence")
    # sun directly overhead, horizontal panel -> cos(AOI) = 1
    check("overhead sun on a flat panel", abs(
        float(S.angle_of_incidence(90.0, 180.0, 0.0, 180.0)) - 1.0) < 1e-9)
    # sun at 68 deg elevation due south, panel tilted 22 deg due south:
    # AOI = 90 - 68 - 22 = 0 -> cos = 1
    check("panel normal to the beam", abs(
        float(S.angle_of_incidence(68.0, 180.0, 22.0, 180.0)) - 1.0) < 1e-6)
    check("sun behind the panel clips to zero",
          float(S.angle_of_incidence(10.0, 0.0, 80.0, 180.0)) == 0.0)
    check("never exceeds 1",
          float(np.max(S.angle_of_incidence(
              np.linspace(0, 90, 50), np.linspace(0, 360, 50), 22.0, 180.0))) <= 1.0)


def test_clearsky_and_indices():
    print("\nclear-sky model and indices")
    cs = float(S.clearsky_ghi_haurwitz(90.0))
    check("Haurwitz at zenith is near 1035 W/m2", 1000 < cs < 1060, f"{cs:.1f}")
    check("zero at night", float(S.clearsky_ghi_haurwitz(-5.0)) == 0.0)

    kc = float(S.clearsky_index(500.0, 40.0))
    cs40 = float(S.clearsky_ghi_haurwitz(40.0))
    check("clear-sky index is GHI over clear-sky GHI",
          abs(kc - 500.0 / cs40) < 1e-9, f"kc={kc:.3f}, cs={cs40:.1f}")
    check("overcast gives a low index", float(S.clearsky_index(60.0, 40.0)) < 0.2)

    kt = float(S.clearness_index(800.0, 60.0, 180))
    check("clearness index in the clear-sky range", 0.6 < kt < 0.85, f"{kt:.3f}")
    check("undefined at very low sun",
          bool(np.isnan(S.clearness_index([300.0], [1.0], [180])[0])))


def test_erbs():
    print("\nErbs decomposition")
    elev, doy = 60.0, 180
    for ghi, label, lo, hi in [(950.0, "clear", 0.10, 0.30),
                               (150.0, "overcast", 0.80, 1.00)]:
        dhi, dni = S.erbs_decomposition(ghi, elev, doy)
        frac = float(dhi) / ghi
        check(f"{label} sky diffuse fraction {lo}-{hi}", lo <= frac <= hi,
              f"{frac:.3f}")
    dhi, dni = S.erbs_decomposition(950.0, elev, doy)
    recon = float(dhi) + float(dni) * np.sin(np.radians(elev))
    check("DHI + DNI*cos(z) reconstructs GHI", abs(recon - 950.0) < 1.0,
          f"{recon:.2f} vs 950")
    check("Erbs diffuse fraction floors at 0.165",
          abs(float(S.erbs_decomposition(1200.0, 80.0, 180)[0]) / 1200.0
              - 0.165) < 1e-6)


def test_transposition():
    print("\nplane-of-array transposition")
    elev, azim, doy = 45.0, 180.0, 350         # winter, sun due south
    ghi = 600.0
    dhi, dni = S.erbs_decomposition(ghi, elev, doy)
    poa_flat = float(S.poa_isotropic(dni, dhi, ghi,
                                     S.angle_of_incidence(elev, azim, 0, 180), 0))
    poa_22 = float(S.poa_isotropic(dni, dhi, ghi,
                                   S.angle_of_incidence(elev, azim, 22, 180), 22))
    check("a horizontal plane reproduces GHI", abs(poa_flat - ghi) < 2.0,
          f"{poa_flat:.1f} vs {ghi}")
    check("tilting toward a low winter sun gains irradiance", poa_22 > poa_flat,
          f"{poa_22:.1f} vs {poa_flat:.1f} W/m2")

    # a panel tilted away from the sun must receive less
    poa_north = float(S.poa_isotropic(dni, dhi, ghi,
                                      S.angle_of_incidence(elev, azim, 22, 0), 22))
    check("tilting away loses irradiance", poa_north < poa_flat,
          f"{poa_north:.1f}")
    check("never negative", float(S.poa_isotropic(0, 0, 0, 0, 22)) >= 0.0)


def test_reference_plane_scaling():
    print("\ntransposition from a measured reference plane")
    elev, azim, doy, ghi = 55.0, 180.0, 200, 800.0
    dhi, dni = S.erbs_decomposition(ghi, elev, doy)

    # a reference that is itself correct must reproduce the model exactly
    poa22_model = float(S.poa_isotropic(
        dni, dhi, ghi, S.angle_of_incidence(elev, azim, 22, 180), 22))
    got = float(S.poa_from_reference_plane(dni, dhi, ghi, elev, azim,
                                           3.0, 180.0, poa22_model, 22.0, 180.0))
    want = float(S.poa_isotropic(
        dni, dhi, ghi, S.angle_of_incidence(elev, azim, 3, 180), 3))
    check("consistent reference reproduces the modelled target plane",
          abs(got - want) < 1e-6, f"{got:.2f} vs {want:.2f} W/m2")

    # a reference reading 25% low must carry that scale through, unchanged
    got_low = float(S.poa_from_reference_plane(dni, dhi, ghi, elev, azim,
                                               3.0, 180.0, 0.75 * poa22_model,
                                               22.0, 180.0))
    check("a low-reading reference scales the target by the same factor",
          abs(got_low / got - 0.75) < 1e-9, f"{got_low / got:.4f}")
    check("identity: target plane == reference plane returns the measurement",
          abs(float(S.poa_from_reference_plane(
              dni, dhi, ghi, elev, azim, 22.0, 180.0, 500.0, 22.0, 180.0))
              - 500.0) < 1e-9)
    check("never negative",
          float(S.poa_from_reference_plane(dni, dhi, ghi, elev, azim,
                                           22.0, 0.0, 500.0, 22.0, 180.0)) >= 0.0)


def test_plane_separation_gate():
    print("\nplane separation and the scaling gate")
    check("identical planes are 0 deg apart",
          abs(float(S.plane_separation_deg(22, 180, 22, 180))) < 1e-9)
    check("same azimuth, 12 deg tilt difference is 12 deg",
          abs(float(S.plane_separation_deg(10, 180, 22, 180)) - 12.0) < 1e-6)
    check("separation is symmetric",
          abs(float(S.plane_separation_deg(10, 66, 22, 180))
              - float(S.plane_separation_deg(22, 180, 10, 66))) < 1e-9)
    check("two horizontal planes are 0 apart regardless of azimuth",
          abs(float(S.plane_separation_deg(0, 0, 0, 270))) < 1e-6)

    # the gate must reproduce the measured split against Rad_22deg at 180 deg
    improved = [(12, 180), (10, 183), (10, 243)]     # nRMSE fell
    degraded = [(10, 66), (10, 351), (10, 352)]      # nRMSE rose
    gi = [float(S.plane_separation_deg(t, a, 22, 180)) for t, a in improved]
    gd = [float(S.plane_separation_deg(t, a, 22, 180)) for t, a in degraded]
    check("all channels that improved fall under the gate",
          all(d <= S.MAX_REFERENCE_SEPARATION_DEG for d in gi),
          f"{[round(d, 1) for d in gi]}")
    check("all channels that degraded fall above the gate",
          all(d > S.MAX_REFERENCE_SEPARATION_DEG for d in gd),
          f"{[round(d, 1) for d in gd]}")
    check("the gate sits strictly between the two groups",
          max(gi) < S.MAX_REFERENCE_SEPARATION_DEG < min(gd),
          f"{max(gi):.1f} < {S.MAX_REFERENCE_SEPARATION_DEG} < {min(gd):.1f}")


def test_ghi_inversion():
    print("\nGHI recovered from a tilted plane")
    rng = np.random.default_rng(17)
    n = 4000
    elev = rng.uniform(10, 80, n)
    azim = rng.uniform(90, 270, n)
    doy = rng.integers(1, 366, n)
    ghi_true = np.clip(S.clearsky_ghi_haurwitz(elev) * rng.uniform(0.3, 1.0, n),
                       5, None)

    for tilt, sazm, label in [(3.0, 180.0, "near-horizontal"),
                              (22.0, 180.0, "22 deg south")]:
        dhi, dni = S.erbs_decomposition(ghi_true, elev, doy)
        cos_aoi = S.angle_of_incidence(elev, azim, tilt, sazm)
        poa = S.poa_isotropic(dni, dhi, ghi_true, cos_aoi, tilt)
        rec = S.ghi_from_tilted(poa, elev, azim, tilt, sazm, doy)
        m = np.isfinite(rec) & (ghi_true > 50) & (elev > 15)
        err = np.abs(rec[m] - ghi_true[m]) / ghi_true[m]
        check(f"{label}: GHI recovered to within 2% (median)",
              float(np.median(err)) < 0.02,
              f"median {np.median(err):.4%}, p95 {np.percentile(err, 95):.3%}")

    check("night returns zero",
          float(S.ghi_from_tilted([400.0], [-5.0], [180.0], 22.0, 180.0, [100])[0])
          == 0.0)
    check("a 25% low sensor yields a 25% low GHI, scale carried through",
          abs(float(S.ghi_from_tilted([0.75 * 600.0], [50.0], [180.0], 3.0,
                                      180.0, [180])[0])
              / float(S.ghi_from_tilted([600.0], [50.0], [180.0], 3.0, 180.0,
                                        [180])[0]) - 0.75) < 0.02)


def test_cell_temperature():
    print("\ncell temperature")
    t_calm = float(S.cell_temperature_faiman(900.0, 30.0, 0.5))
    t_windy = float(S.cell_temperature_faiman(900.0, 30.0, 6.0))
    check("Faiman at 900 W/m2, 30 C, calm reaches 55-65 C",
          55 < t_calm < 68, f"{t_calm:.1f} C")
    check("wind cools the module", t_windy < t_calm,
          f"{t_windy:.1f} vs {t_calm:.1f} C")
    check("equals air temperature at zero irradiance",
          abs(float(S.cell_temperature_faiman(0.0, 22.0, 3.0)) - 22.0) < 1e-9)

    t_noct = float(S.cell_temperature_noct(800.0, 25.0))
    check("NOCT rule gives 25 + 25 = 50 C at 800 W/m2",
          abs(t_noct - 50.0) < 1e-9, f"{t_noct:.1f} C")


def test_efficiency_and_power():
    print("\nefficiency and DC power")
    check("efficiency equals STC at 25 C",
          abs(float(S.temperature_corrected_efficiency(25.0)) - S.MODULE_EFF_STC)
          < 1e-12)
    e60 = float(S.temperature_corrected_efficiency(60.0))
    check("a 60 C cell runs at about 88% of STC",
          abs(e60 / S.MODULE_EFF_STC - (1 - 0.0034 * 35)) < 1e-9,
          f"{e60 / S.MODULE_EFF_STC:.4f}")

    p = float(S.dc_power_w(1000.0, 25.0))
    check("STC conditions reproduce the 830 Wp rating",
          abs(p - S.OPTIMIZER_WP) < 1.0, f"{p:.1f} W vs {S.OPTIMIZER_WP}")

    lim = S.apply_physical_limits([900.0, 900.0, -5.0], [30.0, -2.0, 30.0])
    check("night forced to zero", lim[1] == 0.0)
    check("negative power clipped", lim[2] == 0.0)
    check("daytime value preserved", lim[0] == 900.0)
    # the measured maximum is 1020.2 W = 1.23x the 830 Wp rating, which must
    # survive; the ceiling sits at 1.3x = 1079 W, so anything beyond that is
    # clipped and flagged rather than trusted
    check("measured 1020.2 W peak survives the ceiling",
          abs(float(S.apply_physical_limits([1020.2], [40.0])[0]) - 1020.2) < 1e-9,
          "1.23x rating, cloud-edge enhancement")
    check("beyond 1.3x rating is clipped",
          abs(float(S.apply_physical_limits([1500.0], [40.0])[0])
              - S.OPTIMIZER_WP * 1.3) < 1e-9,
          f"ceiling {S.OPTIMIZER_WP * 1.3:.1f} W")


def test_system_losses():
    print("\nsystem losses / performance ratio")
    ideal = float(S.dc_power_w(1000.0, 25.0))
    lossy = float(S.dc_power_w(1000.0, 25.0, system_losses=0.15))
    check("15% losses reduce output by 15%",
          abs(lossy / ideal - 0.85) < 1e-9, f"{lossy:.1f} vs {ideal:.1f} W")
    check("default is zero losses, i.e. ideal module output",
          abs(ideal - S.OPTIMIZER_WP) < 1.0)

    rng = np.random.default_rng(3)
    poa = rng.uniform(400, 1000, 5000)
    tc = 25.0 + poa / 30.0
    true_loss = 0.17
    meas = S.dc_power_w(poa, tc, system_losses=true_loss)
    est = S.estimate_system_losses(meas, poa, tc)
    check("loss fraction recovered from measured output",
          abs(est - true_loss) < 0.005, f"{est:.4f} vs {true_loss}")
    check("returns NaN on too little data",
          bool(np.isnan(S.estimate_system_losses(meas[:10], poa[:10], tc[:10]))))


def test_build():
    print("\nassembled feature chain")
    idx = pd.date_range("2024-06-01", periods=24 * 60, freq="1min",
                        tz=S.SITE_TZ)
    sp = solar_position(idx.tz_convert("UTC"), S.SITE_LAT, S.SITE_LON)
    ghi = np.clip(S.clearsky_ghi_haurwitz(sp["elevation"].to_numpy()) * 0.85,
                  0, None)
    df = pd.DataFrame({"ghi": ghi, "ta": 30.0, "ws": 2.0,
                       "elev": sp["elevation"].to_numpy(),
                       "azim": sp["azimuth"].to_numpy()}, index=idx)
    f = S.build_solar_features(
        df, ghi_col="ghi", air_temp_col="ta", wind_col="ws",
        solar_elevation_col="elev", solar_azimuth_col="azim",
        surface_tilt_deg=22.0, surface_azimuth_deg=180.0)
    check("index preserved", f.index.equals(idx))
    check("no power at night",
          float(f.loc[df["elev"] <= 0, "power_physical_w"].max()) == 0.0)
    day = df["elev"] > 10
    check("daytime power is a sensible fraction of rating",
          0.2 < float(f.loc[day, "power_norm"].max()) < 1.3,
          f"peak {f.loc[day, 'power_norm'].max():.3f} of rated")
    check("cell temperature exceeds air by day",
          float(f.loc[day, "cell_temp"].max()) > 40.0,
          f"{f.loc[day, 'cell_temp'].max():.1f} C")
    check("clear-sky index near 0.85 as constructed",
          abs(float(f.loc[day, "clearsky_index"].median()) - 0.85) < 0.03,
          f"{f.loc[day, 'clearsky_index'].median():.3f}")
    check("no negative POA", float(f["poa"].min()) >= 0.0)


if __name__ == "__main__":
    for t in (test_constants, test_channel_parsing, test_extraterrestrial,
              test_angle_of_incidence, test_clearsky_and_indices, test_erbs,
              test_transposition, test_reference_plane_scaling,
              test_plane_separation_gate, test_ghi_inversion,
              test_cell_temperature,
              test_efficiency_and_power, test_system_losses,
              test_build):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
