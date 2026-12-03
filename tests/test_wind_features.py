"""Tests for the wind physics feature layer.

Each check is against a value that can be verified independently — standard
atmosphere density, the Betz limit, the documented rotor geometry — rather
than against the code's own output.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import wind as W  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_geometry():
    print("\ngeometry from the turbine metadata")
    check("swept area = pi * 41^2", abs(W.SWEPT_AREA_M2 - 5281.02) < 0.1,
          f"{W.SWEPT_AREA_M2:.2f} m2")
    check("farm rating = 21 x 2300 kW", W.FARM_RATED_KW == 48300.0,
          f"{W.FARM_RATED_KW:.0f} kW")
    check("Betz limit is 16/27", abs(W.BETZ_LIMIT - 0.59259) < 1e-4,
          f"{W.BETZ_LIMIT:.5f}")


def test_air_density():
    print("\nair density")
    rho = float(W.air_density(15.0, pressure_pa=101325.0))
    check("dry air at 15 C, 1013.25 hPa is 1.225 kg/m3", abs(rho - 1.225) < 0.002,
          f"{rho:.4f}")

    rho_moist = float(W.air_density(30.0, 101325.0, relative_humidity_pct=100.0))
    rho_dry = float(W.air_density(30.0, 101325.0))
    check("saturated air is less dense than dry at the same T and p",
          rho_moist < rho_dry, f"{rho_moist:.4f} < {rho_dry:.4f}")
    check("humidity effect at 30 C is about 1%",
          0.002 < (rho_dry - rho_moist) / rho_dry < 0.02,
          f"{(rho_dry - rho_moist) / rho_dry:.4%}")

    p = float(W.barometric_pressure(10.0))
    check("station pressure at 185 m is near 99 kPa", 97000 < p < 100500,
          f"{p:.0f} Pa")

    cold = float(W.air_density(-5.0))
    warm = float(W.air_density(25.0))
    check("cold air is denser than warm", cold > warm,
          f"{cold:.4f} vs {warm:.4f} ({(cold/warm - 1):.1%} spread)")


def test_density_normalisation():
    print("\nIEC density normalisation")
    v = 10.0
    check("no change at standard density",
          abs(float(W.density_normalised_wind(v, W.RHO_STANDARD)) - v) < 1e-9)
    vn_cold = float(W.density_normalised_wind(v, W.air_density(-5.0)))
    vn_warm = float(W.density_normalised_wind(v, W.air_density(25.0)))
    check("denser air normalises to a higher equivalent speed", vn_cold > vn_warm,
          f"{vn_cold:.3f} vs {vn_warm:.3f}")
    # available power must be invariant under the transform
    p_direct = float(W.available_power_kw(v, W.air_density(-5.0)))
    p_norm = float(W.available_power_kw(vn_cold, W.RHO_STANDARD))
    check("available power invariant under normalisation",
          abs(p_direct - p_norm) / p_direct < 1e-9,
          f"{p_direct:.2f} vs {p_norm:.2f} kW")


def test_power_coefficient():
    print("\npower coefficient")
    rho = 1.225
    v = 9.0
    avail = float(W.available_power_kw(v, rho))
    cp = float(W.power_coefficient(0.45 * avail, v, rho))
    check("Cp recovers the fraction it was given", abs(cp - 0.45) < 1e-9,
          f"{cp:.4f}")
    check("a 45% Cp is below Betz", cp < W.BETZ_LIMIT)

    # rated power in a light wind would imply an impossible Cp - the check
    # that catches a wrong density, area or wind channel
    bad = float(W.power_coefficient(W.RATED_POWER_KW, 6.0, rho))
    check("rated power at 6 m/s exceeds Betz (diagnostic fires)",
          bad > W.BETZ_LIMIT, f"Cp = {bad:.2f}")

    # turbulence correction: E[v^3] = v_bar^3 (1 + 3 TI^2)
    ti = 0.178
    a_plain = float(W.available_power_kw(v, rho))
    a_corr = float(W.available_power_kw(v, rho, turbulence_intensity=ti))
    check("turbulence raises available power by (1 + 3 TI^2)",
          abs(a_corr / a_plain - (1 + 3 * ti ** 2)) < 1e-9,
          f"factor {a_corr / a_plain:.4f} at TI={ti}")
    cp_plain = float(W.power_coefficient(0.5 * a_plain, v, rho))
    cp_corr = float(W.power_coefficient(0.5 * a_plain, v, rho,
                                        turbulence_intensity=ti))
    check("and lowers Cp by the same factor", cp_corr < cp_plain,
          f"{cp_corr:.4f} vs {cp_plain:.4f}")
    check("a Cp of 0.58 uncorrected falls below Betz once corrected",
          0.58 / (1 + 3 * ti ** 2) < W.BETZ_LIMIT,
          f"{0.58 / (1 + 3 * ti ** 2):.4f}")

    below = W.power_coefficient([2000.0], [1.0], [rho])
    check("Cp undefined below cut-in", bool(np.isnan(below[0])))


def test_tip_speed_ratio():
    print("\ntip speed ratio")
    # 16 rpm rotor, 41 m radius, 9 m/s -> omega = 1.676 rad/s, lambda = 7.63
    lam = float(W.tip_speed_ratio(16.0, 9.0))
    check("lambda at 16 rpm and 9 m/s is about 7.6", abs(lam - 7.63) < 0.05,
          f"{lam:.3f}")
    check("typical operating lambda is 6-9", 6.0 < lam < 9.0)
    check("undefined at zero wind", bool(np.isnan(W.tip_speed_ratio([16.0], [0.0])[0])))


def test_shear():
    print("\nwind shear")
    v59 = float(W.shear_extrapolate(8.0, 10.0, W.HUB_HEIGHT_M, alpha=0.14))
    check("10 m -> 59 m at alpha 0.14 gains about 27%",
          abs(v59 / 8.0 - 1.27) < 0.02, f"{v59:.3f} m/s from 8.0")

    rng = np.random.default_rng(0)
    v_ref = rng.uniform(5, 15, 5000)
    alpha_true = 0.22
    v_hub = v_ref * (W.HUB_HEIGHT_M / 10.0) ** alpha_true
    est = W.estimate_shear_exponent(v_hub, v_ref)
    check("shear exponent recovered from paired speeds",
          abs(est - alpha_true) < 0.01, f"{est:.4f} vs {alpha_true}")


def test_turbulence_and_yaw():
    print("\nturbulence and yaw")
    ti = float(W.turbulence_intensity(1.2, 10.0))
    check("TI = sigma / mean", abs(ti - 0.12) < 1e-9, f"{ti:.3f}")
    check("TI undefined near calm",
          bool(np.isnan(W.turbulence_intensity([1.2], [1.0])[0])))

    y = W.yaw_misalignment([355.0, 5.0, 180.0], [5.0, 355.0, 180.0])
    check("355 deg nacelle in a 5 deg wind is +10, not -350",
          abs(y[0] - 10.0) < 1e-9, f"{y[0]}")
    check("5 deg nacelle in a 355 deg wind is -10", abs(y[1] + 10.0) < 1e-9)
    check("aligned is zero", abs(y[2]) < 1e-9)
    check("all results wrapped to (-180, 180]", np.all(np.abs(y) <= 180.0))


def test_regime():
    print("\noperating regime")
    p = np.array([0.0, 800.0, 2299.0, 50.0, 0.0])
    v = np.array([1.0, 9.0, 15.0, 28.0, 12.0])
    pitch = np.array([np.nan, 2.0, 8.0, 97.0, 97.0])
    r = W.operating_regime(p, v, pitch).to_numpy()
    check("below cut-in", r[0] == "below_cut_in", r[0])
    check("partial load", r[1] == "partial_load", r[1])
    check("rated at 2299 kW", r[2] == "rated", r[2])
    check("cut out above 25 m/s", r[3] == "cut_out", r[3])
    check("feathered with no output is parked, not partial load",
          r[4] == "parked", r[4])


def test_aeroup():
    print("\nAeroUp indicator")
    dates = pd.DataFrame({"Turbine": ["T01", "T15"],
                          "First date of AeroUp works": ["2022-07-23", "2022-07-14"],
                          "Last date of AeroUp works": ["2022-08-01", "2023-05-26"]})
    idx = pd.date_range("2022-01-01", "2023-12-31", freq="D", tz="UTC")
    a = W.aeroup_indicator(idx, "T01", dates)
    check("pre-works is 0", a.loc["2022-01-01"] == 0.0)
    check("post-works is 1", a.loc["2023-01-01"] == 1.0)
    check("during works is NaN", bool(np.isnan(a.loc["2022-07-27"])))

    b = W.aeroup_indicator(idx, "T15", dates)
    n_nan = int(b.isna().sum())
    check("T15's 10-month works window is excluded, not assigned",
          300 < n_nan < 340, f"{n_nan} days NaN")


def test_build():
    print("\nassembled feature frame")
    n = 2000
    idx = pd.date_range("2016-01-01", periods=n, freq="10min", tz="UTC")
    rng = np.random.default_rng(7)
    v = np.abs(rng.normal(9.0, 3.5, n))
    rho = W.air_density(8.0)
    p = np.clip(0.42 * W.available_power_kw(v, rho), 0, W.RATED_POWER_KW)
    df = pd.DataFrame({"P": p, "V": v, "Vsd": v * 0.11, "T": np.full(n, 8.0),
                       "RPM": np.clip(v * 1.7, 0, 16.0),
                       "PITCH": np.where(p >= 0.98 * W.RATED_POWER_KW, 8.0, 0.5),
                       "NAC": rng.uniform(0, 360, n),
                       "WD": rng.uniform(0, 360, n)}, index=idx)
    f = W.build_wind_features(df, power_col="P", wind_col="V", temp_col="T",
                              wind_std_col="Vsd", rotor_rpm_col="RPM",
                              pitch_col="PITCH", nacelle_col="NAC",
                              wind_dir_col="WD")
    check("frame aligned to the input index", len(f) == n and f.index.equals(idx))
    check("no Betz violations on a physically generated series",
          not bool(f["cp_above_betz"].any()),
          f"{int(f['cp_above_betz'].sum())} violations")
    cp = f["cp"].dropna()
    check("Cp recovers the 0.42 it was built with",
          abs(float(cp.median()) - 0.42) < 0.02, f"median {cp.median():.4f}")
    check("regimes present", set(f["regime"].unique()) >= {"partial_load"},
          str(sorted(set(f["regime"].unique()))))
    check("turbulence intensity near 0.11",
          abs(float(f["turbulence_intensity"].median()) - 0.11) < 0.005,
          f"{f['turbulence_intensity'].median():.4f}")


if __name__ == "__main__":
    for t in (test_geometry, test_air_density, test_density_normalisation,
              test_power_coefficient, test_tip_speed_ratio, test_shear,
              test_turbulence_and_yaw, test_regime, test_aeroup, test_build):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
