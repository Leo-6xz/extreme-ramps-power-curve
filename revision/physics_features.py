"""Physics-derived wind features for the raw-versus-physics ablation (A3).

Answers Reviewer 1, comment 2: the submitted ablation removes raw wind speed,
turbulence intensity and temperature, which measures the value of
meteorology, not of physical principles. These features encode the physics
the paper describes, so that an ablation can separate the two:

  p_curve        power predicted from current wind through the fitted curve
  dpdv           local slope of the fitted curve at current wind: the
                 sensitivity that Section 7 shows governs where ramps occur
  p_curve_trend  P_curve(v + dv_1h) - P_curve(v): the power change the curve
                 implies if the past hour's wind trend continues
  off_curve      P(t) - P_curve(v): how far the farm currently sits from its
                 curve (curtailment, unavailability)
  rho            air density from measured temperature, barometric pressure
                 at site elevation (the SCADA pressure channel is hydraulic)
  p_aero_tc      turbulence-corrected aerodynamic power,
                 0.5 rho A v^3 (1 + 3 TI^2), normalized by rated power

LEAKAGE: the power curve is fitted on each fold's TRAINING rows only and then
applied to that fold's test rows. `fit_curve` must never see test rows. Every
feature here uses quantities measured at or before the forecast origin.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PowerCurve:
    v: np.ndarray        # bin centres, m/s
    p: np.ndarray        # median normalized power in each bin, 0..1
    bin_width: float

    def __call__(self, v):
        v = np.asarray(v, dtype=float)
        out = np.interp(v, self.v, self.p, left=0.0, right=self.p[-1])
        out[~np.isfinite(v)] = np.nan
        return out

    def slope(self, v, dv: float | None = None):
        """Central-difference slope of the interpolated curve, per (m/s)."""
        dv = self.bin_width if dv is None else dv
        v = np.asarray(v, dtype=float)
        return (self(v + dv) - self(v - dv)) / (2.0 * dv)


def fit_curve(v, p_norm, bin_width: float = 0.5, v_max: float = 30.0,
              min_count: int = 20, rated_from: float = 12.0) -> PowerCurve:
    """Median-binned power curve on TRAINING rows.

    The median resists curtailed intervals (Section 6.1). Empty or thin bins
    are filled by interpolation. Below rated the curve is made non-decreasing
    by a running maximum, since a median of a few hundred points can dip;
    above rated it is left as measured, which is how cut-out shows up.
    """
    v = np.asarray(v, dtype=float)
    p = np.asarray(p_norm, dtype=float)
    ok = np.isfinite(v) & np.isfinite(p)
    v, p = v[ok], p[ok]
    edges = np.arange(0.0, v_max + bin_width, bin_width)
    centres = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(v, edges) - 1
    med = np.full(centres.size, np.nan)
    for k in range(centres.size):
        sel = idx == k
        if sel.sum() >= min_count:
            med[k] = np.median(p[sel])
    good = np.isfinite(med)
    if good.sum() < 5:
        raise ValueError("too few populated bins to fit a power curve")
    med = np.interp(centres, centres[good], med[good])
    below = centres < rated_from
    med[below] = np.maximum.accumulate(med[below])
    med = np.clip(med, 0.0, None)
    return PowerCurve(centres, med, bin_width)


def air_density(temp_c, elevation_m: float = 185.45):
    """Air density, kg/m3, from temperature and the barometric formula."""
    T = np.asarray(temp_c, dtype=float) + 273.15
    p = 101325.0 * (1.0 - 2.25577e-5 * elevation_m) ** 5.25588
    return p / (287.05 * T)


def aero_power_tc(rho, v, ti, area_m2: float, p_rated_w: float):
    """Turbulence-corrected aerodynamic power, normalized by rated power."""
    v = np.asarray(v, dtype=float)
    ti = np.asarray(ti, dtype=float)
    return 0.5 * np.asarray(rho) * area_m2 * v ** 3 * (1 + 3 * ti ** 2) / p_rated_w


def build(curve: PowerCurve, v, dv_1h, p_norm, temp_c, ti, *,
          area_m2: float, p_rated_w: float, elevation_m: float = 185.45
          ) -> dict:
    """All physics-derived features for one fold's rows, as named arrays.

    For a FARM model, area_m2 and p_rated_w are per turbine and v is the
    farm-representative wind, so p_aero_tc is a per-turbine equivalent.
    """
    v = np.asarray(v, dtype=float)
    dv = np.asarray(dv_1h, dtype=float)
    rho = air_density(temp_c, elevation_m)
    pc = curve(v)
    return {
        "p_curve": pc,
        "dpdv": curve.slope(v),
        "p_curve_trend": curve(v + dv) - pc,
        "off_curve": np.asarray(p_norm, dtype=float) - pc,
        "rho": rho,
        "p_aero_tc": aero_power_tc(rho, v, ti, area_m2, p_rated_w),
    }


def selftest(verbose: bool = True) -> dict:
    """Plant a known curve; check recovery and the physical properties."""
    rng = np.random.default_rng(0)
    true = lambda v: np.clip(1 / (1 + np.exp(-(v - 8.0) / 1.2)), 0, 1) * (v < 25)
    v = rng.uniform(0, 27, 60000)
    p = np.clip(true(v) + rng.normal(0, 0.03, v.size), 0, 1)
    c = fit_curve(v, p)
    grid = np.linspace(3, 24, 200)
    err = float(np.max(np.abs(c(grid) - true(grid))))
    s_steep = float(c.slope(np.array([8.0]))[0])
    s_flat = float(np.abs(c.slope(np.array([18.0]))[0]))
    trend_flat = float(np.abs(c(np.array([20.0 + 3.0])) - c(np.array([20.0])))[0])
    trend_steep = float(np.abs(c(np.array([7.0 + 3.0])) - c(np.array([7.0])))[0])
    rho15 = float(air_density(15.0))
    out = dict(max_abs_curve_error=err, slope_at_8=s_steep,
               slope_at_18=s_flat, trend_3ms_at_20=trend_flat,
               trend_3ms_at_7=trend_steep, rho_15C=rho15)
    if verbose:
        for k, x in out.items():
            print(f"  {k:22s} {x:.4f}")
    return out


if __name__ == "__main__":
    selftest()
