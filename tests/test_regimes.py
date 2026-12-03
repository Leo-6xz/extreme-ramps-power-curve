"""Tests for regime indicators."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import regimes as R  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_indicator():
    print("\nregime indicator")
    idx = pd.date_range("2016-01-01", "2026-04-30", freq="MS", tz="UTC")
    b = pd.Timestamp("2022-01-01", tz="UTC")
    r = R.regime_indicator(idx, [b])
    check("zero before the boundary", int(r.loc[:"2021-12-31"].max()) == 0)
    check("one from the boundary onward", int(r.loc["2022-01-01":].min()) == 1)
    check("the boundary sample itself is in the later regime",
          int(r.loc[b]) == 1)
    check("exactly two regimes for one boundary", set(r.unique()) == {0, 1},
          str(sorted(r.unique())))

    r2 = R.regime_indicator(idx, [pd.Timestamp("2019-01-01", tz="UTC"), b])
    check("two boundaries give three regimes", set(r2.unique()) == {0, 1, 2},
          str(sorted(r2.unique())))
    lab = R.regime_indicator(idx, [b], labels=["pre2022", "post2022"])
    check("labels applied in order",
          lab.iloc[0] == "pre2022" and lab.iloc[-1] == "post2022")


def test_timezone_guard():
    print("\ntimezone mismatch is rejected, not coerced")
    idx = pd.date_range("2016-01-01", periods=10, freq="D", tz="UTC")
    try:
        R.regime_indicator(idx, [pd.Timestamp("2016-01-05")])
        check("a naive boundary against a tz-aware index raises", False)
    except (ValueError, TypeError) as e:
        check("a naive boundary against a tz-aware index raises",
              "tz-awareness" in str(e) or "tz" in str(e).lower())

    naive = pd.date_range("2016-01-01", periods=10, freq="D")
    try:
        R.regime_indicator(naive, [pd.Timestamp("2016-01-05", tz="UTC")])
        check("and the reverse also raises", False)
    except (ValueError, TypeError):
        check("and the reverse also raises", True)


def test_elapsed():
    print("\ntime since boundary")
    idx = pd.date_range("2021-12-30", periods=5, freq="D", tz="UTC")
    e = R.time_since_boundary(idx, pd.Timestamp("2022-01-01", tz="UTC"))
    check("negative before, zero at, positive after",
          e.iloc[0] == -2.0 and e.iloc[2] == 0.0 and e.iloc[4] == 2.0,
          f"{list(e.to_numpy())}")


def test_frame():
    print("\nassembled regime features")
    idx = pd.date_range("2016-01-01", "2026-04-30", freq="D", tz="UTC")
    df = pd.DataFrame({"x": np.arange(len(idx), dtype=float)}, index=idx)
    b = pd.Timestamp("2022-01-01", tz="UTC")
    out = R.add_regime_features(df, [b], one_hot=True)
    check("original columns preserved", "x" in out.columns)
    check("ordinal and one-hot both present",
          {"regime", "regime_0", "regime_1"} <= set(out.columns),
          str([c for c in out.columns if "regime" in c]))
    check("one-hot columns are mutually exclusive",
          bool(((out["regime_0"] + out["regime_1"]) == 1).all()))
    check("elapsed column present and signed",
          out["days_since_b0"].min() < 0 < out["days_since_b0"].max())
    check("index unchanged", out.index.equals(idx))

    # a regime indicator must be computable from the timestamp alone
    future = pd.date_range("2030-01-01", periods=3, freq="D", tz="UTC")
    fr = R.regime_indicator(future, [b])
    check("computable for future timestamps — it is not leakage",
          int(fr.min()) == 1)


def test_aeroup_boundaries():
    print("\nAeroUp boundaries are documented, not inferred")
    dates = pd.DataFrame({"Turbine": ["T15"],
                          "First date of AeroUp works": ["2022-07-14"],
                          "Last date of AeroUp works": ["2023-05-26"]})
    s, e = R.aeroup_boundaries(dates, "T15")
    check("start and end recovered",
          str(s.date()) == "2022-07-14" and str(e.date()) == "2023-05-26",
          f"{s.date()} -> {e.date()}")
    check("timezone applied", s.tzinfo is not None)
    try:
        R.aeroup_boundaries(dates, "T99")
        check("unknown turbine raises", False)
    except KeyError:
        check("unknown turbine raises", True)


def test_curve_position():
    print("\ncurve position — where ramps can happen at all")
    v = np.array([1.0, 8.0, 18.0, 27.0])
    r = R.curve_position(v).to_numpy()
    check("below cut-in", r[0] == "below_cut_in", r[0])
    check("steep band is cut-in to rated", r[1] == "steep", r[1])
    check("20 m/s is SATURATED, not an extreme ramp regime",
          r[2] == "saturated", r[2])
    check("cut out above 25", r[3] == "cut_out", r[3])
    check("storm-force wind sits in the flat part of the curve",
          R.curve_position([22.0]).iloc[0] == "saturated")


def test_wind_change_and_dynamics():
    print("\nwind change is backward-looking, and site-relative")
    idx = pd.date_range("2016-01-01", periods=13, freq="10min", tz="UTC")
    v = pd.Series(np.arange(13, dtype=float), index=idx)
    dv = R.wind_change(v, pd.Timedelta("1h"))
    check("change over the preceding hour is +6",
          float(dv.iloc[6]) == 6.0, str(float(dv.iloc[6])))
    check("undefined before the window is available",
          bool(dv.iloc[:6].isna().all()))
    check("it looks BACKWARD, so it is a feature not a target",
          bool(dv.iloc[-1] == 6.0))

    holed = v.drop(v.index[0])
    dvh = R.wind_change(holed, pd.Timedelta("1h"))
    check("a missing past endpoint gives NaN, not a wrong pairing",
          bool(np.isnan(float(dvh.loc[idx[6]]))))

    rng = np.random.default_rng(2)
    big = pd.Series(rng.normal(0, 1.5, 20000),
                    index=pd.date_range("2016-01-01", periods=20000,
                                        freq="10min", tz="UTC"))
    th = R.wind_dynamics_thresholds(big)
    check("thresholds ordered", th[0.75] < th[0.95],
          f"{th[0.75]:.3f} < {th[0.95]:.3f}")
    lab = R.wind_dynamics_regime(big.to_numpy(), th)
    frac = (lab == "rapid").mean()
    check("rapid is about the top 5% by construction",
          0.03 < frac < 0.07, f"{frac:.4f}")


def test_relative_turbulence():
    print("\nturbulence relative to wind speed, not a flat cut")
    rng = np.random.default_rng(8)
    n = 20000
    v = np.abs(rng.normal(9, 4, n)) + 0.5
    # TI falls with wind speed, as it does physically. Scaled so the median
    # matches Hill of Towie's measured 0.171 at its median 6.3 m/s, which is
    # what makes the flat IEC cut label most of the record.
    ti = 1.1 / v + rng.normal(0, 0.01, n)
    flat = (ti >= 0.16).mean()
    rel = R.relative_turbulence(ti, v).mean()
    check("a flat 0.16 cut labels a large share of the record",
          flat > 0.20, f"{flat:.3f}  (Hill of Towie measured 0.517)")
    check("the wind-binned version flags about the top decile",
          0.05 < rel < 0.15, f"{rel:.3f}")
    check("and it is far more selective than the flat cut", rel < flat,
          f"{rel:.3f} vs {flat:.3f}")

    # the flagged samples must span the wind range, not cluster at low wind
    m = R.relative_turbulence(ti, v).to_numpy()
    lo = float(np.median(v[m & (v < 6)])) if (m & (v < 6)).any() else np.nan
    hi = float(np.median(v[m & (v > 12)])) if (m & (v > 12)).any() else np.nan
    check("flags occur at both low and high wind",
          np.isfinite(lo) and np.isfinite(hi), f"{lo:.1f} and {hi:.1f} m/s")


def test_wind_weather_regime():
    print("\nwind weather regimes")
    v = np.array([1.0, 8.0, 14.0, 22.0, 27.0])
    r = R.wind_weather_regime(v).to_numpy()
    check("calm below cut-in", r[0] == "calm", r[0])
    check("sub-rated between cut-in and rated", r[1] == "sub_rated", r[1])
    check("rated band", r[2] == "rated", r[2])
    check("storm below cut-out", r[3] == "storm", r[3])
    check("cut-out above 25 m/s", r[4] == "cut_out", r[4])

    ti = np.array([0.05, 0.20, 0.05, 0.05, 0.05])
    r2 = R.wind_weather_regime(v, turbulence=ti).to_numpy()
    check("high turbulence overrides sub_rated", r2[1] == "high_turbulence",
          r2[1])
    check("but not the storm band", r2[3] == "storm", r2[3])

    ice = np.array([True, True, False, False, True])
    r3 = R.wind_weather_regime(v, icing=ice).to_numpy()
    check("an icing flag overrides the wind band", r3[1] == "icing", r3[1])
    check("cut-out still overrides icing", r3[4] == "cut_out", r3[4])
    check("without an icing flag the regime never fires",
          "icing" not in set(R.wind_weather_regime(v).to_numpy()))


def test_icing_from_power_deficit():
    print("\nicing from a power deficit, not from tower humidity")
    t_cold = np.full(6, 0.5)
    t_warm = np.full(6, 12.0)
    v = np.array([8.0, 8.0, 8.0, 2.0, 8.0, 8.0])
    expected = np.full(6, 1000.0)
    power = np.array([1000.0, 600.0, 950.0, 600.0, 600.0, 0.0])

    ice = R.icing_indicator(t_cold, v, power, expected).to_numpy()
    check("cold with full output is NOT icing", not ice[0])
    check("cold with a 40% deficit IS icing", ice[1])
    check("cold with a 5% deficit is not", not ice[2])
    check("a deficit below the wind floor is excluded, not counted", not ice[3])

    warm = R.icing_indicator(t_warm, v, power, expected).to_numpy()
    check("the same deficit in warm weather is NOT icing (fault or curtail)",
          not warm[1])
    check("zero output while cold is flagged", ice[5])


def test_farm_cut_out():
    print("\ncut-out from the fraction of turbines, not the median")
    idx = pd.date_range("2016-01-01", periods=4, freq="10min", tz="UTC")
    w = pd.DataFrame(np.full((4, 21), 12.0), index=idx,
                     columns=[f"t{i}" for i in range(21)])
    w.iloc[1, :4] = 27.0        # 4 of 21 — a storm the median cannot see
    w.iloc[2, :10] = 27.0       # 10 of 21
    w.iloc[3, :] = 27.0         # all
    co = R.farm_cut_out(w).to_numpy()
    check("the farm median is unmoved by 4 turbines over threshold",
          float(w.iloc[1].median()) == 12.0)
    check("4 of 21 is below the fraction", not co[1])
    check("10 of 21 is above it", co[2])
    check("all over threshold is cut-out", co[3])
    check("none over threshold is not", not co[0])


def test_pv_weather_regime():
    print("\nPV sky regimes")
    kc = np.array([0.95, 0.50, 0.10, 0.50])
    r = R.pv_weather_regime(kc).to_numpy()
    check("clear above 0.70", r[0] == "clear", r[0])
    check("partly cloudy in between", r[1] == "partly_cloudy", r[1])
    check("overcast below 0.30", r[2] == "overcast", r[2])

    sd = np.array([0.02, 0.02, 0.02, 0.30])
    r2 = R.pv_weather_regime(kc, kc_std=sd).to_numpy()
    check("high variability outranks the mean-based band",
          r2[3] == "variable" and r2[1] == "partly_cloudy",
          f"{r2[3]}, {r2[1]}")

    el = np.array([40.0, 40.0, 40.0, -3.0])
    r3 = R.pv_weather_regime(kc, kc_std=sd, solar_elevation_deg=el).to_numpy()
    check("night overrides everything", r3[3] == "night", r3[3])


def test_named_events():
    print("\nexternally documented events")
    idx = pd.date_range("2025-07-18", "2025-08-20", freq="D", tz="UTC")
    ev = [{"name": "wipha", "start": "2025-07-20", "end": "2025-07-22"},
          {"name": "black_rain", "start": "2025-07-29", "end": "2025-07-29"}]
    m = R.named_event_mask(idx, ev)
    check("event columns created", {"wipha", "black_rain", "any_named_event"}
          <= set(m.columns), str(list(m.columns)))
    check("wipha window marked", int(m["wipha"].sum()) == 3,
          str(int(m["wipha"].sum())))
    check("outside all windows is clear",
          not bool(m.loc["2025-08-15", "any_named_event"]))
    check("any_named_event is the union",
          int(m["any_named_event"].sum()) == 4,
          str(int(m["any_named_event"].sum())))


def test_regime_event_counts():
    print("\nramp events per weather regime")
    idx = pd.date_range("2016-01-01", periods=200, freq="10min", tz="UTC")
    reg = pd.Series(["storm"] * 100 + ["sub_rated"] * 100, index=idx)
    ev = pd.DataFrame({"onset": [idx[10], idx[20], idx[150]],
                       "cause": ["meteorological", "shutdown",
                                 "meteorological"]})
    t = R.regime_event_counts(reg, ev)
    check("counts split by regime and cause",
          int(t.loc["storm", "total"]) == 2
          and int(t.loc["sub_rated", "total"]) == 1,
          t["total"].to_dict())
    check("empty events give an empty frame",
          R.regime_event_counts(reg, pd.DataFrame()).empty)

    # onsets off the grid must still match, not silently vanish
    off = pd.DataFrame({"onset": [idx[10] + pd.Timedelta("3min")],
                        "cause": ["meteorological"]})
    t2 = R.regime_event_counts(reg, off)
    check("an onset a few minutes off the grid still matches",
          int(t2["total"].sum()) == 1, str(t2["total"].to_dict()))

    far = pd.DataFrame({"onset": [pd.Timestamp("2020-01-01", tz="UTC")],
                        "cause": ["meteorological"]})
    try:
        R.regime_event_counts(reg, far)
        check("events entirely outside the regime index raise", False)
    except ValueError as e:
        check("events entirely outside the regime index raise",
              "same period" in str(e))


if __name__ == "__main__":
    for t in (test_indicator, test_timezone_guard, test_elapsed, test_frame,
              test_aeroup_boundaries, test_curve_position,
              test_wind_change_and_dynamics, test_relative_turbulence,
              test_wind_weather_regime, test_icing_from_power_deficit,
              test_farm_cut_out,
              test_pv_weather_regime, test_named_events,
              test_regime_event_counts):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
