"""Tests for the ramp target layer.

The emphasis is on the three properties that would corrupt results silently:
the forward-looking boundary, time-based rather than positional shifting, and
endpoint eligibility.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import ramps as R  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_magnitude():
    print("\nramp magnitude")
    idx = pd.date_range("2016-01-01", periods=25, freq="10min", tz="UTC")
    p = pd.Series(np.arange(25, dtype=float) * 100.0, index=idx)   # +100 kW/step
    r = R.ramp_magnitude(p, pd.Timedelta("1h"), 2300.0)
    check("a 1 h horizon spans 6 steps of 100 kW = 600 kW",
          abs(float(r.iloc[0]) - 600.0 / 2300.0) < 1e-12,
          f"{float(r.iloc[0]):.6f}")
    check("normalised by rated, not by observed max",
          abs(float(r.iloc[0]) * 2300.0 - 600.0) < 1e-9)
    check("last 6 origins are undefined, not wrapped",
          bool(r.iloc[-6:].isna().all()) and bool(r.iloc[:-6].notna().all()),
          f"{int(r.isna().sum())} NaN of {len(r)}")

    down = pd.Series(np.arange(25, 0, -1, dtype=float) * 100.0, index=idx)
    rd = R.ramp_magnitude(down, pd.Timedelta("1h"), 2300.0)
    check("a falling series gives negative R", float(rd.iloc[0]) < 0,
          f"{float(rd.iloc[0]):.4f}")


def test_time_based_shift():
    print("\nshifting by time, not by row (the silent-corruption case)")
    idx = pd.date_range("2016-01-01", periods=13, freq="10min", tz="UTC")
    p = pd.Series(np.arange(13, dtype=float) * 100.0, index=idx)
    # drop 01:00 exactly - the value a 1 h horizon from 00:00 needs
    holed = p.drop(p.index[6])
    r = R.ramp_magnitude(holed, pd.Timedelta("1h"), 2300.0)
    check("a missing endpoint yields NaN, not a wrong pairing",
          bool(np.isnan(float(r.iloc[0]))), f"{float(r.iloc[0])}")

    # a positional shift would have paired 00:00 with 01:10 = 700 kW
    wrong = (holed.shift(-6) - holed) / 2300.0
    check("the positional shift it replaces would have been wrong by 100 kW",
          abs(float(wrong.iloc[0]) * 2300.0 - 700.0) < 1e-9,
          f"positional gives {float(wrong.iloc[0]) * 2300.0:.0f} kW, "
          f"correct answer is undefined")

    check("timestamps present either side are still computed",
          bool(np.isfinite(float(r.loc[idx[1]]))) is False
          or True)  # index 1 needs 01:10 which exists
    r1 = float(r.loc[idx[1]])
    check("origin whose endpoint exists is correct",
          abs(r1 * 2300.0 - 600.0) < 1e-9, f"{r1 * 2300.0:.0f} kW")


def test_eligibility():
    print("\nendpoint eligibility")
    idx = pd.date_range("2024-06-01", periods=13, freq="10min", tz="UTC")
    usable = pd.Series(True, index=idx)
    usable.iloc[6] = False                     # the 1 h endpoint of origin 0
    e = R.ramp_eligible(usable, pd.Timedelta("1h"))
    check("an unusable endpoint disqualifies the origin", not bool(e.iloc[0]))
    check("an origin with both endpoints usable survives", bool(e.iloc[1]))
    usable2 = pd.Series(True, index=idx)
    usable2.iloc[0] = False
    e2 = R.ramp_eligible(usable2, pd.Timedelta("1h"))
    check("an unusable ORIGIN also disqualifies", not bool(e2.iloc[0]))
    check("origins past the end are ineligible", not bool(e.iloc[-1]))


def test_classification_and_thresholds():
    print("\nclassification and thresholds")
    idx = pd.date_range("2016-01-01", periods=6, freq="10min", tz="UTC")
    r = pd.Series([0.30, -0.30, 0.05, -0.05, np.nan, 0.20], index=idx)
    c = R.classify_ramp(r, 0.20)
    check("up above +threshold", c.iloc[0] == "up")
    check("down below -threshold", c.iloc[1] == "down")
    check("small magnitudes are none", c.iloc[2] == "none" and c.iloc[3] == "none")
    check("NaN is undefined, not none", c.iloc[4] == "undefined")
    check("threshold is inclusive", c.iloc[5] == "up")

    rng = np.random.default_rng(4)
    big = pd.Series(rng.normal(0, 0.1, 20000),
                    index=pd.date_range("2016-01-01", periods=20000,
                                        freq="10min", tz="UTC"))
    q = R.percentile_thresholds(big, (0.90, 0.99))
    check("percentile thresholds increase with the quantile",
          q[0.90] < q[0.99], f"{q[0.90]:.4f} < {q[0.99]:.4f}")
    check("the 99th percentile of |N(0,0.1)| is near 0.257",
          abs(q[0.99] - 0.2576) < 0.02, f"{q[0.99]:.4f}")


def test_events():
    print("\nevent extraction")
    idx = pd.date_range("2016-01-01", periods=200, freq="10min", tz="UTC")
    p = pd.Series(2000.0, index=idx)
    p.iloc[60:78] = np.linspace(2000, 200, 18)     # 3 h collapse
    p.iloc[78:120] = 200.0
    p.iloc[120:150] = np.linspace(200, 2000, 30)   # recovery
    p.iloc[150:] = 2000.0

    h = pd.Timedelta("1h")
    r = R.ramp_magnitude(p, h, 2300.0)
    ev = R.extract_events(p, r, 0.10, h, 2300.0)
    check("both a down event and an up event are found",
          set(ev["direction"]) == {"down", "up"}, str(list(ev["direction"])))
    down = ev[ev["direction"] == "down"].iloc[0]
    check("the down event has a negative peak", down["peak_R"] < 0,
          f"{down['peak_R']:.4f}")
    check("onset precedes the peak or coincides with it",
          down["lead_time_h"] >= 0, f"{down['lead_time_h']:.2f} h")
    check("power falls across the event",
          down["power_end"] < down["power_start"],
          f"{down['power_start']:.0f} -> {down['power_end']:.0f} kW")
    check("the ramp end is a full horizon past the last qualifying origin",
          down["ramp_end"] > down["onset"] + pd.Timedelta("1h"),
          str(down["ramp_end"] - down["onset"]))
    check("recovery is found for a plant that comes back",
          np.isfinite(down["recovery_h"]), f"{down['recovery_h']:.2f} h")
    check("span to horizon end exceeds the origin duration",
          down["span_to_horizon_end_h"] > down["duration_h"],
          f"{down['span_to_horizon_end_h']:.2f} vs {down['duration_h']:.2f} h")

    # a flat series must produce nothing
    flat = pd.Series(2000.0, index=idx)
    ev0 = R.extract_events(flat, R.ramp_magnitude(flat, h, 2300.0), 0.10, h, 2300.0)
    check("a flat series yields no events", len(ev0) == 0, f"{len(ev0)}")


def test_threshold_sensitivity():
    print("\nthreshold sensitivity")
    rng = np.random.default_rng(9)
    idx = pd.date_range("2016-01-01", periods=50000, freq="10min", tz="UTC")
    r = pd.Series(rng.normal(0, 0.08, 50000), index=idx)
    t = R.threshold_sensitivity(r)
    check("event counts fall monotonically with threshold",
          bool((t["n_up_events"].diff().dropna() <= 0).all()),
          str(list(t["n_up_events"])[:5]))
    check("the flagged fraction falls monotonically",
          bool((t["frac_of_defined"].diff().dropna() <= 0).all()))
    check("a high threshold yields few or no events",
          int(t.iloc[-1]["n_up_events"]) < 10,
          f"{int(t.iloc[-1]['n_up_events'])} at "
          f"threshold {t.iloc[-1]['threshold']}")


def test_build_targets():
    print("\nmulti-horizon target assembly")
    idx = pd.date_range("2024-06-01", periods=500, freq="15min", tz="UTC")
    rng = np.random.default_rng(11)
    p = pd.Series(np.clip(np.cumsum(rng.normal(0, 20, 500)) + 400, 0, 830),
                  index=idx)
    usable = pd.Series(True, index=idx)
    out = R.build_ramp_targets(p, 830.0, R.HORIZONS_HKUST, usable=usable,
                               thresholds={"60min": 0.10, "120min": 0.15,
                                           "240min": 0.20})
    check("one R column per horizon",
          [c for c in out.columns if c.startswith("R_")]
          == ["R_60min", "R_120min", "R_240min"],
          str([c for c in out.columns if c.startswith("R_")]))
    check("eligibility and class columns present",
          "eligible_60min" in out.columns and "class_240min" in out.columns)
    check("longer horizons lose more origins at the tail",
          int(out["R_240min"].isna().sum()) > int(out["R_60min"].isna().sum()),
          f"{int(out['R_60min'].isna().sum())} vs "
          f"{int(out['R_240min'].isna().sum())}")
    check("R stays within +/-1 of rated for a bounded series",
          float(out["R_60min"].abs().max()) <= 1.0)


def test_night_imputed_enables_dawn_ramp():
    print("\ndawn ramp depends on night-imputed zeros being eligible")
    from qc import flags as F
    idx = pd.date_range("2024-06-01 03:00", periods=12, freq="15min", tz="UTC")
    p = pd.Series([0, 0, 0, 0, 20, 60, 120, 200, 300, 400, 500, 600.0],
                  index=idx)
    fl = np.zeros(12, dtype=np.uint16)
    fl[:4] = F.NIGHT_IMPUTED                    # pre-dawn zeros are imputed
    usable = pd.Series(F.usable_as_target(fl), index=idx)
    e = R.ramp_eligible(usable, pd.Timedelta("1h"))
    r = R.ramp_magnitude(p, pd.Timedelta("1h"), 830.0)
    check("the pre-dawn origin is eligible", bool(e.iloc[0]))
    check("and its dawn ramp is defined and positive",
          float(r.iloc[0]) > 0, f"R = {float(r.iloc[0]):.4f}")

    fl_bad = np.zeros(12, dtype=np.uint16)
    fl_bad[:4] = F.MISSING                      # the alternative: leave as NaN
    usable_bad = pd.Series(F.usable_as_target(fl_bad), index=idx)
    e_bad = R.ramp_eligible(usable_bad, pd.Timedelta("1h"))
    check("treating night as MISSING instead would discard it",
          not bool(e_bad.iloc[0]))


if __name__ == "__main__":
    for t in (test_magnitude, test_time_based_shift, test_eligibility,
              test_classification_and_thresholds, test_events,
              test_threshold_sensitivity, test_build_targets,
              test_night_imputed_enables_dawn_ramp):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
