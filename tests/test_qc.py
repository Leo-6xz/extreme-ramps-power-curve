"""Tests for the QC layer.

Every fixture reproduces a defect measured in the real data during the audit,
so a passing suite means the pipeline catches the things we know are there.
"""

from __future__ import annotations

import sys
import os

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qc import checks, flags as F  # noqa: E402
from qc.pipeline import QCConfig, run_qc  # noqa: E402
from qc.solar import solar_position  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


# ---------------------------------------------------------------- solar ----
def test_solar():
    print("\nsolar position (NOAA)")
    for date, lat, lon, expect in [
        ("2024-06-21", 22.337, 114.263, 88.90),   # HKUST, summer solstice
        ("2024-12-21", 22.337, 114.263, 44.22),   # HKUST, winter solstice
        ("2024-12-21", 57.4992, -3.0867, 9.06),   # Hill of Towie, winter
    ]:
        t = pd.date_range(f"{date} 00:00", periods=1440, freq="min", tz="UTC")
        got = solar_position(t, lat, lon)["elevation"].max()
        check(f"noon elevation {date} lat={lat}", abs(got - expect) < 0.05,
              f"got {got:.3f}, expected {expect}")

    t = pd.date_range("2024-01-01", periods=366 * 24, freq="h", tz="UTC")
    frac = (solar_position(t, 22.337, 114.263)["elevation"] <= -1.0).mean()
    check("annual night fraction near one half", 0.47 < frac < 0.53, f"{frac:.4f}")


# ------------------------------------------------------------- fixtures ----
def hkust_like(n_days=40):
    """5-minute HKUST-shaped frame: night nulls, a half-output twin, a
    multi-day site-wide outage, a sentinel and an out-of-range value."""
    idx = pd.date_range("2025-05-01 00:00", periods=n_days * 288, freq="5min",
                        tz="Asia/Hong_Kong")
    el = solar_position(idx.tz_convert("UTC"), 22.337, 114.263)["elevation"].to_numpy()
    clear = np.clip(np.sin(np.radians(np.clip(el, 0, None))), 0, None) * 900.0
    rng = np.random.default_rng(0)
    a = clear * rng.uniform(0.85, 1.0, len(idx))
    b = clear * rng.uniform(0.85, 1.0, len(idx))
    a[el <= 0] = np.nan          # night absent at source, as in the real data
    b[el <= 0] = np.nan
    a = a * 0.5                  # the 1.8.1 half-output fault
    df = pd.DataFrame({"DateTime": idx.tz_localize(None),
                       "Optimizer 1.8.1- Production - Power (W)": a,
                       "Optimizer 1.8.2- Production - Power (W)": b,
                       "GHI_Wm2": np.clip(clear * 1.3, 0.01, None),
                       "Dead_Channel": np.zeros(len(idx))})
    out = slice(20 * 288, 20 * 288 + 5 * 288)     # 5-day site-wide outage
    df.iloc[out, 1:3] = np.nan
    df.loc[10, "GHI_Wm2"] = -999.0                 # sentinel
    df.loc[11, "GHI_Wm2"] = 5000.0                 # out of range
    return df


def cfg_hkust():
    return QCConfig(
        step_seconds=300, latitude=22.337, longitude=114.263,
        source_timezone="Asia/Hong_Kong",
        bounds={"Production - Power": (0.0, 1500.0), "GHI_Wm2": (0.0, 1600.0)},
        power_columns=("Optimizer 1.8.1- Production - Power (W)",
                       "Optimizer 1.8.2- Production - Power (W)"),
        night_threshold_deg=None,   # estimate the inverter cutoff from the data
        consistency_pairs=[("Optimizer 1.8.1- Production - Power (W)",
                            "Optimizer 1.8.2- Production - Power (W)")],
        long_gap_steps=144,
    )


# --------------------------------------------------------------- checks ----
def test_pipeline():
    print("\npipeline on an HKUST-shaped frame")
    df = hkust_like()
    data, fl, rep, _ = run_qc(df, cfg_hkust())
    a = "Optimizer 1.8.1- Production - Power (W)"
    b = "Optimizer 1.8.2- Production - Power (W)"

    check("constant column detected", rep["constant_columns"] == ["Dead_Channel"],
          str(rep["constant_columns"]))
    check("sentinel flagged", ((fl["GHI_Wm2"].to_numpy() & int(F.SENTINEL)) != 0).sum() == 1)
    # -999 is both a sentinel and below the lower bound, so it carries both bits
    check("out-of-range flagged (sentinel + the 5000 value)",
          ((fl["GHI_Wm2"].to_numpy() & int(F.OUT_OF_RANGE)) != 0).sum() == 2)

    n_night_imp = int((fl[b].to_numpy() & int(F.NIGHT_IMPUTED)) != 0).__index__() \
        if False else int(((fl[b].to_numpy() & int(F.NIGHT_IMPUTED)) != 0).sum())
    check("night imputed on power channel", n_night_imp > 3000, f"{n_night_imp} cells")
    check("imputed cells are exactly zero",
          np.allclose(data[b].to_numpy()[(fl[b].to_numpy() & int(F.NIGHT_IMPUTED)) != 0], 0.0))
    check("no MISSING left on imputed cells",
          ((fl[b].to_numpy() & int(F.NIGHT_IMPUTED)) != 0
           ).__and__(True) is not None
          and not (((fl[b].to_numpy() & int(F.NIGHT_IMPUTED)) != 0)
                   & ((fl[b].to_numpy() & int(F.MISSING)) != 0)).any())

    check("no night imputation on GHI (not a power column)",
          ((fl["GHI_Wm2"].to_numpy() & int(F.NIGHT_IMPUTED)) != 0).sum() == 0)

    longest = rep["gaps"][b]["longest_run_hours"]
    # extent is measured between the first and last missing DAYLIGHT sample,
    # so it excludes the leading and trailing night of a 120 h outage
    check("5-day outage measured without night inflation or fragmentation",
          104 < longest < 116, f"{longest:.1f} h")
    check("night threshold estimated near the fixture cutoff of 0 deg",
          abs(rep["night_threshold_deg"]) < 0.6,
          f"{rep['night_threshold_deg']:.3f} deg ({rep['night_threshold_source']})")

    n_incons = int(((fl[a].to_numpy() & int(F.INCONSISTENT)) != 0).sum())
    check("half-output twin flagged inconsistent", n_incons > 1000, f"{n_incons} cells")
    check("healthy twin not flagged inconsistent",
          ((fl[b].to_numpy() & int(F.INCONSISTENT)) != 0).sum() == 0)
    check("consistency ratio near one half",
          0.45 < rep["consistency"][a]["median_ratio"] < 0.55,
          f"{rep['consistency'][a]['median_ratio']:.3f}")


def test_stuck_optimizer_caught_despite_night_zeros():
    print("\nflatline: night zeros must not be flagged, a stuck daylight channel must be")
    df = hkust_like(30)
    a = "Optimizer 1.8.1- Production - Power (W)"
    b = "Optimizer 1.8.2- Production - Power (W)"
    # jam one channel at a constant non-zero value for three whole days
    lo, hi = 10 * 288, 13 * 288
    df.loc[lo:hi, a] = 432.1
    _, fl, _, _ = run_qc(df, cfg_hkust())
    fa = (fl[a].to_numpy() & int(F.FLATLINE)) != 0
    fb = (fl[b].to_numpy() & int(F.FLATLINE)) != 0
    check("stuck daylight channel flagged", fa[lo:hi].sum() > 500,
          f"{int(fa[lo:hi].sum())} cells")
    check("healthy channel's night zeros not flagged as flatline", fb.sum() == 0,
          f"{int(fb.sum())} cells")


def test_healthy_twin_not_flagged():
    print("\nfalse-positive control: healthy pair with realistic day-to-day spread")
    df = hkust_like()
    a = "Optimizer 1.8.1- Production - Power (W)"
    b = "Optimizer 1.8.2- Production - Power (W)"
    rng = np.random.default_rng(1)
    daily = pd.Series(df["DateTime"]).dt.normalize()
    # reproduce the measured healthy spread of 0.772-1.082 per day
    factor = daily.map({d: f for d, f in
                        zip(daily.unique(), rng.uniform(0.78, 1.08, daily.nunique()))})
    df[a] = df[b].to_numpy() * factor.to_numpy()
    _, fl, rep, _ = run_qc(df, cfg_hkust())
    n = int(((fl[a].to_numpy() & int(F.INCONSISTENT)) != 0).sum())
    check("healthy pair produces no INCONSISTENT flags", n == 0,
          f"{n} cells, median ratio {rep['consistency'][a]['median_ratio']:.3f}")


def test_ramp_not_flagged_as_spike():
    print("\nramp preservation: a genuine down-ramp must not be flagged SPIKE")
    n = 2000
    idx = pd.date_range("2024-01-01", periods=n, freq="10min", tz="UTC")
    v = np.full(n, 2000.0) + np.random.default_rng(2).normal(0, 20, n)
    v[1000:1030] = np.linspace(2000, 50, 30)   # 5-hour collapse, a real ramp
    v[1030:] = 50.0
    v[500] = 25000.0                            # an isolated spike
    df = pd.DataFrame({"DateTime": idx.tz_localize(None), "ActivePower": v})
    cfg = QCConfig(step_seconds=600, source_timezone="UTC",
                   bounds={"ActivePower": (-2000.0, 50000.0)},
                   flatline_min_run=10000)
    _, fl, _, _ = run_qc(df, cfg)
    sp = (fl["ActivePower"].to_numpy() & int(F.SPIKE)) != 0
    check("isolated spike flagged", sp[500])
    check("ramp samples not flagged as spikes", not sp[1000:1030].any(),
          f"{int(sp[1000:1030].sum())} ramp samples flagged")


def test_quantized_channel_not_spiky():
    print("\nquantized ambient temperature must not read as spiky")
    n = 8000
    idx = pd.date_range("2016-01-01", periods=n, freq="10min", tz="UTC")
    rng = np.random.default_rng(31)
    # a realistic ambient trace: diurnal + synoptic drift + noise, then
    # quantized to 0.1 C exactly as the SCADA records it
    t = np.arange(n)
    temp = (8.0 + 5 * np.sin(2 * np.pi * t / 144)
            + 3 * np.sin(2 * np.pi * t / (144 * 9))
            + rng.normal(0, 0.6, n))
    temp = np.round(temp, 1)
    df = pd.DataFrame({"TimeStamp": idx.tz_localize(None),
                       "wtc_AmbieTmp_mean": temp})
    cfg = QCConfig(step_seconds=600, source_timezone="UTC", time_column="TimeStamp",
                   bounds={"wtc_AmbieTmp_mean": (-30.0, 50.0)})
    _, fl, _, _ = run_qc(df, cfg)
    n_sp = int(((fl["wtc_AmbieTmp_mean"].to_numpy() & int(F.SPIKE)) != 0).sum())
    check("quantized ambient trace produces few spikes", n_sp < n * 0.001,
          f"{n_sp} of {n} ({n_sp / n:.4%})")

    # and a genuine outlier is still caught
    temp2 = temp.copy()
    temp2[4000] = 45.0
    df2 = df.assign(wtc_AmbieTmp_mean=temp2)
    _, fl2, _, _ = run_qc(df2, cfg)
    hit = ((fl2["wtc_AmbieTmp_mean"].to_numpy() & int(F.SPIKE)) != 0)
    check("a real 45 C outlier is still flagged", hit[4000], str(hit.sum()))


def test_duplicates_and_flatline():
    print("\nduplicate timestamps and flatline")
    idx = pd.date_range("2024-01-01", periods=1000, freq="10min", tz="UTC")
    v = np.random.default_rng(3).normal(50, 10, 1000)
    v[200:280] = 7.77                                  # 80-sample flatline
    df = pd.DataFrame({"DateTime": idx.tz_localize(None), "WindSpeed": v})
    df = pd.concat([df, df.iloc[100:105]], ignore_index=True)   # 5 duplicates
    cfg = QCConfig(step_seconds=600, source_timezone="UTC", flatline_min_run=60)
    _, fl, rep, _ = run_qc(df, cfg)
    check("duplicate timestamps counted", rep["n_duplicate_timestamps"] == 5,
          str(rep["n_duplicate_timestamps"]))
    check("duplicate rows flagged",
          ((fl["WindSpeed"].to_numpy() & int(F.DUPLICATE_TIME)) != 0).sum() == 5)
    check("flatline run flagged",
          ((fl["WindSpeed"].to_numpy() & int(F.FLATLINE)) != 0).sum() == 80,
          str(int(((fl["WindSpeed"].to_numpy() & int(F.FLATLINE)) != 0).sum())))


def test_resampling_absorbs_aliasing():
    print("\nresampling: a 6-min stream aliased onto a 5-min grid")
    # Reproduce the measured HKUST artifact: readings every 6 minutes, snapped
    # to the nearest 5-minute slot, so ~28% of cells are empty by construction.
    idx = pd.date_range("2025-05-01 00:00", periods=20 * 288, freq="5min",
                        tz="Asia/Hong_Kong")
    el = solar_position(idx.tz_convert("UTC"), 22.337, 114.263)["elevation"].to_numpy()
    clear = np.clip(np.sin(np.radians(np.clip(el, 0, None))), 0, None) * 900.0
    cols = {}
    for k in range(3):
        v = np.full(len(idx), np.nan)
        raw = np.arange(0, len(idx) * 5, 6)            # a reading every 6 minutes
        slot = np.unique(np.round(raw / 5).astype(int))
        slot = slot[slot < len(idx)]
        v[slot] = clear[slot]
        v[el <= 0] = np.nan
        cols[f"Optimizer {k}- Production - Power (W)"] = v
    df = pd.DataFrame({"DateTime": idx.tz_localize(None), **cols})

    raw_present = df.drop(columns="DateTime").notna().to_numpy()[el > 0].mean()
    # Pure aliasing of a 6-min stream onto a 5-min grid fills exactly 5 of every
    # 6 slots, so 5/6 = 0.8333 is the ceiling with no loss at all. The real
    # HKUST figure is 0.754, which decomposes as 0.833 aliasing x 0.905 genuine
    # presence - i.e. about 9% real telemetry loss on top of the artifact.
    check("raw grid presence matches pure-aliasing 5/6", abs(raw_present - 5/6) < 0.01,
          f"{raw_present:.4f}; real data 0.754 implies ~9% genuine loss")

    cfg = QCConfig(step_seconds=300, latitude=22.337, longitude=114.263,
                   source_timezone="Asia/Hong_Kong", night_threshold_deg=0.0,
                   power_columns=("Production - Power",),
                   resample_grid="15min", resample_with_stats=False)
    data, fl, rep, extra = run_qc(df, cfg)
    r = rep["resample"]
    check("cadence measured as ~6 min, not the 5-min index step",
          5.5 < rep["cadence"]["Optimizer 0- Production - Power (W)"]["mean_gap_min"] < 7.0,
          f"{rep['cadence']['Optimizer 0- Production - Power (W)']['mean_gap_min']} min")
    check("about 2.5 samples per 15-minute bin", 2.2 < r["mean_samples_per_bin"] < 2.8,
          f"{r['mean_samples_per_bin']:.2f}")
    check("counts frame returned alongside the values",
          extra["resample_counts"].shape[1] == 3,
          str(extra["resample_counts"].shape))

    day = solar_position(pd.DatetimeIndex(data.index), 22.337, 114.263)["elevation"].to_numpy() > 0
    present = data.to_numpy()[day]
    check("daylight presence far higher after resampling",
          np.isfinite(present).mean() > 0.95,
          f"{np.isfinite(present).mean():.4f} vs {raw_present:.4f} raw")


def test_screening_before_aggregation():
    print("\nscreening: a sentinel must not survive into a bin mean")
    idx = pd.date_range("2025-05-01 06:00", periods=180, freq="1min", tz="UTC")
    v = np.full(180, 30.0)
    v[7] = -999.99                       # the measured thermocouple sentinel
    df = pd.DataFrame({"DateTime": idx.tz_localize(None), "TC1_Temp": v})
    cfg = QCConfig(step_seconds=60, source_timezone="UTC",
                   bounds={"TC1_Temp": (-10.0, 100.0)}, resample_grid="15min")
    data, _, _, _ = run_qc(df, cfg)
    first = data["TC1_Temp"].iloc[0]
    check("bin mean unaffected by the screened sentinel", abs(first - 30.0) < 1e-9,
          f"{first:.4f} (unscreened would be {(30.0*14 + -999.99)/15:.2f})")


def test_within_bin_statistics():
    print("\nwithin-bin statistics for a genuine 1-minute stream")
    idx = pd.date_range("2025-05-01 00:00", periods=1440, freq="1min", tz="UTC")
    rng = np.random.default_rng(5)
    v = 25.0 + rng.normal(0, 2.0, 1440)
    df = pd.DataFrame({"DateTime": idx.tz_localize(None), "Ta_180cm": v})
    cfg = QCConfig(step_seconds=60, source_timezone="UTC",
                   resample_grid="15min", resample_with_stats=True)
    _, _, rep, extra = run_qc(df, cfg)
    st = extra["resample_stats"]
    check("stat columns generated", rep["resample"]["n_stat_columns"] == 4,
          str(list(st.columns)))
    check("within-bin std recovers the injected noise",
          1.5 < st["Ta_180cm__std"].median() < 2.5,
          f"{st['Ta_180cm__std'].median():.3f}")
    check("range equals max minus min",
          np.allclose((st["Ta_180cm__max"] - st["Ta_180cm__min"]).to_numpy(),
                      st["Ta_180cm__range"].to_numpy()))


def test_sentinel_magnitude_rule():
    print("\nsentinel magnitude rule catches the 999/9999 family")
    n = 600
    idx = pd.date_range("2024-07-01 06:00", periods=n, freq="1min", tz="UTC")
    v = np.full(n, 300.0)
    for i, val in [(10, 9999.9), (20, 999.99), (30, -999.99), (40, 9999.0)]:
        v[i] = val
    df = pd.DataFrame({"DateTime": idx.tz_localize(None),
                       "Pyranometer1_Sensor1": v})
    cfg = QCConfig(step_seconds=60, source_timezone="UTC",
                   sentinel_magnitude_columns=("Pyranometer",))
    _, fl, _, _ = run_qc(df, cfg)
    n_sent = int(((fl["Pyranometer1_Sensor1"].to_numpy() & int(F.SENTINEL)) != 0).sum())
    check("all four sentinel variants flagged", n_sent == 4, f"{n_sent} of 4")
    check("ordinary values untouched", n_sent < n)


def _build_hot_fixture(root="/tmp/hot_test"):
    import os
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(11)
    for y, mo in [(2016, 1), (2016, 2), (2016, 3)]:
        start = pd.Timestamp(f"{y}-{mo:02d}-01")
        t = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="10min")
        os.makedirs(os.path.join(root, str(y)), exist_ok=True)
        n = len(t)
        pd.DataFrame({"TimeStamp": t, "Station": 91,
                      "ActivePower": rng.uniform(-1, 48000, n),
                      "ActivePowerExport": 5.085e8 + np.arange(n) * 140.0,
                      "Frequency": rng.normal(50, 0.05, n)}
                     ).to_csv(os.path.join(root, str(y), f"tblGrid_{y}_{mo:02d}.csv"),
                              index=False)
        rows = []
        for st in range(2304510, 2304531):
            rows.append(pd.DataFrame({
                "TimeStamp": t, "StationId": st,
                "wtc_ActPower_mean": np.clip(rng.normal(600, 500, n), -20, 2306),
                "wtc_PriAnemo_mean": 0.01,
                "wtc_PrWindSp_mean": np.abs(rng.normal(8, 3, n))}))
        pd.concat(rows).to_csv(
            os.path.join(root, str(y), f"tblSCTurGrid_{y}_{mo:02d}.csv"), index=False)
    return root


def test_hot_loader():
    print("\nHill of Towie loader: overlap, counters, long-to-wide")
    from qc.loaders import (drop_counters, farm_series, load_family,
                            pivot_stations)
    root = _build_hot_fixture()

    g, rg = load_family(root, "tblGrid")
    check("boundary timestamps counted once per file, not per row",
          rg["n_boundary_timestamps_dropped"] == 3,
          str(rg["n_boundary_timestamps_dropped"]))
    check("Jan+Feb+Mar 2016 rows exact (leap February)", rg["n_rows"] == 13104,
          str(rg["n_rows"]))
    check("no overlap warning on the farm table", "overlap_warning" not in rg)

    g2, st = farm_series(g)
    check("farm meter station 91 selected", st["station"] == 91)

    g3, cnt = drop_counters(g2, "TimeStamp")
    check("cumulative export register detected by monotonicity",
          cnt == ["ActivePowerExport"], str(cnt))
    check("instantaneous power kept", "ActivePower" in g3.columns)

    d, rd = load_family(root, "tblSCTurGrid")
    check("long table drops the same 3 boundary timestamps",
          rd["n_boundary_timestamps_dropped"] == 3,
          str(rd["n_boundary_timestamps_dropped"]))
    check("no overlap warning on the long table", "overlap_warning" not in rd,
          str(rd.get("overlap_warning")))
    check("long format is 21x the farm row count",
          rd["n_rows"] == 13104 * 21, str(rd["n_rows"]))

    try:
        pivot_stations(d, ["wtc_ActPower_mean", "wtc_NotAColumn"])
        check("missing pivot column raises a helpful error", False, "no error raised")
    except KeyError as e:
        msg = str(e)
        check("missing pivot column names what is missing",
              "wtc_NotAColumn" in msg and "Closest available" in msg)

    w, rw = pivot_stations(d, ["wtc_ActPower_mean", "wtc_PrWindSp_mean"])
    check("21 turbines detected", rw["n_stations"] == 21, str(rw["n_stations"]))
    check("wide frame has 2 variables x 21 stations", rw["n_columns"] == 42,
          str(rw["n_columns"]))
    check("pivot removes the apparent duplicate timestamps",
          int(pd.DatetimeIndex(w["TimeStamp"]).duplicated().sum()) == 0)

    cfg = QCConfig(step_seconds=600, source_timezone="UTC",
                   bounds={"wtc_ActPower_mean": (-1000.0, 2500.0),
                           "wtc_PrWindSp_mean": (0.0, 60.0)},
                   time_column="TimeStamp", flatline_min_run=60)
    _, fl, rep, _ = run_qc(w, cfg)
    check("QC accepts the pivoted frame without duplicate-timestamp noise",
          rep["n_duplicate_timestamps"] == 0, str(rep["n_duplicate_timestamps"]))

    w2, _ = pivot_stations(d, ["wtc_PriAnemo_mean"])
    _, _, rep2, _ = run_qc(w2, QCConfig(step_seconds=600, source_timezone="UTC",
                                        time_column="TimeStamp"))
    check("dead primary anemometer flagged constant on all 21 turbines",
          len(rep2["constant_columns"]) == 21,
          f"{len(rep2['constant_columns'])} of 21")


def test_join_families():
    print("\njoining families on (TimeStamp, StationId)")
    import os
    from qc.loaders import join_families, list_columns, pivot_stations
    root = "/tmp/hot_join_test"
    rng = np.random.default_rng(3)
    for y, mo in [(2016, 1), (2016, 2)]:
        start = pd.Timestamp(f"{y}-{mo:02d}-01")
        t = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="10min")
        os.makedirs(os.path.join(root, str(y)), exist_ok=True)
        for fam, col in [("tblSCTurGrid", "wtc_ActPower_mean"),
                         ("tblSCTurbine", "wtc_AcWindSp_mean")]:
            rows = []
            for st in range(2304510, 2304515):
                # one turbine stops reporting mechanical channels in February
                if fam == "tblSCTurbine" and st == 2304514 and mo == 2:
                    continue
                rows.append(pd.DataFrame({"TimeStamp": t, "StationId": st,
                                          col: rng.uniform(0, 2300, len(t))}))
            pd.concat(rows).to_csv(
                os.path.join(root, str(y), f"{fam}_{y}_{mo:02d}.csv"), index=False)

    check("list_columns reads names without loading the file",
          list_columns(root, "tblSCTurbine") ==
          ["TimeStamp", "StationId", "wtc_AcWindSp_mean"])

    m, rep = join_families(root, {"tblSCTurGrid": ["wtc_ActPower_mean"],
                                  "tblSCTurbine": ["wtc_AcWindSp_mean"]})
    check("join keeps every key from the larger family",
          rep["rows_after_join"] == rep["rows_per_family"]["tblSCTurGrid"],
          str(rep["rows_after_join"]))
    check("asymmetric coverage surfaces as incompleteness, not lost rows",
          rep["column_completeness"]["wtc_ActPower_mean"] == 1.0
          and 0.89 < rep["column_completeness"]["wtc_AcWindSp_mean"] < 0.91,
          str(rep["column_completeness"]))
    check("station and timestamp counts preserved",
          rep["n_stations"] == 5 and rep["n_timestamps"] == 8640,
          f"{rep['n_stations']} stations, {rep['n_timestamps']} timestamps")

    w, rw = pivot_stations(m, ["wtc_ActPower_mean", "wtc_AcWindSp_mean"])
    check("joined frame pivots to 2 variables x 5 stations",
          rw["n_columns"] == 10, str(rw["n_columns"]))

    try:
        join_families(root, {"tblSCTurGrid": ["wtc_ActPower_mean"],
                             "tblSCTurbine": ["wtc_ActPower_mean"]})
        check("absent column named clearly", False, "no error raised")
    except ValueError as e:
        check("absent column named clearly, with suggestions",
              "not present" in str(e) and "Closest matches" in str(e))

    # a genuine collision: the same channel name in two families
    for y, mo in [(2016, 1)]:
        start = pd.Timestamp(f"{y}-{mo:02d}-01")
        t = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="10min")
        for fam in ("tblAlpha", "tblBeta"):
            pd.concat([pd.DataFrame({"TimeStamp": t, "StationId": st,
                                     "shared_col": rng.uniform(0, 1, len(t))})
                       for st in range(2304510, 2304512)]).to_csv(
                os.path.join(root, str(y), f"{fam}_{y}_{mo:02d}.csv"), index=False)
    try:
        join_families(root, {"tblAlpha": ["shared_col"],
                             "tblBeta": ["shared_col"]})
        check("colliding column names rejected", False, "no error raised")
    except ValueError as e:
        check("colliding column names rejected", "collision" in str(e).lower(),
              str(e)[:70])


def test_schema_change_across_files():
    print("\nper-file schema differences are tolerated and reported")
    import os
    from qc.loaders import load_family
    root = "/tmp/hot_schema"
    os.makedirs(os.path.join(root, "2016"), exist_ok=True)
    for mo, has_extra in ((1, True), (2, False), (3, True)):
        t = pd.date_range(f"2016-{mo:02d}-01", periods=100, freq="10min")
        d = {"TimeStamp": t, "StationId": 2304510,
             "wtc_ActPower_mean": np.arange(100.0)}
        if has_extra:
            d["wtc_PwrRedLowSpeed_mean"] = np.zeros(100)
        pd.DataFrame(d).to_csv(
            os.path.join(root, "2016", f"tblSCTurbine_2016_{mo:02d}.csv"),
            index=False)

    df, rep = load_family(root, "tblSCTurbine",
                          usecols=["TimeStamp", "StationId",
                                   "wtc_ActPower_mean",
                                   "wtc_PwrRedLowSpeed_mean"])
    check("load succeeds despite the column vanishing in one file",
          len(df) == 300, str(len(df)))
    check("the column is present, NaN where the file lacked it",
          "wtc_PwrRedLowSpeed_mean" in df.columns
          and int(df["wtc_PwrRedLowSpeed_mean"].isna().sum()) == 100,
          f"{int(df['wtc_PwrRedLowSpeed_mean'].isna().sum())} NaN")
    check("the gap is reported, not silent",
          "columns_missing_in_some_files" in rep,
          str(rep.get("columns_missing_in_some_files")))

    try:
        load_family(root, "tblSCTurbine",
                    usecols=["TimeStamp", "StationId", "wtc_NotAnywhere"])
        check("a column absent from every file still raises", False)
    except ValueError as e:
        check("a column absent from every file still raises",
              "not present in any file" in str(e))


def test_mixed_timestamp_formats():
    print("\nbare-date midnights parse alongside full timestamps")
    import os
    from qc.loaders import load_family
    root = "/tmp/hot_mixed"
    os.makedirs(os.path.join(root, "2017"), exist_ok=True)
    t = pd.date_range("2017-07-01", periods=144, freq="10min")
    txt = [x.strftime("%Y-%m-%d %H:%M:%S") for x in t]
    txt[0] = "2017-07-01"            # midnight written as a bare date
    pd.DataFrame({"TimeStamp": txt, "Station": 91,
                  "ActivePower": np.arange(144.0)}
                 ).to_csv(os.path.join(root, "2017", "tblGrid_2017_07.csv"),
                          index=False)
    df, rep = load_family(root, "tblGrid")
    check("bare-date row parsed, not dropped", rep["n_rows"] == 144,
          str(rep["n_rows"]))
    check("midnight resolves to 00:00:00",
          str(df["TimeStamp"].min()) == "2017-07-01 00:00:00",
          str(df["TimeStamp"].min()))


def test_non_numeric_columns_dropped():
    print("\nnon-numeric columns are dropped, not fatal")
    n = 300
    idx = pd.date_range("2016-01-01", periods=n, freq="10min")
    df = pd.DataFrame({
        "TimeStamp": idx,
        "TimestampStation": (idx - pd.Timedelta(seconds=5)).astype(str),
        "ActivePower": np.random.default_rng(9).uniform(0, 48000, n),
        "NumericAsText": [f"{v:.2f}" for v in np.linspace(0, 50, n)],
    })
    cfg = QCConfig(step_seconds=600, source_timezone="UTC", time_column="TimeStamp")
    data, _, rep, _ = run_qc(df, cfg)
    check("second datetime column dropped",
          rep["non_numeric_columns_dropped"] == ["TimestampStation"],
          str(rep["non_numeric_columns_dropped"]))
    check("numeric-looking text column coerced, not dropped",
          "NumericAsText" in data.columns and data["NumericAsText"].notna().all())
    check("real measurement survives", "ActivePower" in data.columns)


def test_dead_column_reporting():
    print("\ndead columns are separated from the live-column quality figure")
    n = 400
    idx = pd.date_range("2016-01-01", periods=n, freq="10min")
    df = pd.DataFrame({"TimeStamp": idx,
                       "ActivePower": np.random.default_rng(4).uniform(0, 48000, n),
                       "Frequency": np.random.default_rng(5).normal(50, 0.05, n),
                       "DigitalInputBlock1": np.full(n, np.nan),
                       "WPSStatus": np.zeros(n)})
    cfg = QCConfig(step_seconds=600, source_timezone="UTC", time_column="TimeStamp",
                   constant_min_non_null=100)
    _, _, rep, _ = run_qc(df, cfg)
    check("all-null and constant columns both marked dead",
          set(rep["dead_columns"]) == {"DigitalInputBlock1", "WPSStatus"},
          str(rep["dead_columns"]))
    check("overall fraction is dragged down by dead columns",
          abs(rep["usable_as_target_fraction"] - 0.5) < 1e-9,
          f"{rep['usable_as_target_fraction']:.4f}")
    check("live-column fraction is clean",
          rep["usable_as_target_fraction_live_columns"] == 1.0,
          f"{rep['usable_as_target_fraction_live_columns']:.4f}")
    check("per-column breakdown present for every column",
          len(rep["per_column"]) == 4, str(len(rep["per_column"])))


def test_circular_variables():
    print("\ncircular variables: wraps are not spikes")
    from qc.checks import circular_diff, decompose_circular
    a = np.array([359.0, 1.0, 3.0, 358.0])
    d = circular_diff(a)
    check("359 -> 1 is +2 degrees, not -358",
          np.allclose(d, [2.0, 2.0, -5.0]), str(d))

    n = 2000
    idx = pd.date_range("2016-01-01", periods=n, freq="10min")
    rng = np.random.default_rng(21)
    yaw = np.cumsum(rng.normal(0, 3, n)) % 360.0        # wanders across the wrap
    df = pd.DataFrame({"TimeStamp": idx, "wtc_NacelPos_mean": yaw,
                       "wtc_ActPower_mean": rng.uniform(0, 2300, n)})
    base = QCConfig(step_seconds=600, source_timezone="UTC", time_column="TimeStamp")
    _, fl0, _, _ = run_qc(df, base)
    n0 = int(((fl0["wtc_NacelPos_mean"].to_numpy() & int(F.SPIKE)) != 0).sum())

    cfg = QCConfig(step_seconds=600, source_timezone="UTC", time_column="TimeStamp",
                   circular_columns=("NacelPos", "YawPos"))
    _, fl1, rep, _ = run_qc(df, cfg)
    n1 = int(((fl1["wtc_NacelPos_mean"].to_numpy() & int(F.SPIKE)) != 0).sum())
    check("wrapping yaw produces spurious spikes when untreated", n0 > 0, f"{n0}")
    check("circular column exempt from the spike test", n1 == 0, f"{n1}")
    check("exemption recorded in the report",
          rep["spike_exempt_columns"] == ["wtc_NacelPos_mean"],
          str(rep["spike_exempt_columns"]))

    # A stuck yaw encoder must still be caught: equality is well defined on a
    # circle even though differencing is not.
    stuck = df.copy()
    stuck.loc[500:600, "wtc_NacelPos_mean"] = 187.3
    _, fl2, _, _ = run_qc(stuck, QCConfig(
        step_seconds=600, source_timezone="UTC", time_column="TimeStamp",
        circular_columns=("NacelPos",), flatline_min_run=60))
    n_flat = int(((fl2["wtc_NacelPos_mean"].to_numpy() & int(F.FLATLINE)) != 0).sum())
    check("stuck yaw encoder still flagged as flatline", n_flat >= 100,
          f"{n_flat} cells")
    n_spike2 = int(((fl2["wtc_NacelPos_mean"].to_numpy() & int(F.SPIKE)) != 0).sum())
    check("and still exempt from the spike test", n_spike2 == 0, f"{n_spike2}")

    out, made = decompose_circular(df, ["NacelPos"])
    check("decomposition replaces degrees with sin/cos",
          made == ["wtc_NacelPos_mean__sin", "wtc_NacelPos_mean__cos"]
          and "wtc_NacelPos_mean" not in out.columns, str(made))
    check("sin^2 + cos^2 == 1",
          np.allclose(out["wtc_NacelPos_mean__sin"] ** 2
                      + out["wtc_NacelPos_mean__cos"] ** 2, 1.0))


def test_target_mask_semantics():
    print("\ntarget mask semantics")
    arr = np.array([F.OK, F.NIGHT_IMPUTED, F.MISSING, F.KNOWN_FAULT,
                    F.NIGHT_IMPUTED | F.SPIKE], dtype=np.uint16)
    ok = F.usable_as_target(arr)
    check("clean sample usable", ok[0])
    check("night-imputed sample IS usable (dawn ramp depends on it)", ok[1])
    check("missing sample not usable", not ok[2])
    check("known-fault sample not usable", not ok[3])
    check("spike does not disqualify a target", ok[4])


def test_known_fault_span_timezone():
    print("\nknown-fault spans are localised, not compared naively")
    idx = pd.date_range("2025-06-01 00:00", periods=4 * 288, freq="5min")
    df = pd.DataFrame({"DateTime": idx, "Optimizer 1.8.1- x": np.ones(len(idx))})
    cfg = QCConfig(step_seconds=300, source_timezone="Asia/Hong_Kong",
                   known_faults=[{"columns": ["Optimizer 1.8.1"],
                                  "start": "2025-06-02", "end": "2025-06-02 23:59"}])
    _, fl, _, _ = run_qc(df, cfg)
    kf = (fl["Optimizer 1.8.1- x"].to_numpy() & int(F.KNOWN_FAULT)) != 0
    check("fault span covers exactly one local day", 286 <= kf.sum() <= 288,
          f"{int(kf.sum())} cells")
    first_local = fl.index[np.flatnonzero(kf)[0]].tz_convert("Asia/Hong_Kong")
    check("span starts at local midnight, not UTC midnight",
          first_local.hour == 0 and first_local.day == 2, str(first_local))


def test_timezone_conversion():
    print("\ntimezone handling")
    idx = pd.date_range("2025-06-01 00:00", periods=288, freq="5min")
    df = pd.DataFrame({"DateTime": idx, "x": np.arange(288.0)})
    cfg = QCConfig(step_seconds=300, source_timezone="Asia/Hong_Kong")
    data, _, rep, _ = run_qc(df, cfg)
    check("local time converted to UTC", str(data.index[0]) == "2025-05-31 16:00:00+00:00",
          str(data.index[0]))
    check("report records the source zone", rep["source_timezone"] == "Asia/Hong_Kong")


if __name__ == "__main__":
    test_solar()
    test_pipeline()
    test_stuck_optimizer_caught_despite_night_zeros()
    test_healthy_twin_not_flagged()
    test_ramp_not_flagged_as_spike()
    test_quantized_channel_not_spiky()
    test_duplicates_and_flatline()
    test_resampling_absorbs_aliasing()
    test_screening_before_aggregation()
    test_within_bin_statistics()
    test_sentinel_magnitude_rule()
    test_hot_loader()
    test_join_families()
    test_schema_change_across_files()
    test_mixed_timestamp_formats()
    test_non_numeric_columns_dropped()
    test_dead_column_reporting()
    test_circular_variables()
    test_target_mask_semantics()
    test_known_fault_span_timezone()
    test_timezone_conversion()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
