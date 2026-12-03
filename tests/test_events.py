"""Tests for ramp event attribution.

Each case plants an event with a known cause and checks the label. The point
is that a curtailment and a wind ramp of identical magnitude must be
distinguished, since an unfiltered event set would treat them as the same
thing.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import events as E, ramps as RM  # noqa: E402

PASS, FAIL = [], []
RATED = 48300.0


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def true_curve(v):
    """A plausible 48.3 MW farm curve: cubic to rated, flat, then cut-out."""
    v = np.asarray(v, dtype=float)
    p = RATED * np.clip((v - 3.5) / (12.0 - 3.5), 0, 1) ** 3
    return np.where(v > 25.0, 0.0, p)


def test_power_curve():
    print("\nempirical power curve")
    rng = np.random.default_rng(3)
    v = np.abs(rng.normal(9, 4, 40000))
    p = true_curve(v) * rng.uniform(0.97, 1.03, 40000)
    c = E.fit_power_curve(v, p)
    check("curve covers the operating range",
          c["v_mid"].min() < 5 and c["v_mid"].max() > 15,
          f"{c['v_mid'].min():.1f}-{c['v_mid'].max():.1f} m/s")
    for vv in (6.0, 9.0, 14.0):
        got = float(E.predict_from_curve(c, vv))
        want = float(true_curve(vv))
        check(f"curve recovers {vv} m/s within 5%",
              abs(got - want) / max(want, 1) < 0.05,
              f"{got:,.0f} vs {want:,.0f} kW")
    check("thin bins dropped", int(c["n"].min()) >= 30)

    # median must resist curtailed intervals sitting far below the curve
    p_dirty = p.copy()
    hit = rng.random(40000) < 0.15
    p_dirty[hit] *= 0.2
    c2 = E.fit_power_curve(v, p_dirty)
    got = float(E.predict_from_curve(c2, 9.0))
    check("15% curtailed samples barely move the median curve",
          abs(got - float(true_curve(9.0))) / float(true_curve(9.0)) < 0.08,
          f"{got:,.0f} vs {float(true_curve(9.0)):,.0f} kW")


def _series(n, start="2016-03-01"):
    return pd.date_range(start, periods=n, freq="10min", tz="UTC")


def _attribute(power, wind, curve, thr=0.15, h=pd.Timedelta("1h")):
    r = RM.ramp_magnitude(power, h, RATED)
    ev = RM.extract_events(power, r, thr, h, RATED)
    return E.attribute_events(ev, power, wind, curve, RATED)


def test_meteorological():
    print("\na wind ramp must be labelled meteorological")
    idx = _series(120)
    v = np.concatenate([np.full(40, 11.0), np.linspace(11, 5, 20),
                        np.full(60, 5.0)])
    wind = pd.Series(v, index=idx)
    power = pd.Series(true_curve(v), index=idx)
    curve = E.fit_power_curve(np.abs(np.random.default_rng(1).normal(9, 4, 40000)),
                              true_curve(np.abs(np.random.default_rng(1)
                                                .normal(9, 4, 40000))))
    ev = _attribute(power, wind, curve)
    check("at least one event found", len(ev) > 0, f"{len(ev)}")
    if len(ev):
        down = ev[ev["direction"] == "down"]
        check("labelled meteorological",
              bool((down["cause"] == "meteorological").any()),
              str(list(down["cause"])))
        check("explained fraction near 1",
              0.6 <= float(down["explained_fraction"].median()) <= 1.6,
              f"{float(down['explained_fraction'].median()):.3f}")


def test_curtailment():
    print("\ncurtailment: power falls, wind does not")
    idx = _series(120)
    v = np.full(120, 11.0)                      # wind rock steady
    p = true_curve(v).copy()
    p[45:] *= 0.15                              # setpoint cut
    ev = _attribute(pd.Series(p, index=idx), pd.Series(v, index=idx),
                    E.fit_power_curve(
                        np.abs(np.random.default_rng(2).normal(9, 4, 40000)),
                        true_curve(np.abs(np.random.default_rng(2)
                                          .normal(9, 4, 40000)))))
    check("event found", len(ev) > 0, f"{len(ev)}")
    if len(ev):
        check("labelled operational, not meteorological",
              bool((ev["cause"] == "operational").all()),
              str(list(ev["cause"])))
        check("wind explains ~none of the change",
              abs(float(ev["explained_fraction"].iloc[0])) < 0.30,
              f"{float(ev['explained_fraction'].iloc[0]):.4f}")


def test_cut_out():
    print("\nstorm cut-out")
    idx = _series(120)
    v = np.concatenate([np.linspace(18, 27, 50), np.full(70, 27.0)])
    p = true_curve(v)
    ev = _attribute(pd.Series(p, index=idx), pd.Series(v, index=idx),
                    E.fit_power_curve(
                        np.abs(np.random.default_rng(5).normal(12, 6, 60000)),
                        true_curve(np.abs(np.random.default_rng(5)
                                          .normal(12, 6, 60000)))))
    check("event found", len(ev) > 0, f"{len(ev)}")
    if len(ev):
        down = ev[ev["direction"] == "down"]
        check("labelled cut_out, not operational",
              bool((down["cause"] == "cut_out").all()),
              str(list(down["cause"])))
        check("wind_max recorded above the stop threshold",
              float(down["wind_max"].max()) >= E.CUT_OUT_MS,
              f"{float(down['wind_max'].max()):.1f} m/s")


def test_shutdown_vs_curtailment():
    print("\nfarm shutdown is not curtailment")
    idx = _series(120)
    v = np.full(120, 11.0)                       # wind steady throughout
    p = true_curve(v).copy()
    p[45:] = 0.0                                 # whole farm off
    curve = E.fit_power_curve(
        np.abs(np.random.default_rng(6).normal(9, 4, 40000)),
        true_curve(np.abs(np.random.default_rng(6).normal(9, 4, 40000))))
    power, wind = pd.Series(p, index=idx), pd.Series(v, index=idx)
    r = RM.ramp_magnitude(power, pd.Timedelta("1h"), RATED)
    ev = RM.extract_events(power, r, 0.15, pd.Timedelta("1h"), RATED)

    stopped = pd.Series(np.where(np.arange(120) >= 45, 0.90, 0.0), index=idx)
    out = E.attribute_events(ev, power, wind, curve, RATED,
                             stopped_frac=stopped)
    check("a farm switched off is labelled shutdown, not operational",
          bool((out["cause"] == "shutdown").all()), str(list(out["cause"])))
    check("the stopped fraction is recorded",
          float(out["stopped_frac_max"].max()) >= 0.9)

    # the same power drop with the farm still running is curtailment
    p2 = true_curve(v).copy()
    p2[45:] *= 0.15
    power2 = pd.Series(p2, index=idx)
    ev2 = RM.extract_events(power2, RM.ramp_magnitude(
        power2, pd.Timedelta("1h"), RATED), 0.15, pd.Timedelta("1h"), RATED)
    out2 = E.attribute_events(ev2, power2, wind, curve, RATED,
                              stopped_frac=pd.Series(0.0, index=idx))
    check("the same drop with machines running stays operational",
          bool((out2["cause"] == "operational").all()), str(list(out2["cause"])))
    check("omitting the stopped series leaves the old behaviour",
          bool((E.attribute_events(ev, power, wind, curve, RATED)["cause"]
                == "operational").all()))


def test_negligible_and_undefined():
    print("\nsmall and unattributable changes")
    idx = _series(60)
    v = np.full(60, 9.0)
    p = true_curve(v)
    ev = pd.DataFrame({"direction": ["down"], "onset": [idx[10]],
                       "ramp_end": [idx[16]]})
    out = E.attribute_events(ev, pd.Series(p, index=idx),
                             pd.Series(v, index=idx),
                             E.fit_power_curve(v, p, min_per_bin=1), RATED)
    check("a change under 2% of rated is negligible, not forced into a label",
          out["cause"].iloc[0] == "negligible", out["cause"].iloc[0])

    empty = E.attribute_events(
        pd.DataFrame({"direction": ["down"], "onset": [idx[0]],
                      "ramp_end": [idx[1]]}),
        pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")),
        pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")),
        pd.DataFrame(), RATED)
    check("no data in the window gives undefined",
          empty["cause"].iloc[0] == "undefined", empty["cause"].iloc[0])


def test_farm_context():
    print("\nper-turbine collapse to farm context")
    idx = _series(50)
    wind = pd.DataFrame({f"t{i}": np.full(50, 9.0) for i in range(21)}, index=idx)
    wind["t0"] = 0.01                       # one dead anemometer
    power = pd.DataFrame({f"t{i}": np.full(50, 1000.0) for i in range(21)},
                         index=idx)
    pitch = pd.DataFrame({f"t{i}": np.full(50, 1.0) for i in range(21)}, index=idx)
    pitch.loc[:, ["t1", "t2"]] = 97.0       # two feathered
    ctx = E.farm_context(power, wind, pitch)
    check("median wind ignores the dead anemometer",
          abs(float(ctx["wind"].iloc[0]) - 9.0) < 1e-9,
          f"{float(ctx['wind'].iloc[0]):.3f} m/s (mean would be "
          f"{float(wind.iloc[0].mean()):.3f})")
    check("farm power sums the turbines",
          abs(float(ctx["power"].iloc[0]) - 21000.0) < 1e-9)
    check("feathered fraction is 2 of 21",
          abs(float(ctx["feathered"].iloc[0]) - 2 / 21) < 1e-9,
          f"{float(ctx['feathered'].iloc[0]):.4f}")
    check("availability is 1.0 when all report",
          abs(float(ctx["availability"].iloc[0]) - 1.0) < 1e-9)


def test_curtailment_indicators():
    print("\nindependent curtailment evidence")
    idx = _series(60)
    n_turb = 21
    ref = pd.DataFrame({f"t{i}": np.full(60, 2300.0) for i in range(n_turb)},
                       index=idx)
    act = pd.DataFrame({f"t{i}": np.full(60, 1500.0) for i in range(n_turb)},
                       index=idx)
    raw = act.copy()
    red = pd.DataFrame({f"t{i}": np.zeros(60) for i in range(n_turb)}, index=idx)

    ind = E.curtailment_indicators(2300.0, ref, act, raw, red)
    check("no evidence when nothing is curtailed",
          float(ind["any_frac"].max()) == 0.0, f"{float(ind['any_frac'].max())}")

    # 8 of 21 turbines put on a 40% setpoint, delivering less than available
    hit = [f"t{i}" for i in range(8)]
    ref.loc[idx[20:40], hit] = 920.0
    act.loc[idx[20:40], hit] = 900.0
    red.loc[idx[20:40], hit] = 1.0
    ind = E.curtailment_indicators(2300.0, ref, act, raw, red)
    check("setpoint fraction is 8 of 21 during the window",
          abs(float(ind["setpoint_frac"].max()) - 8 / 21) < 1e-9,
          f"{float(ind['setpoint_frac'].max()):.4f}")
    check("raw-excess fraction agrees", 
          abs(float(ind["raw_excess_frac"].max()) - 8 / 21) < 1e-9,
          f"{float(ind['raw_excess_frac'].max()):.4f}")
    check("reduction flag agrees",
          abs(float(ind["pwrred_frac"].max()) - 8 / 21) < 1e-9)
    check("evidence is zero outside the window",
          float(ind["any_frac"].iloc[0]) == 0.0)

    # a stopped turbine must not read as curtailed
    act2 = act.copy(); act2.loc[:, hit] = 5.0
    ind2 = E.curtailment_indicators(2300.0, None, act2, raw, None)
    check("a parked turbine is not counted as curtailed",
          float(ind2["raw_excess_frac"].max()) == 0.0,
          f"{float(ind2['raw_excess_frac'].max())}")

    # the pivot names the same turbine differently in each family
    raw_p = raw.copy()
    raw_p.columns = [f"wtc_RawPower_mean__{c}" for c in raw.columns]
    act_p = act.copy()
    act_p.columns = [f"wtc_ActPower_mean__{c}" for c in act.columns]
    ind3 = E.curtailment_indicators(2300.0, None, act_p, raw_p, None)
    check("station alignment survives differing column prefixes",
          "raw_excess_frac" in ind3.columns
          and abs(float(ind3["raw_excess_frac"].max()) - 8 / 21) < 1e-9,
          f"{float(ind3['raw_excess_frac'].max()):.4f}")
    try:
        E.curtailment_indicators(
            2300.0, None, act_p,
            raw.rename(columns={c: f"other__{i}" for i, c in
                                enumerate(raw.columns)}), None)
        check("unmatched station keys raise rather than drop silently", False)
    except ValueError as ex:
        check("unmatched station keys raise rather than drop silently",
              "station keys" in str(ex))

    # a setpoint of zero is a STOP, not a curtailment
    ref_stop = pd.DataFrame({f"t{i}": np.full(60, 2300.0)
                             for i in range(n_turb)}, index=idx)
    ref_stop.loc[idx[20:40], hit] = 0.0
    ind_stop = E.curtailment_indicators(2300.0, ref_stop, act, raw, None)
    check("a zero setpoint does not count as curtailment",
          float(ind_stop["setpoint_frac"].max()) == 0.0,
          f"{float(ind_stop['setpoint_frac'].max())}")
    check("but it is reported as stopped",
          abs(float(ind_stop["stopped_frac"].max()) - 8 / 21) < 1e-9,
          f"{float(ind_stop['stopped_frac'].max()):.4f}")
    check("stopped turbines never drive the pooled verdict",
          float(ind_stop["any_frac"].max()) == 0.0)

    # a partial setpoint IS curtailment
    ref_part = ref_stop.copy()
    ref_part.loc[idx[20:40], hit] = 1200.0
    ind_part = E.curtailment_indicators(2300.0, ref_part, act, raw, None)
    check("a setpoint between zero and rated IS curtailment",
          abs(float(ind_part["setpoint_frac"].max()) - 8 / 21) < 1e-9,
          f"{float(ind_part['setpoint_frac'].max()):.4f}")

    # the real channel is a kW limit, not a 0/1 flag
    limit = pd.DataFrame({f"t{i}": np.full(60, 2300.0) for i in range(n_turb)},
                         index=idx)
    limit.loc[idx[20:40], hit] = 2100.0          # reduction commanded
    ind_lim = E.curtailment_indicators(2300.0, None, act, raw, limit)
    check("a kW limit channel is detected as a limit, not a flag",
          ind_lim.attrs.get("pwrred_mode") == "limit",
          str(ind_lim.attrs.get("pwrred_mode")))
    check("a limit at rated is NOT active",
          float(ind_lim["pwrred_frac"].iloc[0]) == 0.0,
          f"{float(ind_lim['pwrred_frac'].iloc[0])}")
    check("a limit below rated IS active on the right turbines",
          abs(float(ind_lim["pwrred_frac"].max()) - 8 / 21) < 1e-9,
          f"{float(ind_lim['pwrred_frac'].max()):.4f}")
    check("a 0/1 flag channel is still handled as a flag",
          E.curtailment_indicators(2300.0, None, act, raw, red
                                   ).attrs.get("pwrred_mode") == "flag")

    check("omitted channels give no indicator, not a false one",
          "setpoint_frac" not in E.curtailment_indicators(
              2300.0, None, act, raw, None).columns)


def test_verify_causes():
    print("\ncross-tabulating cause against independent evidence")
    idx = _series(60)
    ind = pd.DataFrame({"any_frac": np.zeros(60)}, index=idx)
    ind.loc[idx[20:30], "any_frac"] = 0.6          # a real curtailment window
    ev = pd.DataFrame({
        "cause": ["meteorological", "operational"],
        "onset": [idx[2], idx[22]],
        "ramp_end": [idx[8], idx[28]]})
    tab = E.verify_causes(ev, ind)
    check("the meteorological event shows no curtailment evidence",
          int(tab.loc["meteorological", "n_curtailed"]) == 0)
    check("the operational event does",
          int(tab.loc["operational", "n_curtailed"]) == 1)
    check("percentages reported",
          float(tab.loc["operational", "pct_curtailed"]) == 100.0)
    check("per-indicator medians reported, not only a pooled number",
          any(c.startswith("med_") for c in tab.columns), str(list(tab.columns)))

    # RawPower's meaning is unverified, so it must not drive the verdict alone
    ind2 = pd.DataFrame({"raw_excess_frac": np.full(60, 0.9),
                         "setpoint_frac": np.zeros(60),
                         "pwrred_frac": np.zeros(60)}, index=idx)
    ind2["any_frac"] = ind2[["setpoint_frac", "pwrred_frac"]].max(axis=1)
    tab2 = E.verify_causes(ev, ind2)
    check("raw-excess alone does not mark an event curtailed",
          int(tab2["n_curtailed"].sum()) == 0,
          f"{int(tab2['n_curtailed'].sum())} of {int(tab2['n'].sum())}")

    check("a single turbine on setpoint is below threshold",
          E.verify_causes(ev, ind.assign(any_frac=1 / 21)).loc[
              "operational", "n_curtailed"] == 0)


def test_pv_attribution():
    print("\nPV events: sunrise is not weather")
    from features import solar as S
    from qc.solar import solar_position
    idx = pd.date_range("2024-06-01", periods=4 * 96, freq="15min",
                        tz="Asia/Hong_Kong")
    sp = solar_position(idx.tz_convert("UTC"), S.SITE_LAT, S.SITE_LON)
    el = sp["elevation"].to_numpy()
    cs = S.clearsky_ghi_haurwitz(el)

    clear = pd.Series(cs, index=idx)
    resp = 3.818 * 0.20                       # aperture x efficiency
    power = pd.Series(np.clip(cs * resp, 0, None), index=idx)
    poa = clear.copy()

    h = pd.Timedelta("1h")
    r = RM.ramp_magnitude(power, h, 830.0)
    ev = RM.extract_events(power, r, 0.10, h, 830.0)
    fit = E.fit_irradiance_response(poa.to_numpy(), power.to_numpy())
    check("irradiance response recovered",
          abs(fit - resp) / resp < 0.02, f"{fit:.4f} vs {resp:.4f}")

    out = E.attribute_pv_events(ev, power, poa, clear, fit)
    check("a cloudless day's ramps are all diurnal, not weather",
          bool((out["cause"] == "diurnal").all()), str(out["cause"].unique()))

    # now a cloud: irradiance departs from clear-sky mid-morning
    cloudy = cs.copy()
    cloudy[40:52] *= 0.25
    poa2 = pd.Series(cloudy, index=idx)
    power2 = pd.Series(np.clip(cloudy * resp, 0, None), index=idx)
    ev2 = RM.extract_events(power2, RM.ramp_magnitude(power2, h, 830.0),
                            0.10, h, 830.0)
    out2 = E.attribute_pv_events(ev2, power2, poa2, clear, fit)
    check("a cloud passage produces cloud-labelled events",
          "cloud" in set(out2["cause"]), str(sorted(set(out2["cause"]))))

    # an inverter trip: power falls, irradiance does not
    power3 = pd.Series(np.clip(cs * resp, 0, None), index=idx)
    power3.iloc[140:] = 0.0
    ev3 = RM.extract_events(power3, RM.ramp_magnitude(power3, h, 830.0),
                            0.10, h, 830.0)
    out3 = E.attribute_pv_events(ev3, power3, poa, clear, fit)
    check("an outage with full sun is operational, not weather",
          "operational" in set(out3["cause"]), str(sorted(set(out3["cause"]))))


if __name__ == "__main__":
    for t in (test_power_curve, test_meteorological, test_curtailment,
              test_cut_out, test_shutdown_vs_curtailment,
          test_negligible_and_undefined, test_farm_context,
          test_curtailment_indicators, test_verify_causes,
          test_pv_attribution):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
