"""Ramp detection metrics, out-of-sample thresholds, and rule-based alarms.

Revision analyses A5 (Reviewer 2, comment 7) and A4 (Reviewer 2, comment 6).

DEFINITIONS, stated once because the submitted manuscript did not:

  An EVENT at origin t is |R(t,H)| >= tau, tau the ramp threshold (p90, p95,
  p99 of |R| on the fold's training partition).
  An ALARM is p_ramp(t) >= theta, where p_ramp = P(up) + P(down) from the
  classification head and theta is the DECISION threshold.

      POD  = hits / events                     (probability of detection)
      FAR  = false alarms / alarms             (false alarm RATIO)
      CSI  = hits / (hits + misses + false alarms)
      alarms per event        = alarms / events           (ALL alarms)
      false alarms per event  = false alarms / events

  The submitted Table 14 column "alarms per event" reconciles with its own
  POD, FAR and CSI only as ALL alarms per event: at p90, POD 0.478 and 2.5
  alarms per event give FAR 2.02/2.5 = 0.81 and CSI 0.478/3.02 = 0.158, as
  tabulated. The text calls the same 2.5 "false alarms per real event";
  the false-alarm figure is about 2.0. Both are reported here, by name.

  "Raw CSI" in the submitted Table 14 is CSI at the classifier's default
  decision. "CSI at optimum" is CSI at the theta that maximizes CSI. If that
  theta is chosen ON THE TEST FOLD it is an in-sample optimum and an upper
  bound. `out_of_sample` chooses theta on a calibration slice that precedes
  the test fold, and applies it unchanged: the only version that is a
  forecast.

RULE-BASED ALARMS (A4) operationalize the hypotheses the paper tests, so
detection is compared against something that could in principle detect
ramps, not only against references that detect nothing by construction:

  high_wind      wind speed at origin >= 20 m/s  (the extreme-wind premise)
  rapid_change   |wind change over the past hour| >= threshold
  sensitivity    |P_curve(v + dv) - P_curve(v)| >= threshold
                 i.e. the power change the fitted curve implies if the past
                 hour's wind trend continues. The paper's mechanism as a rule.
  trend          |P(t) - P(t-H)| / P_rated >= threshold  (the ramp continues)

Every rule threshold except the premise's 20 m/s is chosen on the
calibration slice by the same CSI criterion as the model's theta, so no
competitor is handicapped by an arbitrary cut.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class Scores:
    hits: int
    misses: int
    false_alarms: int
    events: int
    alarms: int
    pod: float
    far: float
    csi: float
    alarms_per_event: float          # ALL alarms / events
    false_alarms_per_event: float    # false alarms / events

    def as_dict(self):
        return asdict(self)


def scores(alarm, event) -> Scores:
    alarm = np.asarray(alarm, dtype=bool)
    event = np.asarray(event, dtype=bool)
    if alarm.shape != event.shape:
        raise ValueError("alarm and event must be aligned row for row")
    h = int((alarm & event).sum())
    m = int((~alarm & event).sum())
    f = int((alarm & ~event).sum())
    ev, al = h + m, h + f
    nan = float("nan")
    return Scores(h, m, f, ev, al,
                  pod=h / ev if ev else nan,
                  far=f / al if al else nan,
                  csi=h / (h + m + f) if (h + m + f) else nan,
                  alarms_per_event=al / ev if ev else nan,
                  false_alarms_per_event=f / ev if ev else nan)


def curve(score, event, thetas=None):
    """CSI, POD, FAR over a grid of decision thresholds on a continuous score."""
    score = np.asarray(score, dtype=float)
    ok = np.isfinite(score)
    score, event = score[ok], np.asarray(event, dtype=bool)[ok]
    if thetas is None:
        qs = np.unique(np.quantile(score, np.linspace(0.0, 0.999, 400)))
        thetas = qs
    rows = []
    for th in thetas:
        s = scores(score >= th, event)
        rows.append((float(th), s.pod, s.far, s.csi, s.alarms_per_event,
                     s.false_alarms_per_event))
    return np.array(rows)   # theta, pod, far, csi, alarms/event, FA/event


def best_theta(score, event, thetas=None) -> float:
    c = curve(score, event, thetas)
    if not np.isfinite(c[:, 3]).any():
        return float("nan")
    return float(c[np.nanargmax(c[:, 3]), 0])


def out_of_sample(score_cal, event_cal, score_test, event_test):
    """Choose theta on the calibration slice; apply it unchanged to test.

    Returns (theta, out-of-sample Scores, oracle Scores at the test-optimal
    theta). The oracle is reported only as an upper bound.
    """
    th = best_theta(score_cal, event_cal)
    oos = scores(np.asarray(score_test) >= th, event_test)
    th_star = best_theta(score_test, event_test)
    oracle = scores(np.asarray(score_test) >= th_star, event_test)
    return th, oos, oracle


# --------------------------------------------------------------------------
# rule-based alarms: each returns a continuous SCORE, so the same
# calibration-slice threshold selection applies to all of them
# --------------------------------------------------------------------------
def score_high_wind(v):
    return np.asarray(v, dtype=float)


def score_rapid_change(dv_1h):
    return np.abs(np.asarray(dv_1h, dtype=float))


def score_sensitivity(v, dv_1h, curve_fn):
    """|P_curve(v + dv) - P_curve(v)| with curve_fn fitted on TRAINING rows."""
    v = np.asarray(v, dtype=float)
    dv = np.asarray(dv_1h, dtype=float)
    return np.abs(curve_fn(v + dv) - curve_fn(v))


def score_trend(p_norm_now, p_norm_lag):
    return np.abs(np.asarray(p_norm_now, float) - np.asarray(p_norm_lag, float))


def evaluate_rules(cal: dict, test: dict, curve_fn, v_storm: float = 20.0):
    """Score every rule out of sample. `cal` and `test` hold aligned arrays:
    v, dv_1h, p_norm_now, p_norm_lag, event. Returns {rule: (theta, Scores)}.

    high_wind is reported twice: at the premise's fixed 20 m/s, and with
    its threshold tuned like every other rule, so the premise is given its
    best chance rather than a strawman.
    """
    out = {}
    s_test = score_high_wind(test["v"])
    out["high_wind (20 m/s)"] = (v_storm, scores(s_test >= v_storm,
                                                 test["event"]))
    builders = {
        "high_wind (tuned)": lambda d: score_high_wind(d["v"]),
        "rapid_change": lambda d: score_rapid_change(d["dv_1h"]),
        "sensitivity": lambda d: score_sensitivity(d["v"], d["dv_1h"],
                                                   curve_fn),
        "trend": lambda d: score_trend(d["p_norm_now"], d["p_norm_lag"]),
    }
    for name, f in builders.items():
        th, oos, _ = out_of_sample(f(cal), cal["event"], f(test),
                                   test["event"])
        out[name] = (th, oos)
    return out


def consistent(values, cv_max: float = 0.30, ratio_max: float = 3.0) -> bool:
    """The manuscript's fold-consistency criterion (Section 10.4)."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size < 2 or np.any(v <= 0):
        return False
    return (v.std(ddof=1) / v.mean() <= cv_max) and (v.max() / v.min()
                                                     <= ratio_max)
