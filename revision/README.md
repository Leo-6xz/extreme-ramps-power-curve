# Revision analyses for NXENER-D-26-02823

Drop `revision/` and `tests/test_revision.py` into the project root. Pure
numpy/scipy/pandas except `pcmci_power.simulate`, which needs tigramite.

    python tests/test_revision.py          # 11 tests, ~3 s; all must pass

| module | analysis | answers |
|---|---|---|
| `skill.py` | A1 skill against every reference, per fold and horizon, strongest named | R1.3, R1.4 |
| `stats_tests.py` | A2 Diebold-Mariano (Andrews HAC, HLN) and Clark-West | R1.4, R1.5 |
| `physics_features.py` | A3 physics-derived wind features (p_curve, dP/dv, curve trend, off-curve, rho, P_aero) | R1.2 |
| `detection.py` | A4 rule-based ramp alarms; A5 out-of-sample CSI threshold; metric definitions | R2.6, R2.7 |
| `cubico.py` | A6 Kelmarsh and Penmanshiel loader | R2.3 |
| `pcmci_power.py` | A7 shortest testable lag and minimum detectable lagged effect | R2.4 |

Measured, not assumed (see each module's docstring):

- Diebold-Mariano with Andrews' bandwidth holds size at 0.056-0.063
  (nominal 0.05) at 17,000 rows and six overlapping steps. The T-only
  Newey-West rule gave 0.122 and an i.i.d. variance 0.49.
- Against a NESTED reference, plain DM rejects at 0.03: it is conservative.
  Section 11.9 of the submitted manuscript says it over-rejects; that is
  backwards and is corrected in the revision.
- Table 14's "alarms per event" is ALL alarms per event; the text calls it
  false alarms. At p90 the false-alarm figure is about 2.0, not 2.5.

Runners that wire these into run_model.py, run_ablation.py, run_causal.py
and the ramp/regime pipeline are written against the project code once it
is available here.
