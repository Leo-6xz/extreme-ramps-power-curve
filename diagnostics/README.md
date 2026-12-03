# diagnostics/

One-off investigations. **Not maintained code.** Each answered one question at
one moment, against the data as it stood then, and several encode findings
that were expensive to reach. They are kept for provenance, not for reuse: a
script here may not run against the current pipeline, and that is acceptable.

Two files are different from the rest. They are **evidence**, not
investigations, and they are the only artefacts supporting claims a referee
may ask about. **The data archive is licence-restricted (CSIRO DOI
102.100.100/384938, attribution and non-commercial), so a third party cannot
regenerate them.** That is why a run output is committed here when the
project's own rules would normally exclude it as reproducible.

## `regime_check.txt` — evidence for three corrected claims

Output of `run_regimes.py --site hot --events ramps_hot_all/ramp_events.csv`.
It is the sole record of three things the manuscript asserts:

1. **The wind-change band thresholds**, p75 = 1.49 and p95 = 3.10 m/s per
   hour, fitted on the training partition. These define `steady`, `moderate`
   and `rapid` in `features/regimes.py`.

2. **The steep-region joint distribution**: 1,080 events below 1.49 m/s, 650
   between, 420 at or above 3.10. This is the evidence for Section VII-D and
   claims C18 and C18b. It matters because the manuscript previously argued
   the same point by pairing the p95 of wind change with the p99 of ramp
   magnitude, which are marginal percentiles of different distributions on
   different partitions and establish nothing about any event. The
   cross-tabulation is the only structure in the study where the same rows
   carry both quantities. See HANDOFF 9.2 and 9k.3.

3. **The 2,758 versus 2,754 discrepancy**, queried in review. The line
   `4 of 2758 event onsets fall outside the regime index and are excluded`
   is its provenance: Table III counts all events, Tables V and VI count
   those that carry a regime label. The footnote in those tables says this;
   this file is why it is true.

It also records that `cut_out` holds 2 events and `storm` 22, which is why
neither supports a held-out performance claim, and that the storm regime
contains exactly one meteorological ramp, which is the paper's central
finding stated in its rawest form.

## `patch_fig15.py` — a spent migration, kept for what it records

Already applied; `make_figures.py` carries the result. Do not run it again,
and expect its anchor to fail if you do.

It is kept because its comment holds a finding recorded nowhere else: the
Figure 15 annotation computed its parameter ratio from a **fold-averaged**
smallest parameter count of 349.33 rather than 349, giving 204x where the
text said 205x. The arm and family counts in the same annotation were
hardcoded. All three now compute from the data, and the figure prints what it
drew so the number can be checked against the text without opening the image.

The general point, which is why this is in the repository rather than
deleted: **an annotation is a claim.** It is rendered into an image, read by
reviewers, and never checked by anything. Two of this project's errors were a
figure and its text disagreeing while both were individually defensible.
