"""Per-observation quality flags (PART V).

Flags are a bitmask stored in one uint16 column per data column, so several
conditions can hold at once and none of them overwrite the data. The raw value
is never modified by a check; only `impute_night_zero` writes values, and it
records NIGHT_IMPUTED when it does.
"""

from __future__ import annotations

import numpy as np

OK = np.uint16(0)
MISSING = np.uint16(1 << 0)        # value absent in the source
SENTINEL = np.uint16(1 << 1)        # matched a documented missing-data sentinel
OUT_OF_RANGE = np.uint16(1 << 2)        # outside the configured physical bounds
FLATLINE = np.uint16(1 << 3)        # inside a run of identical values
SPIKE = np.uint16(1 << 4)        # step exceeded k * IQR against neighbours
CONSTANT_COLUMN = np.uint16(1 << 5)        # whole column constant (unequipped slot)
NIGHT_IMPUTED = np.uint16(1 << 6)        # value written as 0 from solar geometry
STALE = np.uint16(1 << 7)        # held value older than max_age_s
DUPLICATE_TIME = np.uint16(1 << 8)        # duplicated timestamp
KNOWN_FAULT = np.uint16(1 << 9)        # inside a config-declared fault span
INCONSISTENT = np.uint16(1 << 10)       # failed inter-channel consistency test
LONG_OUTAGE = np.uint16(1 << 11)       # inside a gap classified as a long outage

NAMES = {
    MISSING: "MISSING",
    SENTINEL: "SENTINEL",
    OUT_OF_RANGE: "OUT_OF_RANGE",
    FLATLINE: "FLATLINE",
    SPIKE: "SPIKE",
    CONSTANT_COLUMN: "CONSTANT_COLUMN",
    NIGHT_IMPUTED: "NIGHT_IMPUTED",
    STALE: "STALE",
    DUPLICATE_TIME: "DUPLICATE_TIME",
    KNOWN_FAULT: "KNOWN_FAULT",
    INCONSISTENT: "INCONSISTENT",
    LONG_OUTAGE: "LONG_OUTAGE",
}

# Flags that disqualify an observation from being used as a forecasting target.
# NIGHT_IMPUTED is deliberately NOT here: a physically imputed night zero is a
# valid target and is required for the dawn ramp to exist at all.
TARGET_DISQUALIFYING = (
    MISSING | SENTINEL | OUT_OF_RANGE | CONSTANT_COLUMN
    | KNOWN_FAULT | INCONSISTENT | LONG_OUTAGE
)


def describe(mask: int) -> list[str]:
    """Human-readable list of the flags set in `mask`."""
    return [n for bit, n in NAMES.items() if mask & int(bit)]


def usable_as_target(flag_array: np.ndarray) -> np.ndarray:
    """Boolean mask of observations fit to be a forecasting target."""
    return (flag_array & TARGET_DISQUALIFYING) == 0
