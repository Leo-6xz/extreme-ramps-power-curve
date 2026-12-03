"""Tests for the TFT wrapper.

The TFT itself is pytorch_forecasting's and is not tested here. What IS tested
is the boundary where the library makes leakage easy: declaring an observed
variable as known-in-future. Nothing in the library objects to that, and the
resulting numbers would look excellent.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import tft as T  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def frame(n=400):
    idx = pd.date_range("2016-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(2)
    hod = idx.hour + idx.minute / 60.0
    return pd.DataFrame({
        "power_now": rng.normal(0, 1, n),
        "wind_now": rng.normal(0, 1, n),
        "tod_sin": np.sin(2 * np.pi * hod / 24),
        "tod_cos": np.cos(2 * np.pi * hod / 24),
        "post_2022_09": np.zeros(n),
    }, index=idx), pd.Series(rng.normal(0, 1, n), index=idx)


def test_known_covariate_check():
    print("\ndeclaring an observed variable known-in-future is LEAKAGE")
    X, y = frame()
    long = T.to_long_frame(X, y)

    ok = T.verify_known_covariates(long, ["tod_sin", "tod_cos",
                                          "post_2022_09"])
    check("clock-derived covariates pass", ok["ok"], str(ok["offenders"]))

    bad = T.verify_known_covariates(long, ["tod_sin", "power_now"])
    check("an OBSERVED variable declared known is caught", not bad["ok"],
          str(bad["offenders"]))
    check("and the reason names the problem",
          "cannot be known" in bad["reasons"]["power_now"])

    absent = T.verify_known_covariates(long, ["not_a_column"])
    check("a missing column is caught too", not absent["ok"])


def test_long_frame():
    print("\nlong format uses a TIME-derived index, not row position")
    X, y = frame(200)
    long = T.to_long_frame(X, y)
    check("time_idx is contiguous on a gapless series",
          bool((long["time_idx"].diff().dropna() == 1).all()))
    check("target carried through", "target" in long.columns)
    check("a group id is added", set(long["series"]) == {"s0"})

    holed = X.drop(X.index[50:60])
    lh = T.to_long_frame(holed, y.drop(y.index[50:60]))
    gaps = lh["time_idx"].diff().dropna()
    check("a gap leaves a JUMP in time_idx, not a silent renumber",
          bool((gaps > 1).any()),
          f"max step {int(gaps.max())} — rows are absent, not relabelled")
    check("and the index still spans the original range",
          int(lh["time_idx"].max()) == 199, str(int(lh["time_idx"].max())))


def test_build_dataset_refuses_leakage():
    print("\nthe dataset builder refuses a leaky known/unknown split")
    X, y = frame()
    long = T.to_long_frame(X, y)
    if not T.have_tft():
        try:
            T.build_dataset(long, 24, 1, ["tod_sin"], ["power_now"])
            check("absence of pytorch-forecasting is explicit", False)
        except ImportError as e:
            check("absence of pytorch-forecasting is explicit",
                  "pip install pytorch-forecasting" in str(e))
            check("and it says the TFT is not reimplemented",
                  "NOT reimplemented" in str(e))
        return
    try:
        T.build_dataset(long, 24, 1, ["tod_sin", "wind_now"], ["power_now"])
        check("a leaky known list is refused", False)
    except ValueError as e:
        check("a leaky known list is refused", "leakage" in str(e))
    ds = T.build_dataset(long, 24, 1, ["tod_sin", "tod_cos"],
                         ["power_now", "wind_now"])
    check("a clean split builds a dataset", ds is not None)


def test_decoder_timestamp_formula():
    """The decoder timestamp is time + sequence_length - 1.

    There is no `time_idx_last` column on the index; assuming one made the
    first TFT run fall back to POSITIONAL alignment across a span with gaps,
    which would pair the wrong instants and inflate RMSE. The formula is
    checked here against the library's own index so a version change that
    renames these columns fails loudly.
    """
    print("\ndecoder timestamps are derived, not assumed")
    if not T.have_tft():
        check("skipped: pytorch-forecasting absent", True)
        return
    X, y = frame(300)
    long = T.to_long_frame(X, y)
    enc = 24
    ds = T.build_dataset(long, enc, 1, ["tod_sin", "tod_cos"],
                         ["power_now", "wind_now"])
    idx = ds.index
    check("the index carries `time` and `sequence_length`",
          {"time", "sequence_length"} <= set(idx.columns),
          str(list(idx.columns)))
    check("there is NO time_idx_last column to rely on",
          "time_idx_last" not in idx.columns)

    dec = idx["time"].to_numpy() + idx["sequence_length"].to_numpy() - 1
    check("the first decoder step is one encoder length in",
          int(dec[0]) == enc, f"{int(dec[0])} vs encoder length {enc}")
    check("decoder timestamps are strictly increasing",
          bool((np.diff(dec) > 0).all()))
    check("and never exceed the data",
          int(dec.max()) <= int(long["time_idx"].max()),
          f"{int(dec.max())} vs {int(long['time_idx'].max())}")


def test_clock_derived_list_is_conservative():
    print("\nthe clock-derived allowlist is explicit, not inferred")
    check("power is not on it", "power_now" not in T.CLOCK_DERIVED)
    check("wind is not on it", "wind_now" not in T.CLOCK_DERIVED)
    check("calendar terms are", {"tod_sin", "doy_cos"} <= set(T.CLOCK_DERIVED))
    check("solar geometry is", "solar_elevation" in T.CLOCK_DERIVED)
    check("the regime indicator is, being a function of the date",
          "post_2022_09" in T.CLOCK_DERIVED)


if __name__ == "__main__":
    for t in (test_known_covariate_check, test_long_frame,
              test_build_dataset_refuses_leakage,
              test_decoder_timestamp_formula,
              test_clock_derived_list_is_conservative):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
