"""Tests for the LSTM and TCN baselines.

The property that matters most is CAUSALITY of the convolution: a TCN with
symmetric padding sees one step into the future, and no train/test split can
detect that because the leak happens inside the layer. It is tested directly
by checking that changing a future input cannot change a past output.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import sequence as S  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_windowing():
    print("\nwindowing aligns targets to the END of each window")
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = np.arange(20, dtype=float)
    Xw, yw, off = S.make_windows(X, y, 5)
    check("one window per usable row", Xw.shape == (16, 5, 2), str(Xw.shape))
    check("offset equals window minus one", off == 4, str(off))
    check("the target is the row at the window's END", yw[0] == 4.0,
          f"{yw[0]} should be y[4]")
    check("the window's last step is that same row",
          bool(np.array_equal(Xw[0, -1, :], X[4])))
    check("the window's first step is four rows earlier",
          bool(np.array_equal(Xw[0, 0, :], X[0])))
    try:
        S.make_windows(X, y, 50)
        check("an over-long window is refused", False)
    except ValueError:
        check("an over-long window is refused", True)


def test_receptive_field():
    print("\nTCN receptive field is stated, not implied")
    if not S.have_torch():
        check("skipped: torch absent", True)
        return
    m = S.TCNForecaster(levels=3, kernel=3)
    check("receptive field computed from depth and dilation",
          m.receptive_field == 1 + 2 * 2 * 7, str(m.receptive_field))
    deeper = S.TCNForecaster(levels=5, kernel=3)
    check("more levels give exponentially more lookback",
          deeper.receptive_field > 4 * m.receptive_field,
          f"{m.receptive_field} -> {deeper.receptive_field}")


def test_tcn_is_causal():
    print("\nTHE leakage test: a TCN output must not depend on future input")
    if not S.have_torch():
        check("skipped: torch absent", True)
        return
    import torch
    m = S.TCNForecaster(channels=8, levels=3, kernel=3, window=32)
    net = m._build(4)
    net.eval()

    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(0, 1, (1, 32, 4)).astype(np.float32))

    # the head reads only the LAST position, so perturb an earlier one and
    # confirm the internal feature map at a position BEFORE it is unchanged
    body = net.body
    with torch.no_grad():
        h0 = body(x.transpose(1, 2))
        x2 = x.clone()
        x2[0, 20, :] += 10.0                    # perturb step 20
        h1 = body(x2.transpose(1, 2))
    before = float((h0[0, :, :20] - h1[0, :, :20]).abs().max())
    after = float((h0[0, :, 20:] - h1[0, :, 20:]).abs().max())
    check("positions BEFORE the perturbation are unchanged", before < 1e-6,
          f"max change {before:.2e}")
    check("positions AT and AFTER it do change", after > 1e-6,
          f"max change {after:.2e}")
    check("so the convolution is causal, not merely padded",
          before < 1e-6 < after)


def test_fit_predict():
    print("\nboth architectures fit and predict")
    if not S.have_torch():
        check("skipped: torch absent", True)
        return
    rng = np.random.default_rng(2)
    n = 1500
    drive = rng.normal(0, 1, n)
    X = np.column_stack([drive, rng.normal(0, 1, n), np.arange(n) / n])
    y = np.r_[0.0, 2.0 * drive[:-1]] + rng.normal(0, 0.25, n)

    for name, mdl in (("LSTM", S.LSTMForecaster(hidden=16, window=8, epochs=60)),
                      ("TCN", S.TCNForecaster(channels=16, levels=2,
                                              window=8, epochs=60))):
        mdl.fit(X[:1200], y[:1200])
        p, off = mdl.predict(X[1200:])
        yt = y[1200:][off:]
        check(f"{name} predicts one value per complete window",
              len(p) == len(yt), f"{len(p)} vs {len(yt)}")
        rmse = float(np.sqrt(np.mean((p - yt) ** 2)))
        base = float(np.sqrt(np.mean((yt - yt.mean()) ** 2)))
        check(f"{name} beats predicting the mean", rmse < base,
              f"RMSE {rmse:.4f} vs {base:.4f}")
        check(f"{name} reports parameters", mdl.n_parameters() > 0,
              f"{mdl.n_parameters():,}")
        check(f"{name} reports convergence",
              mdl.converged_ in (True, False),
              f"converged={mdl.converged_} after {mdl.epochs_run_} epochs")


def test_patch_and_inverted_transformers():
    print("\npatch-based and inverted transformer arms")
    if not S.have_torch():
        check("skipped: torch absent", True)
        return
    rng = np.random.default_rng(9)
    n = 2000
    drive = rng.normal(0, 1, n)
    X = np.column_stack([drive, rng.normal(0, 1, n), np.arange(n) / n])
    y = 2.0 * drive + rng.normal(0, 0.3, n)          # contemporaneous signal

    for name, mdl in (
            ("PatchTST", S.PatchTSTForecaster(d_model=32, n_heads=2, depth=1,
                                              patch=8, stride=4, window=24,
                                              epochs=80)),
            ("iTransformer", S.ITransformerForecaster(d_model=32, n_heads=2,
                                                      depth=1, window=24,
                                                      epochs=80))):
        mdl.fit(X[:1600], y[:1600])
        p, off = mdl.predict(X[1600:])
        yt = y[1600:][off:]
        check(f"{name} predicts one value per complete window",
              len(p) == len(yt), f"{len(p)} vs {len(yt)}")
        rmse = float(np.sqrt(np.mean((p - yt) ** 2)))
        base = float(np.sqrt(np.mean((yt - yt.mean()) ** 2)))
        check(f"{name} beats predicting the mean", rmse < base,
              f"RMSE {rmse:.4f} vs {base:.4f}")
        check(f"{name} reports parameters and convergence",
              mdl.n_parameters() > 0 and mdl.converged_ in (True, False),
              f"{mdl.n_parameters():,} params, converged={mdl.converged_}")


def test_inverted_attends_over_variables_not_time():
    print("\nthe inverted transformer tokenises VARIABLES, not timesteps")
    if not S.have_torch():
        check("skipped: torch absent", True)
        return
    import torch
    m = S.ITransformerForecaster(d_model=16, n_heads=2, depth=1, window=20)
    net = m._build(4)
    net.eval()
    x = torch.zeros(1, 20, 4)
    with torch.no_grad():
        tok = net.embed(x.permute(0, 2, 1))
    check("there is one token per variable, not per timestep",
          tok.shape[1] == 4, f"{tok.shape[1]} tokens for 4 variables, "
          f"20 timesteps")
    check("and each token embeds the whole window",
          net.embed.in_features == 20, str(net.embed.in_features))


def test_offset_is_returned():
    print("\nthe prediction offset must be returned, or rows misalign")
    if not S.have_torch():
        check("skipped: torch absent", True)
        return
    rng = np.random.default_rng(4)
    X = rng.normal(0, 1, (600, 3))
    y = rng.normal(0, 1, 600)
    m = S.LSTMForecaster(hidden=8, window=12, epochs=5).fit(X[:400], y[:400])
    p, off = m.predict(X[400:])
    check("offset is window minus one", off == 11, str(off))
    check("predictions are shorter than the input by exactly that",
          len(p) == 200 - off, f"{len(p)} for {200} rows")


def test_torch_absent_is_explicit():
    print("\ntorch absence is explicit")
    if S.have_torch():
        check("torch present, exercised above", True)
        return
    for cls in (S.LSTMForecaster, S.TCNForecaster):
        try:
            cls()
            check(f"{cls.__name__} raises without torch", False)
        except ImportError as e:
            check(f"{cls.__name__} raises without torch",
                  "pip install torch" in str(e))


if __name__ == "__main__":
    for t in (test_windowing, test_receptive_field, test_tcn_is_causal,
              test_fit_predict, test_patch_and_inverted_transformers,
              test_inverted_attends_over_variables_not_time,
              test_offset_is_returned,
              test_torch_absent_is_explicit):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
