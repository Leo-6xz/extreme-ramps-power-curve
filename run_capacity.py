#!/usr/bin/env python3
"""Capacity comparison: how much model does this data support? (STEP 11)

Not "does a transformer beat gradient boosting" — that question depends on
tuning and invites a rematch. The question here is where test error stops
improving as capacity grows, which is a property of the DATA and answers the
architecture question as a consequence.

Effective sample size is ~1,000 independent observations per regime
(HANDOFF 9e.2). A TFT at its smallest sensible size is ~10^4 parameters. The
expectation is that it sits past the turn in the curve. **If it wins, the
effective-sample-size argument is wrong somewhere and should be chased.**

Every arm sees identical folds, identical rows, identical features, and every
arm reports whether it CONVERGED — an undertrained neural arm would otherwise
become spurious evidence for the conclusion I already expect.

    python run_capacity.py --site hot --folds 3 --horizon 1h
    python run_capacity.py --site hot --folds 3 --with-tft
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from features import ramps as RM                 # noqa: E402
from models import capacity as CAP               # noqa: E402
from models import causal as C                   # noqa: E402
from models import design as D                   # noqa: E402
from models import metrics as MT                 # noqa: E402
from models import sequence as SEQ                # noqa: E402
from models import splits as SP                  # noqa: E402
from models import tft as TF                     # noqa: E402
import run_model as RMOD                         # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--horizon", default="1h")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--with-seq", action="store_true",
                    help="include LSTM and TCN arms")
    ap.add_argument("--seq-window", type=int, default=24)
    ap.add_argument("--with-tft", action="store_true",
                    help="include the TFT arm (slow on CPU)")
    ap.add_argument("--tft-epochs", type=int, default=40)
    ap.add_argument("--encoder-length", type=int, default=24)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    grid = args.grid or ("1h" if args.site == "hot" else "15min")
    horizon = pd.Timedelta(args.horizon)

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)

    print(f"loading {args.site} at {grid}, horizon {args.horizon}")
    if args.site == "hot":
        power, exog, extra, rated = RMOD.load_hot(paths, args.years, grid)
    else:
        power, exog, extra, rated = RMOD.load_hkust(paths, grid, args.channels)

    all_rows, summaries = [], []
    for name, p in power.items():
        ex, ext = exog[name], extra[name]

        def build(idx, _p=p, _ex=ex, _ext=ext):
            return D.build_design_matrix(_p.reindex(idx), _ex.reindex(idx),
                                         extra=_ext.reindex(idx))

        chk = D.assert_no_lookahead(build, p.index)
        if not chk["ok"]:
            print(f"LEAKAGE in {name}: {chk['offenders']} — aborting")
            return 2

        X = build(p.index)
        y = RM.ramp_magnitude(p, horizon, rated)
        Xa, ya, _ = D.align_xy(X, y)
        print(f"\n{'=' * 70}\n{name}: {len(Xa):,} usable rows, "
              f"{Xa.shape[1]} features")

        # The number the whole comparison is measured against.
        n_eff = C.effective_sample_size(ya.to_numpy())
        print(f"  effective sample size {n_eff:,.0f} of {len(ya):,} rows "
              f"({len(ya) / max(n_eff, 1):.0f}x autocorrelation reduction)")

        folds = list(SP.rolling_origin(Xa.index, n_folds=args.folds,
                                       gap=horizon))
        for train, test, info in folds:
            Xtr, ytr = Xa[train], ya[train]
            Xte, yte = Xa[test], ya[test]
            if len(Xtr) < 800 or len(Xte) < 200:
                continue
            print(f"\n  fold {info['fold']}: {len(Xtr):,} train, "
                  f"{len(Xte):,} test")
            t = CAP.capacity_sweep(Xtr.to_numpy(), ytr.to_numpy(),
                                   Xte.to_numpy(), yte.to_numpy())
            for w in t.attrs.get("warnings", []):
                print(f"    WARNING {w}")

            if args.with_seq and SEQ.have_torch():
                for row in _sequence_arms(Xtr, ytr, Xte, yte, args):
                    t = pd.concat([t, pd.DataFrame([row])], ignore_index=True)
            elif args.with_seq:
                print("    " + SEQ.TORCH_HINT.splitlines()[0])

            if args.with_tft and TF.have_tft():
                row = _tft_arm(Xtr, ytr, Xte, yte, args)
                if row:
                    t = pd.concat([t, pd.DataFrame([row])], ignore_index=True)
            elif args.with_tft:
                print("    " + TF.TFT_HINT.splitlines()[0])

            persist = MT.deterministic(yte.to_numpy(), np.zeros(len(yte)))
            t["skill_vs_persist"] = 1.0 - t["test_rmse"] / persist["rmse"]
            t["series"], t["fold"], t["n_eff"] = name[:30], info["fold"], n_eff
            t["params_per_eff_sample"] = (t["n_parameters"] / n_eff).round(2)
            all_rows.append(t)
            print(t[["family", "config", "n_parameters", "train_rmse",
                     "test_rmse", "skill_vs_persist", "converged"]]
                  .to_string(index=False,
                             float_format=lambda x: f"{x:.5f}"))
            summaries.append({**CAP.summarise_sweep(t, n_eff=n_eff),
                              "series": name[:30], "fold": info["fold"]})

    if not all_rows:
        print("no folds produced results")
        return 1

    full = pd.concat(all_rows, ignore_index=True)
    print(f"\n{'=' * 70}\nCAPACITY CURVE, averaged over folds")
    agg = (full.groupby(["family", "config"])
           .agg(n_parameters=("n_parameters", "mean"),
                train_rmse=("train_rmse", "mean"),
                test_rmse=("test_rmse", "mean"),
                skill=("skill_vs_persist", "mean"),
                converged=("converged", "all"))
           .sort_values("n_parameters"))
    agg["overfit_gap"] = agg["test_rmse"] - agg["train_rmse"]
    print(agg.round(5).to_string())

    best = agg["test_rmse"].idxmin()
    biggest = agg.index[-1]
    n_eff_mean = float(full["n_eff"].mean())
    print(f"\n  effective sample size ~{n_eff_mean:,.0f}")
    print(f"  best test RMSE: {best[0]}/{best[1]} at "
          f"{agg.loc[best, 'n_parameters']:,.0f} parameters "
          f"({agg.loc[best, 'n_parameters'] / n_eff_mean:.1f} per effective "
          f"sample)")
    print(f"  largest model: {biggest[0]}/{biggest[1]} at "
          f"{agg.loc[biggest, 'n_parameters']:,.0f} parameters, test RMSE "
          f"{agg.loc[biggest, 'test_rmse']:.5f}")
    sm = CAP.summarise_sweep(full.rename(columns={"config": "config"}),
                             n_eff=n_eff_mean)
    spread = sm.get("test_rmse_spread", float("nan"))
    slope = sm.get("slope_per_decade", float("nan"))
    print(f"  test RMSE spread across the whole sweep: {spread:.1%}")
    print(f"  trend: {slope:+.5f} RMSE per decade of parameters")
    if sm.get("degrades_with_capacity"):
        print("  -> test error RISES with capacity and the spread is")
        print("     material: capacity has outrun the data.")
    elif sm.get("flat_curve"):
        print("  -> the curve is FLAT. Test error varies by less than 5%")
        print("     across the whole parameter range, so the ceiling is set")
        print("     by the data rather than by capacity or architecture.")
    else:
        print("  -> no consistent capacity trend, but the spread is not")
        print("     negligible; read the per-family rows rather than the")
        print("     aggregate.")

    unconverged = agg[~agg["converged"].astype(bool)]
    if len(unconverged):
        print(f"\n  {len(unconverged)} configuration(s) did not converge: "
              f"{list(unconverged.index)}")
        print("  Their error reflects TRAINING BUDGET, not capacity, and they")
        print("  must not be read as evidence either way.")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        full.to_csv(os.path.join(args.out, "capacity.csv"), index=False)
        print(f"\nwrote {args.out}/capacity.csv")
    return 0


def _sequence_arms(Xtr, ytr, Xte, yte, args) -> list:
    """Fit the LSTM and TCN arms on one fold.

    Both are scored on the SAME rows as every other arm minus the leading
    window, and that reduction is reported. Comparing a sequence model on a
    different row set than a tabular one is the error `metrics.py` exists to
    prevent (HANDOFF 9c.5), and it is easy to make here because windowing
    changes the row count silently.
    """
    out = []
    specs = [
        ("lstm", "h32/w%d" % args.seq_window,
         lambda: SEQ.LSTMForecaster(hidden=32, layers=2,
                                    window=args.seq_window)),
        ("lstm", "h64/w%d" % args.seq_window,
         lambda: SEQ.LSTMForecaster(hidden=64, layers=2,
                                    window=args.seq_window)),
        ("tcn", "c32L3/w%d" % args.seq_window,
         lambda: SEQ.TCNForecaster(channels=32, levels=3,
                                   window=args.seq_window)),
        # Patch-based and inverted attention. These distinguish WHICH part of
        # the TFT underperforms: patching keeps attention but treats channels
        # independently, and inversion attends over variables rather than
        # time. If either succeeds where the TFT fails, the cause is the TFT's
        # variable mixing rather than attention as such.
        ("patchtst", "d64p8/w%d" % args.seq_window,
         lambda: SEQ.PatchTSTForecaster(d_model=64, n_heads=4, depth=2,
                                        patch=8, stride=4,
                                        window=args.seq_window)),
        ("itransformer", "d64/w%d" % args.seq_window,
         lambda: SEQ.ITransformerForecaster(d_model=64, n_heads=4, depth=2,
                                            window=args.seq_window)),
    ]
    for family, label, make in specs:
        try:
            m = make().fit(Xtr.to_numpy(), ytr.to_numpy())
            p_te, off = m.predict(Xte.to_numpy())
        except Exception as e:                       # noqa: BLE001
            print(f"    {family} {label} failed: {type(e).__name__}: {e}")
            continue
        yv = yte.to_numpy()[off:]
        if len(p_te) != len(yv):
            print(f"    {family} {label}: length mismatch, skipped")
            continue
        p_tr, off_tr = m.predict(Xtr.to_numpy())
        ytr_v = ytr.to_numpy()[off_tr:]
        if not m.converged_:
            print(f"    WARNING: {family} {label} hit the epoch cap without "
                  f"converging ({m.epochs_run_} epochs); its error reflects "
                  f"training budget, not capacity")
        rec = {"family": family, "config": label,
               "n_parameters": m.n_parameters(),
               "train_rmse": float(np.sqrt(np.mean((p_tr - ytr_v) ** 2))),
               "test_rmse": float(np.sqrt(np.mean((p_te - yv) ** 2))),
               "converged": bool(m.converged_)}
        rec["overfit_gap"] = rec["test_rmse"] - rec["train_rmse"]
        out.append(rec)
        print(f"  {family} {label}: {rec['n_parameters']:,} params, "
              f"train {rec['train_rmse']:.5f} test {rec['test_rmse']:.5f} "
              f"(scored on {len(yv):,} of {len(yte):,} rows)")
    return out


def _tft_arm(Xtr, ytr, Xte, yte, args) -> dict | None:
    """Fit the TFT on one fold. Returns a sweep row, or None on failure."""
    known = [c for c in Xtr.columns if c in TF.CLOCK_DERIVED]
    unknown = [c for c in Xtr.columns if c not in TF.CLOCK_DERIVED]
    X_all = pd.concat([Xtr, Xte])
    y_all = pd.concat([ytr, yte])
    try:
        long = TF.to_long_frame(X_all, y_all)
    except ValueError as e:
        print(f"    TFT skipped: {e}")
        return None

    cutoff = int(long["time_idx"].iloc[len(Xtr) - 1])
    try:
        training = TF.build_dataset(long, args.encoder_length, 1, known,
                                    unknown, train_cutoff=cutoff)
        from pytorch_forecasting import TimeSeriesDataSet
        # `predict=True` builds only the LAST window per group. With one group
        # and max_prediction_length=1 that leaves a single sample, and the
        # library's filters then remove it entirely — which is the
        # "filters should not remove all entries" assertion, not a library
        # fault. The validation set must be the whole TEST span, starting one
        # encoder length after the cutoff so no window straddles the boundary.
        validation = TimeSeriesDataSet.from_dataset(
            training, long, predict=False, stop_randomization=True,
            min_prediction_idx=cutoff + 1)
        if len(validation) == 0:
            print(f"    TFT skipped: no validation windows after cutoff "
                  f"{cutoff} with encoder length {args.encoder_length}")
            return None
        print(f"    TFT: {len(training):,} training windows, "
              f"{len(validation):,} validation windows")
    except (ValueError, KeyError, AssertionError) as e:
        print(f"    TFT dataset failed: {type(e).__name__}: {e}")
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model, n_par, converged = TF.fit_tft(
                training, validation, max_epochs=args.tft_epochs)
        except Exception as e:                     # noqa: BLE001
            print(f"    TFT fit failed: {type(e).__name__}: {e}")
            return None
        loader = validation.to_dataloader(train=False, batch_size=128,
                                          num_workers=0)
        try:
            pred = TF.predict_median(model, loader)
        except Exception as e:                     # noqa: BLE001
            print(f"    TFT predict failed: {type(e).__name__}: {e}")
            return None

    # The TFT predicts only where a full encoder window exists, so it scores
    # on FEWER rows than the other arms, and NOT the first rows of the test
    # span. Positional alignment would pair the wrong instants across every
    # gap — the same error that made time-based shifts necessary for the ramp
    # target itself.
    #
    # The index carries `time` (the window's FIRST time_idx) and
    # `sequence_length` (encoder + decoder). There is no `time_idx_last`
    # column, which is what made the first attempt fall back to positional
    # matching. The decoder's timestamp is:
    #
    #     decoder time_idx = time + sequence_length - 1
    vidx = validation.index
    needed = {"time", "sequence_length"}
    yv = yte.to_numpy()
    if not needed <= set(vidx.columns):
        print(f"    TFT skipped: index lacks {sorted(needed - set(vidx.columns))}"
              f"; cannot align predictions to timestamps without guessing")
        return None

    dec_time = (vidx["time"].to_numpy() + vidx["sequence_length"].to_numpy()
                - 1)
    if len(dec_time) != len(pred):
        print(f"    TFT skipped: {len(pred):,} predictions for "
              f"{len(dec_time):,} index rows — cannot align")
        return None

    # time_idx -> position in the test target, built from the long frame so
    # gaps are handled by lookup rather than arithmetic.
    test_time = long["time_idx"].to_numpy()[len(Xtr):]
    pos_of = pd.Series(np.arange(len(test_time)), index=test_time)
    hit = pos_of.reindex(dec_time)
    ok = hit.notna().to_numpy()
    if not ok.any():
        print("    TFT skipped: no decoder window lands in the test span")
        return None
    rmse = float(np.sqrt(np.mean(
        (pred[ok] - yv[hit[ok].to_numpy().astype(int)]) ** 2)))
    print(f"    TFT scored on {int(ok.sum()):,} aligned windows "
          f"(of {len(pred):,} predicted, {len(yv):,} test rows)")
    if not converged:
        print(f"    WARNING: TFT hit the epoch cap without converging; its "
              f"error reflects training budget, not capacity")
    return {"family": "tft", "config": f"h16/enc{args.encoder_length}",
            "n_parameters": int(n_par), "train_rmse": np.nan,
            "test_rmse": rmse, "converged": bool(converged),
            "overfit_gap": np.nan}


if __name__ == "__main__":
    raise SystemExit(main())
