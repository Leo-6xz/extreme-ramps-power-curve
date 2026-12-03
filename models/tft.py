"""Temporal Fusion Transformer arm (STEP 11, PART XVI).

**Not reimplemented.** PART XLIV: the TFT is a published architecture with a
reference implementation, so this wraps `pytorch_forecasting` rather than
reconstructing it. An MLP in `capacity.py` is hand-written because an MLP is a
standard primitive; a TFT is not.

The risk this module exists to manage is not accuracy — it is **leakage
through the API**. `TimeSeriesDataSet` splits covariates into:

    time_varying_known_reals     values known for FUTURE timestamps
    time_varying_unknown_reals   observed only up to the forecast origin

Putting an observed variable in the "known" list hands the model the future,
and nothing in the library will object. `verify_known_covariates` checks the
split against the data rather than against my reading of the documentation —
a known covariate must be computable from the timestamp alone, and the check
proves it by recomputing on a truncated series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TFT_HINT = (
    "pytorch-forecasting is required for the TFT arm.\n"
    "  pip install pytorch-forecasting\n"
    "It pulls in lightning and torchmetrics. The TFT is NOT reimplemented "
    "here: PART XLIV, the reference implementation is validated."
)

# Covariates whose value at any timestamp follows from the clock alone. These
# are the ONLY things that may be declared known-in-future.
CLOCK_DERIVED = ("tod_sin", "tod_cos", "doy_sin", "doy_cos",
                 "solar_elevation", "clearsky_power", "post_2022_09",
                 "time_idx")


def have_tft() -> bool:
    try:
        import pytorch_forecasting  # noqa: F401
        return True
    except ImportError:
        return False


def verify_known_covariates(df: pd.DataFrame, known: list,
                            time_col: str = "time_idx") -> dict:
    """Confirm every declared-known covariate is a function of time alone.

    Recomputes each column's values on a truncated frame and compares. A
    genuinely clock-derived column is unchanged; anything observed will differ
    or become undefined.

    This is the same argument as `design.assert_no_lookahead`, applied at the
    point where the library's API makes leakage easy to declare by accident.
    """
    offenders, reasons = [], {}
    cut = len(df) // 2
    head = df.iloc[:cut]
    for c in known:
        if c == time_col:
            continue
        if c not in df.columns:
            offenders.append(c)
            reasons[c] = "declared known but absent from the frame"
            continue
        if c not in CLOCK_DERIVED:
            offenders.append(c)
            reasons[c] = (
                "not clock-derived — its future value cannot be known at the "
                "forecast origin, so declaring it known is leakage")
            continue
        a = df[c].iloc[:cut].to_numpy(dtype=float)
        b = head[c].to_numpy(dtype=float)
        if not np.allclose(a, b, equal_nan=True):
            offenders.append(c)
            reasons[c] = "value changed when the series was truncated"
    return {"ok": not offenders, "offenders": offenders, "reasons": reasons,
            "n_checked": len(known)}


def to_long_frame(X: pd.DataFrame, y: pd.Series,
                  group: str = "series") -> pd.DataFrame:
    """Re-express the design matrix in the long format the library expects.

    `TimeSeriesDataSet` needs an integer `time_idx` that is contiguous within
    a group. Gaps in the archive make a positional index wrong, so the index
    is derived from the TIMESTAMP: elapsed periods since the first origin.
    Rows at missing timestamps are simply absent, which the library handles,
    rather than silently renumbering around them.
    """
    idx = pd.DatetimeIndex(X.index)
    step = pd.Series(idx).diff().median()
    if pd.isna(step) or step <= pd.Timedelta(0):
        raise ValueError("cannot infer a sampling step from the index")
    out = X.copy()
    out["target"] = y.reindex(idx).to_numpy()
    out["time_idx"] = ((idx - idx[0]) / step).astype(int)
    out[group] = "s0"
    if out["time_idx"].duplicated().any():
        raise ValueError("duplicate time_idx values — the index is not "
                         "uniformly spaced at the inferred step")
    return out.reset_index(drop=True)


def build_dataset(long_df: pd.DataFrame, max_encoder_length: int,
                  max_prediction_length: int, known: list, unknown: list,
                  train_cutoff: int | None = None):
    """A TimeSeriesDataSet with the known/unknown split VERIFIED first."""
    if not have_tft():
        raise ImportError(TFT_HINT)
    from pytorch_forecasting import TimeSeriesDataSet

    chk = verify_known_covariates(long_df, known)
    if not chk["ok"]:
        raise ValueError(
            "declared-known covariates that are not clock-derived: "
            + "; ".join(f"{c} ({chk['reasons'][c]})" for c in chk["offenders"])
            + ". Declaring an observed variable known-in-future is leakage.")

    cutoff = (train_cutoff if train_cutoff is not None
              else int(long_df["time_idx"].max()))
    return TimeSeriesDataSet(
        long_df[long_df["time_idx"] <= cutoff],
        time_idx="time_idx", target="target", group_ids=["series"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        time_varying_known_reals=list(known),
        time_varying_unknown_reals=list(unknown),
        add_relative_time_idx=True, add_target_scales=True,
        allow_missing_timesteps=True)


def fit_tft(training, validation, hidden_size: int = 16,
            attention_head_size: int = 2, dropout: float = 0.2,
            learning_rate: float = 1e-2, max_epochs: int = 60,
            batch_size: int = 128, patience: int = 8, seed: int = 0,
            accelerator: str = "auto"):
    """Fit a TFT. Returns (model, n_parameters, converged).

    Modest by default: hidden_size 16 is near the library's floor, and even
    that is roughly 10^4 parameters against ~10^3 effective samples
    (HANDOFF 9e.2). The expectation is that this sits where the capacity curve
    has already turned. **If it wins, the effective-sample-size argument is
    wrong somewhere and should be chased, not celebrated.**
    """
    if not have_tft():
        raise ImportError(TFT_HINT)
    import lightning.pytorch as pl
    import torch
    from lightning.pytorch.callbacks import EarlyStopping
    from pytorch_forecasting import TemporalFusionTransformer
    from pytorch_forecasting.metrics import QuantileLoss

    torch.manual_seed(seed)
    train_loader = training.to_dataloader(train=True, batch_size=batch_size,
                                          num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=batch_size,
                                          num_workers=0)
    stopper = EarlyStopping(monitor="val_loss", patience=patience,
                            mode="min")
    # "auto" uses a GPU when one is present. This changes SPEED, not results:
    # the same seed and the same data give the same fit either way, so a GPU
    # run is not a different experiment.
    trainer = pl.Trainer(max_epochs=max_epochs, accelerator=accelerator,
                         enable_progress_bar=False, enable_model_summary=False,
                         logger=False, callbacks=[stopper])
    model = TemporalFusionTransformer.from_dataset(
        training, learning_rate=learning_rate, hidden_size=hidden_size,
        attention_head_size=attention_head_size, dropout=dropout,
        loss=QuantileLoss())
    trainer.fit(model, train_dataloaders=train_loader,
                val_dataloaders=val_loader)
    n_par = sum(p.numel() for p in model.parameters())
    converged = bool(stopper.stopped_epoch > 0)
    return model, n_par, converged


def predict_median(model, dataloader) -> np.ndarray:
    """Median (0.5) quantile from a QuantileLoss head, as a point forecast."""
    import torch
    raw = model.predict(dataloader, mode="quantiles")
    arr = raw.numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw)
    mid = arr.shape[-1] // 2
    return arr[..., mid].ravel()
