"""Model capacity versus test skill (STEP 11, PART XVI).

The question is not "does a transformer beat gradient boosting". It is **how
much model this data supports**, which is a property of the data and answers
the architecture question as a side effect.

Effective sample size at these sites is ~1,000 independent observations per
regime (HANDOFF 9e.2). A model with far more parameters than that cannot be
constrained by the data: it fits the autocorrelation. Showing where test skill
peaks as capacity grows turns "the transformer lost" into a measurement.

Everything is fitted on training rows only, including feature standardisation
— scaling with statistics computed over the whole record leaks the test
period's distribution into training, which is subtle and real.

Torch is optional. Without it the sweep runs the gradient-boosted arm alone
and says so, rather than failing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

TORCH_HINT = (
    "torch is required for the neural arms of the capacity sweep.\n"
    "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
    "The CPU build is the right one here: with ~1,000 effective samples there "
    "is nothing for a GPU to accelerate."
)


def have_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def gbm_parameter_count(model) -> int:
    """Total leaf and split nodes across every tree.

    Not a perfect analogue of a neural parameter, but the right order of
    magnitude and the quantity that governs how much the ensemble can memorise.
    """
    total = 0
    for stage in model._predictors:
        for tree in stage:
            total += int(tree.get_n_leaf_nodes()) * 2 - 1
    return total


class TorchMLP:
    """A plain multilayer perceptron.

    Hand-written deliberately: an MLP is a standard primitive, not a published
    algorithm with a reference implementation, so PART XLIV does not apply. A
    Temporal Fusion Transformer IS such an algorithm and must come from
    `pytorch-forecasting` rather than being reconstructed here.

    Standardisation uses TRAINING statistics only.
    """

    def __init__(self, hidden=(64, 32), epochs: int = 500, lr: float = 1e-2,
                 batch_size: int = 256, weight_decay: float = 1e-4,
                 patience: int = 30, seed: int = 0):
        if not have_torch():
            raise ImportError(TORCH_HINT)
        self.hidden = tuple(hidden)
        self.epochs, self.lr = epochs, lr
        self.batch_size, self.weight_decay = batch_size, weight_decay
        self.patience, self.seed = patience, seed
        self.net_ = None
        self.mu_ = self.sd_ = None
        self.history_ = []
        # An undertrained network is not a capacity result. If the fit stops
        # at max epochs without early stopping having triggered, it had not
        # converged, and comparing it against a well-tuned booster would
        # measure tuning rather than capacity. Measured: 40 epochs at lr 1e-3
        # left a 113-parameter MLP at RMSE 1.52 on a signal where 0.30 is
        # achievable.
        self.converged_ = None
        self.epochs_run_ = 0

    def _build(self, n_in):
        import torch.nn as nn
        layers, prev = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y, val_fraction: float = 0.15):
        import torch
        torch.manual_seed(self.seed)
        Xv = np.asarray(X, dtype=np.float32)
        yv = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        # A CHRONOLOGICAL validation split, not random: a random split puts
        # neighbouring samples in both halves, and at this autocorrelation
        # that is an optimistic early-stopping signal.
        n_val = max(1, int(val_fraction * len(Xv)))
        Xtr, ytr, Xva, yva = Xv[:-n_val], yv[:-n_val], Xv[-n_val:], yv[-n_val:]

        self.mu_ = Xtr.mean(axis=0)
        self.sd_ = Xtr.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        Xtr = (Xtr - self.mu_) / self.sd_
        Xva = (Xva - self.mu_) / self.sd_

        self.net_ = self._build(Xtr.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        lossf = torch.nn.MSELoss()
        Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
        Xq, yq = torch.from_numpy(Xva), torch.from_numpy(yva)

        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=max(3, self.patience // 3))
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                lossf(self.net_(Xt[idx]), yt[idx]).backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                v = float(lossf(self.net_(Xq), yq))
            self.history_.append(v)
            sched.step(v)
            self.epochs_run_ = epoch + 1
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: t.clone()
                              for k, t in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        # Converged means early stopping fired: validation loss stopped
        # improving. Hitting the epoch cap means it was still learning.
        self.converged_ = bool(bad >= self.patience)
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict(self, X):
        import torch
        Xv = (np.asarray(X, dtype=np.float32) - self.mu_) / self.sd_
        self.net_.eval()
        with torch.no_grad():
            return self.net_(torch.from_numpy(Xv)).numpy().ravel()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net_.parameters())


# Capacity is not depth alone. Measured: sweeping `max_depth` over 1, 4 and 10
# with `min_samples_leaf=100` and `early_stopping=True` gave IDENTICAL training
# error at every depth — the regularisers bound the model long before depth
# did, so the sweep varied nothing while appearing to vary capacity. Each rung
# must relax every constraint together, and early stopping must be OFF: it is
# itself a capacity control and would mask the effect being measured.
GBM_RUNGS = (
    {"max_depth": 2, "min_samples_leaf": 200, "max_iter": 50},
    {"max_depth": 4, "min_samples_leaf": 50, "max_iter": 150},
    {"max_depth": 8, "min_samples_leaf": 20, "max_iter": 300},
    {"max_depth": None, "min_samples_leaf": 5, "max_iter": 600},
)


def capacity_sweep(X_train, y_train, X_test, y_test, gbm_rungs=None,
                   mlp_hidden=((8,), (32,), (64, 32), (256, 128, 64)),
                   gbm_depths=None, verbose: bool = True) -> pd.DataFrame:
    """Fit models of increasing capacity and report train and test error.

    The gap between train and test RMSE is the diagnostic. A model that
    improves on training while worsening on test has passed the point the data
    supports, and where that happens is the answer being sought.

    `gbm_depths` is accepted for convenience and expanded into rungs that
    relax leaf size and iteration count alongside depth, because depth alone
    does not vary capacity when the other regularisers bind first.
    """
    if gbm_rungs is None:
        if gbm_depths is not None:
            gbm_rungs = [{"max_depth": (None if d >= 10 else d),
                          "min_samples_leaf": max(5, 400 // max(d, 1)),
                          "max_iter": min(600, 50 * max(d, 1))}
                         for d in gbm_depths]
        else:
            gbm_rungs = GBM_RUNGS

    rows = []
    yte = np.asarray(y_test, dtype=float)
    ytr = np.asarray(y_train, dtype=float)

    for cfg in gbm_rungs:
        # gbm rungs always "converge": the iteration count is the budget

        m = HistGradientBoostingRegressor(
            learning_rate=0.05, l2_regularization=0.0,
            early_stopping=False, random_state=0, **cfg).fit(X_train, ytr)
        label = (f"d{cfg.get('max_depth') or 'inf'}"
                 f"/leaf{cfg.get('min_samples_leaf')}"
                 f"/it{cfg.get('max_iter')}")
        rows.append({
            "family": "gbm", "config": label,
            "n_parameters": gbm_parameter_count(m), "converged": True,
            "train_rmse": float(np.sqrt(np.mean((m.predict(X_train) - ytr) ** 2))),
            "test_rmse": float(np.sqrt(np.mean((m.predict(X_test) - yte) ** 2)))})
        if verbose:
            print(f"  gbm {label}: {rows[-1]['n_parameters']:,} params, "
                  f"train {rows[-1]['train_rmse']:.5f} "
                  f"test {rows[-1]['test_rmse']:.5f}")

    if have_torch():
        for h in mlp_hidden:
            m = TorchMLP(hidden=h).fit(X_train, ytr)
            if not m.converged_:
                print(f"  WARNING: mlp {'x'.join(map(str, h))} hit the epoch "
                      f"cap without converging ({m.epochs_run_} epochs). Its "
                      f"error reflects TRAINING BUDGET, not capacity.")
            rows.append({
                "family": "mlp", "config": "x".join(map(str, h)),
                "converged": bool(m.converged_),
                "epochs": int(m.epochs_run_),
                "n_parameters": m.n_parameters(),
                "train_rmse": float(np.sqrt(np.mean((m.predict(X_train) - ytr) ** 2))),
                "test_rmse": float(np.sqrt(np.mean((m.predict(X_test) - yte) ** 2)))})
            if verbose:
                print(f"  mlp {rows[-1]['config']}: "
                      f"{rows[-1]['n_parameters']:,} params, "
                      f"test RMSE {rows[-1]['test_rmse']:.5f}")
    elif verbose:
        print("  torch absent — gradient-boosted arm only")

    t = pd.DataFrame(rows)
    if len(t):
        t["overfit_gap"] = t["test_rmse"] - t["train_rmse"]
        # A sweep whose rungs do not differ measures nothing. Say so rather
        # than reporting a flat curve as evidence that capacity is irrelevant.
        span = t.groupby("family")["n_parameters"].agg(["min", "max"])
        for fam, r in span.iterrows():
            if r["max"] < 2 * r["min"]:
                t.attrs.setdefault("warnings", []).append(
                    f"{fam}: parameter count varies only "
                    f"{r['min']:,} to {r['max']:,} — the rungs are not "
                    f"varying capacity, so this arm measures nothing")
    return t.sort_values("n_parameters").reset_index(drop=True)


def summarise_sweep(t: pd.DataFrame, n_eff: float | None = None) -> dict:
    """Where test error is minimised, and whether capacity outran the data."""
    if t.empty:
        return {}
    best = t.loc[t["test_rmse"].idxmin()]
    out = {"best_family": best["family"], "best_config": best["config"],
           "best_parameters": int(best["n_parameters"]),
           "best_test_rmse": float(best["test_rmse"]),
           "largest_parameters": int(t["n_parameters"].max()),
           "largest_test_rmse": float(
               t.loc[t["n_parameters"].idxmax(), "test_rmse"])}
    # Degradation is a TREND across the capacity range, not a comparison
    # between the best model and whichever arm happens to be largest. With
    # fourteen arms from seven families, the largest is not necessarily the
    # most capable, and reading "largest is worse than best" as degradation
    # produced a false verdict when an inverted transformer sorted last.
    #
    # The test is instead whether test error rises with log capacity across
    # the WHOLE sweep, and whether the total spread is material at all.
    v = t.dropna(subset=["test_rmse", "n_parameters"])
    spread = ((v["test_rmse"].max() - v["test_rmse"].min())
              / v["test_rmse"].min()) if len(v) else np.nan
    slope = np.nan
    if len(v) >= 4:
        lg = np.log10(v["n_parameters"].to_numpy(dtype=float))
        slope = float(np.polyfit(lg, v["test_rmse"].to_numpy(dtype=float),
                                 1)[0])
    out["test_rmse_spread"] = float(spread) if np.isfinite(spread) else np.nan
    out["slope_per_decade"] = slope
    out["flat_curve"] = bool(np.isfinite(spread) and spread < 0.05)
    # Degradation requires BOTH a rising trend and a material spread.
    out["degrades_with_capacity"] = bool(
        np.isfinite(slope) and slope > 0
        and np.isfinite(spread) and spread >= 0.05)
    if n_eff:
        out["params_per_effective_sample"] = round(
            out["best_parameters"] / n_eff, 2)
    return out
