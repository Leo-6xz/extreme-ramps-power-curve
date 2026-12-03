"""Recurrent and convolutional sequence baselines (addressing Reviewer 1).

The capacity comparison previously spanned tree ensembles, feedforward
networks and one attention architecture. A reviewer is entitled to ask why the
two standard sequence families for time-series forecasting were absent, and
whether the transformer result would survive their inclusion.

Both are implemented over the SAME design matrix as every other arm, reshaped
into windows. This matters: a sequence model given different inputs is not a
comparison, and the difference would be confounded with architecture.

    LSTMForecaster    two-layer LSTM over an encoder window
    TCNForecaster     dilated causal convolutions, receptive field set by
                      depth and dilation

**Causality of the convolution is enforced by left-padding only.** A
symmetric or 'same' padding lets a filter see one step ahead of its output
position, which is leakage that no split can detect because it happens inside
the layer. The receptive field is reported so the effective lookback is
explicit rather than implied.
"""

from __future__ import annotations

import numpy as np

TORCH_HINT = (
    "torch is required for the sequence baselines.\n"
    "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
)


def have_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def make_windows(X, y, length: int):
    """Reshape a design matrix into (n, length, features) windows.

    Window $i$ ends at row $i$ inclusive, so the target at row $i$ is
    predicted from rows $i-\\text{length}+1 \\ldots i$. The first
    `length - 1` rows cannot form a window and are dropped; the returned
    index offset lets the caller align predictions to the original rows.
    """
    Xv = np.asarray(X, dtype=np.float32)
    yv = np.asarray(y, dtype=np.float32)
    n, f = Xv.shape
    if length > n:
        raise ValueError(f"window {length} exceeds {n} rows")
    m = n - length + 1
    out = np.empty((m, length, f), dtype=np.float32)
    for i in range(length):
        out[:, i, :] = Xv[i:i + m]
    return out, yv[length - 1:], length - 1


class _SeqBase:
    """Shared training loop: chronological validation split, early stopping."""

    def __init__(self, window=24, epochs=300, lr=1e-3, batch_size=128,
                 weight_decay=1e-4, patience=25, seed=0):
        if not have_torch():
            raise ImportError(TORCH_HINT)
        self.window, self.epochs, self.lr = window, epochs, lr
        self.batch_size, self.weight_decay = batch_size, weight_decay
        self.patience, self.seed = patience, seed
        self.net_ = self.mu_ = self.sd_ = None
        self.converged_ = None
        self.epochs_run_ = 0

    def _build(self, n_features):
        raise NotImplementedError

    def fit(self, X, y, val_fraction=0.15):
        import torch
        torch.manual_seed(self.seed)
        Xw, yw, _ = make_windows(X, y, self.window)

        # Standardisation on the TRAINING portion of the windows only.
        n_val = max(1, int(val_fraction * len(Xw)))
        tr, va = slice(0, len(Xw) - n_val), slice(len(Xw) - n_val, None)
        flat = Xw[tr].reshape(-1, Xw.shape[2])
        self.mu_, self.sd_ = flat.mean(0), flat.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        Xw = (Xw - self.mu_) / self.sd_

        self.net_ = self._build(Xw.shape[2])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=max(3, self.patience // 3))
        lossf = torch.nn.MSELoss()
        Xt = torch.from_numpy(Xw[tr]); yt = torch.from_numpy(yw[tr]).view(-1, 1)
        Xq = torch.from_numpy(Xw[va]); yq = torch.from_numpy(yw[va]).view(-1, 1)

        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                lossf(self.net_(Xt[idx]), yt[idx]).backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                v = float(lossf(self.net_(Xq), yq))
            sched.step(v)
            self.epochs_run_ = ep + 1
            if v < best - 1e-7:
                best, bad = v, 0
                best_state = {k: t.clone()
                              for k, t in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.converged_ = bool(bad >= self.patience)
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict(self, X, y=None):
        """Predict, returning (predictions, offset).

        The offset is the number of leading rows with no complete window. The
        caller must drop those rows from the target before scoring, or the
        comparison silently pairs the wrong instants.
        """
        import torch
        Xv = np.asarray(X, dtype=np.float32)
        dummy = np.zeros(len(Xv), dtype=np.float32)
        Xw, _, off = make_windows(Xv, dummy, self.window)
        Xw = (Xw - self.mu_) / self.sd_
        self.net_.eval()
        with torch.no_grad():
            p = self.net_(torch.from_numpy(Xw)).numpy().ravel()
        return p, off

    def n_parameters(self):
        return sum(p.numel() for p in self.net_.parameters())


class LSTMForecaster(_SeqBase):
    """Two-layer LSTM; the final hidden state feeds a linear head."""

    def __init__(self, hidden=64, layers=2, dropout=0.1, **kw):
        self.hidden, self.layers, self.dropout = hidden, layers, dropout
        super().__init__(**kw)

    def _build(self, n_features):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self, nf, h, L, do):
                super().__init__()
                self.rnn = nn.LSTM(nf, h, num_layers=L, batch_first=True,
                                   dropout=do if L > 1 else 0.0)
                self.head = nn.Linear(h, 1)

            def forward(self, x):
                out, _ = self.rnn(x)
                return self.head(out[:, -1, :])

        return Net(n_features, self.hidden, self.layers, self.dropout)


class TCNForecaster(_SeqBase):
    """Dilated CAUSAL convolutions.

    Each layer left-pads by `dilation * (kernel - 1)` and the excess is
    trimmed from the right, so an output at position $t$ depends only on
    inputs at or before $t$. Using symmetric padding would let the filter see
    one step ahead, which is leakage occurring inside the layer where no data
    split can detect it.
    """

    def __init__(self, channels=32, levels=3, kernel=3, dropout=0.1, **kw):
        self.channels, self.levels = channels, levels
        self.kernel, self.dropout = kernel, dropout
        super().__init__(**kw)

    @property
    def receptive_field(self):
        return 1 + 2 * (self.kernel - 1) * (2 ** self.levels - 1)

    def _build(self, n_features):
        import torch.nn as nn

        class Chomp(nn.Module):
            def __init__(self, n):
                super().__init__(); self.n = n

            def forward(self, x):
                return x[:, :, :-self.n] if self.n > 0 else x

        layers, cin = [], n_features
        for i in range(self.levels):
            d = 2 ** i
            pad = d * (self.kernel - 1)
            layers += [
                nn.Conv1d(cin, self.channels, self.kernel, padding=pad,
                          dilation=d),
                Chomp(pad), nn.ReLU(), nn.Dropout(self.dropout),
            ]
            cin = self.channels

        class Net(nn.Module):
            def __init__(self, body, c):
                super().__init__()
                self.body = nn.Sequential(*body)
                self.head = nn.Linear(c, 1)

            def forward(self, x):
                h = self.body(x.transpose(1, 2))
                return self.head(h[:, :, -1])

        return Net(layers, self.channels)


class PatchTSTForecaster(_SeqBase):
    """Patch-based transformer, after Nie et al.

    Two ideas distinguish it from a standard encoder transformer. The input
    sequence is split into PATCHES of consecutive timesteps, so attention
    operates over segments rather than individual steps, which shortens the
    attention sequence quadratically in cost. And channels are treated
    INDEPENDENTLY, sharing one backbone, rather than being mixed at each step.

    **Channel independence is the interesting property for this study.** The
    TFT mixes variables at every timestep through its variable-selection
    network. If the failure reported for the TFT stems from that mixing rather
    than from attention itself, a channel-independent transformer should not
    share it. This arm distinguishes the two explanations.

    A faithful reimplementation is not attempted: this is the patching and
    channel-independence structure with a standard encoder, which is enough to
    test the mechanism, and it is described as such rather than as PatchTST.
    """

    def __init__(self, d_model=64, n_heads=4, depth=2, patch=8, stride=4,
                 dropout=0.1, **kw):
        self.d_model, self.n_heads, self.depth = d_model, n_heads, depth
        self.patch, self.stride, self.dropout = patch, stride, dropout
        super().__init__(**kw)

    def _build(self, n_features):
        import torch
        import torch.nn as nn

        patch, stride, dm = self.patch, self.stride, self.d_model
        n_patch = max(1, (self.window - patch) // stride + 1)

        class Net(nn.Module):
            def __init__(self, nf, heads, depth, do):
                super().__init__()
                self.nf, self.patch, self.stride = nf, patch, stride
                self.embed = nn.Linear(patch, dm)
                self.pos = nn.Parameter(torch.zeros(1, n_patch, dm))
                layer = nn.TransformerEncoderLayer(
                    d_model=dm, nhead=heads, dim_feedforward=dm * 2,
                    dropout=do, batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(layer, num_layers=depth)
                self.head = nn.Linear(dm * nf, 1)

            def forward(self, x):
                # x: (batch, time, features). Patch each feature SEPARATELY
                # and push all (batch, feature) pairs through one backbone.
                b, t, f = x.shape
                xs = x.permute(0, 2, 1).reshape(b * f, t)
                p = xs.unfold(1, self.patch, self.stride)
                h = self.embed(p) + self.pos[:, :p.shape[1], :]
                h = self.enc(h)
                h = h[:, -1, :].reshape(b, f * h.shape[-1])
                return self.head(h)

        return Net(n_features, self.n_heads, self.depth, self.dropout)


class ITransformerForecaster(_SeqBase):
    """Inverted transformer, after Liu et al.

    The inversion is that attention operates over VARIABLES rather than over
    time: each variable's whole series becomes one token, and the attention
    map is a variable-by-variable matrix.

    **This is the sharpest test of the paper's causal finding.** An inverted
    transformer models cross-variable dependence explicitly and temporal
    dependence only through the embedding. If no lagged cross-variable
    structure exists, as Section IX reports, this architecture is aimed at
    precisely the structure that is absent, and should not outperform a model
    that ignores it.

    As with the patch arm, this is the inversion mechanism with a standard
    encoder, not a faithful reproduction, and is labelled accordingly.
    """

    def __init__(self, d_model=64, n_heads=4, depth=2, dropout=0.1, **kw):
        self.d_model, self.n_heads = d_model, n_heads
        self.depth, self.dropout = depth, dropout
        super().__init__(**kw)

    def _build(self, n_features):
        import torch.nn as nn

        dm = self.d_model
        win = self.window

        class Net(nn.Module):
            def __init__(self, nf, heads, depth, do):
                super().__init__()
                # one token per VARIABLE, embedding its whole window
                self.embed = nn.Linear(win, dm)
                layer = nn.TransformerEncoderLayer(
                    d_model=dm, nhead=heads, dim_feedforward=dm * 2,
                    dropout=do, batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(layer, num_layers=depth)
                self.head = nn.Linear(dm * nf, 1)

            def forward(self, x):
                b, t, f = x.shape
                tokens = self.embed(x.permute(0, 2, 1))   # (b, f, dm)
                h = self.enc(tokens)
                return self.head(h.reshape(b, -1))

        return Net(n_features, self.n_heads, self.depth, self.dropout)
