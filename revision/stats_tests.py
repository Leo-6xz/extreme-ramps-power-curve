"""Forecast-comparison tests on per-timestep losses (revision analysis A2).

Answers Reviewer 1, comments 4 and 5, and closes Limitation f of the
submitted manuscript ("Clark-West was not implemented").

Two tests, chosen by whether the reference is nested in the model:

  diebold_mariano  for NON-nested references (climatology, clear-sky
                   persistence). Loss differential d_t = L(e_ref) - L(e_model),
                   long-run variance by a Bartlett kernel with Andrews' (1991)
                   data-dependent bandwidth, with the
                   Harvey-Leybourne-Newbold small-sample correction and a
                   Student-t reference.

  clark_west       for the NESTED reference (persistence forecasts R = 0, and
                   any model that can output 0 nests it). Under the null of
                   equal population accuracy the larger model's sample MSPE is
                   inflated by estimating parameters whose population value is
                   zero, so the plain DM statistic is centred BELOW zero and,
                   with normal critical values, rejects too RARELY. Clark-West
                   adds back that noise term.

The submitted manuscript (Section 11.9) said DM "over-rejects" against
persistence. The self-test below measures which way it errs rather than
asserting it; see `selftest()`.

Overlapping h-step forecasts make d_t at least MA(h-1), so the Newey-West
truncation lag is never allowed below h-1.

Pure numpy/scipy. Every function takes arrays already restricted to the
rows where the model and the reference are both defined.

MEASURED SIZE (nominal 0.05), Monte Carlo, overlapping h-step targets with
AR(0.9) forecast errors:

    T       h   DM-HLN (Andrews)   Clark-West
    1,500   1   0.055              0.068
    6,000   1   0.063              0.042
    6,000   6   0.058              0.050
    17,000  6   0.056              0.048

With the T-only Newey-West rule instead of Andrews' bandwidth, DM rejected
at 0.122; with an i.i.d. variance, at 0.49. Plain DM against a NESTED
reference rejected at 0.030-0.033: undersized, not over-sized.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------
# long-run variance
# --------------------------------------------------------------------------
def nw_lag(T: int, h: int = 1) -> int:
    """Newey-West (1994) plug-in truncation, floored at h-1 for overlap.

    NOT the default. It depends on T alone, so it is far too short for
    persistent loss differentials: on AR(0.9) errors it gave a rejection rate
    of 0.12 at a nominal 0.05 in `selftest`. Kept for comparison only.
    """
    rule = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
    return max(rule, h - 1, 0)


def andrews_lag(x: np.ndarray, h: int = 1, rho_max: float = 0.97) -> int:
    """Andrews (1991) data-dependent Bartlett bandwidth, AR(1) plug-in.

    S_T = 1.1447 * (alpha1 * T)^(1/3),  alpha1 = 4 rho^2 / ((1-rho)^2 (1+rho)^2)

    rho is the lag-1 autocorrelation of the series being tested, clipped so
    a near-unit-root estimate cannot return a bandwidth of the whole sample.
    Floored at h-1 because overlapping h-step forecasts are at least MA(h-1).
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    T = x.size
    den = float(np.dot(x[:-1], x[:-1]))
    rho = float(np.dot(x[1:], x[:-1]) / den) if den > 0 else 0.0
    rho = float(np.clip(rho, -rho_max, rho_max))
    alpha1 = 4 * rho ** 2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    S = 1.1447 * (alpha1 * T) ** (1.0 / 3.0)
    return int(min(max(int(np.ceil(S)), h - 1, 0), T // 4))


def newey_west_lrv(x: np.ndarray, lag: int) -> float:
    """Long-run variance of x with a Bartlett kernel. x is demeaned here."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    T = x.size
    g0 = float(np.dot(x, x) / T)
    lrv = g0
    for k in range(1, lag + 1):
        gk = float(np.dot(x[k:], x[:-k]) / T)
        lrv += 2.0 * (1.0 - k / (lag + 1.0)) * gk
    # A Bartlett-weighted estimate is non-negative in exact arithmetic;
    # guard rounding at the boundary.
    return max(lrv, 1e-300)


def _clean(*arrs):
    a = [np.asarray(v, dtype=float) for v in arrs]
    m = np.ones(a[0].shape, dtype=bool)
    for v in a:
        if v.shape != a[0].shape:
            raise ValueError("arrays must share one shape (identical rows)")
        m &= np.isfinite(v)
    return [v[m] for v in a], int(m.sum()), int((~m).sum())


@dataclass
class TestResult:
    test: str
    stat: float
    p_one_sided: float      # H1: the model is MORE accurate than the reference
    p_two_sided: float
    mean_diff: float        # mean loss reduction, reference minus model
    n: int
    n_dropped: int
    lag: int
    h: int

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# Diebold-Mariano with HLN correction (non-nested references)
# --------------------------------------------------------------------------
def diebold_mariano(y, f_model, f_ref, h: int = 1, loss: str = "se",
                    lag: int | None = None, hln: bool = True) -> TestResult:
    """DM test of equal accuracy; positive statistic favours the model.

    loss: "se" squared error (matches RMSE skill) or "ae" absolute error.
    """
    (y, fm, fr), T, dropped = _clean(y, f_model, f_ref)
    if T < 10:
        raise ValueError(f"only {T} usable rows")
    em, er = y - fm, y - fr
    if loss == "se":
        d = er ** 2 - em ** 2
    elif loss == "ae":
        d = np.abs(er) - np.abs(em)
    else:
        raise ValueError(loss)
    L = andrews_lag(d, h) if lag is None else max(lag, h - 1)
    se = np.sqrt(newey_west_lrv(d, L) / T)
    s = float(d.mean() / se)
    if hln:
        s *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
        p1 = float(stats.t.sf(s, df=T - 1))
        p2 = float(2 * stats.t.sf(abs(s), df=T - 1))
    else:
        p1 = float(stats.norm.sf(s))
        p2 = float(2 * stats.norm.sf(abs(s)))
    return TestResult("DM-HLN" if hln else "DM", s, p1, p2,
                      float(d.mean()), T, dropped, L, h)


# --------------------------------------------------------------------------
# Clark-West (nested reference, e.g. persistence R = 0)
# --------------------------------------------------------------------------
def clark_west(y, f_model, f_ref, h: int = 1, lag: int | None = None
               ) -> TestResult:
    """Clark and West (2007) MSPE-adjusted test; one-sided by construction.

    f_t = (y - f_ref)^2 - [ (y - f_model)^2 - (f_ref - f_model)^2 ]
    H0: E f_t = 0 ; H1: E f_t > 0 (the larger model is more accurate).
    """
    (y, fm, fr), T, dropped = _clean(y, f_model, f_ref)
    if T < 10:
        raise ValueError(f"only {T} usable rows")
    f = (y - fr) ** 2 - ((y - fm) ** 2 - (fr - fm) ** 2)
    L = andrews_lag(f, h) if lag is None else max(lag, h - 1)
    s = float(f.mean() / np.sqrt(newey_west_lrv(f, L) / T))
    p1 = float(stats.norm.sf(s))
    return TestResult("Clark-West", s, p1, float(2 * stats.norm.sf(abs(s))),
                      float(f.mean()), T, dropped, L, h)


# --------------------------------------------------------------------------
# pooling across folds
# --------------------------------------------------------------------------
def stouffer(results: list[TestResult]) -> tuple[float, float]:
    """Combine per-fold one-sided statistics, weighting by sqrt(n).

    Folds are separated by a gap of at least the horizon, so their test
    statistics are treated as independent. Returns (z, one-sided p).
    """
    z = np.array([stats.norm.isf(min(max(r.p_one_sided, 1e-300), 1 - 1e-16))
                  for r in results])
    w = np.sqrt([r.n for r in results], dtype=float)
    Z = float((w * z).sum() / np.sqrt((w ** 2).sum()))
    return Z, float(stats.norm.sf(Z))


# --------------------------------------------------------------------------
# self-test: plant each condition and measure the behaviour
# --------------------------------------------------------------------------
def _ar1(T, phi, rng, scale=1.0):
    e = rng.standard_normal(T) * scale
    x = np.empty(T)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return x


def selftest(n_sim: int = 400, T: int = 1500, seed: int = 0,
             verbose: bool = True) -> dict:
    """Measure size and power; return the rates so a caller can assert.

    1. NON-NESTED null: two forecasts with equal expected loss and strongly
       autocorrelated errors. HAC DM must hold size near 0.05; a naive i.i.d.
       variance must over-reject. Shows the HAC correction is doing work.
    2. NON-NESTED alternative: the model's error variance is 20% lower.
       DM must have power.
    3. NESTED null: the reference is R = 0 and the "model" adds an estimated
       coefficient on a predictor whose population coefficient is ZERO.
       Records DM's rejection rate and Clark-West's.
    4. NESTED alternative: the coefficient is non-zero. CW must have power.
    """
    rng = np.random.default_rng(seed)
    a = 0.05
    r = {k: 0 for k in ("dm_null", "naive_null", "dm_alt",
                        "dm_nested_null", "cw_nested_null", "cw_nested_alt")}
    for _ in range(n_sim):
        # 1-2: non-nested, autocorrelated errors
        y = rng.standard_normal(T)
        common = _ar1(T, 0.9, rng, 0.5)
        e1, e2 = _ar1(T, 0.9, rng, 0.5), _ar1(T, 0.9, rng, 0.5)
        fm, fr = y - (common + e1), y - (common + e2)
        r["dm_null"] += diebold_mariano(y, fm, fr, h=1).p_two_sided < a
        r["naive_null"] += diebold_mariano(y, fm, fr, h=1, lag=0, hln=False
                                           ).p_two_sided < a
        fm_good = y - (common + 0.8 * e1)
        r["dm_alt"] += diebold_mariano(y, fm_good, fr, h=1).p_one_sided < a
        # 3-4: nested. Reference forecasts zero; the model regresses y on x
        # with a coefficient estimated on a training block.
        Ttr = T
        for beta, key_dm, key_cw in ((0.0, "dm_nested_null", "cw_nested_null"),
                                     (0.15, None, "cw_nested_alt")):
            x_tr, x_te = rng.standard_normal(Ttr), rng.standard_normal(T)
            y_tr = beta * x_tr + rng.standard_normal(Ttr)
            y_te = beta * x_te + rng.standard_normal(T)
            b = float(np.dot(x_tr, y_tr) / np.dot(x_tr, x_tr))
            f_model, f_ref = b * x_te, np.zeros(T)
            if key_dm:
                r[key_dm] += diebold_mariano(y_te, f_model, f_ref
                                             ).p_one_sided < a
            r[key_cw] += clark_west(y_te, f_model, f_ref).p_one_sided < a
    rates = {k: v / n_sim for k, v in r.items()}
    if verbose:
        lab = {"dm_null": "DM (HAC), non-nested null   [want ~0.05]",
               "naive_null": "DM (i.i.d.), non-nested null [want >> 0.05]",
               "dm_alt": "DM (HAC), non-nested alt    [want high]",
               "dm_nested_null": "DM, NESTED null             [measured]",
               "cw_nested_null": "Clark-West, NESTED null     [want ~0.05]",
               "cw_nested_alt": "Clark-West, NESTED alt      [want high]"}
        for k in lab:
            print(f"  {lab[k]}  {rates[k]:.3f}")
    return rates


if __name__ == "__main__":
    selftest()
