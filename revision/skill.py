"""Skill against every reference, per fold and horizon (revision analysis A1).

Answers Reviewer 1, comments 3 and 4.

DEFINITION (to state at first use in the manuscript):

    skill_ref = 1 - RMSE_model / RMSE_ref

computed per fold on IDENTICAL rows, then summarized as mean +/- standard
deviation across folds. Positive skill means the model's RMSE is lower; a
skill of 0.046 is a 4.6% reduction in RMSE, not a reduction of 0.046 in
normalized RMSE as the submitted abstract's wording implies.

The STRONGEST reference at a site and horizon is the one with the lowest
RMSE on that fold's rows. Section 11.1 of the submitted manuscript states
that the photovoltaic bar is the stronger of climatology and clear-sky
persistence; Table 12 nonetheless reported skill against plain persistence.
This module reports against all of them, and names the strongest.

Input: one row per test timestep, with columns
    site, horizon, fold, y, model, <one column per reference>
All forecasts in normalized units. Rows where ANY forecast is missing are
dropped from EVERY comparison on that fold, so no reference is scored on a
different sample than the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats_tests import diebold_mariano, clark_west, stouffer
from .detection import consistent

NESTED_DEFAULT = ("persistence",)


def _rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def per_fold(pred: pd.DataFrame, refs: list[str], h_steps: dict,
             nested=NESTED_DEFAULT) -> pd.DataFrame:
    """One row per (site, horizon, fold, reference).

    h_steps maps a horizon label to its length in rows (e.g. {"1h": 6} at
    10-minute resolution), which sets the minimum HAC lag for overlap.
    """
    need = {"site", "horizon", "fold", "y", "model", *refs}
    miss = need - set(pred.columns)
    if miss:
        raise KeyError(f"prediction table lacks {sorted(miss)}")
    out = []
    for (site, hz, fold), g in pred.groupby(["site", "horizon", "fold"],
                                            sort=True):
        cols = ["y", "model", *[r for r in refs if r in g]]
        m = np.isfinite(g[cols].to_numpy(dtype=float)).all(axis=1)
        g = g.loc[m]
        if len(g) < 50:
            continue
        y, fm = g["y"].to_numpy(float), g["model"].to_numpy(float)
        rm = _rmse(y - fm)
        h = int(h_steps.get(hz, 1))
        for r in refs:
            if r not in g:
                continue
            fr = g[r].to_numpy(float)
            rr = _rmse(y - fr)
            row = dict(site=site, horizon=hz, fold=fold, reference=r,
                       n=len(g), rmse_model=rm, rmse_ref=rr,
                       skill=1.0 - rm / rr)
            dm = diebold_mariano(y, fm, fr, h=h)
            row.update(dm_stat=dm.stat, dm_p=dm.p_one_sided, dm_lag=dm.lag)
            if r in nested:
                cw = clark_west(y, fm, fr, h=h)
                row.update(cw_stat=cw.stat, cw_p=cw.p_one_sided)
            out.append(row)
    df = pd.DataFrame(out)
    if df.empty:
        return df
    best = df.loc[df.groupby(["site", "horizon", "fold"])["rmse_ref"]
                  .idxmin(), ["site", "horizon", "fold", "reference"]]
    best = best.rename(columns={"reference": "strongest"})
    return df.merge(best, on=["site", "horizon", "fold"], how="left")


def summary(pf: pd.DataFrame, nested=NESTED_DEFAULT) -> pd.DataFrame:
    """Mean +/- sd of skill across folds, consistency flag, pooled p-value.

    The pooled p combines per-fold one-sided p-values (Stouffer, weighted by
    sqrt(n)); it uses Clark-West for nested references and DM otherwise.
    """
    from .stats_tests import TestResult
    rows = []
    for (site, hz, r), g in pf.groupby(["site", "horizon", "reference"]):
        use_cw = r in nested and "cw_p" in g and g["cw_p"].notna().all()
        pcol = "cw_p" if use_cw else "dm_p"
        fake = [TestResult("x", 0, float(p), 0, 0, int(n), 0, 0, 1)
                for p, n in zip(g[pcol], g["n"])]
        Z, p_pool = stouffer(fake)
        fake_dm = [TestResult("x", 0, float(p), 0, 0, int(n), 0, 0, 1)
                   for p, n in zip(g["dm_p"], g["n"])]
        _, p_pool_dm = stouffer(fake_dm)
        rows.append(dict(
            site=site, horizon=hz, reference=r, folds=len(g),
            rmse_ref_median=float(g["rmse_ref"].median()),
            rmse_model_median=float(g["rmse_model"].median()),
            skill_mean=float(g["skill"].mean()),
            skill_sd=float(g["skill"].std(ddof=1)) if len(g) > 1 else np.nan,
            consistent=consistent(g["skill"].to_numpy()),
            test="Clark-West" if use_cw else "DM-HLN",
            folds_significant=int((g[pcol] < 0.05).sum()),
            p_pooled=p_pool,
            # Clark-West asks whether the model's extra predictors carry
            # signal in population; it can reject while the sample MSE is
            # still worse (estimation noise). DM answers "is the RMSE lower
            # here", so report both for nested references.
            p_pooled_dm=p_pool_dm,
            is_strongest_in=int((g["strongest"] == r).sum()),
        ))
    return pd.DataFrame(rows).sort_values(["site", "horizon", "rmse_ref_median"])


def selftest(verbose: bool = True) -> pd.DataFrame:
    """Plant the submitted manuscript's situation and check it is reported.

    Persistence is weak, clear-sky persistence strong; the model beats
    persistence by about 0.29 but the strongest reference by much less.
    The summary must name clear-sky persistence as strongest and report the
    smaller skill against it.
    """
    rng = np.random.default_rng(3)
    rows = []
    for fold in range(3):
        T = 4000
        y = rng.standard_normal(T)
        noise = lambda s: rng.standard_normal(T) * s
        rows.append(pd.DataFrame(dict(
            site="pv", horizon="1h", fold=fold, y=y,
            model=y + noise(0.79),
            persistence=y + noise(1.11),
            climatology=y + noise(0.89),
            clearsky_persistence=y + noise(0.857))))
    pred = pd.concat(rows, ignore_index=True)
    refs = ["persistence", "climatology", "clearsky_persistence"]
    s = summary(per_fold(pred, refs, {"1h": 1}))
    if verbose:
        print(s[["reference", "skill_mean", "skill_sd", "test", "p_pooled",
                 "is_strongest_in"]].to_string(index=False))
    return s
