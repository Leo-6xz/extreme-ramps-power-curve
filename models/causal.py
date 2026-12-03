"""Causal discovery preparation and PCMCI+ wrapper (STEP 9, PART IX).

**PCMCI+ itself is NOT reimplemented here.** PART XLIV forbids reimplementing
an algorithm whose reference implementation exists and is validated:
`run_pcmci` is a thin wrapper over tigramite, and raises a clear instruction
if tigramite is absent.

What IS here is the preparation and assumption-checking layer, because that is
where causal discovery on this kind of data goes wrong. PCMCI+ will return a
graph from any matrix you hand it. Whether that graph means anything depends
on four things it cannot check for you:

1. **Stationarity.** A diurnal cycle drives irradiance, temperature, and power
   simultaneously. Feed them in raw and PCMCI+ finds dense spurious links
   between everything, because they share a common periodic driver. The cycle
   must be removed or supplied as a context variable.

2. **Effective sample size.** 543,214 samples at 10-minute resolution with
   lag-1 autocorrelation near 0.99 carry far less information than n suggests.
   Significance computed on n rather than n_eff will call noise causal. This
   module computes n_eff and warns when the test count outruns it.

3. **Causal sufficiency.** PCMCI+ assumes no unobserved confounder. Solar
   geometry and synoptic weather are exactly that unless included. What cannot
   be included must be stated as a limitation, not quietly assumed away.

4. **Regime stationarity.** Hill of Towie's operating regime changes at
   2022-09 (HANDOFF 8.6). A graph fitted across the boundary mixes two
   mechanisms. Run per regime and compare, or condition on the indicator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TIGRAMITE_HINT = (
    "tigramite is required for PCMCI+ and is not importable at all.\n"
    "  pip install tigramite\n"
    "PCMCI+ is deliberately NOT reimplemented here: the reference "
    "implementation is validated and a hand-rolled version would not be."
)


def deseasonalise(df: pd.DataFrame, diurnal: bool = True, annual: bool = True,
                  method: str = "mean") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove the diurnal and annual cycles, returning (residual, cycle).

    A shared periodic driver makes every variable correlate with every other.
    PCMCI+ reads that as dense causal structure. Removing the cycle first is
    standard practice in causal discovery on geophysical series.

    **Fit on training data only** when the residual will be used for a graph
    that informs a forecast — the cycle is estimated from the data and carries
    information about it.

    The cycle is returned as well as the residual so it can be inspected and,
    if wanted, supplied to PCMCI+ as a context variable instead.
    """
    idx = pd.DatetimeIndex(df.index)
    keys = []
    if diurnal:
        keys.append(idx.hour + idx.minute / 60.0)
    if annual:
        keys.append(idx.dayofyear)
    if not keys:
        return df.copy(), df * 0.0

    grouper = [pd.Series(k, index=df.index) for k in keys]
    agg = df.groupby(grouper, observed=True).transform(method)
    return df - agg, agg


def effective_sample_size(x, max_lag: int = 200) -> float:
    """n_eff from the integrated autocorrelation.

        n_eff = n / (1 + 2 * sum_k rho_k)

    At 10-minute resolution with rho_1 near 0.99, a 543,214-sample series can
    carry the information of only a few thousand independent observations.
    Significance thresholds computed on n rather than n_eff will call noise
    causal, and the error is severe: a factor of 100 in n is a factor of 10 in
    the standard error.
    """
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    if n < 50:
        return float(n)
    v = v - v.mean()
    denom = float(np.dot(v, v))
    if denom <= 0:
        return float(n)
    total = 0.0
    for k in range(1, min(max_lag, n - 1)):
        rho = float(np.dot(v[:-k], v[k:]) / denom)
        if rho <= 0:                       # standard truncation at first
            break                          # non-positive autocorrelation
        total += rho
    return float(n / (1.0 + 2.0 * total))


def subsample_to_independence(df: pd.DataFrame, target: str | None = None,
                              max_lag: int = 200) -> tuple[pd.DataFrame, int]:
    """Thin the series to roughly the decorrelation interval.

    Returns (thinned, stride). PCMCI+ handles autocorrelation explicitly, so
    thinning is not always necessary — but it makes the effective and nominal
    sample sizes comparable, which makes significance interpretable, and it
    keeps runtime tractable on 543k samples.
    """
    col = target or df.columns[0]
    n_eff = effective_sample_size(df[col].to_numpy(), max_lag)
    stride = max(1, int(round(len(df) / max(n_eff, 1.0))))
    return df.iloc[::stride].copy(), stride


def check_assumptions(df: pd.DataFrame, tau_max: int = 6,
                      alpha: float = 0.05, deterministic=()) -> pd.DataFrame:
    """Per-variable report on what PCMCI+ needs and cannot verify itself.

    Reports missingness, lag-1 autocorrelation, effective sample size, and
    whether n_eff supports the number of conditional independence tests the
    run will perform. PCMCI+ tests roughly N^2 * tau_max links; with far fewer
    effective samples than tests, the result is not interpretable.
    """
    # A DETERMINISTIC variable — solar elevation, a calendar cycle — has an
    # n_eff near zero because it is perfectly autocorrelated, but that number
    # is meaningless: it carries no sampling error to begin with. Reported for
    # transparency, excluded from the verdict.
    det = set(deterministic)
    rows = []
    n_vars = df.shape[1]
    n_tests = n_vars * n_vars * tau_max
    for c in df.columns:
        v = df[c].to_numpy(dtype=float)
        finite = v[np.isfinite(v)]
        if finite.size < 50:
            rows.append({"variable": c, "n": int(finite.size),
                         "verdict": "TOO FEW"})
            continue
        d = finite - finite.mean()
        rho1 = (float(np.dot(d[:-1], d[1:]) / np.dot(d, d))
                if np.dot(d, d) > 0 else np.nan)
        n_eff = effective_sample_size(v)
        # A rule of thumb, not a theorem: fewer than ~10 effective samples per
        # test and the graph is being read out of noise.
        per_test = n_eff / max(n_tests, 1)
        rows.append({
            "variable": c, "n": int(finite.size),
            "missing": round(1 - finite.size / len(v), 4),
            "lag1_autocorr": round(rho1, 4) if np.isfinite(rho1) else np.nan,
            "n_eff": round(n_eff, 1),
            "n_eff_per_test": round(per_test, 2),
            "verdict": ("DETERMINISTIC" if c in det else
                        "OK" if per_test >= 10 else
                        "THIN" if per_test >= 1 else "INSUFFICIENT")})
    out = pd.DataFrame(rows)
    out.attrs["n_tests"] = n_tests
    out.attrs["tau_max"] = tau_max
    return out


def cycle_context(index, latitude: float | None = None,
                  longitude: float | None = None) -> pd.DataFrame:
    """Time-of-day and season as EXPLICIT variables, rather than removed.

    Deseasonalising blinds the algorithm to the cycle. Supplying it instead
    lets PCMCI+ CONDITION on it: a link between two variables that survives
    conditioning on solar geometry is a link the cycle does not explain, which
    is a stronger statement than one made after the cycle was subtracted.

    It also matters physically at a wind site: solar elevation drives
    boundary-layer stability, which drives shear and turbulence. That is a
    real mechanism, not a nuisance, and removing it deletes the pathway.

    Sine and cosine pairs rather than raw hour and day-of-year, so that 23:00
    and 01:00 are adjacent rather than maximally distant.
    """
    idx = pd.DatetimeIndex(index)

    # SOLAR ELEVATION ALONE by default. It encodes diurnal AND annual geometry
    # in ONE variable, where sin/cos pairs for both need four. PCMCI+ runs
    # roughly n_vars^2 * tau_max tests, so four extra variables take a 4-var
    # problem from 96 tests to 486 — and the data supports a few hundred
    # effective samples. Parsimony in the variable set buys statistical power
    # directly.
    if latitude is not None and longitude is not None:
        from qc.solar import solar_position
        sp = solar_position(idx.tz_convert("UTC") if idx.tz else idx,
                            latitude, longitude)
        return pd.DataFrame({"solar_elevation": sp["elevation"].to_numpy()},
                            index=idx)

    hod = idx.hour + idx.minute / 60.0
    return pd.DataFrame({
        "tod_sin": np.sin(2 * np.pi * hod / 24.0),
        "tod_cos": np.cos(2 * np.pi * hod / 24.0),
        "doy_sin": np.sin(2 * np.pi * idx.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * idx.dayofyear / 365.25),
    }, index=idx)


def exogenous_constraints(var_names, exogenous, tau_max: int) -> dict:
    """Forbid any link INTO an exogenous variable.

    Solar geometry, teleconnection indices and reanalysis pressure can cause
    what happens at a wind farm; nothing at the farm causes them. Encoding
    that removes whole classes of nonsense orientation and gives PCMCI+ fixed
    points to orient the rest against — a variable that cannot be an effect
    can break a contemporaneous tie that would otherwise stay `o-o`.

    This is the physics entering the causal discovery, and it is knowledge
    the algorithm cannot obtain from the data.

    Returns tigramite's `link_assumptions`: {target_index: {(source_index,
    -lag): link_type}}. An omitted entry is a FORBIDDEN link.
    """
    exo = set(exogenous)
    unknown = exo - set(var_names)
    if unknown:
        raise ValueError(f"exogenous names not among variables: {sorted(unknown)}")
    la: dict[int, dict] = {}
    for j, vj in enumerate(var_names):
        entries: dict = {}
        if vj in exo:
            # its own past only — an exogenous variable may still be
            # autocorrelated, but nothing else may point into it
            for t in range(1, tau_max + 1):
                entries[(j, -t)] = "-?>"
        else:
            for i, _vi in enumerate(var_names):
                for t in range(0, tau_max + 1):
                    if t == 0 and i == j:
                        continue
                    entries[(i, -t)] = "o?o" if t == 0 else "-?>"
        la[j] = entries
    return la


def run_pcmci(df: pd.DataFrame, tau_max: int = 6, alpha: float = 0.05,
              test: str = "parcorr", mask: np.ndarray | None = None,
              link_assumptions: dict | None = None,
              verbosity: int = 0):
    """Thin wrapper over tigramite's PCMCI+.

    `test`: 'parcorr' (linear, fast, the default) or 'gpdc'/'cmiknn'
    (nonlinear, far slower). Start linear: a nonlinear test on a series this
    autocorrelated is expensive and the linear result is the one to sanity
    check against.

    `mask` marks samples to EXCLUDE (True = masked out), which is how the QC
    flags enter: an observation that failed quality control must not
    contribute to a causal link.

    Returns tigramite's own results dict unchanged, so nothing is lost in
    translation.
    """
    # Distinguish "tigramite absent" from "tigramite present but a dependency
    # or API path is wrong". ModuleNotFoundError subclasses ImportError, so
    # catching ImportError blindly reports a missing joblib as a missing
    # tigramite — which is what happened here, and a test read the misleading
    # message as a legitimate absence and passed.
    try:
        import tigramite  # noqa: F401
    except ImportError as e:
        raise ImportError(TIGRAMITE_HINT) from e

    try:
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI
    except ImportError as e:
        raise ImportError(
            f"tigramite is installed but importing PCMCI+ failed: {e}\n"
            f"Its wheel does not declare every dependency; `joblib` is the "
            f"usual missing one:\n  pip install joblib\n"
            f"If the failure names a tigramite submodule instead, the API "
            f"path has changed between versions — check "
            f"tigramite.independence_tests for the current layout."
        ) from e

    if test == "parcorr":
        ci = ParCorr(significance="analytic")
    elif test == "gpdc":  # pragma: no cover
        from tigramite.independence_tests.gpdc import GPDC
        ci = GPDC(significance="analytic")
    elif test == "cmiknn":  # pragma: no cover
        from tigramite.independence_tests.cmiknn import CMIknn
        ci = CMIknn(significance="shuffle_test")
    else:
        raise ValueError(f"unknown test {test!r}")

    data = df.to_numpy(dtype=float)
    frame = (pp.DataFrame(data, var_names=list(df.columns),
                          mask=mask.astype(bool) if mask is not None else None)
             if mask is not None else
             pp.DataFrame(data, var_names=list(df.columns)))
    pcmci = PCMCI(dataframe=frame, cond_ind_test=ci, verbosity=verbosity)
    kwargs = {"tau_min": 0, "tau_max": tau_max, "pc_alpha": alpha}
    if link_assumptions is not None:
        kwargs["link_assumptions"] = link_assumptions
    return pcmci.run_pcmciplus(**kwargs)


# PCMCI+ link types in its `graph` array. The distinction matters: only
# '-->' is a directed causal claim. The others say the data could not settle
# the direction, or that a latent confounder is implied.
LINK_MEANING = {
    "-->": "directed",
    "<--": "directed (reversed indexing)",
    "o-o": "adjacent, direction UNDETERMINED",
    "o->": "partially oriented",
    "<->": "confounded — a latent common cause is implied",
    "x-x": "conflicting orientation",
}


def summarise_links(results: dict, var_names, alpha: float = 0.05
                    ) -> pd.DataFrame:
    """Flatten a PCMCI+ result into a readable table of links.

    **Uses the `graph` when PCMCI+ provides one.** The p-value matrix alone
    says which links are significant, not which are ORIENTED — and PCMCI+'s
    whole contribution over a correlation screen is that it orients what it
    can and admits what it cannot. Reading p-values only would discard that
    and report an undirected screen as if it were causal.

    A '<->' link means a latent common cause is implied, which at these sites
    is a live possibility: synoptic weather is unobserved unless supplied.
    """
    p = np.asarray(results["p_matrix"])
    val = np.asarray(results["val_matrix"])
    graph = results.get("graph")
    g = np.asarray(graph) if graph is not None else None
    rows = []
    n = p.shape[0]
    for i in range(n):
        for j in range(n):
            for tau in range(p.shape[2]):
                link = str(g[i, j, tau]) if g is not None else ""
                # With a graph, the graph decides. Without one, fall back to
                # significance and say so in `kind`.
                if g is not None:
                    if not link or link == "":
                        continue
                elif p[i, j, tau] >= alpha:
                    continue
                if g is not None:
                    kind = LINK_MEANING.get(link, f"unrecognised {link!r}")
                else:
                    kind = ("contemporaneous (direction may be undetermined)"
                            if tau == 0 else "lagged, from p-value only")
                rows.append({
                    "source": var_names[i], "target": var_names[j],
                    "lag": tau, "link": link or "n/a",
                    "strength": float(val[i, j, tau]),
                    "p": float(p[i, j, tau]), "kind": kind})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.reindex(out["strength"].abs().sort_values(
            ascending=False).index).reset_index(drop=True)
    return out


def bootstrap_graph_stability(df: pd.DataFrame, n_boot: int = 50,
                              block: int = 48, tau_max: int = 6,
                              alpha: float = 0.01,
                              link_assumptions: dict | None = None,
                              random_state: int = 0,
                              verbose: bool = True) -> pd.DataFrame:
    """How often does each link survive resampling?

    A graph reported from one fit is a point estimate with no stated
    uncertainty. Refitting on block-resampled series gives an occurrence
    frequency per link, and only links appearing in most resamples should
    carry interpretive weight.

    **This matters more for a NEGATIVE result than a positive one.** The claim
    here is that no lagged cross-variable link exists. A single fit finding
    none could mean the structure is absent or that this particular sample
    missed it. If no resample finds one either, the absence is a property of
    the data rather than of one draw.

    Blocks preserve local dependence; an i.i.d. resample of an autocorrelated
    series destroys exactly the structure being tested for.
    """
    rng = np.random.default_rng(random_state)
    n = len(df)
    if n < block * 3:
        raise ValueError(f"{n} rows is too short for block {block}")
    names = list(df.columns)
    counts: dict = {}
    n_ok = 0

    for b in range(n_boot):
        k = int(np.ceil(n / block))
        starts = rng.integers(0, n - block, size=k)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        sample = df.iloc[idx].reset_index(drop=True)
        try:
            res = run_pcmci(sample, tau_max=tau_max, alpha=alpha,
                            link_assumptions=link_assumptions)
        except Exception as e:                       # noqa: BLE001
            if verbose:
                print(f"    resample {b}: {type(e).__name__}: {e}")
            continue
        n_ok += 1
        links = summarise_links(res, names, alpha=alpha)
        for _, r in links.iterrows():
            key = (r["source"], r["target"], int(r["lag"]))
            e = counts.setdefault(key, {"n": 0, "strengths": [],
                                        "links": []})
            e["n"] += 1
            e["strengths"].append(float(r["strength"]))
            e["links"].append(str(r.get("link", "")))
        if verbose and (b + 1) % 10 == 0:
            print(f"    {b + 1}/{n_boot} resamples")

    rows = []
    for (src, tgt, lag), e in counts.items():
        st = np.array(e["strengths"])
        rows.append({
            "source": src, "target": tgt, "lag": lag,
            "frequency": e["n"] / max(n_ok, 1),
            "mean_strength": float(st.mean()),
            "sign_stability": float(max((st > 0).mean(), (st < 0).mean())),
            "modal_link": max(set(e["links"]), key=e["links"].count),
            "cross_variable": src != tgt, "lagged": lag > 0,
        })
    t = pd.DataFrame(rows)
    if len(t):
        t = t.sort_values("frequency", ascending=False).reset_index(drop=True)
    t.attrs["n_resamples"] = n_ok
    t.attrs["n_requested"] = n_boot
    return t


def summarise_stability(t: pd.DataFrame, threshold: float = 0.8) -> dict:
    """Verdict on a bootstrap stability table.

    Reports how many links are stable, and separately whether any LAGGED
    CROSS-VARIABLE link appeared in any resample at all. The second is the
    positive control for the negative claim: if none ever appears, the
    absence is robust to resampling.
    """
    if t.empty:
        return {"n_links": 0, "note": "no links in any resample"}
    stable = t[t["frequency"] >= threshold]
    lagged_cross = t[t["lagged"] & t["cross_variable"]]
    return {
        "n_resamples": t.attrs.get("n_resamples"),
        "n_links_seen": int(len(t)),
        "n_stable": int(len(stable)),
        "stable_links": [f"{r.source}->{r.target}@{r.lag}"
                         for r in stable.itertuples()],
        "lagged_cross_variable_ever_seen": int(len(lagged_cross)),
        "max_frequency_lagged_cross": (float(lagged_cross["frequency"].max())
                                       if len(lagged_cross) else 0.0),
        "negative_result_robust": bool(
            len(lagged_cross) == 0
            or lagged_cross["frequency"].max() < 0.2),
    }
