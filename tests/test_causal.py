"""Tests for causal discovery preparation.

PCMCI+ itself is tigramite's and is not tested here. What is tested is the
layer that decides whether its output means anything: cycle removal, effective
sample size, and the assumption checks.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import causal as C  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def test_deseasonalise():
    print("\ncycle removal — a shared driver fakes causal structure")
    n = 24 * 60 * 6
    idx = pd.date_range("2024-01-01", periods=n, freq="10min", tz="UTC")
    rng = np.random.default_rng(3)
    cycle = np.sin(2 * np.pi * (idx.hour + idx.minute / 60) / 24)

    # three variables driven ONLY by the shared cycle, plus private noise
    df = pd.DataFrame({
        "a": 10 * cycle + rng.normal(0, 0.5, n),
        "b": 5 * cycle + rng.normal(0, 0.5, n),
        "c": -3 * cycle + rng.normal(0, 0.5, n)}, index=idx)

    raw = float(np.corrcoef(df["a"], df["b"])[0, 1])
    resid, cyc = C.deseasonalise(df, diurnal=True, annual=False)
    out = float(np.corrcoef(resid["a"], resid["b"])[0, 1])
    check("raw variables look strongly related", abs(raw) > 0.9,
          f"r = {raw:.3f}")
    check("after cycle removal the spurious link is gone", abs(out) < 0.1,
          f"r = {out:.3f} — PCMCI+ on the raw frame would find dense "
          "structure that is only the sun")
    check("the cycle is returned for inspection",
          cyc.shape == df.shape and float(cyc["a"].std()) > 1.0)
    check("residual has near-zero mean per bucket",
          abs(float(resid["a"].mean())) < 0.05)

    # a genuine relationship must SURVIVE cycle removal
    df2 = df.copy()
    df2["d"] = 2.0 * df["a"].to_numpy() + rng.normal(0, 0.5, n)
    r2, _ = C.deseasonalise(df2, diurnal=True, annual=False)
    kept = float(np.corrcoef(r2["a"], r2["d"])[0, 1])
    # With a = 10*cycle + N(0,0.5) and d = 2a + N(0,0.5), the residuals are
    # 2*noise_a + noise_d against noise_a, so the expected correlation is
    # 2*0.25 / (0.5 * sqrt(1.25)) = 0.894 — high, but not 0.9. The point is
    # that it SURVIVES while the spurious link (0.03) does not.
    check("a real relationship survives cycle removal", kept > 0.85,
          f"r = {kept:.3f} (expected ~0.894), against {out:.3f} for the "
          "purely cycle-driven pair")


def test_effective_sample_size():
    print("\neffective sample size — n is not the information content")
    rng = np.random.default_rng(7)
    n = 20000
    iid = rng.normal(0, 1, n)
    n_eff_iid = C.effective_sample_size(iid)
    check("independent data has n_eff about n",
          0.7 * n < n_eff_iid < 1.3 * n, f"{n_eff_iid:,.0f} of {n:,}")

    # AR(1) with rho = 0.99, like 10-minute power
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.99 * ar[i - 1] + rng.normal(0, 1)
    n_eff_ar = C.effective_sample_size(ar)
    check("strongly autocorrelated data has far fewer effective samples",
          n_eff_ar < n / 20, f"{n_eff_ar:,.0f} of {n:,} "
          f"({n / max(n_eff_ar, 1):.0f}x reduction)")
    check("and that is the factor significance would be wrong by",
          n_eff_ar < n_eff_iid / 10)

    check("a short series returns its own length",
          C.effective_sample_size(np.arange(10.0)) == 10.0)


def test_subsample():
    print("\nthinning to roughly independent samples")
    rng = np.random.default_rng(11)
    n = 20000
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.98 * ar[i - 1] + rng.normal(0, 1)
    idx = pd.date_range("2016-01-01", periods=n, freq="10min", tz="UTC")
    df = pd.DataFrame({"x": ar}, index=idx)
    thin, stride = C.subsample_to_independence(df)
    check("a stride greater than one is chosen", stride > 1, f"stride {stride}")
    check("the thinned series is shorter by that stride",
          abs(len(thin) - n / stride) <= 1, f"{len(thin)} rows")
    r_before = C.effective_sample_size(df["x"].to_numpy()) / n
    r_after = C.effective_sample_size(thin["x"].to_numpy()) / len(thin)
    check("thinned data is closer to independent",
          r_after > r_before, f"{r_before:.3f} -> {r_after:.3f}")


def test_check_assumptions():
    print("\nassumption report")
    rng = np.random.default_rng(5)
    n = 5000
    idx = pd.date_range("2016-01-01", periods=n, freq="10min", tz="UTC")
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.995 * ar[i - 1] + rng.normal(0, 1)
    df = pd.DataFrame({"iid": rng.normal(0, 1, n), "sticky": ar}, index=idx)
    df.loc[df.index[:500], "iid"] = np.nan

    t = C.check_assumptions(df, tau_max=6)
    check("one row per variable", len(t) == 2)
    check("missingness reported",
          abs(float(t[t["variable"] == "iid"]["missing"].iloc[0]) - 0.1) < 0.01)
    sticky = t[t["variable"] == "sticky"].iloc[0]
    iid = t[t["variable"] == "iid"].iloc[0]
    check("autocorrelation distinguishes the two",
          sticky["lag1_autocorr"] > 0.9 and abs(iid["lag1_autocorr"]) < 0.1,
          f"{sticky['lag1_autocorr']:.3f} vs {iid['lag1_autocorr']:.3f}")
    check("the sticky variable has far fewer effective samples",
          sticky["n_eff"] < iid["n_eff"] / 10,
          f"{sticky['n_eff']:.0f} vs {iid['n_eff']:.0f}")
    check("a verdict is given per variable",
          set(t["verdict"]) <= {"OK", "THIN", "INSUFFICIENT", "TOO FEW"},
          str(list(t["verdict"])))
    check("the test count is recorded", t.attrs["n_tests"] == 2 * 2 * 6,
          str(t.attrs["n_tests"]))

    thin = C.check_assumptions(df.iloc[:200], tau_max=6)
    check("a short record is flagged, not silently accepted",
          "OK" not in set(thin["verdict"]), str(list(thin["verdict"])))


def test_pcmci_absent_is_explicit():
    print("\nPCMCI+ is wrapped, not reimplemented")
    idx = pd.date_range("2016-01-01", periods=200, freq="10min", tz="UTC")
    df = pd.DataFrame({"a": np.arange(200.0), "b": np.arange(200.0)},
                      index=idx)
    try:
        import tigramite  # noqa: F401
        have = True
    except ImportError:
        have = False

    if have:
        # tigramite is importable, so the end-to-end test MUST run. Letting an
        # ImportError from inside the wrapper fall through to the "absent"
        # branch is how a missing dependency became a passing test.
        try:
            _pcmci_end_to_end()
        except ImportError as e:
            check("tigramite present and PCMCI+ importable", False,
                  f"{type(e).__name__}: {str(e).splitlines()[0]}")
    else:
        try:
            C.run_pcmci(df)
            check("a clear install instruction is raised", False)
        except ImportError as e:
            check("a clear install instruction is raised",
                  "pip install tigramite" in str(e))
            check("and it says why PCMCI+ is not reimplemented",
                  "NOT reimplemented" in str(e))


def _pcmci_end_to_end():
    """Run the real wrapper on a system with a KNOWN causal structure.

    Planted:  x0 -> x1 at lag 1,  x1 -> x2 at lag 2.
    Absent:   x0 -> x2 directly, and every reverse direction.

    If PCMCI+ cannot recover a structure this clean, the wrapper's settings
    are wrong and nothing downstream can be trusted.
    """
    rng = np.random.default_rng(19)
    n = 4000
    x0 = rng.normal(0, 1, n)
    x1 = np.zeros(n)
    x2 = np.zeros(n)
    for t in range(2, n):
        x1[t] = 0.7 * x0[t - 1] + 0.3 * x1[t - 1] + rng.normal(0, 0.3)
        x2[t] = 0.7 * x1[t - 2] + 0.2 * x2[t - 1] + rng.normal(0, 0.3)
    idx = pd.date_range("2016-01-01", periods=n, freq="10min", tz="UTC")
    df = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2}, index=idx)

    res = C.run_pcmci(df, tau_max=3, alpha=0.05)
    links = C.summarise_links(res, list(df.columns))
    check("PCMCI+ ran and returned links", len(links) > 0, f"{len(links)}")

    def has(src, tgt, lag):
        return bool(((links["source"] == src) & (links["target"] == tgt)
                     & (links["lag"] == lag)).any())

    check("recovers x0 -> x1 at lag 1", has("x0", "x1", 1))
    check("recovers x1 -> x2 at lag 2", has("x1", "x2", 2))
    check("does NOT invent a direct x0 -> x2 link",
          not any(has("x0", "x2", L) for L in (1, 2, 3)),
          "the indirect path must not appear as a direct one")
    check("does not reverse x1 -> x0",
          not any(has("x1", "x0", L) for L in (1, 2, 3)))
    check("link types reported, not just p-values",
          "link" in links.columns and links["link"].notna().all())


def test_bootstrap_stability():
    print("\nbootstrap stability: a negative result needs it most")
    rng = np.random.default_rng(23)
    n = 3000
    x0 = rng.normal(0, 1, n)
    x1 = np.zeros(n)
    for t in range(1, n):
        x1[t] = 0.8 * x0[t - 1] + 0.2 * x1[t - 1] + rng.normal(0, 0.3)
    idx = pd.date_range("2016-01-01", periods=n, freq="1h", tz="UTC")
    df = pd.DataFrame({"x0": x0, "x1": x1}, index=idx)

    if not C.have_tigramite() if hasattr(C, "have_tigramite") else False:
        check("skipped: tigramite absent", True)
        return
    try:
        import tigramite  # noqa: F401
    except ImportError:
        check("skipped: tigramite absent", True)
        return

    t = C.bootstrap_graph_stability(df, n_boot=8, block=96, tau_max=2,
                                    alpha=0.01, verbose=False)
    check("a frequency is reported per link", "frequency" in t.columns
          and len(t) > 0, f"{len(t)} distinct links")
    check("frequencies lie in (0, 1]",
          bool(((t["frequency"] > 0) & (t["frequency"] <= 1)).all()))
    check("cross-variable and lagged flags are set",
          {"cross_variable", "lagged"} <= set(t.columns))
    check("sign stability is reported",
          bool(((t["sign_stability"] >= 0.5) & (t["sign_stability"] <= 1)).all()))

    planted = t[(t["source"] == "x0") & (t["target"] == "x1")
                & (t["lag"] == 1)]
    check("the PLANTED lagged link is found in most resamples",
          len(planted) and float(planted["frequency"].iloc[0]) >= 0.6,
          f"frequency {float(planted['frequency'].iloc[0]):.2f}"
          if len(planted) else "not found")

    sm = C.summarise_stability(t)
    check("the summary counts stable links", sm["n_stable"] >= 1,
          f"{sm['n_stable']} of {sm['n_links_seen']}")
    check("and detects that lagged cross-variable structure IS present here",
          not sm["negative_result_robust"],
          f"{sm['lagged_cross_variable_ever_seen']} lagged cross-variable "
          f"links, max frequency {sm['max_frequency_lagged_cross']:.2f}")
    check("a series shorter than three blocks is refused",
          _raises(lambda: C.bootstrap_graph_stability(df.iloc[:100],
                                                      block=96)))


def _raises(fn):
    try:
        fn()
        return False
    except (ValueError, ImportError):
        return True


def test_summarise_links():
    print("\nlink summary separates contemporaneous from lagged")
    names = ["wind", "power"]
    p = np.ones((2, 2, 3))
    val = np.zeros((2, 2, 3))
    p[0, 1, 1] = 0.001                     # wind -> power at lag 1
    val[0, 1, 1] = 0.8
    p[0, 1, 0] = 0.01                      # contemporaneous
    val[0, 1, 0] = 0.5
    # no `graph` key: the p-value fallback path
    t = C.summarise_links({"p_matrix": p, "val_matrix": val}, names)
    check("only significant links are listed", len(t) == 2, str(len(t)))
    check("sorted by strength", t.iloc[0]["lag"] == 1)
    check("contemporaneous links are marked as possibly unoriented",
          "undetermined" in t[t["lag"] == 0]["kind"].iloc[0])
    check("no significant links gives an empty frame",
          C.summarise_links({"p_matrix": np.ones((2, 2, 3)),
                             "val_matrix": np.zeros((2, 2, 3))}, names).empty)

    # with a graph, the GRAPH decides — not the p-values
    g = np.full((2, 2, 3), "", dtype=object)
    g[0, 1, 1] = "-->"
    g[0, 1, 0] = "o-o"
    g[1, 0, 2] = "<->"
    t2 = C.summarise_links({"p_matrix": np.ones((2, 2, 3)),
                            "val_matrix": np.ones((2, 2, 3)) * 0.4,
                            "graph": g}, names)
    check("graph links are reported even where p is not significant",
          len(t2) == 3, str(len(t2)))
    kinds = dict(zip(t2["link"], t2["kind"]))
    check("a directed link is called directed",
          kinds.get("-->") == "directed")
    check("an unoriented link says the direction is UNDETERMINED",
          "UNDETERMINED" in kinds.get("o-o", ""))
    check("a bidirected link says a latent confounder is implied",
          "latent common cause" in kinds.get("<->", ""))


if __name__ == "__main__":
    for t in (test_deseasonalise, test_effective_sample_size, test_subsample,
              test_check_assumptions, test_pcmci_absent_is_explicit,
              test_bootstrap_stability, test_summarise_links):
        t()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        raise SystemExit(1)
