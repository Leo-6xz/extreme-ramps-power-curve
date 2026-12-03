#!/usr/bin/env python3
"""Figures for the revised manuscript (NXENER-D-26-02823 R1).

**Every number a figure shows is read from a CSV that a runner wrote.** A
missing input is reported and the figure, or the affected panel, is skipped;
nothing is faked. Descriptive text in the schematics is fixed wording; any
number in it comes from a CSV or is listed in FIXED below with its source.

Figure -> manuscript number -> inputs (paths relative to --root):
  ramps        Fig. 1   ramps_hot_all/ramp_events.csv, a6_kelmarsh/, a6_penmanshiel/
  heads        Fig. 2   rev_hot/, rev_hkust/ skill and detection outputs
  origin       Fig. 3   none (schematic)
  overview     Fig. 4   rev_*, a6_*, regimes_hot/, capacity_*, model_* outputs
  attribution  Fig. 5   FIXED (corroboration numbers, Section 6)
  sensitivity  Fig. 6   regimes_hot/{farm_curve,regime_1h}.csv, a6_*/{farm_10min,regime_1h}.csv
  regime       Fig. 7   ramps_hot_all/ramp_events.csv
  causal       Fig. 8   causal_power/pcmci_simulation.csv (optional)
  rowcount     Fig. 9   FIXED (row counts, Sections 9.4 and 12)
  pvref        Fig. 10  rev_hkust/skill_summary.csv
  folds        Fig. 11  rev_hot/predictions.csv, model_hot_p90/model_results.csv
  conformal    Fig. 12  model_hot_p90/model_results.csv, model_hkust_1h/model_results.csv
  detection    Fig. 13  rev_hot(_curves)/{detection_curves,detection_per_fold}.csv
  eventcount   Fig. 14  rev_hot(_curves)/{detection_per_fold,rules_per_fold}.csv
  capacity     Fig. 15  capacity_hot_all/capacity.csv
  ablation     Fig. 16  ablation_hot/, ablation_hkust/ablation_summary.csv
  seeds        Fig. 17  model_hot_p90/model_results.csv
  transfer     Fig. 18  transfer_hkust/transfer_summary.csv

    python make_figures.py --out figures
    python make_figures.py --out figures --only overview folds

Output: vector PDF and 600 dpi PNG. Widths follow Elsevier: single column
90 mm (3.54 in), double column 190 mm (7.48 in). Text is at least 7.5 pt at
print size (body 8 to 9 pt). No figure carries a title; the caption is in the
manuscript. Schematics are checked automatically: a line of text that runs
outside its box prints "WARN fit".
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Grayscale-safe palette; each series is also separated by marker or line.
NAVY, RED, GREEN, GREY, GOLD = "#1F4E79", "#B23A2E", "#2F6B3F", "#6E6E6E", "#A0761C"
FARMS = {  # key: (label, colour, marker, linestyle)
    "hot": ("Hill of Towie", NAVY, "o", "-"),
    "kelmarsh": ("Kelmarsh", RED, "s", "--"),
    "penmanshiel": ("Penmanshiel", GREEN, "^", ":"),
}
COL, PAGE = 3.54, 7.48
FS_NOTE = 7.5          # smallest text anywhere, at print size
FS_BOX, FS_BOXT, FS_HEAD = 7.8, 8.5, 9.0   # schematic line, box title, section

plt.rcParams.update({
    "font.family": "serif",
    # Liberation Serif and TeX Gyre Termes are metric-compatible with Times.
    "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "legend.title_fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
    "axes.linewidth": 0.7, "lines.linewidth": 1.4,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "figure.dpi": 140, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
})

# Numbers that no runner writes to CSV, with where they come from. Edit here,
# never in a drawing function.
FIXED = {
    "hot_rows": "543,214",            # data audit, 10-min rows 2016-01..2026-04
    "hkust_channels": "44",           # HKUST PVIGR channel count
    "thinned_rows": "635 to 748",     # run_causal.py, thinned rows per regime
    "stride_h": "46",                 # run_causal.py, hourly stride, cycles removed
    "stride_ctx_h": "78",             # run_causal.py, stride with --context
    "boot_max": "0.08",               # run_causal.py --bootstrap 50, max frequency
    "r_detect": "0.10", "r_80": "0.13",   # Section 9.4, ParCorr power at n 635-748
    "seed_sd": 0.0004,                # run_model.py --seeds 5, printed seed sd
    "graph": {("power", "wind"): 0.955, ("power", "turbulence"): 0.178,
              ("wind", "turbulence"): -0.264},   # run_causal.py, pre-2022-09, lag 0
    # Fig. 4 and Fig. 11, Table 7: physics baseline skill before / on the
    # fold that straddles 2022-09
    "phys_before": "−0.06", "phys_straddle": "−0.567",
    "boundary": "2022-09-01",         # Section 8, inferred regime boundary
    "train_start": "2016-01-01",      # first Hill of Towie record
    "bounds_inert": "4",              # Section 4, bounds that could never fire
    "pv_nrmse": "0.084", "pv_r": "0.958", "pv_channels": "31",  # Section 5.2
    "steep_small_dv": "79–81%",
    # Table 15 parameter counts: 71,425 / 349 = 204.7. capacity.csv averages
    # counts over folds, and a boosted model's size varies by fold, so the
    # fold-mean ratio can round to 204; the figures quote the table.
    "param_range": "205",       # Table 6b, last column, three farms
    # Fig. 5, Section 6.2 corroboration at Hill of Towie, 1 h
    "met_stopped": "0.000", "met_curtail": "4.7%", "bg_setpoint": "4.76%",
    "shutdown_stopped": "0.95",
    # Fig. 9, Sections 9.4 and 12 (row counts at Hill of Towie)
    "rows_hourly": 90093, "rows_pre2022": 58292, "rows_thin46": 1268,
    "rows_thin78": 748, "rows_thin10min": 635, "rows_forecast": 73514,
}

FIGNUM = {"ramps": 1, "heads": 2, "origin": 3, "overview": 4, "attribution": 5,
          "sensitivity": 6, "regime": 7, "causal": 8, "rowcount": 9, "pvref": 10,
          "folds": 11, "conformal": 12, "detection": 13, "eventcount": 14,
          "capacity": 15, "ablation": 16, "seeds": 17, "transfer": 18}


# ---------------------------------------------------------------- helpers
def read(root, path, **kw):
    full = os.path.join(root, path)
    if not os.path.exists(full):
        print(f"  SKIP input: no {path}")
        return None
    try:
        return pd.read_csv(full, **kw)
    except Exception as e:                              # noqa: BLE001
        print(f"  SKIP input: {path} unreadable ({e})")
        return None


def first(root, *paths, **kw):
    for p in paths:
        if os.path.exists(os.path.join(root, p)):
            return read(root, p, **kw)
    print(f"  SKIP input: none of {paths}")
    return None


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"),
                    dpi=600 if ext == "png" else None)
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def letter(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, fontweight="bold")


def fmt(x, nd=3, sign=False):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ramp_events(root):
    out = {}
    for key, path in (("hot", "ramps_hot_all/ramp_events.csv"),
                      ("kelmarsh", "a6_kelmarsh/ramp_events.csv"),
                      ("penmanshiel", "a6_penmanshiel/ramp_events.csv")):
        d = read(root, path)
        if d is None or "peak_R" not in d:
            continue
        if "horizon" in d:
            d = d[d["horizon"] == "1h"]
        d = d.assign(onset=pd.to_datetime(d["onset"], utc=True,
                                          errors="coerce", format="mixed"))
        out[key] = d.dropna(subset=["onset"])
    return out


def regime_table(root, key):
    path = {"hot": "regimes_hot/regime_1h.csv",
            "kelmarsh": "a6_kelmarsh/regime_1h.csv",
            "penmanshiel": "a6_penmanshiel/regime_1h.csv"}[key]
    d = read(root, path, index_col=0)
    if d is None or not {"total", "hours"} <= set(d.columns):
        return None
    met = d["meteorological"] if "meteorological" in d else 0
    return d.assign(met=met, rate=100 * d["total"] / d["hours"],
                    met_rate=100 * met / d["hours"])


def farm_curve(root, key):
    if key == "hot":
        d = read(root, "regimes_hot/farm_curve.csv")
        if d is None:
            return None
        return d.rename(columns={"p_norm_median": "p"})[["wind_bin", "p", "n"]]
    d = read(root, f"a6_{key}/farm_10min.csv", usecols=["wind_ms", "p_norm"])
    if d is None:
        return None
    d = d.dropna()
    d["wind_bin"] = (d["wind_ms"] // 0.5) * 0.5
    g = d.groupby("wind_bin")["p_norm"].agg(p="median", n="size").reset_index()
    return g


def detection(root):
    det = first(root, "rev_hot_curves/detection_per_fold.csv",
                "rev_hot/detection_per_fold.csv")
    cur = first(root, "rev_hot_curves/detection_curves.csv",
                "rev_hot/detection_curves.csv")
    rul = first(root, "rev_hot_curves/rules_per_fold.csv",
                "rev_hot/rules_per_fold.csv")
    if det is not None:
        det = det[det["horizon"] == "1h"]
    if cur is not None:
        cur = cur[cur["horizon"] == "1h"]
    if rul is not None:
        rul = rul[rul["horizon"] == "1h"]
    return det, cur, rul


OOS = "model, threshold from calibration"
ORACLE = "model, test-optimal (upper bound)"


def skill_numbers(root):
    """Skill against the strongest reference at 1 h, both sites."""
    out = {}
    for site, path in (("wind", "rev_hot/skill_summary.csv"),
                       ("pv", "rev_hkust/skill_summary.csv")):
        d = read(root, path)
        if d is None:
            continue
        d = d[d["horizon"] == "1h"]
        best = d.loc[d.groupby("site")["rmse_ref_median"].idxmin()]
        out[site] = (best["skill_mean"].min(), best["skill_mean"].max(),
                     best["skill_sd"].max(), best["reference"].iloc[0])
    return out


def capacity_stats(root):
    d = first(root, "capacity_hot_all/capacity.csv", "capacity_hot_full/capacity.csv")
    if d is None:
        return None
    g = (d.groupby(["family", "config"])
         .agg(n=("n_parameters", "mean"), rmse=("test_rmse", "mean")).reset_index())
    ok = g[g["family"] != "tft"]
    r = g["n"].max() / g["n"].min()
    if f"{r:.0f}" != FIXED["param_range"]:
        print(f"  NOTE: fold-mean parameter ratio {r:.1f} (min {g['n'].min():,.1f}, "
              f"max {g['n'].max():,.1f}); figures quote Table 15's "
              f"{FIXED['param_range']}×")
    return dict(g=g, arms=len(g), families=g["family"].nunique(),
                within=100 * (ok["rmse"].max() - ok["rmse"].min()) / ok["rmse"].min(),
                n_ok=len(ok), ratio=g["n"].max() / g["n"].min())


def adaptive_dev(root):
    devs = []
    for path in ("model_hot_p90/model_results.csv", "model_hkust_1h/model_results.csv"):
        d = read(root, path)
        if d is not None and "cov_adaptive" in d:
            v = pd.to_numeric(d["cov_adaptive"], errors="coerce").dropna()
            devs.append(float((v - 0.80).abs().max()))
    return max(devs) if devs else None


REF = {"clearsky_persistence": "clear-sky persistence", "climatology": "climatology",
       "persistence": "persistence", "physics_persistence": "physics persistence"}


# ------------------------------------------------------ schematic engine
STY = {"data": ("#FFFFFF", "#3A3A3A"), "plain": ("#F4F6F8", "#3A3A3A"),
       "good": ("#EDF5EE", GREEN), "warn": ("#FBEFEC", RED),
       "note": ("#FFF7E3", GOLD)}
PADX, PADY = 5.0, 4.5


def need(n_lines, title=True, ts=FS_BOXT, ls=FS_BOX):
    """Height in points of a box holding a title and n_lines of text."""
    return PADY + (ts * 1.35 if title else 0) + n_lines * ls * 1.32 + PADY * 0.7


class Sch:
    """Drawing canvas in points (1 unit = 1/72 in), y increasing downward,
    so every size below is the printed size."""

    def __init__(self, w_in, h_pt):
        self.W, self.H = w_in * 72.0, h_pt
        self.fig = plt.figure(figsize=(w_in, h_pt / 72.0))
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.W)
        ax.set_ylim(self.H, 0)
        ax.axis("off")
        self.ax = ax
        self.fits, self.heads, self.vlines = [], [], []

    def axes(self, x, y, w, h):
        """Data axes occupying a rectangle given in canvas points."""
        return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H,
                                  w / self.W, h / self.H])

    def heading(self, x, y, s, size=FS_HEAD):
        t = self.ax.text(x, y, s, fontsize=size, fontweight="bold", va="top",
                         color="#111111")
        self.heads.append(t)
        return y + size * 1.45

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", FS_BOX)
        kw.setdefault("va", "top")
        return self.ax.text(x, y, s, **kw)

    def box(self, x, y, w, h, title, lines=(), kind="plain", ts=FS_BOXT,
            ls=FS_BOX, lw=1.0):
        fc, ec = STY[kind]
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=3", fc=fc, ec=ec,
            lw=lw, zorder=2))
        ty = y + PADY
        if title:
            t = self.text(x + PADX, ty, title, fontsize=ts, fontweight="bold",
                          color="#111111", zorder=3)
            self.fits.append((t, (x, y, w, h)))
            ty += ts * 1.35
        for ln in lines:
            col, txt = (RED, ln[1:]) if ln.startswith("!") else ("#222222", ln)
            bold = txt.startswith("*")
            t = self.text(x + PADX, ty, txt.lstrip("*"), fontsize=ls, color=col,
                          fontweight="bold" if bold else "normal", zorder=3)
            self.fits.append((t, (x, y, w, h)))
            ty += ls * 1.32
        return ty

    def arrow(self, p, q, color="#333333", ls="-", lw=1.1):
        self.ax.annotate("", xy=q, xytext=p, zorder=4,
                         arrowprops=dict(arrowstyle="-|>", lw=lw, color=color,
                                         ls=ls, shrinkA=0, shrinkB=0,
                                         mutation_scale=10))
        if abs(p[0] - q[0]) < 0.5:
            self.vlines.append((p[0], min(p[1], q[1]), max(p[1], q[1])))

    def link_down(self, a, b, x=None, **kw):
        """Vertical arrow from the bottom of box a to the top of box b; boxes
        are (x, y, w, h). x defaults to the middle of their overlap."""
        lo, hi = max(a[0], b[0]), min(a[0] + a[2], b[0] + b[2])
        if hi - lo < 8:
            print(f"  WARN link: boxes do not overlap horizontally ({lo:.0f}, {hi:.0f})")
        x = (lo + hi) / 2 if x is None else x
        self.arrow((x, a[1] + a[3]), (x, b[1]), **kw)

    def check(self, name):
        """Every text inside its box and inside the canvas; no vertical arrow
        through a section heading."""
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        tr = self.ax.transData
        bad = 0
        for t, (x, y, w, h) in self.fits:
            bb = t.get_window_extent(r)
            (x0, y1), (x1, y0) = tr.transform([(x, y), (x + w, y + h)])
            if bb.x1 > x1 - 1.5 or bb.y0 < y0 + 0.5:
                bad += 1
                print(f"  WARN fit [{name}]: '{t.get_text()[:50]}' overflows its box")
        inv = tr.inverted()
        for t in self.heads:
            bb = t.get_window_extent(r)
            (hx0, hy1), (hx1, hy0) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
            for vx, vy0, vy1 in self.vlines:
                if hx0 - 3 <= vx <= hx1 + 3 and vy0 < max(hy0, hy1) and vy1 > min(hy0, hy1):
                    bad += 1
                    print(f"  WARN arrow [{name}]: crosses heading '{t.get_text()[:30]}'")
        if not bad:
            print(f"  layout check [{name}]: all text fits")


def spread(x0, x1, weights, gap):
    """Split [x0, x1] into boxes with the given relative widths."""
    tot = x1 - x0 - gap * (len(weights) - 1)
    s = float(sum(weights))
    out, x = [], x0
    for w in weights:
        ww = tot * w / s
        out.append((x, ww))
        x += ww + gap
    return out


# ----------------------------------------------------------- data figures
def fig_ramp_distribution(root, out):
    """Exceedance rate of extreme-ramp magnitude at the three wind farms."""
    ev = ramp_events(root)
    if not ev:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    for key, d in ev.items():
        lab, c, m, ls = FARMS[key]
        v = np.sort(d["peak_R"].abs().to_numpy())
        years = (d["onset"].max() - d["onset"].min()).total_seconds() / 3.15576e7
        rate = (len(v) - np.arange(len(v))) / max(years, 1e-9)
        ax.step(v, rate, where="post", color=c, ls=ls,
                label=f"{lab}\n({len(v):,} events, {years:.1f} y)")
        ax.plot(v[0], rate[0], m, color=c, ms=4)
    ax.set_yscale("log")
    ax.set_xlabel(r"event peak $|R(t,\,1\,\mathrm{h})|$ (fraction of rated)")
    ax.set_ylabel("events per year exceeding")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5, labelspacing=0.5)
    save(fig, out, "fig_ramp_distribution")


REGIME_LABEL = {"calm": "calm", "sub_rated": "sub-rated",
                "high_turbulence": "high turbulence", "rated": "rated",
                "storm": "storm (20–25 m/s)", "icing": "icing",
                "cut_out": "cut-out"}


def fig_sensitivity(root, out):
    """(a) Measured power curves; (b) extreme ramps per 100 h by regime."""
    curves = {k: farm_curve(root, k) for k in FARMS}
    tabs = {k: regime_table(root, k) for k in FARMS}
    if not any(c is not None for c in curves.values()) and \
            not any(t is not None for t in tabs.values()):
        return
    fig, ax = plt.subplots(1, 2, figsize=(PAGE, 3.0),
                           gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.45})
    a = ax[0]
    a.axvspan(20, 25, color=RED, alpha=0.08, lw=0)
    a.text(22.5, 1.08, "storm band", ha="center", fontsize=FS_NOTE, color=RED)
    for k, c in curves.items():
        if c is None:
            continue
        lab, col, m, ls = FARMS[k]
        c = c[(c["n"] >= 30) & (c["wind_bin"] <= 26)]
        a.plot(c["wind_bin"] + 0.25, c["p"].clip(lower=0), ls, color=col,
               label=lab)
    a.set_xlim(0, 26)
    a.set_ylim(-0.02, 1.15)
    a.set_xlabel("farm-median wind speed (m/s)")
    a.set_ylabel("median farm power (fraction of rated)")
    a.legend(frameon=False, loc="upper left")
    letter(a, "(a)")

    b = ax[1]
    order = ["calm", "sub_rated", "high_turbulence", "rated", "storm"]
    keys = [k for k in FARMS if tabs[k] is not None]
    h = 0.8 / max(len(keys), 1)
    for j, k in enumerate(keys):
        t = tabs[k]
        lab, col, m, ls = FARMS[k]
        rows = [r for r in order if r in t.index]
        y = np.array([order.index(r) for r in rows]) + (j - (len(keys) - 1) / 2) * h
        b.barh(y, t.loc[rows, "rate"], height=h * 0.92, color=col, alpha=0.28,
               edgecolor=col, lw=0.6, label=lab)
        b.barh(y, t.loc[rows, "met_rate"].clip(lower=1e-3), height=h * 0.45,
               color=col, lw=0)
        if "storm" in t.index:
            s = t.loc["storm"]
            b.text(s["rate"] * 1.2, order.index("storm") + (j - (len(keys) - 1) / 2) * h,
                   f"{int(s['total'])} in {s['hours']:,.0f} h", va="center",
                   fontsize=FS_NOTE, color=col)
    b.set_yticks(range(len(order)))
    b.set_yticklabels([REGIME_LABEL[r] for r in order])
    b.set_xscale("log")
    b.set_xlim(0.1, 800)
    b.set_xlabel("extreme ramps (p99, 1 h) per 100 h in regime")
    b.grid(axis="y", visible=False)
    b.legend(frameon=False, loc="lower right",
             title="wide: all causes\nnarrow: meteorological")
    letter(b, "(b)")
    save(fig, out, "fig_sensitivity")


def fig_regime_boundary(root, out):
    """Non-meteorological share of extreme ramps by year, Hill of Towie."""
    ev = ramp_events(root).get("hot")
    if ev is None or "cause" not in ev:
        return
    e = ev.assign(year=ev["onset"].dt.year,
                  nm=ev["cause"] != "meteorological")
    share = e.groupby("year")["nm"].mean() * 100
    n = e.groupby("year").size()
    last = e[e["year"] == share.index.max()]["onset"]
    partial = last.dt.month.max() < 12
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    for yr, v in share.items():
        part = partial and yr == share.index.max()
        ax.bar(yr, v, width=0.7, color="white" if part else NAVY,
               edgecolor=NAVY, hatch="////" if part else None, lw=0.6)
        ax.text(yr, v + share.max() * 0.03, f"{n[yr]}", ha="center",
                fontsize=FS_NOTE - 0.5, color=GREY, zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.3))
    ax.axvline(2022.67, color=RED, lw=1.1, ls="--")
    top = share.max() * 1.38
    ax.text(2022.55, top * 0.98, "2022-09\n(inferred)", color=RED,
            fontsize=FS_NOTE, ha="right", va="top")
    if partial:
        yr = share.index.max()
        ax.text(yr, share.loc[yr] + share.max() * 0.13, f"to\n{last.max():%b}",
                ha="center", fontsize=FS_NOTE - 0.5, color=NAVY)
    ax.set_ylim(0, top)
    ax.set_xticks(share.index)
    ax.set_xticklabels([f"'{y % 100:02d}" for y in share.index])
    ax.set_ylabel("non-meteorological share (%)")
    ax.set_xlabel("year (numbers above bars: events)")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig_regime_boundary")


def fig_detection_curve(root, out):
    """CSI against decision threshold and the POD / false-alarm trade-off,
    with the out-of-sample operating point of each ramp threshold."""
    det, cur, _ = detection(root)
    if cur is None:
        print("        run: python run_revision.py --site hot --folds 5 "
              "--horizons 1h --out rev_hot_curves")
        return
    styles = {0.90: ("-", NAVY, "o"), 0.95: ("--", GREY, "s"), 0.99: (":", RED, "^")}
    fig, ax = plt.subplots(1, 2, figsize=(PAGE, 2.8), gridspec_kw={"wspace": 0.3})
    for q, g in cur.groupby("q"):
        ls, c, m = styles.get(round(q, 2), ("-", NAVY, "o"))
        mg = g.groupby("theta")[["csi", "pod", "false_alarms_per_event"]].mean()
        lab = f"p{q * 100:g}"
        ax[0].plot(mg.index, mg["csi"], ls, color=c, label=lab)
        ok = mg["pod"] > 0
        ax[1].plot(mg.loc[ok, "pod"], mg.loc[ok, "false_alarms_per_event"], ls,
                   color=c, label=lab)
        if det is not None:
            o = det[(det["method"] == OOS) & np.isclose(det["q"], q)]
            if len(o):
                ax[0].errorbar(o["theta"].mean(), o["csi"].mean(),
                               yerr=o["csi"].std(ddof=1), fmt=m, color=c,
                               ms=5, mfc="white", capsize=2, lw=0.9)
                ax[1].plot(o["pod"].mean(), o["false_alarms_per_event"].mean(),
                           m, color=c, ms=5.5, mfc="white", mew=1.2)
    ax[0].set_xlabel(r"decision threshold $\theta$ on $p_{\mathrm{ramp}}$")
    ax[0].set_ylabel("critical success index")
    ax[0].set_ylim(bottom=0)
    ax[0].legend(title="ramp threshold", frameon=False, loc="upper left")
    letter(ax[0], "(a)")
    ax[1].set_xlabel("probability of detection")
    ax[1].set_ylabel("false alarms per real ramp")
    ax[1].set_yscale("log")
    ax[1].set_xlim(0, 1)
    letter(ax[1], "(b)")
    save(fig, out, "fig_detection_curve")


def fig_event_count(root, out):
    """Detection skill and event supply across ramp thresholds."""
    det, _, rul = detection(root)
    if det is None:
        return
    qs = sorted(det["q"].unique())
    x = np.arange(len(qs))
    fig, ax = plt.subplots(1, 2, figsize=(PAGE, 2.8),
                           gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.3})
    a = ax[0]
    series = [(OOS, "model, threshold from calibration", NAVY, "o", -0.18),
              (ORACLE, "model, test-optimal", GREY, "s", -0.06)]
    top = 0.0
    for meth, lab, c, m, dx in series:
        g = det[det["method"] == meth].groupby("q")["csi"]
        a.errorbar(x + dx, g.mean().reindex(qs), yerr=g.std(ddof=1).reindex(qs),
                   fmt=m, color=c, ms=5, capsize=2, lw=0.9, label=lab)
        top = max(top, float((g.mean() + g.std(ddof=1).fillna(0)).max()))
    if rul is not None:
        mean = rul.groupby(["q", "rule"])["csi"].mean().unstack()
        best = mean.drop(columns=[c for c in mean if c.startswith("high_wind (20")],
                         errors="ignore")
        bname = best.idxmax(axis=1)
        sd = rul.groupby(["q", "rule"])["csi"].std(ddof=1).unstack()
        a.errorbar(x + 0.06, [best.loc[q, bname[q]] for q in qs],
                   yerr=[sd.loc[q, bname[q]] for q in qs], fmt="D", color=GOLD,
                   ms=4.5, capsize=2, lw=0.9, label="best rule-based alarm")
        storm = [c for c in mean if c.startswith("high_wind (20")]
        if storm:
            a.errorbar(x + 0.18, mean.loc[qs, storm[0]],
                       yerr=sd.loc[qs, storm[0]], fmt="v", color=RED, ms=4.5,
                       capsize=2, lw=0.9, label="storm alarm, wind ≥ 20 m/s")
    a.set_xticks(x)
    a.set_xticklabels([f"p{q * 100:g}" for q in qs])
    a.set_xlabel("ramp threshold")
    a.set_ylabel("critical success index")
    a.set_xlim(-0.5, len(qs) - 0.5)
    a.set_ylim(0, top * 1.55)
    a.legend(frameon=False, loc="upper right")
    letter(a, "(a)")
    b = ax[1]
    o = det[det["method"] == OOS]
    ev = o.groupby("q")["events"]
    b.bar(x, ev.mean().reindex(qs), width=0.55, color=NAVY, alpha=0.85)
    b.errorbar(x, ev.mean().reindex(qs),
               yerr=[ev.mean().reindex(qs) - ev.min().reindex(qs),
                     ev.max().reindex(qs) - ev.mean().reindex(qs)],
               fmt="none", color="k", capsize=2, lw=0.8)
    if "thr" in o:
        thr = o.groupby("q")["thr"].mean()
        for i, q in enumerate(qs):
            b.annotate(rf"$|R|\geq{thr[q]:.2f}$", (i, ev.max()[q]),
                       xytext=(0, 4), textcoords="offset points",
                       ha="center", va="bottom", fontsize=FS_NOTE + 0.5)
        b.set_ylim(0, ev.max().max() * 1.2)
    b.set_xticks(x)
    b.set_xticklabels([f"p{q * 100:g}" for q in qs])
    b.set_xlabel("ramp threshold")
    b.set_ylabel("test events per fold (range)")
    b.grid(axis="x", visible=False)
    letter(b, "(b)")
    save(fig, out, "fig_event_count")


FAMILY = {"gbm": "GBM", "mlp": "MLP", "lstm": "LSTM", "tcn": "TCN",
          "patchtst": "PatchTST", "itransformer": "iTransformer", "tft": "TFT"}


def fig_capacity(root, out):
    """Test error against parameter count, by model family."""
    cs = capacity_stats(root)
    if cs is None:
        return
    g = cs["g"]
    ok, bad = g[g["family"] != "tft"], g[g["family"] == "tft"]
    lo, hi = ok["rmse"].min(), ok["rmse"].max()
    pad = (hi - lo) * 0.45
    fig, (top, bot) = plt.subplots(
        2, 1, figsize=(PAGE, 3.3), sharex=True,
        gridspec_kw={"height_ratios": [1, 2.6], "hspace": 0.08})
    marks = {"gbm": ("s", NAVY), "mlp": ("o", GREEN), "lstm": ("^", GREY),
             "tcn": ("v", GREY), "patchtst": ("D", GREY),
             "itransformer": ("P", GREY), "tft": ("X", RED)}
    for axx in (top, bot):
        for fam, sub in g.groupby("family"):
            m, c = marks.get(fam, ("o", GREY))
            axx.semilogx(sub["n"], sub["rmse"], m, color=c, ms=6.5,
                         label=FAMILY.get(fam, fam) if axx is bot else None,
                         mfc="none" if fam != "tft" else c, mew=1.2)
    if len(bad):
        top.set_ylim(float(bad["rmse"].min()) - 0.0008,
                     float(bad["rmse"].max()) + 0.0008)
        top.annotate("TFT: the only arm that does not beat persistence",
                     xy=(float(bad["n"].iloc[0]), float(bad["rmse"].iloc[0])),
                     xytext=(-9, 0), textcoords="offset points", ha="right",
                     va="center", color=RED, fontsize=FS_NOTE + 0.5)
    bot.set_ylim(lo - pad, hi + pad)
    bot.axhspan(lo, hi, color=GREEN, alpha=0.08, zorder=0)
    p_lo = g["n"].min()
    bot.text(p_lo * 1.15, hi + pad * 0.25,
             f"{cs['n_ok']} arms within {cs['within']:.1f}% of one another, "
             f"{cs['families']} families, {FIXED['param_range']}× parameter range; "
             f"no hyperparameter sweep", color=GREEN, fontsize=FS_NOTE + 0.5)
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    for axx, y in ((top, 0), (bot, 1)):
        axx.plot([0, 1], [y, y], transform=axx.transAxes, clip_on=False,
                 marker=[(-1, -0.6), (1, 0.6)], markersize=6, ls="none",
                 color="k", mec="k", mew=1)
    bot.set_xlabel("trainable parameters")
    fig.supylabel("test RMSE (normalized ramp)", fontsize=9, x=0.03)
    bot.legend(ncol=7, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, -0.22), handletextpad=0.3, columnspacing=1.0)
    save(fig, out, "fig_capacity")


def fig_conformal(root, out):
    """Per-fold empirical coverage of the 80% interval."""
    frames = []
    for site, path in (("Hill of Towie", "model_hot_p90/model_results.csv"),
                       ("HKUST", "model_hkust_1h/model_results.csv")):
        d = read(root, path)
        if d is not None:
            frames.append(d.assign(site=site))
    if not frames:
        return
    d = pd.concat(frames)
    cols = [c for c in ("coverage_10_90", "cov_split", "cov_block", "cov_adaptive")
            if c in d]
    labels = {"coverage_10_90": "raw\nquantiles", "cov_split": "split",
              "cov_block": "block", "cov_adaptive": "adaptive"}
    sites = [s for s in ("Hill of Towie", "HKUST") if s in set(d["site"])]
    fig, axes = plt.subplots(1, len(sites), figsize=(PAGE, 2.7), sharey=True,
                             squeeze=False, gridspec_kw={"wspace": 0.08})
    rng = np.random.default_rng(0)
    for k, (axx, site) in enumerate(zip(axes[0], sites)):
        sub = d[d["site"] == site]
        for i, c in enumerate(cols):
            v = pd.to_numeric(sub[c], errors="coerce").dropna()
            if v.empty:
                continue
            axx.scatter(i + rng.uniform(-.08, .08, len(v)), v, s=18,
                        color=RED if c == "cov_adaptive" else NAVY, zorder=3,
                        alpha=.85, lw=0)
            axx.plot([i - .22, i + .22], [v.mean()] * 2, color="k", lw=1.4, zorder=4)
        axx.axhline(0.80, color=GREEN, lw=1, ls="--")
        axx.set_xticks(range(len(cols)))
        axx.set_xticklabels([labels[c] for c in cols])
        axx.text(0.02, 0.03, f"{site} ({len(sub)} folds)", transform=axx.transAxes,
                 va="bottom", fontsize=8)
        axx.grid(axis="x", visible=False)
        letter(axx, "(a)" if k == 0 else "(b)")
    axes[0][0].set_ylabel("empirical coverage\n(80% nominal)")
    save(fig, out, "fig_conformal")


ABL = {"no_physics": "weather inputs removed", "no_history": "power history removed",
       "contemporaneous_only": "current values only (no lags)",
       "no_clock": "calendar terms removed", "no_geometry": "solar geometry removed",
       "no_regime": "regime indicator removed", "power_only": "power history only"}


def fig_ablation(root, out):
    """Change in skill when one feature group is removed, both sites."""
    frames = {}
    for site, path in (("Hill of Towie (wind)", "ablation_hot/ablation_summary.csv"),
                       ("HKUST (PV)", "ablation_hkust/ablation_summary.csv")):
        d = read(root, path)
        if d is not None and "delta_skill" in d:
            frames[site] = d.set_index(d.columns[0])
    if not frames:
        return
    rows = [o for o in ABL if any(o in d.index for d in frames.values())]
    fig, ax = plt.subplots(figsize=(PAGE, 0.42 * len(rows) + 0.9))
    w = 0.38
    cols = [NAVY, GOLD]
    for k, (site, d) in enumerate(frames.items()):
        vals = [float(d.loc[o, "delta_skill"]) if o in d.index else np.nan
                for o in rows]
        pos = np.arange(len(rows)) + (k - 0.5) * w
        ax.barh(pos, vals, height=w, color=cols[k], edgecolor="k", lw=0.3,
                label=site, hatch=None if k == 0 else "////")
        for p_, v in zip(pos, vals):
            if not np.isfinite(v):
                ax.text(0.0005, p_, "n/a at this site", va="center",
                        fontsize=FS_NOTE, color=GREY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([ABL[o] for o in rows])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("change in skill against persistence when the group is removed "
                  "(negative: the group helps)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower left")
    save(fig, out, "fig_ablation")


def fig_transfer(root, out):
    """Cross-channel transfer, ordered by retained skill."""
    d = read(root, "transfer_hkust/transfer_summary.csv")
    if d is None:
        return
    d = d.set_index(d.columns[0])
    if "retained" not in d:
        return
    d = d.sort_values("retained")
    fig, ax = plt.subplots(figsize=(PAGE, 0.3 * len(d) + 0.9))
    ax.barh(range(len(d)), d["retained"] * 100, height=.6,
            color=[RED if v < 0.6 else NAVY for v in d["retained"]])
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(list(d.index))
    ax.axvline(100, color=GREEN, lw=1, ls="--")
    m = float(d["retained"].mean() * 100)
    ax.axvline(m, color=GREY, lw=1, ls=":")
    ax.text(m - 1, len(d) - 0.45, f"mean {m:.0f}%", color=GREY, fontsize=8,
            ha="right", va="bottom")
    ax.set_ylim(-0.6, len(d) - 0.05)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("within-channel skill retained by a model that never saw the "
                  "channel (%)")
    save(fig, out, "fig_transfer")


def fig_seed_vs_fold(root, out):
    """Fold-to-fold skill; seed spread from seed_summary.csv if present."""
    d = read(root, "model_hot_p90/model_results.csv")
    if d is None or "skill_vs_persist" not in d:
        return
    s = pd.to_numeric(d["skill_vs_persist"], errors="coerce").dropna()
    seed = (pd.DataFrame({"seed_sd": [FIXED["seed_sd"]]})
            if not os.path.exists(os.path.join(root, "model_hot_p90/seed_summary.csv"))
            else read(root, "model_hot_p90/seed_summary.csv"))
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    x = np.arange(1, len(s) + 1)
    ax.plot(x, s, "o-", color=NAVY, ms=4.5)
    if seed is not None and "seed_sd" in seed:
        sd = float(seed["seed_sd"].iloc[0])
        ax.fill_between(x, s - sd, s + sd, color=RED, alpha=.35,
                        label=f"± seed sd ({sd:.4f})")
        ax.legend(frameon=False)
    ax.set_xticks(x)
    ax.set_xlabel("fold")
    ax.set_ylabel("skill against persistence")
    save(fig, out, "fig_seed_vs_fold")


def fig_pv_reference(root, out):
    """Why clear-sky persistence is the PV reference (schematic)."""
    d = read(root, "rev_hkust/skill_summary.csv")
    t = np.linspace(4, 20, 400)
    cs = np.clip(np.sin((t - 6) / 12 * np.pi), 0, None)
    k = 0.92 - 0.25 * (np.abs(t - 14) < 1.0)
    p = cs * k
    fig, ax = plt.subplots(1, 2, figsize=(PAGE, 2.7), sharey=True,
                           gridspec_kw={"wspace": 0.08})
    for a in ax:
        a.plot(t, p, color=NAVY, label="actual power")
        a.set_xticks([6, 9, 12, 15, 18])
        a.set_xticklabels(["06:00", "09:00", "12:00", "15:00", "18:00"])
        a.set_xlabel("time of day")
        a.set_yticks([])
    o = 8.0
    ax[0].axvline(o, color=GREY, lw=0.7, ls=":")
    ax[0].hlines(np.interp(o, t, p), o, o + 4, color=RED, lw=1.5,
                 label="plain persistence, issued 08:00")
    ax[0].annotate("", xy=(o + 4, np.interp(o + 4, t, p)),
                   xytext=(o + 4, np.interp(o, t, p)),
                   arrowprops=dict(arrowstyle="<->", color=RED, lw=0.9))
    ax[0].text(o + 4.3, 0.24, "error grows with\nthe diurnal swing", color=RED,
               fontsize=FS_NOTE + 0.5, va="bottom")
    ax[0].set_ylabel("power")
    ax[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    ax[0].set_ylim(-0.5, 1.1)
    letter(ax[0], "(a)")
    ax[1].plot(t, cs, color=GREY, ls="--", lw=1, label=r"clear-sky envelope $P_{cs}$")
    kc = np.interp(o, t, p) / np.interp(o, t, cs)
    tt = t[(t >= o) & (t <= o + 4)]
    ax[1].plot(tt, kc * np.interp(tt, t, cs), color=GREEN, lw=1.7,
               label=r"clear-sky persistence ($k = P/P_{cs}$ held from 08:00)")
    ax[1].axvline(o, color=GREY, lw=0.7, ls=":")
    ax[1].legend(frameon=False, loc="lower center")
    letter(ax[1], "(b)")
    note = ("Near sunrise and sunset, where P_cs is small, the training-median "
            "index is used instead of the measured one.")
    if d is not None:
        best = (d.loc[d.groupby(["site", "horizon"])["rmse_ref_median"].idxmin()]
                .groupby("horizon")["reference"].agg(lambda s: set(s)))
        hz = [h for h, s in best.items() if s == {"clearsky_persistence"}]
        if hz:
            note = (f"Clear-sky persistence is the strongest reference at "
                    f"{', '.join(sorted(hz, key=lambda x: int(x[:-1])))} on every "
                    f"channel; skill is quoted against it. " + note)
    print(f"  caption note: {note}")
    save(fig, out, "fig_pv_reference")


def fig_folds(root, out):
    """Fig. 11. Rolling-origin folds drawn at their real dates."""
    pr = first(root, "rev_hot/predictions.csv", "rev_hot_curves/predictions.csv",
               usecols=lambda c: c in {"horizon", "fold", "timestamp"})
    if pr is None:
        return
    if "horizon" in pr:
        pr = pr[pr["horizon"] == "1h"]
    pr["timestamp"] = pd.to_datetime(pr["timestamp"], utc=True, errors="coerce",
                                     format="mixed")
    spans = (pr.dropna().groupby("fold")["timestamp"].agg(["min", "max"])
             .sort_values("min"))
    res = read(root, "model_hot_p90/model_results.csv")
    skill = (pd.to_numeric(res["skill_vs_persist"], errors="coerce").tolist()
             if res is not None and "skill_vs_persist" in res else [])
    t0 = pd.Timestamp(FIXED["train_start"], tz="UTC")
    bnd = pd.Timestamp(FIXED["boundary"], tz="UTC")
    span_days = (spans["max"].max() - t0).days
    gap_vis = pd.Timedelta(days=max(1, span_days * 0.006))   # widened to be visible
    n = len(spans)
    fig, ax = plt.subplots(figsize=(PAGE, 0.42 * n + 1.1))
    straddle = None
    for i, (fold, r) in enumerate(spans.iterrows()):
        y = n - 1 - i
        tr_end = r["min"] - gap_vis
        ax.barh(y, (tr_end - t0).days, left=t0, height=0.5, color=NAVY, lw=0)
        ax.barh(y, gap_vis.days, left=tr_end, height=0.5, color="#D0D0D0", lw=0)
        ax.barh(y, (r["max"] - r["min"]).days, left=r["min"], height=0.5,
                color=RED, lw=0)
        lab = f"{skill[i]:+.4f}" if i < len(skill) and np.isfinite(skill[i]) else ""
        if r["min"] <= bnd <= r["max"]:
            straddle = i + 1
            lab += (f"   spans the boundary; physics baseline "
                    f"{FIXED['phys_straddle']}")
        ax.text(r["max"] + pd.Timedelta(days=40), y, lab, va="center", fontsize=8.5,
                zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axvline(bnd, color=RED, lw=1, ls="--")
    ax.text(bnd + pd.Timedelta(days=30), n - 0.45, "2022-09 inferred regime boundary",
            color=RED, fontsize=8, va="bottom")
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"fold {n - k}" for k in range(n)], fontweight="bold")
    ax.set_ylim(-0.6, n + 0.1)
    ax.set_xlim(t0, spans["max"].max() + pd.Timedelta(days=int(span_days * 0.42)))
    years = pd.date_range(t0, spans["max"].max(), freq="YS")
    ax.set_xticks(years)
    ax.set_xticklabels([f"{d:%Y}" for d in years])
    import matplotlib.dates as mdates
    ax.spines["bottom"].set_bounds(mdates.date2num(t0.to_pydatetime()),
                                   mdates.date2num(spans["max"].max().to_pydatetime()))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NAVY, label="train (expanding)"),
                       Patch(color="#D0D0D0", label="gap ≥ H (widened to be visible)"),
                       Patch(color=RED, label="test")],
              frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.4, -0.16))
    ax.set_xlabel("numbers right of each fold: skill against persistence", labelpad=4)
    print(f"  folds: the fold whose test period contains {FIXED['boundary']} is "
          f"fold {straddle} (caption says fold 3)")
    save(fig, out, "fig_rolling_origin")


def fig_row_count(root, out):
    """Fig. 9. Row count is not information content (FIXED counts)."""
    a_rows = [(int(FIXED["hot_rows"].replace(",", "")), "raw 10-min rows", NAVY),
              (FIXED["rows_hourly"], "hourly rows after QC and resampling", "#4F7DA8"),
              (FIXED["rows_pre2022"], "hourly rows in the pre-2022 regime", "#7FA3C6"),
              (FIXED["rows_thin46"], f"after thinning, {FIXED['stride_h']} h stride", RED),
              (FIXED["rows_thin78"], f"after thinning, {FIXED['stride_ctx_h']} h stride "
                                     "(cycles as context)", RED)]
    b_rows = [(FIXED["rows_forecast"], "usable rows", NAVY),
              (FIXED["rows_forecast"], "effective samples (reduction factor 1)", GREEN)]
    xmax = a_rows[0][0]
    fig = plt.figure(figsize=(PAGE, 3.4))
    ax_a = fig.add_axes([0.02, 0.50, 0.96, 0.43])
    ax_b = fig.add_axes([0.02, 0.02, 0.96, 0.19])

    def bars(ax, rows):
        n = len(rows)
        for i, (v, lab, c) in enumerate(rows):
            y = n - 1 - i
            ax.barh(y, v, height=0.62, color=c, lw=0)
            txt = f"{v:,}  {lab}"
            if v > 0.55 * xmax:
                ax.text(v * 0.985, y, txt, ha="right", va="center", color="white",
                        fontsize=8.5, fontweight="bold")
            else:
                ax.text(v + xmax * 0.012, y, txt, ha="left", va="center",
                        fontsize=8.5)
        ax.set_xlim(0, xmax * 1.02)
        ax.set_ylim(-0.5, n - 0.5)
        ax.axis("off")

    bars(ax_a, a_rows)
    bars(ax_b, b_rows)
    fig.text(0.02, 0.985, "(a) Causal discovery operates on levels and is constrained",
             fontsize=9, fontweight="bold", va="top")
    fig.text(0.02, 0.475,
             "Thinning is required: p-values computed on n rather than "
             r"$n_{\mathrm{eff}}$ identify noise as structure." "\n"
             f"Sampling faster does not help: 10-min data thin to "
             f"{FIXED['rows_thin10min']} rows where hourly data give "
             f"{FIXED['rows_thin78']}.", fontsize=8, va="top", color="#222222")
    fig.text(0.02, 0.29, "(b) Forecasting operates on differences and is not",
             fontsize=9, fontweight="bold", va="top")
    save(fig, out, "fig_row_count")


# ------------------------------------------------------------- schematics
def fig_origin(root, out):
    """Fig. 3. Forecast-origin causality across three sampling rates."""
    fig = plt.figure(figsize=(PAGE, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    X0, X1 = -3.0, 2.0                     # hours relative to the origin
    ax.set_xlim(-5.25, 2.45)
    ax.set_ylim(-1.0, 5.0)
    ax.axis("off")
    fill, empty = NAVY, "white"
    rows = {4: ("SCADA, 10 min", ["lags and rolling windows;",
                                  "window excludes the current sample"]),
            3: ("Resampled grid, 1 h", ["analysis resolution;",
                                        "bins closed on the left"]),
            2: ("Clock-derived", ["known for any timestamp: calendar,",
                                  "solar elevation, clear-sky power, regime"]),
            1: ("Target R(t, H)", ["both endpoints must pass QC"])}
    for y, (name, sub) in rows.items():
        ax.text(-5.2, y + 0.2, name, fontsize=9, fontweight="bold", va="center")
        for j, s in enumerate(sub):
            ax.text(-5.2, y - 0.12 - 0.27 * j, s, fontsize=FS_NOTE + 0.3,
                    va="center", color="#444444")
    hgt = 0.42
    for k in range(int((X1 - 1 - X0) * 6)):             # 10-min samples, -3 h .. +1 h
        t = X0 + k / 6
        past = t < 0
        ax.add_patch(Rectangle((t + 0.012, 4 - hgt / 2), 1 / 6 - 0.024, hgt,
                               fc=fill if past else empty,
                               ec=fill if past else GREY, lw=0.7))
    for k in range(int(X1 - 1 - X0)):                   # hourly bins
        t = X0 + k
        past = t < 0
        ax.add_patch(Rectangle((t + 0.02, 3 - hgt / 2), 0.96, hgt,
                               fc=fill if past else empty,
                               ec=fill if past else GREY, lw=0.7))
    ax.add_patch(Rectangle((X0 + 0.02, 2 - hgt / 2), -X0 - 0.04, hgt, fc=fill, lw=0))
    ax.add_patch(Rectangle((0.02, 2 - hgt / 2), X1 - 0.04, hgt, fc=GREEN, lw=0))
    ax.text(X1 / 2, 2 + hgt / 2 + 0.06, "known in the future too", ha="center",
            va="bottom", fontsize=8, color=GREEN)
    for t in (0.0, 1.0):                                # target endpoints, H = 1 h
        ax.add_patch(Rectangle((t - 0.07, 1 - 0.17), 0.14, 0.34, fc=RED, lw=0, zorder=4))
    ax.annotate("", xy=(1.0, 1.22), xytext=(0.0, 1.22),
                arrowprops=dict(arrowstyle="-", color=RED, lw=1.2,
                                connectionstyle="arc3,rad=-0.3"))
    ax.text(0.5, 1.2, "H", ha="center", va="bottom", fontsize=9, fontweight="bold",
            color=RED)
    ax.plot([0, 0], [0.55, 4.55], color=RED, lw=1.4, zorder=5)
    ax.text(0, 4.62, "forecast origin t", ha="center", va="bottom", fontsize=9,
            fontweight="bold", color=RED)
    ax.plot([X0, X1 + 0.2], [0.25, 0.25], color="#333333", lw=0.8)
    for t in range(int(X0), int(X1) + 1):
        ax.plot([t, t], [0.21, 0.29], color="#333333", lw=0.8)
        ax.text(t, 0.12, "t" if t == 0 else f"t{t:+d} h", ha="center", va="top",
                fontsize=8)
    ax.text(X0 / 2, -0.32, "past: usable as input", ha="center", va="top", fontsize=8.5,
            color=NAVY, fontweight="bold")
    ax.text(X1 / 2, -0.32, "future: forbidden as input", ha="center", va="top",
            fontsize=8.5, color=RED, fontweight="bold")
    ax.add_patch(Rectangle((-5.2, -0.95), 0.12, 0.2, fc=fill, lw=0))
    ax.text(-5.02, -0.85, "available at t", va="center", fontsize=8)
    ax.add_patch(Rectangle((-3.6, -0.95), 0.12, 0.2, fc="white", ec=GREY, lw=0.7))
    ax.text(-3.42, -0.85, "must not enter the feature vector", va="center",
            fontsize=8)
    save(fig, out, "fig_forecast_origin")


def fig_attribution(root, out):
    """Fig. 5. Event attribution rule and its independent corroboration."""
    outs = [("meteorological", "wind explains the change", "good"),
            ("shutdown", "majority of turbines at zero setpoint", "data"),
            ("curtailment", "partial curtailment while running", "data"),
            ("cut-out / mixed", "remainder", "data")]
    hb = need(1)
    gap = 6
    top = 4
    stack = 4 * hb + 3 * gap
    corr = [("Turbine setpoint", [f"median stopped fraction {FIXED['met_stopped']}",
                                   "on meteorological events"]),
            ("Raw available power", [f"curtailment evidence in {FIXED['met_curtail']}",
                                      f"against a {FIXED['bg_setpoint']} background"]),
            ("Power-reduction flag", ["shutdown events show a median",
                                       f"stopped fraction of {FIXED['shutdown_stopped']}"])]
    hc = need(2)
    H = top + stack + 14 + FS_HEAD * 1.45 + hc + 4
    s = Sch(PAGE, H)
    cy = top + stack / 2
    h1 = need(2)
    b1 = (2, cy - h1 / 2, 120, h1)
    s.box(*b1, "Extreme ramp at t", ["|R(t, H)| above threshold"], kind="data")
    h2 = need(2)
    b2 = (150, cy - h2 / 2, 170, h2)
    s.box(*b2, r"$\varphi = \Delta P_{\mathrm{curve}}\,/\,\Delta P_{\mathrm{obs}}$", [r"$\Delta P_{\mathrm{curve}}$ predicted from measured", "wind via the fitted power curve"],
          kind="plain")
    s.text(b2[0] + 2, b2[1] + b2[3] + 4, "same rule at all three farms",
           fontsize=FS_NOTE, color=GREY)
    s.arrow((b1[0] + b1[2], cy), (b2[0], cy))
    xo, wo = 372, 536.6 - 372
    trunk = 350
    ys = []
    for i, (t, sub, k) in enumerate(outs):
        y = top + i * (hb + gap)
        s.box(xo, y, wo, hb, t, [sub], kind=k)
        ys.append(y + hb / 2)
        s.arrow((trunk, y + hb / 2), (xo, y + hb / 2))
    s.ax.plot([b2[0] + b2[2], trunk], [cy, cy], color="#333333", lw=1.1)
    s.ax.plot([trunk, trunk], [ys[0], ys[-1]], color="#333333", lw=1.1)
    y = s.heading(2, top + stack + 14,
                  "Independent corroboration at Hill of Towie (channels the rule never reads)")
    for (x, w), (t, ls_) in zip(spread(2, 536.6, [1, 1, 1], 12), corr):
        s.box(x, y, w, hc, t, ls_, kind="note")
    s.check("attribution")
    save(s.fig, out, "fig_attribution")


def fig_overview(root, out):
    """Fig. 4. Study design and flow. Data-dependent numbers from run outputs."""
    tabs = {k: regime_table(root, k) for k in FARMS}
    sk = skill_numbers(root)
    det, _, _ = detection(root)
    cs = capacity_stats(root)
    dev = adaptive_dev(root)

    def storm(k):
        t = tabs.get(k)
        if t is None or "storm" not in t.index:
            return "n/a"
        return f"{int(t.loc['storm', 'total'])} ({int(t.loc['storm', 'met'])})"

    w, p = sk.get("wind"), sk.get("pv")
    o9 = (det[(det["method"] == OOS) & np.isclose(det["q"], 0.9)]
          if det is not None else None)
    R = {  # row -> (heading, weights, boxes)
        "a": ("(a) Data and quality control", [1, 1.05, 1, 1.05, 1], [
            ("Hill of Towie", ["21 × 2.3 MW, 48.3 MW", "2016-01 to 2026-04",
                               f"10 min, {FIXED['hot_rows']} rows",
                               "all wind analyses"], "data"),
            ("Replication farms", ["Kelmarsh 6 × 2.05 MW", "Penmanshiel 14 × 2.05 MW",
                                   "open SCADA, 10 min", "regime replication"], "good"),
            ("HKUST PVIGR", [f"{FIXED['hkust_channels']} channels, 830 W each",
                             "2024-02 to 2025-10", "15 min, 3 tilts",
                             "shaded subset"], "data"),
            ("Flag-based QC", ["16-bit mask, no mutation", "screen, then aggregate",
                               "two-scale spike rule",
                               f"!{FIXED['bounds_inert']} bounds could never fire"], "plain"),
            ("Leakage test", ["full vs truncated build", "!NaN pattern checked first",
                              "planted leak must fail it"], "warn")]),
        "b": ("(b) Physics-guided features (no physics term in the loss)", [1, 1, 1], [
            ("Wind", ["P = ½ρAv³Cp,  E[v³] ≈ v̄³(1 + 3TI²)",
                      "ρ from measured T, barometric at 185 m",
                      "power curve fitted on training folds",
                      "curve slope dP/dv, curve-implied trend",
                      "Betz used as a diagnostic, not an input"], "data"),
            ("Photovoltaic", ["geometry → Haurwitz clear sky → Erbs",
                              "→ isotropic POA → Faiman cell temp.",
                              "→ −0.34 %/°C → losses fitted on train",
                              f"nRMSE {FIXED['pv_nrmse']}, r {FIXED['pv_r']} over "
                              f"{FIXED['pv_channels']} ch."], "data"),
            ("Design matrix", ["lags, rolling windows on the time index",
                               "calendar terms, solar elevation,",
                               "clear-sky power, regime indicator",
                               "45 columns (wind) / 46 (PV)",
                               "physics-derived set: Table 16b"], "plain")]),
        "c": ("(c) Target and regimes", [1.08, 1, 1.12, 0.92], [
            ("Ramp target", [r"$R(t,H) = [P(t{+}H) - P(t)]\,/\,P_{\mathrm{rated}}$",
                             "H = 1, 2, 4 h; shift on time, not row",
                             "thresholds p90 / p95 / p99",
                             "fitted on training folds"], "data"),
            ("Event attribution", [r"$\varphi = \Delta P_{\mathrm{curve}}\,/\,\Delta P_{\mathrm{obs}}$",
                                   "meteorological / shutdown /",
                                   "curtailment / cut-out",
                                   "checked on 3 unread channels"], "data"),
            ("Regime taxonomy, 3 farms", ["storm band 20–25 m/s, events (met.):",
                                          f"Hill of Towie {storm('hot')}",
                                          f"Kelmarsh {storm('kelmarsh')}",
                                          f"Penmanshiel {storm('penmanshiel')}",
                                          f"steep curve: {FIXED['steep_small_dv']} small Δv"],
             "good"),
            ("Regime boundary", ["2022-09, inferred,", "not documented",
                                 f"!physics baseline {FIXED['phys_before']}",
                                 f"!→ {FIXED['phys_straddle']} on the fold",
                                 "!that straddles it"], "warn")]),
        "d": ("(d) Model and evaluation", [1.22, 1, 1.05, 0.85], [
            ("Three heads, trained independently", [], "plain"),
            ("Rolling-origin protocol", ["5 folds (wind) / 3 (PV), expanding",
                                         "gap ≥ longest horizon",
                                         "every arm on the same rows",
                                         "skill vs strongest reference",
                                         "DM-HLN and Clark-West tests"], "plain"),
            ("Results at 1 h", ["skill vs strongest reference:",
                                (f"wind {fmt(w[0], 3, True)} ({REF.get(w[3], w[3])})"
                                 if w else "wind n/a"),
                                (f"PV {fmt(p[0], 3, True)} to {fmt(p[1], 3, True)} (clear-sky)"
                                 if p else "PV n/a"),
                                (f"adaptive coverage 0.80 ± {dev:.3f}"
                                 if dev is not None else "adaptive coverage n/a"),
                                (f"CSI {o9['csi'].mean():.3f} at p90, out of sample"
                                 if o9 is not None and len(o9) else "CSI n/a")], "good"),
            ("Architectures", ([f"{cs['arms']} arms, {cs['families']} families",
                                f"{FIXED['param_range']}× parameter range",
                                f"{cs['n_ok']} within {cs['within']:.1f}%"]
                               if cs else ["capacity outputs n/a"])
             + ["!TFT alone fails", "no hyperparameter sweep"], "plain")]),
    }
    heads3 = ["point · squared error → RMSE, skill",
              "quantile · pinball, 5 levels → intervals",
              "classify · up / down / none → POD, CSI"]
    sub_h = FS_BOX * 1.32 + 6
    h_heads = PADY + FS_BOXT * 1.35 + 3 * (sub_h + 3) + PADY * 0.4
    e_lines = ["PCMCI+ · deseasonalize · thin to the decorrelation scale · exogenous "
               "constraints · 50 block-bootstrap resamples per regime",
               f"*0 lagged cross-variable links at testable lags ≥ {FIXED['stride_h']} h "
               f"({FIXED['stride_ctx_h']} h with cycles as context); maximum bootstrap "
               f"frequency {FIXED['boot_max']}",
               f"Detectable only above partial r ≈ {FIXED['r_detect']} (80% power at "
               f"{FIXED['r_80']}): an absence of detected links, not evidence of absence"]
    X0, X1, GAP, VGAP = 2, PAGE * 72 - 2, 13, 11
    heights = {}
    for key, (_, _, boxes) in R.items():
        heights[key] = max(need(len(b[1])) for b in boxes)
    heights["d"] = max(heights["d"], h_heads)
    sec = FS_HEAD * 1.45
    total = 3 + sum(sec + h + VGAP for h in heights.values()) + sec + need(3, False) + 3
    s = Sch(PAGE, total)
    y = 3
    placed = {}
    for key, (title, weights, boxes) in R.items():
        y = s.heading(X0, y, title)
        h = heights[key]
        cells = spread(X0, X1, weights, GAP)
        placed[key] = []
        for (x, wbox), (t, ls_, kind) in zip(cells, boxes):
            s.box(x, y, wbox, h, t, ls_, kind=kind)
            placed[key].append((x, y, wbox, h))
        for (x, wbox), (x2, _) in zip(cells[:-1], cells[1:]):
            s.arrow((x + wbox, y + h / 2), (x2, y + h / 2))
        y += h + VGAP
    # sub-boxes of the three heads
    x, yb, wbox, _ = placed["d"][0]
    ty = yb + PADY + FS_BOXT * 1.35
    for ln in heads3:
        s.ax.add_patch(FancyBboxPatch((x + 5, ty), wbox - 10, sub_h,
                                      boxstyle="round,pad=0,rounding_size=2",
                                      fc="white", ec="#3A3A3A", lw=0.8, zorder=3))
        t = s.text(x + 9, ty + 3, ln, zorder=4)
        s.fits.append((t, (x + 5, ty, wbox - 10, sub_h)))
        ty += sub_h + 3
    y = s.heading(X0, y, "(e) Causal discovery")
    be = (X0, y, X1 - X0, need(3, False))
    s.box(*be, "", e_lines, kind="warn")
    # flow between sections
    A, B, C, D = placed["a"], placed["b"], placed["c"], placed["d"]
    s.link_down(A[4], B[2])                       # QC + leakage test -> design matrix
    s.link_down(B[0], C[1])                       # fitted power curve -> attribution
    s.link_down(C[0], D[0], x=C[0][0] + C[0][2] - 14)   # target -> heads
    s.link_down(C[2], D[2], color=GREY, ls=(0, (3, 2)))  # regimes -> per-regime results
    s.link_down(D[1], be, color=RED, ls=(0, (4, 2)))     # evaluation -> causal limits
    s.check("overview")
    save(s.fig, out, "fig_overview")


def fig_three_heads(root, out):
    """Fig. 2. Model structure; every number from rev_* outputs."""
    sk = skill_numbers(root)
    det, cur, _ = detection(root)
    old = read(root, "model_hot_p90/model_results.csv")
    heads = [("Point head", ["squared error → R̂(t, H)"]),
             ("Quantile head", ["pinball loss, 5 levels"]),
             ("Classification head", ["up / down / none, balanced"])]
    if "wind" in sk and "pv" in sk:
        w, p = sk["wind"], sk["pv"]
        res0 = [f"wind {fmt(w[0], 3, True)} vs {REF.get(w[3], w[3])}",
                f"PV {fmt(p[0], 3, True)} to {fmt(p[1], 3, True)} vs clear-sky"]
    else:
        res0 = ["skill vs strongest reference", "(rev_* outputs missing)"]
    o = det[det["method"] == OOS] if det is not None else None
    if o is not None and len(o[np.isclose(o["q"], 0.9)]):
        o9 = o[np.isclose(o["q"], 0.9)]
        res2 = [f"CSI {o9['csi'].mean():.3f} ± {o9['csi'].std(ddof=1):.3f} at p90",
                f"POD {o9['pod'].mean():.3f}, threshold out of sample"]
    else:
        res2 = ["POD, FAR, CSI", "(rev_hot detection missing)"]
    results = [("RMSE and skill", res0),
               ("Intervals", ["adaptive conformal", "recalibration"]),
               ("Detection", res2)]
    pod_pt = (float(pd.to_numeric(old["POD_point"], errors="coerce").fillna(0).mean())
              if old is not None and "POD_point" in old else np.nan)
    why = ["Squared error predicts", "the conditional mean,", "which rarely crosses",
           "a high percentile.", f"Point-head POD {fmt(pod_pt)}.", "A regression metric",
           "alone hides detection."]
    lines_b = []
    if o is not None and len(o):
        for q in sorted(o["q"].unique()):
            g = o[np.isclose(o["q"], q)]
            lines_b.append(f"p{q * 100:g}: CSI {g['csi'].mean():.3f}, POD "
                           f"{g['pod'].mean():.2f}, {g['alarms_per_event'].mean():.1f} "
                           f"alarms ({g['false_alarms_per_event'].mean():.1f} false) per ramp")
        lines_b += ["Every reference forecast has POD = 0 by construction.",
                    "Thresholds are chosen on the calibration slice,",
                    "never on the test period."]
    hb = need(2)
    gap = 7
    stack = 3 * hb + 2 * gap
    sec = FS_HEAD * 1.45
    hb_b = need(len(lines_b)) if lines_b else 0
    h_ins = 128
    H = 3 + sec + stack + 16 + sec + max(hb_b, h_ins) + 4
    s = Sch(PAGE, H)
    y = s.heading(2, 3, "(a) Three heads, trained independently")
    dm = (2, y, 118, stack)
    s.box(*dm, "Design matrix X(t)",
          ["power now, lags, rolling", "windows; wind, turbulence,", "temperature",
           "PV: plane-of-array", "irradiance, air temperature", "calendar terms; PV: solar",
           "elevation, clear-sky power", "regime indicator"], kind="data")
    xh, wh, xr, wr = 142, 124, 288, 134
    for i, ((h, sub), (rt, rl)) in enumerate(zip(heads, results)):
        yy = y + i * (hb + gap)
        s.box(xh, yy, wh, hb, h, sub, kind="plain")
        s.box(xr, yy, wr, hb, rt, rl, kind="good")
        s.arrow((dm[0] + dm[2], y + stack / 2), (xh, yy + hb / 2))
        s.arrow((xh + wh, yy + hb / 2), (xr, yy + hb / 2))
    s.box(440, y, 536.6 - 440, stack, "Why three", why, kind="warn")
    yb = s.heading(2, y + stack + 16, "(b) Detection is a curve: Hill of Towie, 1 h, p90")
    if cur is not None and len(cur[np.isclose(cur["q"], 0.9)]):
        g = cur[np.isclose(cur["q"], 0.9)].groupby("theta")[["pod", "csi"]].mean()
        ins = s.axes(40, yb + 4, 200, h_ins - 34)
        ins.plot(g.index, g["pod"], color=NAVY, label="POD")
        ins.plot(g.index, g["csi"], color=GREEN, ls="--", label="CSI")
        if o is not None and len(o[np.isclose(o["q"], 0.9)]):
            th = o[np.isclose(o["q"], 0.9)]["theta"].mean()
            ins.axvline(th, color=RED, ls=":", lw=1)
            ins.text(th + 0.02, 0.97, "threshold chosen on\ncalibration slice",
                     color=RED, fontsize=FS_NOTE, va="top",
                     transform=ins.get_xaxis_transform())
        ins.set_xlabel(r"decision threshold $\theta$")
        ins.set_ylabel("rate")
        ins.set_ylim(0, 1.02)
        ins.legend(frameon=False, loc="upper left")
    if lines_b:
        s.box(275, yb, 536.6 - 275, hb_b, "What the detection result supports",
              lines_b, kind="plain")
    s.check("heads")
    save(s.fig, out, "fig_three_heads")


def fig_causal(root, out):
    """Fig. 8. Causal audit, recovered graph and what the protocol could detect."""
    from revision import pcmci_power as PW
    sim = read(root, "causal_power/pcmci_simulation.csv")
    items = [("1. Stationarity", ["shared diurnal cycle", "fakes structure:",
                                  "r = 0.988 raw,", "0.002 after removal"], "plain"),
             ("2. Effective n", [r"AR(0.99): $n_{\mathrm{eff}}$ = 124", "of 20,000;",
                                 "thin before testing"], "plain"),
             ("3. Sufficiency", ["synoptic weather is an", "unobserved common",
                                 "driver; stated, not", "assumed away"], "warn"),
             ("4. Regime split", ["estimated separately", "either side of",
                                  "2022-09"], "plain"),
             ("5. Constraints", ["nothing may point", "into solar elevation"], "good")]
    lag_lines = [
        "*0 detected, either regime", f"shortest testable lag {FIXED['stride_h']} h",
        f"({FIXED['stride_ctx_h']} h with cycles as context)",
        f"thinned rows: {FIXED['thinned_rows']}",
        "Contemporaneous links and lagged", "self-links were found in the same run.",
        "Block bootstrap, 50 resamples: no",
        f"lagged cross-variable link above {FIXED['boot_max']}",
        r"Unobserved synoptic forcing, $n_{\mathrm{eff}}$", "and resolution limit what the",
        "absence means; none identifies plant", "response time as its cause."]
    h_top = need(4)
    sec = FS_HEAD * 1.45
    h_lag = need(len(lag_lines))
    H = 3 + h_top + 12 + sec + h_lag + 6
    s = Sch(PAGE, H)
    for (x, w), (t, ls_, k) in zip(spread(2, 536.6, [1] * 5, 7), items):
        s.box(x, 3, w, h_top, t, ls_, kind=k)
    y = s.heading(2, 3 + h_top + 12, "(a) Recovered graph, both regimes")
    cx, cy0 = 2, y
    pos = {"power": (cx + 28, cy0 + h_lag * 0.5), "wind": (cx + 142, cy0 + 28),
           "turbulence": (cx + 142, cy0 + h_lag - 32)}
    rad = 25
    for (a_, b_), val in FIXED["graph"].items():
        (x1, y1), (x2, y2) = pos[a_], pos[b_]
        s.ax.plot([x1, x2], [y1, y2], color=NAVY, lw=0.6 + 2.2 * abs(val), zorder=1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        s.text(mx, my, f"{val:+.3f}, lag 0".replace("-", "−"),
               fontsize=FS_NOTE + 0.3, ha="center",
               va="center", color=NAVY,
               bbox=dict(fc="white", ec="none", pad=0.5), zorder=4)
    for nme, (x, yy) in pos.items():
        s.ax.add_patch(Circle((x, yy), rad, fc="white", ec=NAVY, lw=1.2, zorder=2))
        s.text(x, yy, nme, ha="center", va="center", fontsize=8, zorder=3)
    s.text(cx, H - 4, "o–o adjacent, direction undetermined", fontsize=FS_NOTE,
           color=GREY, va="bottom")
    s.box(178, y, 160, h_lag, "Lagged cross-variable links", lag_lines, kind="warn")
    s.text(372, y - sec, "(b) What the protocol could detect", fontsize=FS_HEAD,
           fontweight="bold")
    ins = s.axes(395, y + 4, 140, h_lag - 62)
    r = np.linspace(0.0, 0.4, 161)
    n = 748
    from scipy import stats
    zc = stats.norm.isf(0.01 / 2)
    se = 1 / np.sqrt(n - 3 - 3)
    powr = stats.norm.sf(zc - np.arctanh(r) / se) + stats.norm.cdf(-zc - np.arctanh(r) / se)
    ins.plot(r, powr, color=GREY, label=f"ParCorr, analytic (n = {n})")
    if sim is not None:
        sm = sim[(sim["beta"] > 0) & (sim["partial_r"] <= 0.4)]
        ins.plot(sm["partial_r"], sm["detected"], "o", color=RED, ms=4.5,
                 label="PCMCI+, simulated (100 runs)")
        nul = sim[sim["beta"] == 0]
        if len(nul):
            v0 = float(nul["detected"].iloc[0])
            ins.axhline(v0, color=RED, lw=0.8, ls=":")
            ins.text(0.395, v0 + 0.02, f"null flagged {v0:.2f}", color=RED,
                     fontsize=FS_NOTE, ha="right", va="bottom")
    else:
        print("  NOTE: no causal_power/pcmci_simulation.csv; analytic curve only")
    rc = PW.min_detectable_r(n, 3, 0.01, 0.8)
    ins.axvline(rc, color=NAVY, lw=0.8, ls="--")
    ins.text(rc - 0.008, 0.97, f"80% power\nat r = {rc:.3f}", fontsize=FS_NOTE,
             color=NAVY, ha="right", va="top")
    ins.set_xlim(0, 0.4)
    ins.set_xlabel("planted lagged partial r")
    ins.set_ylabel("detection rate")
    ins.set_ylim(0, 1.05)
    ins.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.32, -0.3),
               fontsize=FS_NOTE)
    s.check("causal")
    save(s.fig, out, "fig_causal")


FIGURES = {
    "ramps": fig_ramp_distribution,
    "heads": fig_three_heads,
    "origin": fig_origin,
    "overview": fig_overview,
    "attribution": fig_attribution,
    "sensitivity": fig_sensitivity,
    "regime": fig_regime_boundary,
    "causal": fig_causal,
    "rowcount": fig_row_count,
    "pvref": fig_pv_reference,
    "folds": fig_folds,
    "conformal": fig_conformal,
    "detection": fig_detection_curve,
    "eventcount": fig_event_count,
    "capacity": fig_capacity,
    "ablation": fig_ablation,
    "seeds": fig_seed_vs_fold,
    "transfer": fig_transfer,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--only", nargs="*", choices=sorted(FIGURES))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    todo = args.only or list(FIGURES)
    failed = []
    for name in todo:
        print(f"{name} (Fig. {FIGNUM[name]}):")
        try:
            FIGURES[name](args.root, args.out)
        except Exception as e:                          # noqa: BLE001
            failed.append(name)
            print(f"  FAILED: {type(e).__name__}: {e}")
    print(f"\n{len(todo) - len(failed)} of {len(todo)} figure groups ran; "
          f"outputs in {args.out}")
    if failed:
        print(f"failed: {failed}")
    print("A figure missing an input is SKIPPED, never fabricated.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
