#!/usr/bin/env python3
"""Has each configured QC bound ever actually fired?

The `ActivePower` bound of [-2000, 55000] was inert for the whole project: the
farm meter reports MW, every value sat comfortably inside a kW range, and the
channel reported zero out-of-range across eleven years. **A bound that has
never fired is indistinguishable from a bound that always passes**, and it
looked like clean data rather than a broken check.

Three verdicts per bound:

  INERT       nothing fired AND the data sits orders of magnitude inside the
              bound. Almost always a unit error. This is the one that hides.
  LOOSE       nothing fired but the data is within a plausible margin — fine,
              though the margin is worth knowing.
  ACTIVE      the bound fires at a sensible rate.
  TIGHT       the bound fires often enough to suspect it is wrong rather than
              the data being bad.

    python diagnostics/bound_audit.py --site hot --years 2016 2017
    python diagnostics/bound_audit.py --site hkust
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qc.loaders import list_columns, load_family  # noqa: E402

HOT_FAMILIES = ["tblGrid", "tblSCTurbine", "tblSCTurGrid", "tblSCTurTemp",
                "tblSCTurPress"]
# INERT means the bound CANNOT fire because the data is in different units,
# not merely that the bound is wide. Those are different things:
#
#   Frequency [45, 55] against data spanning 49.8-50.2 is a WIDE bound on a
#   naturally stable variable — correct design, headroom 33.
#   ActivePower [-2000, 55000] against data spanning -0.3 to 48.3 is a UNIT
#   ERROR — the bound's edge is 1,138x the data's maximum.
#
# So the discriminator is the MAGNITUDE ratio, not the width ratio: how far
# the bound's edge sits from the data's own scale.
INERT_MAGNITUDE_RATIO = 10.0
TIGHT_FRACTION = 0.01


def verdict(n_out, n, lo, hi, p_lo, p_hi, obs_max_abs):
    if n == 0:
        return "NO DATA", np.nan, np.nan
    headroom = (hi - lo) / max(p_hi - p_lo, 1e-9)
    edge = max(abs(lo), abs(hi))
    magnitude = edge / max(obs_max_abs, 1e-9)
    frac = n_out / n
    if frac >= TIGHT_FRACTION:
        return "TIGHT", headroom, magnitude
    if n_out == 0 and magnitude >= INERT_MAGNITUDE_RATIO:
        return "INERT", headroom, magnitude
    if n_out == 0:
        return "LOOSE", headroom, magnitude
    return "ACTIVE", headroom, magnitude


def audit(values: np.ndarray, lo: float, hi: float):
    v = values[np.isfinite(values)]
    if not v.size:
        return dict(n=0)
    p_lo, p_hi = np.percentile(v, [0.1, 99.9])
    below = int((v < lo).sum())
    above = int((v > hi).sum())
    obs_max_abs = float(np.max(np.abs(v)))
    vd, head, mag = verdict(below + above, v.size, lo, hi, p_lo, p_hi,
                            obs_max_abs)
    return dict(n=int(v.size), below=below, above=above,
                frac=(below + above) / v.size, obs_min=float(v.min()),
                obs_max=float(v.max()), p_lo=float(p_lo), p_hi=float(p_hi),
                headroom=head, mag_ratio=mag, verdict=vd)


def match_columns(available, bound_col):
    """Columns a bound applies to. EXACT match wins outright.

    Prefix matching exists for pivoted names (`wtc_ActPower_mean__st2304510`),
    but applied blindly it also catches `ActivePowerExport` — the cumulative
    energy register at 6.7e8 that the audit itself identified and excluded.
    That made a correct bound look TIGHT with a 67% failure rate.

    So: exact first, prefix only when nothing matches exactly, and then only
    where the remainder starts with a separator so `ActivePower` cannot claim
    `ActivePowerExport`.
    """
    exact = [c for c in available if c == bound_col]
    if exact:
        return exact, "exact"

    # A bound key that already ends in a separator IS a prefix: `Temp_` must
    # match `Temp_1`. Requiring the next character to be a separator too would
    # reject it.
    ends_sep = bound_col[-1] in "_ -"
    pre = [c for c in available
           if c.startswith(bound_col)
           and (ends_sep or len(c) == len(bound_col)
                or c[len(bound_col)] in "_ -")]
    if pre:
        return pre, "prefix"

    # Last resort. HKUST names channels `Optimizer 2.2.20- Production -
    # Power (W)`, so a bound on `Production - Power` appears only as a
    # substring. Reported as such: substring matching is loose enough that
    # the caller should see it was used.
    sub = [c for c in available if bound_col in c]
    return sub, ("substring" if sub else "none")


def find_family(root, bound_col, years):
    """Which family carries a bounded column? Searched, not assumed."""
    for fam in HOT_FAMILIES:
        try:
            cols = list_columns(root, fam, years)
        except (FileNotFoundError, ValueError):
            continue
        m, how = match_columns(cols, bound_col)
        if m:
            return fam, m, how
    return None, [], "none"


def hkust_sources(merged):
    """Every merged CSV a bound might refer to, not just the power file."""
    out = []
    for sub in ("power", "microclimate", "weather"):
        d = os.path.join(merged, sub)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".csv"):
                out.append(os.path.join(d, f))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["hot", "hkust"])
    ap.add_argument("--paths", default=os.path.join(ROOT, "config", "paths.json"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--years", nargs="*", type=int, default=[2016])
    args = ap.parse_args()

    with open(args.paths, encoding="utf-8") as fh:
        paths = json.load(fh)
    cfg_path = args.config or os.path.join(
        ROOT, "config", f"{args.site}_qc.json")
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)

    bounds = cfg.get("bounds", {})
    if not bounds:
        print(f"no bounds in {cfg_path}")
        return 0
    print(f"auditing {len(bounds)} bounds from {os.path.basename(cfg_path)}")

    rows = []
    if args.site == "hot":
        root = paths["hot"]
        for col, (lo, hi) in bounds.items():
            fam, matches, how = find_family(root, col, args.years)
            if fam is None:
                rows.append({"bound": col, "family": "NOT FOUND",
                             "verdict": "MISSING", "lo": lo, "hi": hi})
                continue
            df, _ = load_family(root, fam, args.years,
                                usecols=["TimeStamp"] + matches)
            v = df[matches].to_numpy(dtype=float).ravel()
            r = audit(v, float(lo), float(hi))
            rows.append({"bound": col, "family": fam, "match": how,
                         "lo": lo, "hi": hi, **r})
            print(f"  {col:<28} {fam:<14} {r.get('verdict', '?')} "
                  f"({how}, {len(matches)} cols)")
    else:
        merged = paths["hkust_merged"]
        sources = hkust_sources(merged)
        print(f"  searching {len(sources)} merged CSVs")
        heads = {f: list(pd.read_csv(f, nrows=0).columns) for f in sources}
        for col, (lo, hi) in bounds.items():
            found = None
            for f, head in heads.items():
                m, how = match_columns(head, col)
                if m:
                    found = (f, m, how)
                    break
            if found is None:
                rows.append({"bound": col, "family": "NOT FOUND",
                             "verdict": "MISSING", "lo": lo, "hi": hi})
                print(f"  {col:<28} MISSING")
                continue
            f, matches, how = found
            d = pd.read_csv(f, usecols=matches[:40])
            v = d.to_numpy(dtype=float).ravel()
            r = audit(v, float(lo), float(hi))
            rows.append({"bound": col, "family": os.path.basename(f)[:22],
                         "match": how, "lo": lo, "hi": hi, **r})
            print(f"  {col:<28} {os.path.basename(f)[:24]:<26} "
                  f"{r.get('verdict', '?')}  ({how}, {len(matches)} cols)")

    t = pd.DataFrame(rows)
    cols = ["bound", "family", "match", "lo", "hi", "obs_min", "obs_max", "below",
            "above", "frac", "headroom", "mag_ratio", "verdict"]
    t = t[[c for c in cols if c in t.columns]]
    print("\n" + t.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    # A bound written against one frame's names cannot fire on another's.
    # Three HKUST bounds were keyed to the EXTRACTED names (`RH_pct`,
    # `WS_ms`, `WDir_deg`) while the QC layer runs on merged/, which spells
    # them out in full. Same failure class as the ActivePower unit error:
    # silent, and indistinguishable from clean data.
    for v_, note in (
            ("INERT", "the bound cannot fire; almost certainly a unit error"),
            ("MISSING", "the bounded column does not exist in any family"),
            ("TIGHT", "fires often enough that the BOUND may be wrong"),
    ):
        hit = t[t["verdict"] == v_] if "verdict" in t else pd.DataFrame()
        if len(hit):
            print(f"\n{v_}: {', '.join(hit['bound'])}")
            print(f"  -> {note}")

    print("\n`mag_ratio` is the bound's furthest edge divided by the data's")
    print(f"largest magnitude. Above {INERT_MAGNITUDE_RATIO:.0f} the bound is "
          "in different units from the data.")
    print("`headroom` is the bound's width over the data's 0.1-99.9 spread — a")
    print("wide bound on a naturally stable variable is fine, so headroom")
    print("alone does NOT mean a bound is broken.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
