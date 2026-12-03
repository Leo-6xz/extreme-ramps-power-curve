#!/usr/bin/env python3
"""Is the ramp event composition stationary over the record?

The full-record run showed the meteorological share falling from 93.6% on
2016-2017 to 85.2% on 2016-2026 at the same horizon, with shutdowns and
operational events more common later. If that reflects a trend or a step, a
chronological split puts a different event MIX in test than in train, and any
performance difference between the two is partly a composition artifact rather
than a modelling result.

Three candidate shapes, three consequences:

  STEADY TREND      shutdown rate creeping up with plant age. A chronological
                    split is still defensible if the model can see it, but the
                    test period is genuinely harder and that must be said.
  STEP              something changed on a date. Pre- and post- are different
                    regimes and pooling them is wrong.
  TRACKS AeroUp     the 2021-09 to 2023-05 blade works. Then the shutdowns are
                    maintenance outages, they are known and dated, and they
                    can be excluded rather than modelled.

Reads the events CSV written by run_ramps.py; no reloading of the archive.

    python diagnostics/event_composition.py
    python diagnostics/event_composition.py --events ramps_hot_all/ramp_events.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events",
                    default=os.path.join(ROOT, "ramps_hot_all",
                                         "ramp_events.csv"))
    ap.add_argument("--aeroup", default=None,
                    help="Hill_of_Towie_AeroUp_install_dates.csv")
    ap.add_argument("--horizon", default="1h")
    args = ap.parse_args()

    ev = pd.read_csv(args.events)
    ev["onset"] = pd.to_datetime(ev["onset"], utc=True, format="mixed")
    ev["year"] = ev["onset"].dt.year
    print(f"{len(ev):,} events, {ev['onset'].min().date()} -> "
          f"{ev['onset'].max().date()}")
    if "cause" not in ev.columns:
        print("ERROR: no 'cause' column — rerun run_ramps.py with --attribute",
              file=sys.stderr)
        return 2

    h = ev[ev["horizon"] == args.horizon]
    if h.empty:
        print(f"no events at horizon {args.horizon}; available: "
              f"{sorted(ev['horizon'].unique())}", file=sys.stderr)
        return 2

    print(f"\n=== composition by year, horizon {args.horizon} ===")
    tab = pd.crosstab(h["year"], h["cause"])
    pct = (tab.div(tab.sum(axis=1), axis=0) * 100).round(1)
    out = tab.copy()
    out["total"] = tab.sum(axis=1)
    for c in tab.columns:
        out[f"%{c[:4]}"] = pct[c]
    print(out.to_string())

    if "meteorological" in pct.columns:
        m = pct["meteorological"]
        print(f"\nmeteorological share: {m.min():.1f}% - {m.max():.1f}%, "
              f"mean {m.mean():.1f}%")
        yrs = m.index.to_numpy(dtype=float)
        slope, _ = np.polyfit(yrs, m.to_numpy(), 1)
        r = float(np.corrcoef(yrs, m.to_numpy())[0, 1])
        print(f"linear trend {slope:+.2f} %/year, r = {r:+.3f}")
        print("  |r| > 0.7 with a clear slope is a trend; a single outlying")
        print("  year with the rest flat is a step, not a trend")

    non_met = [c for c in ("shutdown", "operational") if c in tab.columns]
    if non_met:
        nm = pct[non_met].sum(axis=1)
        print("\nnon-weather share (shutdown + operational) by year:")
        print("  " + "  ".join(f"{y}:{v:.1f}%" for y, v in nm.items()))
        hi = nm.sort_values(ascending=False)
        print(f"  worst years: "
              f"{', '.join(f'{y} ({v:.1f}%)' for y, v in hi.head(3).items())}")

    if "stopped_frac_max" in h.columns:
        print("\nmedian stopped fraction by year (all causes):")
        sf = h.groupby("year")["stopped_frac_max"].median().round(3)
        print("  " + "  ".join(f"{y}:{v}" for y, v in sf.items()))

    if args.aeroup:
        a = pd.read_csv(args.aeroup, encoding="latin-1")
        first = pd.to_datetime(a["First date of AeroUp works"]).min()
        last = pd.to_datetime(a["Last date of AeroUp works"]).max()
        print(f"\nAeroUp works span {first.date()} to {last.date()}")
        works = set(range(first.year, last.year + 1))
        if non_met:
            inside = nm[[y for y in nm.index if y in works]]
            outside = nm[[y for y in nm.index if y not in works]]
            if len(inside) and len(outside):
                print(f"  non-weather share during works years "
                      f"{inside.mean():.1f}% vs {outside.mean():.1f}% outside")
                print("  a large gap supports the maintenance explanation;")
                print("  a small one means the shutdowns are something else")

    print("\nFor split design: if the composition is not stationary, a")
    print("chronological cut puts a different event mix in test than in")
    print("train, and part of any train/test gap is composition, not skill.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
