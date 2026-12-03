"""Loader for the Kelmarsh and Penmanshiel open SCADA archives (A6).

Answers Reviewer 2, comment 3: test the regime analysis at additional wind
farms. Both archives are by C. Plumley (Cubico), CC BY 4.0, on Zenodo:

    Kelmarsh     6 x Senvion MM92,  ~12.3 MW, 2016-2022
    Penmanshiel  13 x Senvion MM82, ~28.7 MW, 2016-mid 2021 (no WT03)

Confirm per-turbine rated power from each archive's static data file and the
pitch-regulation of both turbine types from the datasheets before stating
either in the manuscript.

COLUMN NAMES ARE NOT HARDCODED. They were not verifiable from this
workspace, so columns are found by pattern and the loader STOPS if a
required one is missing or ambiguous. Run `inspect` on one file first:

    python -m revision.cubico inspect path/to/Turbine_Data_Kelmarsh_1_....csv

and check the mapping it prints before converting anything.

Output is one farm-level 10-minute table per farm, in the units the Hill of
Towie pipeline uses, so the existing ramp, attribution and regime code can
run on it unchanged once a thin adapter maps these names onto that
pipeline's loader interface:

    timestamp (UTC, interval start), p_kw, p_norm, wind_ms, temp_c,
    n_reporting, n_turbines, stopped_frac, avail_mean
"""
from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PATTERNS = {
    # key: (regex on lower-cased header, required). Anchored: the archives
    # carry many near-duplicates ("..., Max", "... (Planned)", "(converter)").
    "time": (r"^\s*#?\s*(date and time|timestamp)\s*$", True),
    "wind": (r"^wind speed \(m/s\)$", True),
    "power": (r"^power \(kw\)$", True),
    "wind_sd": (r"^wind speed, standard deviation \(m/s\)$", False),
    "temp": (r"^nacelle ambient temperature \(°c\)$", False),
    "avail": (r"^time-based system avail\.?$", False),
    "lost_downtime": (r"^lost production to downtime \(kwh\)$", False),
    "lost_curtail": (r"^lost production to curtailment \(total\) \(kwh\)$", False),
    "setpoint": (r"^turbine power setpoint \(kw\)$", False),
    "pitch": (r"^blade angle \(pitch position\) a \(°\)$", False),
}
# output name for each key
OUT = {"wind": "wind_ms", "power": "p_kw", "wind_sd": "wind_sd", "temp": "temp_c",
       "avail": "avail", "lost_downtime": "lost_kwh", "lost_curtail": "curtail_kwh",
       "setpoint": "setpoint_kw", "pitch": "pitch_deg"}


def _read_header(path: Path, max_lines: int = 60):
    """Return (comment_lines, header_line_index, header_fields)."""
    lines = []
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for i, ln in enumerate(fh):
            lines.append(ln.rstrip("\n"))
            if i >= max_lines:
                break
    # The column header is the first line whose comma-split fields include a
    # date/time field; it may itself start with '#'.
    for i, ln in enumerate(lines):
        # csv, not str.split: column names such as
        # "Wind speed, Standard deviation (m/s)" contain commas and are quoted
        fields = [f.strip() for f in next(csv.reader([ln.lstrip("#").lstrip()]))]
        if any(re.match(PATTERNS["time"][0], f.lower()) for f in fields):
            return lines[:i], i, fields
    raise ValueError(f"{path.name}: no header line with a date/time column "
                     f"in the first {max_lines} lines")


def find_columns(fields: list[str]) -> dict:
    found = {}
    low = [f.lower().strip() for f in fields]
    for key, (pat, required) in PATTERNS.items():
        hits = [fields[j] for j, f in enumerate(low) if re.search(pat, f)]
        if len(hits) > 1 and key in ("wind", "power", "time"):
            raise ValueError(f"column '{key}' is ambiguous: {hits}")
        if hits:
            found[key] = hits[0]
        elif required:
            raise ValueError(f"required column '{key}' not found; first "
                             f"fields are {fields[:12]}")
    return found


def inspect(path) -> dict:
    path = Path(path)
    comments, hi, fields = _read_header(path)
    print(f"{path.name}")
    print(f"  {len(comments)} comment lines before the header; header at line {hi}")
    for c in comments[:8]:
        print(f"    | {c[:110]}")
    print(f"  {len(fields)} columns. Mapping found:")
    m = find_columns(fields)
    for k, v in m.items():
        print(f"    {k:14s} <- {v!r}")
    df = load_turbine(path)
    print(f"  rows {len(df):,}, {df.index.min()} .. {df.index.max()}")
    step = df.index.to_series().diff().dropna().dt.total_seconds().mode()
    print(f"  modal step {int(step.iloc[0]) if len(step) else 'n/a'} s")
    print(df.head(3).to_string())
    return m


def load_turbine(path) -> pd.DataFrame:
    """One turbine file -> table indexed by UTC interval start, OUT names.

    Only the mapped columns are read (a Cubico file has ~300), and they are
    selected BY NAME after reading: `usecols` returns columns in file order,
    so positional renaming would silently swap them.
    """
    path = Path(path)
    _, hi, fields = _read_header(path)
    m = find_columns(fields)
    raw = pd.read_csv(path, skiprows=hi + 1, header=None, names=fields,
                      usecols=list(m.values()), encoding="utf-8-sig", encoding_errors="replace",
                      low_memory=False)
    out = pd.DataFrame(index=pd.to_datetime(raw[m["time"]], utc=True,
                                            errors="coerce", format="mixed"))
    if out.index.isna().mean() > 0.01:
        raise ValueError(f"{path.name}: >1% of timestamps did not parse")
    for key, name in OUT.items():
        if key in m:
            v = pd.to_numeric(raw[m[key]], errors="coerce").to_numpy()
            v = np.where(np.abs(v) >= 999_000, np.nan, v)   # coded missing
            out[name] = v
    out = out[~out.index.isna()]
    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out


FILE_RE = re.compile(r"Turbine_Data_([A-Za-z]+)_(\d+)_", re.I)


def load_farm(folder, farm: str) -> dict[str, pd.DataFrame]:
    """Every Turbine_Data_<farm>_<n>_*.csv under `folder` (recursive), joined
    across years per turbine. Returns {turbine id: table}."""
    files = sorted(p for p in Path(folder).rglob("Turbine_Data_*.csv")
                   if (mm := FILE_RE.search(p.name)) and
                   mm.group(1).lower() == farm.lower())
    if not files:
        raise FileNotFoundError(f"no Turbine_Data_{farm}_*.csv under {folder}")
    parts: dict[str, list] = {}
    for p in files:
        tid = f"T{int(FILE_RE.search(p.name).group(2)):02d}"
        parts.setdefault(tid, []).append(load_turbine(p))
        print(f"  {p.name}: {len(parts[tid][-1]):,} rows")
    out = {}
    for tid, lst in parts.items():
        t = pd.concat(lst).sort_index()
        out[tid] = t[~t.index.duplicated(keep="first")]
    return out


def wide(turbines: dict[str, pd.DataFrame], col: str):
    """One column across turbines as a wide frame (None if absent anywhere),
    named like the Hill of Towie pivot: <col>_<turbine>."""
    if not all(col in t for t in turbines.values()):
        return None
    w = pd.DataFrame({f"{col}_{k}": t[col] for k, t in turbines.items()})
    return w if w.notna().any().any() else None


def load_meter(path) -> pd.Series:
    """Farm-level meter as power in kW, for cross-checking the turbine sum.

    PMU files carry 'GMS Power (kW)'. The Kelmarsh grid-meter file carries
    only 10-minute energy, converted as kWh * 6.
    """
    path = Path(path)
    _, hi, fields = _read_header(path)
    tcol = next(f for f in fields if re.match(PATTERNS["time"][0], f.lower()))
    if "GMS Power (kW)" in fields:
        col, scale = "GMS Power (kW)", 1.0
    elif "Grid Meter Energy Export (kWh)" in fields:
        col, scale = "Grid Meter Energy Export (kWh)", 6.0
    else:
        raise ValueError(f"{path.name}: no power or energy column")
    raw = pd.read_csv(path, skiprows=hi + 1, header=None, names=fields,
                      usecols=[tcol, col], low_memory=False,
                      encoding="utf-8-sig", encoding_errors="replace")
    s = pd.Series(pd.to_numeric(raw[col], errors="coerce").to_numpy() * scale,
                  index=pd.to_datetime(raw[tcol], utc=True), name="meter_kw")
    return s[~s.index.duplicated(keep="first")].sort_index()


def farm_series(turbines: dict[str, pd.DataFrame], rated_kw: float,
                cut_in_ms: float = 3.5, min_reporting: float = 0.8
                ) -> pd.DataFrame:
    """Aggregate per-turbine tables to one farm table.

    Farm power is the SUM over turbines and is set to NaN where fewer than
    `min_reporting` of turbines report, so a missing turbine is never read
    as a ramp. Farm wind is the MEDIAN, as at Hill of Towie. A turbine is
    STOPPED when it reports near-zero power while its own wind exceeds
    cut-in; stopped_frac is what the shutdown attribution reads.
    """
    n = len(turbines)
    idx = sorted(set().union(*[t.index for t in turbines.values()]))
    P = pd.DataFrame({k: t["p_kw"] for k, t in turbines.items()}, index=idx)
    W = pd.DataFrame({k: t["wind_ms"] for k, t in turbines.items()}, index=idx)
    rep = P.notna() & W.notna()
    nrep = rep.sum(axis=1)
    out = pd.DataFrame(index=pd.DatetimeIndex(idx, name="timestamp"))
    out["n_turbines"] = n
    out["n_reporting"] = nrep
    ok = nrep >= int(np.ceil(min_reporting * n))
    out["p_kw"] = P.where(rep).sum(axis=1, min_count=1).where(ok)
    out["p_norm"] = out["p_kw"] / (rated_kw * n)
    out["wind_ms"] = W.where(rep).median(axis=1).where(ok)
    stopped = (P.abs() <= 0.01 * rated_kw) & (W > cut_in_ms) & rep
    out["stopped_frac"] = (stopped.sum(axis=1) / nrep.replace(0, np.nan)).where(ok)
    if all("temp_c" in t for t in turbines.values()):
        out["temp_c"] = pd.DataFrame({k: t["temp_c"] for k, t in
                                      turbines.items()}, index=idx).median(axis=1)
    if all("wind_sd" in t for t in turbines.values()):
        sd = pd.DataFrame({k: t["wind_sd"] for k, t in turbines.items()},
                          index=idx).where(rep)
        out["ti"] = (sd.median(axis=1) / out["wind_ms"]).where(
            out["wind_ms"] > 3.0)
    if all("curtail_kwh" in t for t in turbines.values()):
        cu = pd.DataFrame({k: t["curtail_kwh"] for k, t in turbines.items()},
                          index=idx)
        out["curtailed_frac"] = ((cu > 0) & rep).sum(axis=1) / nrep.replace(0, np.nan)
    if all("avail" in t for t in turbines.values()):
        out["avail_mean"] = pd.DataFrame({k: t["avail"] for k, t in
                                          turbines.items()}, index=idx).mean(axis=1)
    return out


def selftest(verbose: bool = True):
    """Build two fake turbine files in the expected shape; round-trip them."""
    import tempfile
    rng = np.random.default_rng(0)
    t = pd.date_range("2018-01-01", periods=500, freq="10min", tz="UTC")
    tmp = Path(tempfile.mkdtemp())
    for k in (1, 2):
        w = np.clip(8 + rng.normal(0, 2, t.size), 0, None)
        p = np.clip((w - 3.5) / 8.5, 0, 1) * 2050
        p[50:60] = 0.0 if k == 1 else p[50:60]      # turbine 1 stopped
        hdr = ("# This file was exported by a SCADA system\n"
               "# Turbine: KWF" + str(k) + "\n"
               "# Date and time,Wind speed (m/s),\"Wind speed, Standard deviation (m/s)\","
               "Power (kW),Nacelle ambient temperature (°C),Time-based System Avail.\n")
        body = "\n".join(f"{ts:%Y-%m-%d %H:%M:%S},{a:.2f},0.5,{b:.1f},6.0,1"
                         for ts, a, b in zip(t, w, p))
        (tmp / f"Turbine_Data_Fake_{k}.csv").write_text(hdr + body, encoding="utf-8")
    tb = {f"T{k}": load_turbine(tmp / f"Turbine_Data_Fake_{k}.csv") for k in (1, 2)}
    f = farm_series(tb, rated_kw=2050)
    res = dict(rows=len(f), stopped_peak=float(f["stopped_frac"].iloc[50:60].max()),
               p_norm_max=float(f["p_norm"].max()),
               wind_col=find_columns(_read_header(tmp / "Turbine_Data_Fake_1.csv")[2])["wind"])
    if verbose:
        print(res)
    return res


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "inspect":
        inspect(sys.argv[2])
    else:
        selftest()
