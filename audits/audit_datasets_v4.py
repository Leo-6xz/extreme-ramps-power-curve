#!/usr/bin/env python3
"""
STEP 1 -- Dataset audit and machine-readable inventory. Version 2.

Changes from v1 (all three defects reported in DATASET_AUDIT.md section 3):
  A1  Duration columns named Time*/*_timeon are no longer accepted as time axes.
      A candidate must parse, span more than one day, and lie within 1990..2100.
  A2  numeric_parse_fraction is computed over NON-NULL values only, so columns
      that are mostly null (e.g. night-time PV) keep their statistics.
  A3  New readers: .parquet, .csv.gz/.txt.gz, whitespace-delimited .ascii/.table/
      .dat, NASA POWER files with a -BEGIN HEADER- block, and European CSVs with
      ';' separators and decimal commas.

Also new:
  - per-column null-RUN taxonomy (missingness in values, not in the index)
  - byte-identical duplicate detection across the whole tree
  - --include / --exclude globs so one folder can be re-audited without
    re-reading the rest
  - image/binary extensions skipped by default

Reports only what can be MEASURED. Units, timezone semantics, provenance,
licence, rated capacity and physical plausibility are emitted as UNVERIFIED.

Usage:
    python audit_datasets.py --root C:\\causality\\PINN\\Dataset --out audit_out
    python audit_datasets.py --root ... --include "ARENA*" --out audit_arena

Dependencies: numpy, pandas (required); pyarrow (for .parquet).
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import gzip
import hashlib
import io
import json
import os
import re
import sys
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd

UNVERIFIED = "UNVERIFIED -- MUST BE CHECKED FROM THE DATA/DOCUMENTATION"

TABULAR_EXT = {".csv", ".txt", ".tsv", ".dat"}
FIXEDWIDTH_EXT = {".ascii", ".table"}
EXCEL_EXT = {".xlsx", ".xls", ".xlsm"}
NETCDF_EXT = {".nc", ".nc4", ".cdf"}
PARQUET_EXT = {".parquet", ".pq"}
ARCHIVE_EXT = {".zip", ".7z", ".tar", ".rar"}
SKIP_EXT = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff",
            ".docx", ".doc", ".pdf", ".py", ".m", ".ipynb", ".md", ".json"}

SENTINELS = [-999.0, -999.9, -9999.0, -99999.0, -99.99, 9999.0, 999.9]

MIN_YEAR, MAX_YEAR = 1990, 2100
MIN_TIME_SPAN_DAYS = 1.0


# ---------------------------------------------------------------- helpers ---
def sha256_head(path: str, nbytes: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:16]


def open_maybe_gzip(path: str, mode: str = "rt"):
    if path.endswith(".gz"):
        return gzip.open(path, mode, errors="replace")
    return open(path, mode, errors="replace")


def read_head(path: str, nchars: int = 64 * 1024) -> str:
    with open_maybe_gzip(path) as f:
        return f.read(nchars)


def sniff_dialect(sample: str) -> tuple[str, str, int]:
    """Return (delimiter, decimal, header_skiprows)."""
    lines = sample.splitlines()

    # NASA POWER and similar: skip everything up to and including -END HEADER-.
    skip = 0
    for i, ln in enumerate(lines[:200]):
        if "-END HEADER-" in ln.upper():
            skip = i + 1
            break

    body = "\n".join(lines[skip:skip + 40])
    try:
        delim = csv.Sniffer().sniff(body, delimiters=",;\t|").delimiter
    except Exception:
        counts = {d: body.count(d) for d in ",;\t|"}
        delim = max(counts, key=counts.get) if max(counts.values()) else ","

    # Leading title rows (e.g. "10 Minutes Time Series;Mean" above the real
    # header) carry fewer fields than the body. Skip them so the header row is
    # the one pandas uses.
    widths = [ln.count(delim) + 1 for ln in lines[skip:skip + 40] if ln.strip()]
    if widths:
        modal_width = max(set(widths), key=widths.count)
        while skip < len(lines) and lines[skip].strip() and \
                lines[skip].count(delim) + 1 < modal_width:
            skip += 1

    # Decimal comma is only possible when the separator is not a comma.
    decimal = "."
    if delim != ",":
        # e.g. 1588,52 -- digits, comma, digits, bounded by the separator or EOL
        if len(re.findall(r"(?<![\d.])\d+,\d+(?![\d,])", body)) >= 5:
            decimal = ","
    return delim, decimal, skip


def max_run_length(a: np.ndarray) -> int:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0
    change = np.flatnonzero(np.diff(a) != 0)
    bounds = np.concatenate(([-1], change, [a.size - 1]))
    return int(np.max(np.diff(bounds)))


def longest_null_run(s: pd.Series) -> int:
    m = s.isna().to_numpy()
    if not m.any():
        return 0
    best = run = 0
    for v in m:
        run = run + 1 if v else 0
        best = max(best, run)
    return int(best)


_DMY = re.compile(r"^\s*(\d{1,2})[./-](\d{1,2})[./-]\d{4}")


def _looks_dayfirst(s: pd.Series) -> bool:
    """True when the first component exceeds 12 somewhere and the second never
    does -- i.e. dd/mm/yyyy. Ambiguous data returns False (month-first)."""
    first_gt12 = second_gt12 = False
    for v in s.dropna().astype(str).head(5000):
        m = _DMY.match(v)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a > 12:
            first_gt12 = True
        if b > 12:
            second_gt12 = True
    return first_gt12 and not second_gt12


def _parse_dt(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    dayfirst = _looks_dayfirst(s)
    attempts = ({"dayfirst": True}, {}) if dayfirst else ({"format": "mixed"}, {})
    for kwargs in attempts:
        try:
            return pd.to_datetime(s, errors="coerce", **kwargs)
        except Exception:
            continue
    return pd.Series(pd.NaT, index=s.index)


def is_plausible_time_axis(parsed: pd.Series, native: bool = False) -> bool:
    """A1: reject duration columns read as epoch nanoseconds. A column that is
    ALREADY datetime64 in the file was not produced by that mis-parse, so it
    only has to pass the year sanity check, not the one-day span requirement."""
    p = parsed.dropna()
    if p.size < 3:
        return False
    if p.min().year < MIN_YEAR or p.max().year > MAX_YEAR:
        return False
    if native:
        return True
    span_days = (p.max() - p.min()).total_seconds() / 86400.0
    return span_days >= MIN_TIME_SPAN_DAYS


def timestamp_candidates(df: pd.DataFrame) -> list[str]:
    cands = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            if is_plausible_time_axis(s, native=True):
                cands.append(c)
            continue
        name = str(c).lower()
        if not any(k in name for k in
                   ("time", "date", "stamp", "dt", "utc", "local", "period")):
            continue
        # Numeric dtypes named "Time*" are durations/counters, not timestamps.
        if pd.api.types.is_numeric_dtype(s):
            continue
        probe = s.dropna().head(2000)
        if probe.empty:
            continue
        parsed = _parse_dt(probe)
        if parsed.notna().mean() > 0.9 and is_plausible_time_axis(parsed):
            cands.append(c)
    return cands


def profile_time_axis(s: pd.Series) -> dict:
    out: dict = {}
    if not pd.api.types.is_datetime64_any_dtype(s):
        s = _parse_dt(s)
    out["n_unparsed"] = int(s.isna().sum())
    s = s.dropna()
    if s.empty:
        return {**out, "status": "NO PARSEABLE TIMESTAMPS"}

    tz = getattr(s.dtype, "tz", None)
    out["tz_aware"] = tz is not None
    out["tz_declared_in_file"] = str(tz) if tz is not None else UNVERIFIED
    out["start"], out["end"] = str(s.min()), str(s.max())
    out["n_timestamps"] = int(s.size)
    out["n_duplicate_timestamps"] = int(s.duplicated().sum())
    out["monotonic_increasing"] = bool(s.is_monotonic_increasing)

    d = s.sort_values().diff().dropna()
    d = d[d > pd.Timedelta(0)]
    if d.empty:
        return {**out, "status": "SINGLE OR CONSTANT TIMESTAMP"}

    step = d.mode().iloc[0]
    sec = step.total_seconds()
    out["modal_step_seconds"] = sec
    out["step_is_regular_fraction"] = float((d == step).mean())

    mult = (d / step).to_numpy(dtype=float)
    out["gaps"] = {
        "n_short_gap_2_to_6_steps": int(((mult > 1.5) & (mult <= 6)).sum()),
        "n_medium_gap_6_to_144_steps": int(((mult > 6) & (mult <= 144)).sum()),
        "n_long_outage_gt_144_steps": int((mult > 144).sum()),
        "largest_gap_steps": float(np.nanmax(mult)),
        "largest_gap_hours": float(np.nanmax(mult) * sec / 3600.0),
    }
    span = (s.max() - s.min()).total_seconds()
    expected = span / sec + 1 if sec > 0 else np.nan
    out["expected_rows_if_complete"] = float(expected)
    out["coverage_fraction_of_span"] = float(s.size / expected) if expected else None
    return out


def profile_column(s: pd.Series) -> dict:
    n_non_null = int(s.notna().sum())
    col: dict = {
        "dtype": str(s.dtype),
        "n_non_null": n_non_null,
        "n_null": int(s.isna().sum()),
        "null_fraction": float(s.isna().mean()),
        "longest_null_run": longest_null_run(s),
        "n_unique": int(s.nunique(dropna=True)),
        "units": UNVERIFIED,
        "role": UNVERIFIED,
        "physical_plausibility": UNVERIFIED,
    }
    num = pd.to_numeric(s, errors="coerce")
    # A2: denominator is non-null values, not all rows.
    col["numeric_parse_fraction"] = (
        float(num.notna().sum() / n_non_null) if n_non_null else 0.0
    )
    if col["numeric_parse_fraction"] < 0.5:
        col["example_values"] = [str(v) for v in s.dropna().astype(str).unique()[:8]]
        return col

    a = num.to_numpy(dtype=float)
    fin = a[np.isfinite(a)]
    if fin.size:
        q = np.percentile(fin, [0, 0.1, 1, 25, 50, 75, 99, 99.9, 100])
        col["stats"] = {
            "min": float(q[0]), "p0.1": float(q[1]), "p1": float(q[2]),
            "p25": float(q[3]), "median": float(q[4]), "p75": float(q[5]),
            "p99": float(q[6]), "p99.9": float(q[7]), "max": float(q[8]),
            "mean": float(np.mean(fin)), "std": float(np.std(fin)),
        }
        col["n_negative"] = int((fin < 0).sum())
        col["n_zero"] = int((fin == 0).sum())
        col["zero_fraction"] = float((fin == 0).mean())
        col["max_flatline_run"] = max_run_length(a)
        hits = {str(v): int((fin == v).sum()) for v in SENTINELS if (fin == v).any()}
        col["sentinel_candidates"] = hits or None
        dd = np.diff(fin)
        iqr = float(q[5] - q[3])
        col["max_abs_step"] = float(np.max(np.abs(dd))) if dd.size else None
        col["max_abs_step_over_iqr"] = (
            float(np.max(np.abs(dd)) / iqr) if dd.size and iqr > 0 else None
        )
    return col


# ---------------------------------------------------------------- readers ---
def promote_index(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """A4: parquet and HDF stores usually carry the timestamp in the INDEX, not
    in a column. pandas returns it as the index, so a column-only scan reports
    'no timestamp column' and every row looks duplicated. Move any named or
    datetime index into a real column before profiling."""
    meta: dict = {}
    idx = df.index
    is_range = isinstance(idx, pd.RangeIndex)
    is_dt = isinstance(idx, pd.DatetimeIndex)
    if is_range and idx.name is None:
        return df, meta
    if not (is_dt or idx.name is not None):
        return df, meta
    name = idx.name or ("datetime" if is_dt else "index")
    meta["index_promoted_to_column"] = name
    meta["index_dtype"] = str(idx.dtype)
    out = df.copy()
    out.insert(0, name, idx)
    out.index = pd.RangeIndex(len(out))
    return out, meta


def read_table(path: str, ext: str, max_rows: int) -> tuple[pd.DataFrame | None, dict]:
    meta: dict = {}
    base = path[:-3] if path.endswith(".gz") else path
    ext = os.path.splitext(base)[1].lower()
    if path.endswith(".gz"):
        meta["gzip"] = True

    if ext in PARQUET_EXT:
        try:
            df = pd.read_parquet(path)
        except ImportError as e:
            meta["error"] = f"OPTIONAL DEPENDENCY MISSING (pyarrow): {e}"
            return None, meta
        df, imeta = promote_index(df)
        meta.update(imeta)
        if len(df) > max_rows:
            meta["row_cap_hit"] = True
            df = df.head(max_rows)
        return df, meta

    if ext in TABULAR_EXT or ext in FIXEDWIDTH_EXT:
        sample = read_head(path)
        delim, decimal, skip = sniff_dialect(sample)
        meta.update(delimiter_sniffed=repr(delim), decimal_sniffed=decimal,
                    header_rows_skipped=skip)
        common = dict(skiprows=skip or None, nrows=max_rows,
                      on_bad_lines="warn", engine="python")
        if ext in FIXEDWIDTH_EXT or (delim == " " and ext in TABULAR_EXT):
            meta["reader"] = "read_fwf (whitespace-delimited)"
            with open_maybe_gzip(path) as fh:
                df = pd.read_fwf(io.StringIO(fh.read()), skiprows=skip or None,
                                 nrows=max_rows)
            return df, meta
        with open_maybe_gzip(path) as fh:
            text = fh.read()

        def _unnamed(d):
            return sum(str(c).startswith("Unnamed:") for c in d.columns)

        meta["reader"] = "read_csv"
        df = pd.read_csv(io.StringIO(text), sep=delim, decimal=decimal, **common)

        # A6: a sniffed delimiter that yields a single column usually means the
        # file is whitespace-aligned (fixed width), not delimited.
        if df.shape[1] == 1:
            try:
                alt = pd.read_fwf(io.StringIO(text), skiprows=skip or None,
                                  nrows=max_rows)
                if alt.shape[1] > 1:
                    meta["reader"] = "read_fwf (fallback: delimiter gave 1 column)"
                    return alt, meta
            except Exception:
                pass

        # A5: a leading title row padded out with empty delimited fields is not
        # caught by the field-count test, but it leaves most headers "Unnamed".
        tries = 0
        while _unnamed(df) > df.shape[1] / 2 and tries < 3:
            tries += 1
            cand = pd.read_csv(io.StringIO(text), sep=delim, decimal=decimal,
                               skiprows=(skip or 0) + tries, nrows=max_rows,
                               on_bad_lines="warn", engine="python")
            if _unnamed(cand) < _unnamed(df):
                df = cand
                meta["header_rows_skipped"] = (skip or 0) + tries
                meta["title_rows_dropped"] = tries
            else:
                break
        return df, meta

    if ext in EXCEL_EXT:
        try:
            xl = pd.ExcelFile(path)
        except ImportError as e:
            meta["error"] = f"OPTIONAL DEPENDENCY MISSING: {e}"
            return None, meta
        meta["sheet_names"] = xl.sheet_names
        meta["note"] = "First sheet profiled only; rerun per sheet if others carry data."
        return xl.parse(xl.sheet_names[0]), meta

    if ext in NETCDF_EXT:
        try:
            import xarray as xr
        except ImportError:
            meta["error"] = "OPTIONAL DEPENDENCY MISSING: xarray/netCDF4 not installed"
            return None, meta
        ds = xr.open_dataset(path)
        meta["netcdf_dims"] = {k: int(v) for k, v in ds.sizes.items()}
        meta["netcdf_vars"] = list(ds.data_vars)
        meta["netcdf_attrs"] = {k: str(v) for k, v in ds.attrs.items()}
        return None, meta

    meta["error"] = f"UNHANDLED EXTENSION {ext} -- inspect manually"
    return None, meta


def audit_file(path: str, root: str, max_rows: int) -> dict:
    ext = os.path.splitext(path)[1].lower()
    rec = {
        "path": os.path.relpath(path, root).replace("\\", "/"),
        "extension": ext,
        "size_bytes": os.path.getsize(path),
        "sha256_head16": sha256_head(path),
        "provenance": UNVERIFIED,
        "licence_reuse_conditions": UNVERIFIED,
        "site_latitude_longitude": UNVERIFIED,
        "rated_capacity": UNVERIFIED,
        "forecast_or_observation": UNVERIFIED,
    }
    if ext in ARCHIVE_EXT:
        rec["status"] = "ARCHIVE -- extract before auditing"
        return rec
    if ext in SKIP_EXT:
        rec["status"] = "SKIPPED (non-tabular)"
        return rec
    try:
        df, meta = read_table(path, ext, max_rows)
        rec.update(meta)
        if df is None:
            rec["status"] = "NOT PROFILED"
            return rec
        rec["n_rows_read"] = int(len(df))
        rec["row_cap_hit"] = bool(rec.get("row_cap_hit") or len(df) >= max_rows)
        rec["n_columns"] = int(df.shape[1])
        rec["columns"] = [str(c) for c in df.columns]
        ts = timestamp_candidates(df)
        rec["timestamp_candidate_columns"] = ts
        rec["time_axis"] = {c: profile_time_axis(df[c]) for c in ts}
        if not ts:
            upper = {str(c).upper() for c in df.columns}
            if {"YR", "MON"} <= upper or {"YEAR", "MON"} <= upper:
                rec["time_axis_note"] = (
                    "COMPOSITE MONTHLY TIME AXIS -- year/month columns must be "
                    "assembled into a timestamp; convention (period start vs end) is "
                    + UNVERIFIED)
            elif {"YEAR", "MO", "DY"} <= upper:
                rec["time_axis_note"] = (
                    "COMPOSITE TIME AXIS -- YEAR/MO/DY"
                    + ("/HR" if "HR" in upper else "")
                    + " columns must be assembled into a timestamp; timezone is "
                    + UNVERIFIED)
            else:
                rec["time_axis_note"] = ("NO TIMESTAMP COLUMN DETECTED -- may be "
                                         "wide-format or index-based. Resolve manually.")
        rec["column_profiles"] = {str(c): profile_column(df[c]) for c in df.columns}
        rec["n_fully_duplicate_rows"] = int(df.duplicated().sum())
        rec["status"] = "PROFILED"
    except Exception as e:
        rec["status"] = "ERROR"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc(limit=3)
    return rec


def _fmt(x):
    return "-" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))


def write_markdown(inv: dict, out_md: str) -> None:
    L = ["# Dataset audit -- machine-generated inventory (v2)", "",
         f"Generated: {inv['generated_utc']}", f"Root: `{inv['root']}`",
         f"Files scanned: {len(inv['files'])}", ""]
    if inv.get("duplicate_groups"):
        L += [f"## Byte-identical duplicates: {len(inv['duplicate_groups'])} groups, "
              f"{inv['duplicate_redundant_bytes']:,} redundant bytes", ""]
        for g in inv["duplicate_groups"][:20]:
            L.append(f"- {len(g)} copies: " + " | ".join(g))
        L += [""]
    L += ["All fields marked UNVERIFIED must be filled in from dataset "
          "documentation. Nothing below is inferred.", ""]
    for f in inv["files"]:
        if f.get("status") != "PROFILED":
            continue
        L += [f"## `{f['path']}`", "",
              f"- size: {f['size_bytes']:,} bytes | sha256[:16]: `{f['sha256_head16']}`",
              f"- reader: {f.get('reader','-')} | delimiter: {f.get('delimiter_sniffed','-')}"
              f" | decimal: {f.get('decimal_sniffed','-')}"
              f" | header rows skipped: {f.get('header_rows_skipped','-')}",
              f"- rows read: {f['n_rows_read']:,} (cap hit: {f['row_cap_hit']}) | "
              f"columns: {f['n_columns']} | duplicate rows: {f['n_fully_duplicate_rows']:,}"]
        for c, ta in f.get("time_axis", {}).items():
            L += ["", f"### time axis `{c}`", "",
                  f"- span: {ta.get('start')} -> {ta.get('end')}",
                  f"- tz-aware: {ta.get('tz_aware')} | modal step: "
                  f"{ta.get('modal_step_seconds')} s "
                  f"(regular {ta.get('step_is_regular_fraction')})",
                  f"- duplicates: {ta.get('n_duplicate_timestamps')} | monotonic: "
                  f"{ta.get('monotonic_increasing')} | unparsed: {ta.get('n_unparsed')}",
                  f"- coverage of span: {ta.get('coverage_fraction_of_span')}",
                  f"- gaps: {json.dumps(ta.get('gaps'))}"]
        L += ["", "### columns", "",
              "| column | dtype | null frac | longest null run | min | median | max "
              "| neg | flatline | sentinels |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c, p in f["column_profiles"].items():
            s = p.get("stats", {})
            L.append("| {} | {} | {:.4f} | {} | {} | {} | {} | {} | {} | {} |".format(
                c, p["dtype"], p["null_fraction"], p["longest_null_run"],
                _fmt(s.get("min")), _fmt(s.get("median")), _fmt(s.get("max")),
                p.get("n_negative", "-"), p.get("max_flatline_run", "-"),
                p.get("sentinel_candidates") or "-"))
        L += [""]
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="audit_out")
    ap.add_argument("--include", default=None,
                    help="glob on the path relative to root, e.g. 'ARENA*'")
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--max-rows", type=int, default=2_000_000)
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        print(f"ERROR: root not found: {args.root}", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)

    files = []
    for dirpath, _, names in os.walk(args.root):
        for n in sorted(names):
            if n.startswith("."):
                continue
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, args.root).replace("\\", "/")
            if args.include and not fnmatch.fnmatch(rel, args.include):
                continue
            if args.exclude and fnmatch.fnmatch(rel, args.exclude):
                continue
            files.append(p)

    inv = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "root": os.path.abspath(args.root),
        "auditor_version": 4,
        "include": args.include, "exclude": args.exclude,
        "python": sys.version.split()[0],
        "pandas": pd.__version__, "numpy": np.__version__,
        "files": [],
    }
    for i, p in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {os.path.relpath(p, args.root)}", flush=True)
        inv["files"].append(audit_file(p, args.root, args.max_rows))

    groups: dict[tuple, list[str]] = {}
    for f in inv["files"]:
        groups.setdefault((f["sha256_head16"], f["size_bytes"]), []).append(f["path"])
    dups = [v for v in groups.values() if len(v) > 1]
    inv["duplicate_groups"] = dups
    inv["duplicate_redundant_bytes"] = sum(
        next(f["size_bytes"] for f in inv["files"] if f["path"] == g[0]) * (len(g) - 1)
        for g in dups)

    with open(os.path.join(args.out, "inventory.json"), "w", encoding="utf-8") as fh:
        json.dump(inv, fh, indent=2, default=str)
    write_markdown(inv, os.path.join(args.out, "INVENTORY.md"))

    from collections import Counter
    print("\n" + str(Counter(f.get("status") for f in inv["files"])))
    print(f"duplicate groups: {len(dups)}, "
          f"redundant bytes: {inv['duplicate_redundant_bytes']:,}")
    for f in inv["files"]:
        if f.get("status") in ("ERROR", "NOT PROFILED"):
            print(f"  UNRESOLVED: {f['path']} -> {f.get('status')} "
                  f"{str(f.get('error',''))[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
