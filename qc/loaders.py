"""
Hill of Towie SCADA loader (STEP 4).

Three properties of this dataset need handling before the QC layer can see it,
all established by audit:

1. MONTHLY FILES OVERLAP BY ONE ROW.
   Each file ends with a single row belonging to the following month, so
   concatenating the monthly files of a family produces duplicate boundary
   timestamps. These are dropped here, and the number of distinct boundary
   timestamps is reported/asserted.

2. TURBINE TABLES ARE LONG FORMAT.
   A month of tblSCTurGrid/tblSCTurbine contains repeated timestamps because
   21 turbines report at each timestamp. Feeding this directly to the QC
   duplicate check would incorrectly flag legitimate turbine observations.
   pivot_stations() converts long format into one column per
   (variable, station).

3. CUMULATIVE COUNTERS MASQUERADE AS POWER.
   ActivePowerExport and related registers are cumulative energy counters,
   not instantaneous power. They are approximately monotonic and therefore
   potentially misleading as predictive features. drop_counters() identifies
   near-monotonic numeric channels behaviourally rather than by column name.

IMPORTANT SCHEMA HANDLING
-------------------------
The Hill of Towie archive does not have a perfectly constant monthly schema.
A requested SCADA channel may exist in some monthly files but not others.

Therefore load_family():

    - reads each monthly header independently;
    - determines which requested columns exist in that file;
    - reads only those columns;
    - creates requested-but-absent columns as NaN;
    - preserves the caller's requested column order;
    - records which columns were missing from which files.

This prevents pandas from raising:

    ValueError: Usecols do not match columns

when an optional channel such as wtc_PwrRedLowSpeed_mean is absent from
some monthly files.

A missing channel is represented by NaN, never by zero. This distinction is
important because "no measurement channel available" is not equivalent to
"the measured quantity was zero".

Timestamps are UTC with no DST. TimeStamp labels the interval END, inferred
from TimestampStation being approximately five seconds earlier. A record
stamped T therefore summarises approximately (T-10 min, T] and is legitimately
known at forecast origin T.
"""

from __future__ import annotations

import os
import re
from glob import glob

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Families that carry power, wind, availability, flags, or alarms.
#
# The remaining archive families (Temp, Press, DigiIn, DigiOut, Count,
# Intern, etc.) are substantially larger and are not required by the core
# wind-ramp/attribution pipeline.
# ---------------------------------------------------------------------------
CORE_FAMILIES = (
    "tblGrid",
    "tblGridScientific",
    "tblSCTurGrid",
    "tblSCTurbine",
    "tblSCTurFlag",
    "tblAlarmLog",
)


# ---------------------------------------------------------------------------
# Expected monthly filename pattern.
#
# Example:
#     tblSCTurbine_2017_07.csv
# ---------------------------------------------------------------------------
FILE_RE = re.compile(
    r"(?P<family>tbl\w+?)_(?P<year>\d{4})_(?P<month>\d{2})\.csv$"
)


# ---------------------------------------------------------------------------
# Timestamp parsing
# ---------------------------------------------------------------------------
def _to_datetime(s: pd.Series) -> pd.Series:
    """
    Parse a SCADA timestamp column tolerantly.

    Hill of Towie writes most timestamps as:

        2017-07-01 00:00:00

    but some midnight values may appear as the bare date:

        2017-07-01

    pandas can infer one format from the first value and then fail when it
    encounters a differently formatted value. Therefore ISO8601 parsing is
    attempted first, followed by mixed-format parsing.
    """

    if pd.api.types.is_datetime64_any_dtype(s):
        return s

    try:
        return pd.to_datetime(
            s,
            format="ISO8601",
        )
    except (ValueError, TypeError):
        return pd.to_datetime(
            s,
            format="mixed",
        )


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------
def list_files(
    root: str,
    family: str,
    years=None,
) -> list[str]:
    """
    Return sorted monthly CSV files for a SCADA family.

    Parameters
    ----------
    root:
        Hill of Towie SCADA root directory.

    family:
        Family name, e.g. "tblSCTurbine".

    years:
        Optional iterable of integer years. If supplied, only files belonging
        to those years are returned.
    """

    out: list[str] = []

    year_set = set(years) if years is not None else None

    pattern = os.path.join(
        root,
        "*",
        f"{family}_*.csv",
    )

    for p in sorted(glob(pattern)):

        m = FILE_RE.search(
            os.path.basename(p)
        )

        if not m:
            continue

        if year_set is not None:
            year = int(m.group("year"))

            if year not in year_set:
                continue

        out.append(p)

    return out


# ---------------------------------------------------------------------------
# Counter detection
# ---------------------------------------------------------------------------
def drop_counters(
    df: pd.DataFrame,
    time_col: str,
    min_monotone: float = 0.999,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Remove cumulative registers identified by near-monotone non-decrease.

    A cumulative counter generally has first differences that are
    non-negative for essentially all valid observations.

    Parameters
    ----------
    df:
        Input dataframe.

    time_col:
        Timestamp column that must not be treated as a numeric channel.

    min_monotone:
        Minimum fraction of non-negative first differences required to classify
        a numeric column as a counter.

    Returns
    -------
    cleaned_df:
        Dataframe with detected counters removed.

    counters:
        Names of removed columns.
    """

    counters: list[str] = []

    for c in df.columns:

        if c == time_col:
            continue

        if not pd.api.types.is_numeric_dtype(df[c]):
            continue

        d = df[c].diff().dropna()

        # Constant columns are not automatically counters.
        if d.empty or (d == 0).all():
            continue

        frac_nonnegative = float(
            (d >= 0).mean()
        )

        if frac_nonnegative >= min_monotone:
            counters.append(c)

    return (
        df.drop(columns=counters),
        counters,
    )


# ---------------------------------------------------------------------------
# Family loader
# ---------------------------------------------------------------------------
def load_family(
    root: str,
    family: str,
    years=None,
    usecols=None,
    time_col: str = "TimeStamp",
    assert_overlap: bool = True,
):
    """
    Concatenate a family's monthly files and remove monthly boundary overlap.

    The archive schema varies across months. A requested channel can therefore
    be present in one file and absent in another.

    The loader deliberately performs a HEADER CHECK FOR EVERY FILE before
    reading its data.

    For every file:

        header = pd.read_csv(p, nrows=0)

        available = set(header.columns)

        read_cols = [
            c for c in usecols
            if c in available
        ]

        x = pd.read_csv(
            p,
            usecols=read_cols
        )

    Requested columns absent from that file are subsequently created as NaN.

    This is intentionally different from silently dropping them.

    Parameters
    ----------
    root:
        SCADA archive root.

    family:
        Family to load.

    years:
        Optional iterable of years.

    usecols:
        Optional requested columns. If None, all columns are loaded.

    time_col:
        Timestamp column.

    assert_overlap:
        If True, report an overlap warning when the observed number of
        boundary timestamps is inconsistent with the expected monthly pattern.

    Returns
    -------
    df:
        Concatenated dataframe.

    report:
        Loading/alignment diagnostics.
    """

    files = list_files(
        root,
        family,
        years,
    )

    if not files:
        raise FileNotFoundError(
            f"no files for {family} under {root}"
        )

    # -----------------------------------------------------------------------
    # Normalise requested columns.
    #
    # dict.fromkeys() removes accidental duplicate requests while preserving
    # the original order.
    # -----------------------------------------------------------------------
    if usecols is not None:

        usecols = list(
            dict.fromkeys(usecols)
        )

        # The timestamp is structurally mandatory because it is required for
        # monthly overlap detection and chronological alignment.
        if time_col not in usecols:
            usecols.insert(
                0,
                time_col,
            )

    # -----------------------------------------------------------------------
    # Diagnostics for intermittent schema variation.
    # -----------------------------------------------------------------------
    missing_by_col: dict[str, int] = {}

    missing_files_by_col: dict[str, list[str]] = {}

    parts: list[pd.DataFrame] = []

    n_boundary = 0

    # -----------------------------------------------------------------------
    # Read each monthly file independently.
    # -----------------------------------------------------------------------
    for p in files:

        basename = os.path.basename(p)

        m = FILE_RE.search(
            basename
        )

        if not m:
            raise ValueError(
                f"Could not parse year/month from filename: {p}"
            )

        y = int(
            m.group("year")
        )

        mo = int(
            m.group("month")
        )

        # ===================================================================
        # PER-FILE HEADER CHECK
        # ===================================================================
        #
        # This is the critical correction.
        #
        # We MUST inspect the header of THIS monthly file rather than assume
        # that the first file's schema applies to every month.
        # ===================================================================
        header = pd.read_csv(
            p,
            nrows=0,
        )

        available = set(
            header.columns
        )

        # -------------------------------------------------------------------
        # Requested-column mode
        # -------------------------------------------------------------------
        if usecols is not None:

            # ---------------------------------------------------------------
            # Timestamp is mandatory.
            #
            # Unlike an optional measurement channel, a file without a
            # timestamp cannot be safely aligned or overlap-filtered.
            # ---------------------------------------------------------------
            if time_col not in available:

                raise ValueError(
                    f"{family}: required timestamp column "
                    f"{time_col!r} is missing from file "
                    f"{basename}. "
                    f"Available columns: "
                    f"{sorted(available)}"
                )

            # ---------------------------------------------------------------
            # Only request columns that exist in THIS file.
            #
            # Preserve the exact caller-specified order.
            # ---------------------------------------------------------------
            read_cols = [
                c
                for c in usecols
                if c in available
            ]

            # ---------------------------------------------------------------
            # Read only columns actually available in this file.
            # ---------------------------------------------------------------
            x = pd.read_csv(
                p,
                usecols=read_cols,
            )

            # ---------------------------------------------------------------
            # Explicitly represent missing requested columns as NaN.
            #
            # Missing SCADA channel:
            #       NaN
            #
            # Measured zero:
            #       0.0
            #
            # These are NOT interchangeable.
            # ---------------------------------------------------------------
            for c in usecols:

                if c not in available:

                    x[c] = np.nan

                    missing_by_col[c] = (
                        missing_by_col.get(c, 0) + 1
                    )

                    missing_files_by_col.setdefault(
                        c,
                        [],
                    ).append(
                        basename
                    )

            # ---------------------------------------------------------------
            # Restore exact requested column ordering.
            # ---------------------------------------------------------------
            x = x[usecols]

        # -------------------------------------------------------------------
        # Full-table mode
        # -------------------------------------------------------------------
        else:

            x = pd.read_csv(p)

            if time_col not in x.columns:

                raise ValueError(
                    f"{family}: required timestamp column "
                    f"{time_col!r} is missing from file "
                    f"{basename}. "
                    f"Available columns: "
                    f"{sorted(x.columns)}"
                )

        # -------------------------------------------------------------------
        # Parse timestamps.
        # -------------------------------------------------------------------
        t = _to_datetime(
            x[time_col]
        )

        # -------------------------------------------------------------------
        # Keep only rows belonging to the month represented by the filename.
        #
        # The archive contains a boundary overlap: a file may contain one
        # timestamp belonging to the following month.
        # -------------------------------------------------------------------
        own = (
            (t.dt.year == y)
            &
            (t.dt.month == mo)
        )

        # -------------------------------------------------------------------
        # Count DISTINCT timestamps outside the owning month.
        #
        # This matters because turbine tables are long-format.
        #
        # One boundary timestamp can legitimately have 21 rows, one for each
        # turbine. We therefore count timestamps rather than rows.
        # -------------------------------------------------------------------
        n_boundary += int(
            t[~own].nunique()
        )

        # -------------------------------------------------------------------
        # Keep only this file's own monthly records.
        # -------------------------------------------------------------------
        parts.append(
            x.loc[
                own.to_numpy()
            ].copy()
        )

    # -----------------------------------------------------------------------
    # Concatenate monthly data.
    # -----------------------------------------------------------------------
    df = pd.concat(
        parts,
        ignore_index=True,
    )

    # -----------------------------------------------------------------------
    # Re-normalise timestamp dtype after concatenation.
    # -----------------------------------------------------------------------
    df[time_col] = _to_datetime(
        df[time_col]
    )

    # -----------------------------------------------------------------------
    # Stable chronological ordering.
    # -----------------------------------------------------------------------
    df = (
        df
        .sort_values(
            time_col,
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )

    # -----------------------------------------------------------------------
    # Loading report.
    # -----------------------------------------------------------------------
    report = {
        "family": family,
        "n_files": len(files),
        "n_boundary_timestamps_dropped": int(
            n_boundary
        ),
        "n_rows": int(
            len(df)
        ),
        "span": [
            str(df[time_col].min()),
            str(df[time_col].max()),
        ],
    }

    # -----------------------------------------------------------------------
    # A column absent from EVERY file is a request error, not schema variation.
    #
    # Schema variation means a channel exists for part of the record. A channel
    # that appears in none of the files is almost always a typo, and letting it
    # through as an all-NaN column is the worst outcome: downstream code reads
    # NaN as "not measured here" rather than "you asked for something that does
    # not exist", so the mistake propagates silently into the results.
    # -----------------------------------------------------------------------
    if usecols is not None:

        never_present = [
            c
            for c, n in missing_by_col.items()
            if n == len(files) and c != time_col
        ]

        if never_present:

            import difflib

            seen: set[str] = set()

            for p in files[:50]:
                seen |= set(
                    pd.read_csv(p, nrows=0).columns
                )

            hints = {
                c: difflib.get_close_matches(
                    c, sorted(seen), n=3, cutoff=0.5
                )
                for c in never_present
            }

            raise ValueError(
                f"{family}: requested columns not present in any file: "
                f"{never_present}. Closest matches: {hints}"
            )

    # -----------------------------------------------------------------------
    # Report schema variation.
    # -----------------------------------------------------------------------
    if missing_by_col:

        report[
            "columns_missing_in_some_files"
        ] = {
            c: f"{n}/{len(files)} files"
            for c, n in sorted(
                missing_by_col.items()
            )
        }

        report[
            "missing_files_by_column"
        ] = {
            c: missing_list
            for c, missing_list in sorted(
                missing_files_by_col.items()
            )
        }

    # -----------------------------------------------------------------------
    # Boundary-overlap diagnostic.
    #
    # For N monthly files, N-1 distinct boundary timestamps is the normal
    # expectation. N is retained as an allowable value for archive variants
    # where the final file also contains a trailing overlap.
    # -----------------------------------------------------------------------
    if (
        assert_overlap
        and len(files) > 1
    ):

        expected = {
            len(files) - 1,
            len(files),
        }

        if n_boundary not in expected:

            report[
                "overlap_warning"
            ] = (
                f"expected "
                f"{sorted(expected)} "
                f"boundary timestamps, "
                f"found "
                f"{n_boundary}"
            )

    return (
        df,
        report,
    )


# ---------------------------------------------------------------------------
# Long-format station pivot
# ---------------------------------------------------------------------------
def pivot_stations(
    df: pd.DataFrame,
    value_cols,
    time_col: str = "TimeStamp",
    station_col: str = "StationId",
):
    """
    Convert long-format (timestamp, station) data into wide format.

    Input:
        TimeStamp | StationId | variable

    Output:
        TimeStamp | variable__st2304510 | variable__st2304511 | ...

    This is necessary before the QC layer performs timestamp-level duplicate
    checks because repeated timestamps are legitimate in the original
    long-format turbine tables.
    """

    if station_col not in df.columns:

        raise ValueError(
            f"{station_col!r} not present; "
            f"is this a farm-level table?"
        )

    value_cols = list(
        value_cols
    )

    # -----------------------------------------------------------------------
    # Check requested channels before pivoting.
    # -----------------------------------------------------------------------
    missing = [
        c
        for c in value_cols
        if c not in df.columns
    ]

    if missing:

        import difflib

        numeric = [
            c
            for c in df.columns
            if c not in (
                time_col,
                station_col,
            )
            and pd.api.types.is_numeric_dtype(
                df[c]
            )
        ]

        hints = {
            m: difflib.get_close_matches(
                m,
                numeric,
                n=3,
                cutoff=0.5,
            )
            for m in missing
        }

        raise KeyError(
            f"columns not in this table: {missing}. "
            f"Closest available: {hints}. "
            f"This table has {len(numeric)} numeric columns; "
            f"wind speed channels are in tblSCTurbine, "
            f"not tblSCTurGrid."
        )

    # -----------------------------------------------------------------------
    # Identify stations.
    # -----------------------------------------------------------------------
    stations = sorted(
        df[station_col]
        .dropna()
        .unique()
    )

    # -----------------------------------------------------------------------
    # Pivot long -> wide.
    #
    # "first" is appropriate because the upstream monthly loader has already
    # handled boundary overlap and the normal SCADA structure has one record
    # per timestamp/station/channel.
    # -----------------------------------------------------------------------
    wide = df.pivot_table(
        index=time_col,
        columns=station_col,
        values=value_cols,
        aggfunc="first",
    )

    # -----------------------------------------------------------------------
    # Flatten MultiIndex columns.
    # -----------------------------------------------------------------------
    wide.columns = [
        f"{var}__st{int(st)}"
        for var, st in wide.columns
    ]

    wide = (
        wide
        .sort_index()
        .reset_index()
    )

    report = {
        "n_stations": len(stations),
        "stations": [
            int(s)
            for s in stations
        ],
        "n_timestamps": int(
            len(wide)
        ),
        "n_columns": int(
            wide.shape[1] - 1
        ),
    }

    return (
        wide,
        report,
    )


# ---------------------------------------------------------------------------
# Farm-level series selection
# ---------------------------------------------------------------------------
def farm_series(
    df: pd.DataFrame,
    station: int | None = None,
    time_col: str = "TimeStamp",
    station_col: str = "Station",
):
    """
    Select the farm-level meter from tblGrid.

    Hill of Towie farm meter:
        Station 91

    This is distinct from the turbine StationId range
        2304510–2304530.

    If station=None, the dataframe must contain exactly one station.
    """

    # -----------------------------------------------------------------------
    # Some farm-level tables do not have a station column.
    # -----------------------------------------------------------------------
    if station_col not in df.columns:

        return (
            df,
            {
                "station_filter":
                "none (no station column)"
            },
        )

    present = sorted(
        df[station_col]
        .dropna()
        .unique()
    )

    # -----------------------------------------------------------------------
    # If no station was specified, require exactly one station.
    # -----------------------------------------------------------------------
    if station is None:

        if len(present) != 1:

            raise ValueError(
                f"expected one station, "
                f"found {present}"
            )

        station = int(
            present[0]
        )

    # -----------------------------------------------------------------------
    # Select requested farm meter.
    # -----------------------------------------------------------------------
    out = (
        df[
            df[station_col] == station
        ]
        .drop(
            columns=[station_col]
        )
        .reset_index(
            drop=True
        )
    )

    report = {
        "station": int(
            station
        ),
        "stations_present": [
            int(s)
            for s in present
        ],
    }

    return (
        out,
        report,
    )


# ---------------------------------------------------------------------------
# Column listing
# ---------------------------------------------------------------------------
def list_columns(
    root: str,
    family: str,
    years=None,
) -> list[str]:
    """
    Return column names from the first file of a family.

    NOTE:
        This function is intended for quick schema inspection only.

        Because the Hill archive has monthly schema variation, this function
        should NOT be used as evidence that a column exists throughout the
        entire archive.

        For robust loading use load_family(), which checks every file.
    """

    files = list_files(
        root,
        family,
        years,
    )

    if not files:

        raise FileNotFoundError(
            f"no files for {family} under {root}"
        )

    return list(
        pd.read_csv(
            files[0],
            nrows=0,
        ).columns
    )


# ---------------------------------------------------------------------------
# Family joining
# ---------------------------------------------------------------------------
def join_families(
    root: str,
    spec: dict[str, list[str]],
    years=None,
    time_col: str = "TimeStamp",
    station_col: str = "StationId",
):
    """
    Outer-join several per-turbine families on (timestamp, station).

    Parameters
    ----------
    root:
        SCADA archive root.

    spec:
        Mapping from family name to requested value columns.

        Example:

            {
                "tblSCTurGrid": [
                    "wtc_ActPower_mean"
                ],

                "tblSCTurbine": [
                    "wtc_AcWindSp_mean",
                    "wtc_GenRpm_mean"
                ],

                "tblSCTurTemp": [
                    "wtc_AmbieTmp_mean"
                ]
            }

    years:
        Optional iterable of years.

    time_col:
        Timestamp key.

    station_col:
        Turbine station key.

    Returns
    -------
    merged:
        Outer-joined long-format dataframe.

    report:
        Alignment and completeness diagnostics.

    Notes
    -----
    Joining in LONG form before pivoting is deliberate.

    The key is only:

        (TimeStamp, StationId)

    rather than 21 station-specific columns per variable.

    An OUTER JOIN is also deliberate. An inner join would silently discard
    observations present in one family but absent in another.

    That asymmetry matters for maintenance/outage analysis because a turbine
    can continue reporting electrical channels while mechanical channels are
    unavailable.
    """

    merged = None

    reports: dict[str, dict] = {}

    key_counts: dict[str, int] = {}

    # -----------------------------------------------------------------------
    # Load each requested family.
    # -----------------------------------------------------------------------
    for family, cols in spec.items():

        requested = [
            time_col,
            station_col,
        ] + list(cols)

        df, rep = load_family(
            root=root,
            family=family,
            years=years,
            usecols=requested,
            time_col=time_col,
        )

        # -------------------------------------------------------------------
        # Check duplicate (timestamp, station) keys.
        #
        # Legitimate repeated timestamps in the original long-format file
        # should have already been retained because different stations have
        # different keys. Duplicate keys at this point indicate a genuine
        # structural duplication.
        # -------------------------------------------------------------------
        dup = int(
            df.duplicated(
                [
                    time_col,
                    station_col,
                ]
            ).sum()
        )

        if dup:

            rep[
                "duplicate_keys_dropped"
            ] = dup

            df = df.drop_duplicates(
                [
                    time_col,
                    station_col,
                ],
                keep="first",
            )

        reports[family] = rep

        key_counts[family] = int(
            len(df)
        )

        # -------------------------------------------------------------------
        # First family becomes the initial merged dataframe.
        # -------------------------------------------------------------------
        if merged is None:

            merged = df

            continue

        # -------------------------------------------------------------------
        # Prevent accidental measurement-column collisions.
        # -------------------------------------------------------------------
        clash = (
            set(merged.columns)
            & set(df.columns)
        ) - {
            time_col,
            station_col,
        }

        if clash:

            raise ValueError(
                f"column name collision between families: "
                f"{sorted(clash)}. "
                f"Rename or request different channels."
            )

        # -------------------------------------------------------------------
        # Outer join preserves all timestamp/station keys.
        # -------------------------------------------------------------------
        merged = merged.merge(
            df,
            on=[
                time_col,
                station_col,
            ],
            how="outer",
        )

    # -----------------------------------------------------------------------
    # Defensive check.
    # -----------------------------------------------------------------------
    if merged is None:

        raise ValueError(
            "No families were supplied in spec."
        )

    # -----------------------------------------------------------------------
    # Stable sorting.
    # -----------------------------------------------------------------------
    merged = (
        merged
        .sort_values(
            [
                time_col,
                station_col,
            ],
            kind="stable",
        )
        .reset_index(
            drop=True
        )
    )

    # -----------------------------------------------------------------------
    # Final alignment report.
    # -----------------------------------------------------------------------
    report = {
        "families": reports,

        "rows_per_family": key_counts,

        "rows_after_join": int(
            len(merged)
        ),

        "n_stations": int(
            merged[station_col]
            .nunique()
        ),

        "n_timestamps": int(
            merged[time_col]
            .nunique()
        ),

        "column_completeness": {
            c: round(
                float(
                    merged[c]
                    .notna()
                    .mean()
                ),
                4,
            )
            for c in merged.columns
            if c not in (
                time_col,
                station_col,
            )
        },
    }

    # -----------------------------------------------------------------------
    # Surface expansion caused by the outer join.
    #
    # If the merged dataframe is larger than the largest family input, some
    # timestamp/station keys existed in one family but not another.
    # -----------------------------------------------------------------------
    report[
        "join_expanded_rows"
    ] = int(
        len(merged)
        - max(
            key_counts.values()
        )
    )

    return (
        merged,
        report,
    )