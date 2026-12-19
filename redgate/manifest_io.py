"""One way to read a manifest and to recognize raw identifiers, shared by every tool.

Letting pandas guess column types is unsafe here: a column holding only phone numbers becomes integers,
loses its leading zeros and escapes every text check.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RAW_PATTERNS = {
    "vin": re.compile(r"[A-HJ-NPR-Z0-9]{17}"),
    "phone": re.compile(r"(0|\+?84)\d{9}"),  # Vietnamese format; adapt it for other countries
}
SEPARATORS = re.compile(r"[\s.()\-]+")
# every other known column is text
NUMERIC_COLUMNS = {"trip_offset_s", "trip_duration_s", "lat", "lon", "blurred", "anonymization_version",
                   "size_bytes"}


def normalize(value: str) -> str:
    """Canonical form, so lowercase, spaces or separators cannot hide an identifier."""
    return SEPARATORS.sub("", value).upper()


def raw_kind(value: object) -> str | None:
    """'vin' or 'phone' if the value looks like a raw identifier, else None."""
    if not isinstance(value, str):
        return None
    v = normalize(value)
    return next((kind for kind, p in RAW_PATTERNS.items() if p.fullmatch(v)), None)


def read_manifest(path: Path) -> pd.DataFrame:
    """Read as text, then convert only the columns that are safe to treat as numbers."""
    from redgate.schemas.manifest_schema import manifest_schema

    header = pd.read_csv(path, nrows=0).columns
    df = pd.read_csv(path, dtype={c: str for c in header if c not in NUMERIC_COLUMNS})
    for col in df.columns.difference([*manifest_schema.columns, *NUMERIC_COLUMNS]):
        if not df[col].map(raw_kind).notna().any():
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass  # genuine text
    return df
