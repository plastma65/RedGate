"""One way to read a manifest and to recognize raw identifiers, shared by every tool.

Letting pandas guess column types is unsafe here: a column holding only phone numbers becomes integers,
loses its leading zeros and escapes every text check.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from redgate.config import COLUMNS, DEFAULT, Config, ConfigError, load_config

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


def read_manifest(path: Path, config: Config = DEFAULT, need: Sequence[str] = ()) -> pd.DataFrame:
    """Read as text, then convert only the columns that are safe to treat as numbers. Columns get their
    RedGate names. `need` lists the columns the caller cannot work without."""
    header = list(pd.read_csv(path, nrows=0).columns)
    names = config.names(header)
    df = pd.read_csv(path, dtype={h: str for h in header if names[h] not in NUMERIC_COLUMNS}).rename(columns=names)
    absent = [c for c in need if c not in df]
    if absent:
        raise ConfigError(f"the manifest lacks the columns {', '.join(absent)}. If they have other names in your "
                          "file, list them in a configuration file (see redgate.example.toml) and pass --config")
    text = [c for c in need if c in NUMERIC_COLUMNS and not pd.api.types.is_numeric_dtype(df[c])]
    if text:
        raise ConfigError(f"these columns must hold numbers: {', '.join(text)}")
    for col in df.columns.difference(COLUMNS):
        if not df[col].map(raw_kind).notna().any():
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass  # genuine text
    return df


def open_manifest(args: argparse.Namespace, need: Sequence[str] = ()) -> tuple[pd.DataFrame, Config]:
    """For command lines: load --config and the manifest, or exit with a readable message."""
    try:
        config = load_config(args.config)
        df = read_manifest(args.manifest, config, need)
    except (ValueError, OSError) as e:
        sys.exit(str(e))
    if config.describe():
        print(config.describe())
    return df, config
