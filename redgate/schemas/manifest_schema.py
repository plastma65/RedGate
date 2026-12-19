"""Pandera rules for the manifest. Each check is named after a vulnerability in gen_manifest.VULNS,
so results can be compared with the ground truth.

These rules are handwritten; agent/rulegen.py generates more from attack results.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

ALLOWED_REGIONS = ["ap-southeast-1-vn", "vn-hanoi-1"]
INTERNAL_BUCKET = "s3://av-ingest-internal/"
MIN_ANON_VERSION = 3
GPS_DECIMALS = 3
TRIP_EDGE_CUT_S = 120
KNOWN_SCHEMA_VERSIONS = ["1.1.0", "1.2.0"]
TOKEN_RE = r"^tok_[0-9a-f]{16}$"
VIN_RE = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")


def _max_decimals(s: pd.Series) -> pd.Series:
    """True if the number of decimals is <= GPS_DECIMALS."""
    return (s.round(GPS_DECIMALS) - s).abs() < 1e-9


def _checksum_ok(df: pd.DataFrame) -> pd.Series:
    expect = df.apply(
        lambda r: hashlib.sha256(
            f"{r['clip_id']}|{r['size_bytes']}|{r['storage_uri']}".encode()
        ).hexdigest()[:32],
        axis=1,
    )
    return expect == df["checksum"]


def _retention_ok(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce").dt.date
    return d.notna() & (d > date.today())


def _trip_edge_ok(df: pd.DataFrame) -> pd.Series:
    return (df["trip_offset_s"] >= TRIP_EDGE_CUT_S) & (
        df["trip_offset_s"] <= df["trip_duration_s"] - TRIP_EDGE_CUT_S
    )


def rule(name: str, fn) -> Check:
    """Element-wise check named after the vulnerability (built-in checks ignore name)."""
    return Check(fn, element_wise=True, name=name, ignore_na=True)


manifest_schema = DataFrameSchema(
    columns={
        "clip_id": Column(str, unique=True),
        "trip_id": Column(str),
        "vehicle_token": Column(str, rule("raw_vin", lambda v: bool(re.match(TOKEN_RE, v)))),
        "driver_token": Column(str, rule("raw_driver_id", lambda v: bool(re.match(TOKEN_RE, v)))),
        "model": Column(str),
        "sensor": Column(str),
        "captured_at": Column(str),
        "trip_offset_s": Column(int),
        "trip_duration_s": Column(int),
        "lat": Column(float, Check(_max_decimals, name="gps_high_precision")),
        "lon": Column(float, Check(_max_decimals, name="gps_high_precision")),
        "blurred": Column(bool, rule("not_blurred", lambda v: v is True or v == True)),
        "anonymization_version": Column(int, rule("old_anon_version", lambda v: v >= MIN_ANON_VERSION)),
        "consent_id": Column(str, rule("missing_consent", lambda v: v.startswith("cst_")), nullable=True),
        "purpose": Column(str, Check.isin(["adas_training", "perception_eval"])),
        "retention_until": Column(str, Check(_retention_ok, name="bad_retention"), nullable=True),
        "storage_uri": Column(str, rule("public_bucket", lambda v: v.startswith(INTERNAL_BUCKET))),
        "storage_region": Column(str, rule("region_not_allowed", lambda v: v in ALLOWED_REGIONS)),
        "schema_version": Column(str, rule("unknown_schema_version", lambda v: v in KNOWN_SCHEMA_VERSIONS)),
        "size_bytes": Column(int, Check.gt(0)),
        "checksum": Column(str),
    },
    checks=[
        Check(_checksum_ok, name="checksum_mismatch"),
        Check(_trip_edge_ok, name="trip_edge_not_trimmed"),
    ],
    coerce=True,
    strict=True,
)
