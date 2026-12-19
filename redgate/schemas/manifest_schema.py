"""Pandera rules for the manifest. Each check is named after a vulnerability in gen_manifest.VULNS,
so results can be compared with the ground truth.

These rules are handwritten; agent/rulegen.py generates more from attack results.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date

import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

from redgate.config import DEFAULT, Config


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


def _element(name: str, fn) -> Check:
    """Element-wise check named after the vulnerability (built-in checks ignore name)."""
    return Check(fn, element_wise=True, name=name, ignore_na=True)


def build_manifest_schema(config: Config = DEFAULT) -> DataFrameSchema:
    """Schema for the given policy, without the columns declared missing and the rules turned off."""
    p, off = config.policy, set(config.unchecked_rules())
    token = re.compile(p.token_pattern)

    def max_decimals(s: pd.Series) -> pd.Series:
        return (s.round(p.gps_decimals) - s).abs() < 1e-9

    def trip_edge_ok(df: pd.DataFrame) -> pd.Series:
        return (df["trip_offset_s"] >= p.trip_edge_cut_s) & (
            df["trip_offset_s"] <= df["trip_duration_s"] - p.trip_edge_cut_s)

    def rule(check: Check) -> list[Check]:
        return [] if check.name in off else [check]

    columns = {
        "clip_id": Column(str, unique=True),
        "trip_id": Column(str),
        "vehicle_token": Column(str, rule(_element("raw_vin", lambda v: bool(token.fullmatch(v))))),
        "driver_token": Column(str, rule(_element("raw_driver_id", lambda v: bool(token.fullmatch(v))))),
        "model": Column(str),
        "sensor": Column(str),
        "captured_at": Column(str),
        "trip_offset_s": Column(int),
        "trip_duration_s": Column(int),
        "lat": Column(float, rule(Check(max_decimals, name="gps_high_precision"))),
        "lon": Column(float, rule(Check(max_decimals, name="gps_high_precision"))),
        "blurred": Column(bool, rule(_element("not_blurred", bool))),
        "anonymization_version": Column(int, rule(_element(
            "old_anon_version", lambda v: v >= p.min_anonymization_version))),
        "consent_id": Column(str, rule(_element("missing_consent", lambda v: v.startswith(p.consent_prefix))),
                             nullable=True),
        "purpose": Column(str, Check.isin(list(p.purposes))),
        "retention_until": Column(str, rule(Check(_retention_ok, name="bad_retention")), nullable=True),
        "storage_uri": Column(str, rule(_element("public_bucket", lambda v: v.startswith(p.storage_prefix)))),
        "storage_region": Column(str, rule(_element("region_not_allowed", lambda v: v in p.allowed_regions))),
        "schema_version": Column(str, rule(_element("unknown_schema_version", lambda v: v in p.schema_versions))),
        "size_bytes": Column(int, Check.gt(0)),
        "checksum": Column(str),
    }
    return DataFrameSchema(
        columns={k: v for k, v in columns.items() if k not in config.missing},
        checks=rule(Check(_checksum_ok, name="checksum_mismatch"))
        + rule(Check(trip_edge_ok, name="trip_edge_not_trimmed")),
        coerce=True,
        strict=True,
    )
