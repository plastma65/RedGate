"""Optional TOML file that adapts RedGate to another manifest: column names, absent columns and policy.

Without a file, RedGate expects the sample manifest. See redgate.example.toml for a commented example.
Everything that relaxes a check must be written down explicitly, and the tools print what was not checked.
"""
from __future__ import annotations

import argparse
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

COLUMNS = ["clip_id", "trip_id", "vehicle_token", "driver_token", "model", "sensor", "captured_at",
           "trip_offset_s", "trip_duration_s", "lat", "lon", "blurred", "anonymization_version", "consent_id",
           "purpose", "retention_until", "storage_uri", "storage_region", "schema_version", "size_bytes", "checksum"]
# a safe release is impossible without these
ESSENTIAL = {"clip_id", "trip_id", "vehicle_token", "lat", "lon"}
# rule -> columns it reads; the rule cannot run if one of them is declared missing
RULE_COLUMNS = {
    "raw_vin": ["vehicle_token"], "raw_driver_id": ["driver_token"], "gps_high_precision": ["lat", "lon"],
    "trip_edge_not_trimmed": ["trip_offset_s", "trip_duration_s"], "not_blurred": ["blurred"],
    "old_anon_version": ["anonymization_version"], "missing_consent": ["consent_id"],
    "bad_retention": ["retention_until"], "public_bucket": ["storage_uri"],
    "region_not_allowed": ["storage_region"], "unknown_schema_version": ["schema_version"],
    "checksum_mismatch": ["clip_id", "size_bytes", "storage_uri", "checksum"],
}
UNMAPPED = "source:"  # prefix of a file column whose name clashes with a mapped RedGate column


class ConfigError(ValueError):
    """The configuration file is invalid or does not fit the manifest."""


@dataclass(frozen=True)
class Policy:
    token_pattern: str = r"tok_[0-9a-f]{16}"
    gps_decimals: int = 3
    trip_edge_cut_s: int = 120
    min_anonymization_version: int = 3
    consent_prefix: str = "cst_"
    purposes: tuple[str, ...] = ("adas_training", "perception_eval")
    storage_prefix: str = "s3://av-ingest-internal/"
    allowed_regions: tuple[str, ...] = ("ap-southeast-1-vn", "vn-hanoi-1")
    schema_versions: tuple[str, ...] = ("1.1.0", "1.2.0")


INT_LIMITS = {"gps_decimals": (0, 5), "trip_edge_cut_s": (1, 3600), "min_anonymization_version": (0, 10 ** 6)}


@dataclass(frozen=True)
class Config:
    columns: dict[str, str] = field(default_factory=dict)  # RedGate name -> name in the file
    missing: frozenset[str] = frozenset()
    extra: frozenset[str] = frozenset()
    skip_rules: frozenset[str] = frozenset()
    policy: Policy = Policy()

    def unchecked_rules(self) -> list[str]:
        return [r for r, cols in RULE_COLUMNS.items() if r in self.skip_rules or self.missing & set(cols)]

    def is_extra(self, column: str) -> bool:
        return column not in COLUMNS and column.removeprefix(UNMAPPED) in self.extra

    def names(self, header: list[str]) -> dict[str, str]:
        """File column -> name used inside RedGate."""
        absent = sorted(s for s in self.columns.values() if s not in header)
        if absent:
            raise ConfigError(f"[columns] names columns that the file does not have: {', '.join(absent)}")
        back = {source: name for name, source in self.columns.items()}
        out = {h: back.get(h) or (UNMAPPED + h if h in self.columns else h) for h in header}
        wrong = sorted(self.missing & set(out.values()))
        if wrong:
            raise ConfigError(f"declared missing but present in the file: {', '.join(wrong)}")
        return out

    def describe(self) -> str:
        rules = self.unchecked_rules()
        return f"NOT checked because of the configuration: {', '.join(rules)}" if rules else ""


DEFAULT = Config()


def _names(table: dict, key: str, allowed: set[str] | None = None) -> frozenset[str]:
    v = table.get(key, [])
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ConfigError(f"{key} must be a list of names")
    if allowed is not None and set(v) - allowed:
        raise ConfigError(f"names not allowed in {key}: {sorted(set(v) - allowed)}; allowed: {sorted(allowed)}")
    return frozenset(v)


def _policy(table: dict) -> Policy:
    defaults = {f.name: f.default for f in fields(Policy)}
    if set(table) - set(defaults):
        raise ConfigError(f"unknown [policy] settings {sorted(set(table) - set(defaults))}; "
                          f"allowed: {sorted(defaults)}")
    out = {}
    for key, v in table.items():
        if key in INT_LIMITS:
            lo, hi = INT_LIMITS[key]
            if type(v) is not int or not lo <= v <= hi:
                raise ConfigError(f"policy.{key} must be an integer from {lo} to {hi}")
        elif isinstance(defaults[key], tuple):
            if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v):
                raise ConfigError(f"policy.{key} must be a non-empty list of text values")
            v = tuple(v)
        elif not isinstance(v, str) or not v:
            raise ConfigError(f"policy.{key} must be non-empty text")
        out[key] = v
    try:
        re.compile(out.get("token_pattern", ""))
    except re.error as e:
        raise ConfigError(f"policy.token_pattern is not a valid regular expression: {e}") from e
    return Policy(**out)


def load_config(path: Path | None) -> Config:
    if path is None:
        return DEFAULT
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))  # Windows editors may add a BOM
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror}") from e
    except ValueError as e:  # invalid TOML or not UTF-8
        raise ConfigError(f"{path}: {e}") from e
    sections = {"columns", "manifest", "policy"}
    if set(data) - sections or not all(isinstance(t, dict) for t in data.values()):
        raise ConfigError(f"{path}: only the sections {sorted(sections)} are allowed")
    columns, manifest = data.get("columns", {}), data.get("manifest", {})
    if set(columns) - set(COLUMNS):
        raise ConfigError(f"unknown RedGate columns in [columns]: {sorted(set(columns) - set(COLUMNS))}. "
                          'Write redgate_name = "your_name"')
    if not all(isinstance(v, str) and v for v in columns.values()):
        raise ConfigError("every entry of [columns] must be a column name")
    if len(set(columns.values())) < len(columns):
        raise ConfigError("[columns] uses the same file column twice")
    if set(manifest) - {"missing_columns", "extra_columns", "skip_rules"}:
        raise ConfigError("[manifest] allows only missing_columns, extra_columns and skip_rules")
    missing = _names(manifest, "missing_columns", set(COLUMNS) - ESSENTIAL)
    if missing & set(columns):
        raise ConfigError(f"both mapped and declared missing: {sorted(missing & set(columns))}")
    return Config(dict(columns), missing, _names(manifest, "extra_columns"),
                  _names(manifest, "skip_rules", set(RULE_COLUMNS)), _policy(data.get("policy", {})))


def add_config_argument(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", type=Path, help="TOML file with your column names and policy "
                                                "(see redgate.example.toml)")
