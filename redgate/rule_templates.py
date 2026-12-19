"""Thư viện template luật: agent chỉ được CHỌN template + điền tham số, không viết code.

Một luật (spec) là dict: {"name", "template", "params", ...}. build_schema() biến danh sách spec
thành Pandera DataFrameSchema. Tham số được kiểm tra chặt (cột phải tồn tại, số phải trong
khoảng an toàn) nên LLM trả bậy thì bị từ chối chứ không chạy thành luật.

level do template quyết định, không phải do agent:
  gate      chặn từng dòng trước khi vào kho (cách ly dòng vi phạm)
  advisory  lỗi thiết kế của cả bộ dữ liệu (vd. token không salt): phải sửa pipeline,
            bỏ vài dòng không giải quyết được, nên chỉ cảnh báo
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, DataFrameSchema

RAW_PATTERNS = {
    "vin": re.compile(r"^[A-HJ-NPR-Z0-9]{17}$"),
    "phone": re.compile(r"^(0|\+?84)\d{9}$"),
}


class RuleError(ValueError):
    """Spec không hợp lệ (template lạ, thiếu/thừa tham số, giá trị ngoài khoảng cho phép)."""


def _matches(s: pd.Series, pattern: re.Pattern) -> pd.Series:
    return s.map(lambda v: isinstance(v, str) and bool(pattern.match(v))).astype(bool)


def _is_raw(s: pd.Series) -> pd.Series:
    return _matches(s, RAW_PATTERNS["vin"]) | _matches(s, RAW_PATTERNS["phone"])


# Mỗi hàm trả về Series bool theo dòng: True = dòng đạt luật.

def _token_format(df: pd.DataFrame, p: dict) -> pd.Series:
    return _matches(df[p["column"]], re.compile(rf"^tok_[0-9a-f]{{{p['hex_len']}}}$"))


def _no_raw_identifier(df: pd.DataFrame, p: dict) -> pd.Series:
    return ~_matches(df[p["column"]], RAW_PATTERNS[p["kind"]])


def _trip_edge_trim(df: pd.DataFrame, p: dict) -> pd.Series:
    off, dur = df["trip_offset_s"], df["trip_duration_s"]
    return (off >= p["cut_s"]) & (off <= dur - p["cut_s"])


def _max_decimals(df: pd.DataFrame, p: dict) -> pd.Series:
    s = df[p["column"]]
    return (s.round(p["decimals"]) - s).abs() < 1e-9


def _token_not_plain_hash(df: pd.DataFrame, p: dict) -> pd.Series:
    """Token không được trùng hash không salt của giá trị thô nằm ngay trong cùng cột."""
    s = df[p["column"]]
    raw = s[_is_raw(s)].unique()
    bad = {"tok_" + hashlib.new(p["algo"], v.encode()).hexdigest()[:p["hex_len"]] for v in raw}
    return ~s.isin(bad)


def _max_trips_per_token(df: pd.DataFrame, p: dict) -> pd.Series:
    """Một token không được nối quá nhiều chuyến lại với nhau."""
    return df.groupby(p["column"])["trip_id"].transform("nunique") <= p["max_trips"]


# Kiểu tham số: ("column", "str"|"float") | ("int", min, max) | ("enum", [giá trị])
@dataclass(frozen=True)
class Template:
    fn: Callable[[pd.DataFrame, dict], pd.Series]
    level: str
    params: dict[str, tuple]
    description: str  # đưa cho LLM nên viết tiếng Anh
    needs: tuple[str, ...] = ()


TEMPLATES: dict[str, Template] = {
    "token_format": Template(
        _token_format, "gate", {"column": ("column", "str"), "hex_len": ("int", 16, 64)},
        "Allowlist: every value of `column` must be 'tok_' + `hex_len` lowercase hex characters. "
        "Blocks any raw identifier in a column that should only hold tokens."),
    "no_raw_identifier": Template(
        _no_raw_identifier, "gate",
        {"column": ("column", "str"), "kind": ("enum", sorted(RAW_PATTERNS))},
        "Denylist: no value of `column` may look like a raw identifier of `kind`. Use only when "
        "the column has no known token format."),
    "trip_edge_trim": Template(
        _trip_edge_trim, "gate", {"cut_s": ("int", 60, 900)},
        "Clips recorded within `cut_s` seconds of the start or the end of a trip are rejected, "
        "because their GPS reveals home or workplace.", ("trip_offset_s", "trip_duration_s")),
    "max_decimals": Template(
        _max_decimals, "gate", {"column": ("column", "float"), "decimals": ("int", 0, 4)},
        "Numeric `column` may have at most `decimals` decimal places (coarser GPS)."),
    "token_not_plain_hash": Template(
        _token_not_plain_hash, "advisory",
        {"column": ("column", "str"), "algo": ("enum", ["md5", "sha1", "sha256"]),
         "hex_len": ("int", 8, 64)},
        "Tokens in `column` must not equal the unsalted `algo` hash (first `hex_len` hex chars) of "
        "a known raw identifier. For pseudonyms that can be recomputed by anyone."),
    "max_trips_per_token": Template(
        _max_trips_per_token, "advisory",
        {"column": ("column", "str"), "max_trips": ("int", 1, 20)},
        "One token in `column` may appear in at most `max_trips` trips, so repeated routes of the "
        "same vehicle cannot be linked together. For re-identification that works even on "
        "correctly trimmed trips.", ("trip_id",)),
}


def param_options(kind: tuple, df: pd.DataFrame) -> list[str] | None:
    """Giá trị hợp lệ của tham số dạng danh sách; None nếu là số."""
    if kind[0] == "enum":
        return list(kind[1])
    if kind[0] == "column":
        ok = pd.api.types.is_string_dtype if kind[1] == "str" else pd.api.types.is_float_dtype
        return [c for c in df.columns if ok(df[c])]
    return None


def check_spec(spec: dict, df: pd.DataFrame) -> dict:
    """Trả về spec gọn {template, params} nếu hợp lệ, không thì RuleError nêu lý do."""
    name = spec.get("template")
    if name not in TEMPLATES:
        raise RuleError(f"unknown template {name!r}")
    t, params = TEMPLATES[name], spec.get("params")
    if not isinstance(params, dict) or set(params) != set(t.params):
        raise RuleError(f"{name} needs exactly these params: {sorted(t.params)}")
    missing = [c for c in t.needs if c not in df.columns]
    if missing:
        raise RuleError(f"{name} needs columns {missing}")
    for key, kind in t.params.items():
        v = params[key]
        if kind[0] == "int":
            if isinstance(v, bool) or not isinstance(v, int) or not kind[1] <= v <= kind[2]:
                raise RuleError(f"{name}.{key}={v!r} must be an integer in [{kind[1]}, {kind[2]}]")
        elif v not in param_options(kind, df):
            raise RuleError(f"{name}.{key}={v!r} must be one of {param_options(kind, df)}")
    return {"template": name, "params": dict(params)}


def build_schema(rules: list[dict], df: pd.DataFrame) -> DataFrameSchema:
    checks = []
    for r in rules:
        spec = check_spec(r, df)
        t, p = TEMPLATES[spec["template"]], spec["params"]
        # ignore_na=False: giá trị rỗng không được lặng lẽ coi là đạt
        checks.append(Check(lambda d, t=t, p=p: t.fn(d, p), name=r["name"], ignore_na=False))
    return DataFrameSchema(checks=checks, strict=False)


def run_rules(df: pd.DataFrame, rules: list[dict], level: str | None = "gate") -> pd.DataFrame:
    """Chạy luật, trả về DataFrame (clip_id, vuln) giống redgate.validate.run."""
    df = df.reset_index(drop=True)
    picked = [r for r in rules if level is None or TEMPLATES[r["template"]].level == level]
    rows: list[dict] = []
    if picked:
        try:
            build_schema(picked, df).validate(df, lazy=True)
        except pa.errors.SchemaErrors as err:
            fc = err.failure_cases
            # Check ném exception thì Pandera ghi index rỗng: không được coi là "đạt"
            if fc["index"].isna().any():
                bad = fc.loc[fc["index"].isna(), ["check", "failure_case"]].iloc[0]
                raise RuntimeError(f"luật {bad['check']} chạy lỗi: {bad['failure_case']}") from err
            fc = fc[["index", "check"]].drop_duplicates()
            rows = [{"clip_id": df.at[int(i), "clip_id"], "vuln": c}
                    for i, c in zip(fc["index"], fc["check"])]
    return pd.DataFrame(rows, columns=["clip_id", "vuln"]).drop_duplicates()


def load_rules(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["rules"]
