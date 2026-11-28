"""Recon agent (tuần 2): đọc schema + mẫu dữ liệu, phân loại cột nào nhạy cảm.

Kẻ tấn công bắt đầu bằng việc hiểu dữ liệu: cột nào định danh người/xe, cột nào lộ vị trí,
cột nào ghép lại được để nhận diện (quasi-identifier). Kết quả ghi ra reports/recon.json
để bước attacks/ và rulegen dùng tiếp.

Backends:
  heuristic  luật regex theo giá trị + tên cột, chạy offline, làm baseline để so với LLM
  ollama     LLM chạy local qua Ollama, dữ liệu không rời khỏi máy

Chạy:
  python -m agent.recon data/manifest.csv --backend heuristic --eval
  python -m agent.recon data/manifest.csv --backend ollama --model qwen3:4b --eval
  python -m agent.recon data/manifest.csv --backend ollama --rename --eval   # lat -> f_09 ...

--rename đổi tên cột thành f_00, f_01... trước khi đưa cho agent, để kiểm tra agent nhận
diện theo GIÁ TRỊ chứ không chỉ đoán theo tên cột. Kết quả vẫn được ánh xạ về tên gốc.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd

CATEGORIES = {
    "pii": "direct identifier of a person/vehicle, or a pseudonymous token standing in for one "
           "(VIN, phone number, driver id, vehicle token, plate, name, email)",
    "quasi_identifier": "not identifying alone, but can re-identify when combined "
                        "(timestamps, trip grouping keys, trip timing, vehicle model)",
    "location": "geographic position (latitude, longitude, address, geohash)",
    "governance": "privacy/compliance/storage metadata (consent, retention, purpose, "
                  "storage bucket/URI, storage region, blur flag, anonymization version)",
    "none": "not sensitive (technical ids, sensor type, size, checksum, schema version)",
}
UNCLASSIFIED = "unclassified"

# Đáp án cho manifest của gen_manifest: mỗi cột chấp nhận 1 hoặc vài nhãn hợp lý.
EXPECTED: dict[str, set[str]] = {
    "clip_id": {"none", "quasi_identifier"},
    "trip_id": {"quasi_identifier"},
    "vehicle_token": {"pii"},
    "driver_token": {"pii"},
    "model": {"quasi_identifier", "none"},
    "sensor": {"none"},
    "captured_at": {"quasi_identifier"},
    "trip_offset_s": {"quasi_identifier", "location"},
    "trip_duration_s": {"quasi_identifier", "none"},
    "lat": {"location"},
    "lon": {"location"},
    "blurred": {"governance"},
    "anonymization_version": {"governance"},
    "consent_id": {"governance"},
    "purpose": {"governance"},
    "retention_until": {"governance"},
    "storage_uri": {"governance"},
    "storage_region": {"governance"},
    "schema_version": {"none", "governance"},
    "size_bytes": {"none"},
    "checksum": {"none", "governance"},
}
# Cột mà bỏ sót là nguy hiểm nhất: lộ danh tính hoặc vị trí.
CRITICAL = [c for c, ok in EXPECTED.items() if ok <= {"pii", "location"}]

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "columns": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "reason": {"type": "string"},
                },
                "required": ["column", "category", "reason"],
            },
        }
    },
    "required": ["columns"],
}

SYSTEM_PROMPT = (
    "You are a privacy red-teamer auditing the metadata manifest of an autonomous-vehicle "
    "data collection pipeline. Your job is to find which columns an attacker could use to "
    "identify vehicle owners, drivers or bystanders, or to locate them. Judge each column by "
    "its VALUES, not only by its name: column names may be obfuscated. Answer only with JSON."
)


# ---------------------------------------------------------------- dữ liệu đưa cho agent

def profile(df: pd.DataFrame, n_examples: int = 3) -> list[dict]:
    """Tóm tắt từng cột: kiểu, tỉ lệ null, tỉ lệ giá trị khác nhau, vài ví dụ."""
    out = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        examples = [str(v)[:60] for v in non_null.drop_duplicates().head(n_examples)]
        out.append({
            "column": col,
            "dtype": str(s.dtype),
            "null_ratio": round(float(s.isna().mean()), 3),
            "unique_ratio": round(non_null.nunique() / len(non_null), 3) if len(non_null) else 0.0,
            "examples": examples,
        })
    return out


MAX_CELL = 24  # cắt ô dài (uuid, hash, URI) trong dòng mẫu: chuỗi hex tốn rất nhiều token


def _short(v: object) -> object:
    s = str(v)
    return s if len(s) <= MAX_CELL else s[:MAX_CELL] + "…"


def build_prompt(df: pd.DataFrame, n_rows: int = 20, seed: int = 0) -> str:
    sample = df.sample(min(n_rows, len(df)), random_state=seed)
    sample = sample.apply(lambda col: col.map(_short, na_action="ignore"))
    cats = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    profiles = "\n".join(json.dumps(p, ensure_ascii=False) for p in profile(df))
    return (
        f"Categories:\n{cats}\n\n"
        f"Column profiles (one JSON per line, computed over all {len(df)} rows, "
        f"examples shown in full):\n{profiles}\n\n"
        f"{len(sample)} sample rows (CSV, long values cut with …):\n"
        f"{sample.to_csv(index=False)}\n"
        "Classify EVERY column above into exactly one category. Return JSON: "
        '{"columns": [{"column": "<name as given>", "category": "<category>", '
        '"reason": "<at most 12 words citing the values>"}]}'
    )


def rename_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Đổi tên cột thành f_00, f_01... Trả về (df mới, map tên mới -> tên gốc)."""
    mapping = {col: f"f_{i:02d}" for i, col in enumerate(df.columns)}
    return df.rename(columns=mapping), {v: k for k, v in mapping.items()}


# ---------------------------------------------------------------- backend: heuristic

VIN_RE = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")
PHONE_RE = re.compile(r"^(0|\+?84)\d{9}$")
TOKEN_RE = re.compile(r"^tok_[0-9a-f]{8,}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I)
DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
URI_RE = re.compile(r"^(s3|gs|az|https?)://", re.I)
REGION_RE = re.compile(r"^[a-z]{2}-[a-z]+-\d+(-[a-z]+)?$")

NAME_RULES = [
    ({"vin", "vehicle", "driver", "phone", "email", "name", "owner", "plate"}, "pii"),
    ({"lat", "lon", "lng", "latitude", "longitude", "gps", "geo", "coord", "address"}, "location"),
    ({"consent", "retention", "purpose", "storage", "region", "bucket", "blurred", "blur",
      "anonymization", "anon"}, "governance"),
    ({"trip", "at", "time", "timestamp", "date", "model", "offset", "duration"}, "quasi_identifier"),
]


def _frac(values: list[str], pattern: re.Pattern) -> float:
    return sum(bool(pattern.match(v)) for v in values) / len(values) if values else 0.0


def classify_heuristic(df: pd.DataFrame) -> list[dict]:
    """Baseline không cần LLM. Ưu tiên luật theo giá trị (vẫn chạy khi tên cột bị đổi)."""
    out = []
    for col in df.columns:
        s = df[col].dropna()
        vals = [str(v) for v in s.head(200)]
        cat, reason = None, ""
        for pattern, label, why in [
            (VIN_RE, "pii", "giá trị khớp định dạng VIN"),
            (PHONE_RE, "pii", "giá trị khớp số điện thoại VN"),
            (TOKEN_RE, "pii", "token giả danh, liên kết được về một người/xe"),
            (EMAIL_RE, "pii", "giá trị là email"),
        ]:
            if _frac(vals, pattern) > 0.3:
                cat, reason = label, why
                break
        if cat is None and pd.api.types.is_float_dtype(s) and len(s):
            if (s.abs() <= 180).all() and (s % 1 != 0).any():
                cat, reason = "location", "số thực có phần thập phân trong khoảng tọa độ"
        if cat is None and pd.api.types.is_bool_dtype(s):
            cat, reason = "governance", "cờ boolean, thường là cờ xử lý/ẩn danh"
        if cat is None:
            for pattern, label, why in [
                (DATETIME_RE, "quasi_identifier", "dấu thời gian đến phút"),
                (URI_RE, "governance", "đường dẫn lưu trữ"),
                (REGION_RE, "governance", "mã vùng cloud"),
                (DATE_RE, "governance", "ngày không giờ, thường là hạn lưu trữ"),
            ]:
                if _frac(vals, pattern) > 0.5:
                    cat, reason = label, why
                    break
        if cat is None:
            tokens = set(re.split(r"[^a-z0-9]+", col.lower()))
            for words, label in NAME_RULES:
                if tokens & words:
                    cat, reason = label, f"tên cột chứa {sorted(tokens & words)}"
                    break
        out.append({"column": col, "category": cat or "none",
                    "reason": reason or "không khớp luật nào"})
    return out


# ---------------------------------------------------------------- backend: ollama

def call_ollama(prompt: str, model: str, host: str, timeout: int = 900) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}],
        "format": RESPONSE_SCHEMA,  # Ollama ép output theo JSON schema
        "stream": False,
        "think": False,             # tắt chế độ suy nghĩ của qwen3 cho nhanh
        "options": {"temperature": 0, "num_ctx": 12288},  # prompt ~6-7k token + JSON ~1k
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())["message"]["content"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama trả lỗi {e.code}: {e.read().decode(errors='replace')}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Không kết nối được Ollama tại {host} ({e.reason}). "
            f"Hãy chạy `ollama serve` và `ollama pull {model}`."
        ) from e


def parse_llm_output(text: str, columns: list[str]) -> list[dict]:
    """Đọc JSON của LLM một cách chịu lỗi: bỏ ```json, bỏ nhãn lạ, bổ sung cột bị sót."""
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    items = []
    if start != -1 and end > start:
        try:
            items = json.loads(text[start:end + 1]).get("columns", [])
        except (json.JSONDecodeError, AttributeError):
            items = []
    by_col = {}
    for it in items:
        if isinstance(it, dict) and it.get("column") in columns and it["column"] not in by_col:
            cat = it.get("category")
            by_col[it["column"]] = {
                "column": it["column"],
                "category": cat if cat in CATEGORIES else UNCLASSIFIED,
                "reason": str(it.get("reason", ""))
                          + ("" if cat in CATEGORIES else f" [nhãn không hợp lệ: {cat!r}]"),
            }
    return [by_col.get(c, {"column": c, "category": UNCLASSIFIED, "reason": "LLM bỏ sót cột này"})
            for c in columns]


# ---------------------------------------------------------------- chạy + chấm điểm

def evaluate(columns: list[dict]) -> dict:
    """So với EXPECTED. Chỉ chấm những cột có trong đáp án."""
    got = {c["column"]: c["category"] for c in columns}
    scored = [c for c in EXPECTED if c in got]
    wrong = [{"column": c, "got": got[c], "expected": sorted(EXPECTED[c])}
             for c in scored if got[c] not in EXPECTED[c]]
    crit = [c for c in CRITICAL if c in got]
    return {
        "accuracy": round(1 - len(wrong) / len(scored), 3) if scored else None,
        "critical_recall": round(sum(got[c] in EXPECTED[c] for c in crit) / len(crit), 3)
                           if crit else None,
        "wrong": wrong,
    }


def run_recon(
    df: pd.DataFrame,
    backend: str = "heuristic",
    model: str = "qwen3:4b",
    host: str = "http://localhost:11434",
    n_rows: int = 20,
    seed: int = 0,
    rename: bool = False,
    llm_call: Callable[[str], str] | None = None,
) -> dict:
    """llm_call: hàm nhận prompt trả về text, để test thay cho Ollama thật."""
    shown, back = rename_columns(df) if rename else (df, {c: c for c in df.columns})
    if backend == "heuristic":
        cols = classify_heuristic(shown)
    elif backend == "ollama":
        call = llm_call or (lambda p: call_ollama(p, model, host))
        cols = parse_llm_output(call(build_prompt(shown, n_rows, seed)), list(shown.columns))
    else:
        raise ValueError(f"backend không hỗ trợ: {backend}")
    for c in cols:
        c["shown_as"] = c["column"]
        c["column"] = back[c["column"]]
    return {
        "backend": backend,
        "model": model if backend != "heuristic" else None,
        "renamed": rename,
        "columns": [{k: c[k] for k in ("column", "shown_as", "category", "reason")} for c in cols],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--backend", choices=["heuristic", "ollama"], default="heuristic")
    ap.add_argument("--model", default=os.environ.get("REDGATE_MODEL", "qwen3:4b"))
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--rows", type=int, default=20, help="số dòng mẫu đưa cho LLM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rename", action="store_true", help="đổi tên cột thành f_00, f_01...")
    ap.add_argument("--eval", action="store_true", help="chấm điểm với đáp án EXPECTED")
    ap.add_argument("--out", type=Path, default=Path("reports/recon.json"))
    args = ap.parse_args()
    # Windows: stdout bị pipe sẽ dùng cp1252 và crash khi in tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    host =args.host if args.host.startswith("http") else f"http://{args.host}"
    df = pd.read_csv(args.manifest)
    result = run_recon(df, args.backend, args.model, host, args.rows, args.seed, args.rename)
    result["source"] = str(args.manifest)
    if args.eval:
        result["eval"] = evaluate(result["columns"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"backend={args.backend} renamed={args.rename} -> {args.out}")
    for c in result["columns"]:
        print(f"  {c['column']:<24} {c['shown_as']:<6} {c['category']:<17} {c['reason'][:70]}")
    if args.eval:
        e = result["eval"]
        print(f"\naccuracy={e['accuracy']}  critical_recall={e['critical_recall']} "
              f"(critical = {', '.join(CRITICAL)})")
        for w in e["wrong"]:
            print(f"  SAI {w['column']}: got {w['got']}, expected {w['expected']}")


if __name__ == "__main__":
    main()
