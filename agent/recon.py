"""Recon agent: read the schema + sample data and classify which columns are sensitive.

An attacker starts by understanding the data: which columns identify people/vehicles, which reveal
location, which can be combined to re-identify (quasi-identifiers). The result is written to
reports/recon.json.

Backends:
  heuristic  regex rules on values + column names, offline; the baseline to compare the LLM with
  ollama     a local LLM through Ollama; other machines are refused unless --allow-remote-llm is set

Run:
  python -m agent.recon data/manifest.csv --backend heuristic --eval
  python -m agent.recon data/manifest.csv --backend ollama --model qwen3:4b --eval
  python -m agent.recon data/manifest.csv --backend ollama --rename --eval   # lat -> f_09 ...

--rename changes column names to f_00, f_01... before the agent sees them, to check that it judges
by VALUES instead of guessing from names. Results are mapped back to the original names.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd

from redgate.manifest_io import raw_kind, read_manifest

CATEGORIES = {
    "pii": "direct identifier of a person/vehicle, or a pseudonymous token standing in for one "
           "(VIN, phone number, driver id, vehicle token, plate, name, email). Such tokens REPEAT "
           "across rows (low unique_ratio) because one person/vehicle appears in many records",
    "quasi_identifier": "not identifying alone, but can re-identify when combined "
                        "(timestamps, trip grouping keys, trip timing, vehicle model)",
    "location": "geographic position (latitude, longitude, address, geohash)",
    "governance": "privacy/compliance/storage metadata (consent, retention, purpose, "
                  "storage bucket/URI, storage region, blur flag, anonymization version)",
    "none": "not sensitive: per-record technical ids that are unique on every row "
            "(unique_ratio ~1.0, e.g. a random UUID per clip), sensor type, file size, "
            "checksum/hash, schema version",
}
UNCLASSIFIED = "unclassified"

# Answer key for gen_manifest's manifest: each column accepts one or more reasonable labels.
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
# Columns that are most dangerous to miss: they reveal identity or location.
CRITICAL = [c for c, ok in EXPECTED.items() if ok <= {"pii", "location"}]

def response_schema(columns: list[str] | None = None) -> dict:
    """JSON schema that constrains Ollama's output. With `columns`, names are limited to that list and
    the array must be full length, so the model cannot stop early and skip the last columns."""
    column = {"type": "string"}
    array: dict = {"type": "array"}
    if columns:
        column["enum"] = list(columns)
        array["minItems"] = array["maxItems"] = len(columns)
    array["items"] = {
        "type": "object",
        "properties": {
            "column": column,
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "reason": {"type": "string"},
        },
        "required": ["column", "category", "reason"],
    }
    return {"type": "object", "properties": {"columns": array}, "required": ["columns"]}


RESPONSE_SCHEMA = response_schema()

SYSTEM_PROMPT = (
    "You are a privacy red-teamer auditing the metadata manifest of an autonomous-vehicle "
    "data collection pipeline. Your job is to find which columns an attacker could use to "
    "identify vehicle owners, drivers or bystanders, or to locate them. Judge each column by "
    "its VALUES, not only by its name: column names may be obfuscated. Answer only with JSON."
)


# ---------------------------------------------------------------- data shown to the agent

def profile(df: pd.DataFrame, n_examples: int = 3) -> list[dict]:
    """Summarize each column: dtype, null ratio, unique ratio, a few examples."""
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


MAX_CELL = 24  # cut long cells (uuid, hash, URI) in sample rows: hex strings cost many tokens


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
    """Rename columns to f_00, f_01... Return (new df, map new name -> original name)."""
    mapping = {col: f"f_{i:02d}" for i, col in enumerate(df.columns)}
    return df.rename(columns=mapping), {v: k for k, v in mapping.items()}


# ---------------------------------------------------------------- backend: heuristic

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
    """LLM-free baseline. Value rules come first, so it still works when columns are renamed."""
    out = []
    for col in df.columns:
        s = df[col].dropna()
        vals = [str(v) for v in s.head(200)]
        cat, reason = None, ""
        kinds = [raw_kind(v) for v in vals]
        for share, label, why in [
            (kinds.count("vin") / max(len(vals), 1), "pii", "values match the VIN format"),
            (kinds.count("phone") / max(len(vals), 1), "pii", "values match Vietnamese phone numbers"),
            (_frac(vals, TOKEN_RE), "pii", "pseudonymous token, linkable to one person/vehicle"),
            (_frac(vals, EMAIL_RE), "pii", "values are email addresses"),
        ]:
            if share > 0.3:
                cat, reason = label, why
                break
        if cat is None and pd.api.types.is_float_dtype(s) and len(s):
            if (s.abs() <= 180).all() and (s % 1 != 0).any():
                cat, reason = "location", "decimals within the coordinate range"
        if cat is None and pd.api.types.is_bool_dtype(s):
            cat, reason = "governance", "boolean flag, usually a processing/anonymization flag"
        if cat is None:
            for pattern, label, why in [
                (DATETIME_RE, "quasi_identifier", "timestamp with minutes"),
                (URI_RE, "governance", "storage path"),
                (REGION_RE, "governance", "cloud region code"),
                (DATE_RE, "governance", "date without time, usually a retention limit"),
            ]:
                if _frac(vals, pattern) > 0.5:
                    cat, reason = label, why
                    break
        if cat is None:
            tokens = set(re.split(r"[^a-z0-9]+", col.lower()))
            for words, label in NAME_RULES:
                if tokens & words:
                    cat, reason = label, f"column name contains {sorted(tokens & words)}"
                    break
        out.append({"column": col, "category": cat or "none",
                    "reason": reason or "no rule matched"})
    return out


# ---------------------------------------------------------------- backend: ollama

def resolve_host(host: str, allow_remote: bool = False) -> str:
    """Return the Ollama base URL. Prompts hold raw sample rows, so other machines are refused unless
    explicitly allowed."""
    url = urllib.parse.urlsplit(host if "://" in host else f"http://{host}")
    name = url.hostname or ""
    if url.scheme not in ("http", "https") or not name:
        raise ValueError(f"invalid Ollama host {host!r}")
    if name == "0.0.0.0":  # OLLAMA_HOST doubles as the server's listen address
        return f"{url.scheme}://127.0.0.1:{url.port or 11434}"
    if not (_is_local(name) or allow_remote):
        raise ValueError(f"Ollama host {name!r} is another machine and would receive raw sample data. "
                         "Use a local server, or pass --allow-remote-llm if you accept that.")
    return f"{url.scheme}://{url.netloc.rpartition('@')[2]}{url.path.rstrip('/')}"


def _is_local(name: str) -> bool:
    try:
        return name == "localhost" or ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def call_ollama(prompt: str, model: str, host: str, timeout: int = 900, schema: dict | None = None,
                system: str = SYSTEM_PROMPT, allow_remote: bool = False) -> str:
    host = resolve_host(host, allow_remote)
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "format": schema or RESPONSE_SCHEMA,  # Ollama constrains output to this JSON schema
        "stream": False,
        "think": False,             # disable qwen3 thinking mode for speed
        "options": {"temperature": 0, "num_ctx": 12288},  # prompt ~6-7k token + JSON ~1k
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        # a local server never needs a proxy, and a proxy would see the data
        proxy = [urllib.request.ProxyHandler({})] if _is_local(urllib.parse.urlsplit(host).hostname) else []
        with urllib.request.build_opener(*proxy).open(req, timeout=timeout) as resp:
            return json.loads(resp.read())["message"]["content"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama returned error {e.code}: {e.read().decode(errors='replace')}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Cannot reach Ollama at {host} ({e.reason}). "
            f"Run `ollama serve` and `ollama pull {model}`."
        ) from e


def parse_llm_output(text: str, columns: list[str]) -> list[dict]:
    """Parse the LLM's JSON tolerantly: strip ```json, drop unknown labels, fill in skipped columns."""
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
                          + ("" if cat in CATEGORIES else f" [invalid label: {cat!r}]"),
            }
    return [by_col.get(c, {"column": c, "category": UNCLASSIFIED, "reason": "skipped by the LLM"})
            for c in columns]


def classify_llm(
    df: pd.DataFrame,
    call: Callable[[str, list[str]], str],
    n_rows: int = 20,
    seed: int = 0,
    retries: int = 1,
) -> list[dict]:
    """Ask the LLM; re-ask only for skipped/invalid columns (up to `retries` times), then fall back
    to the heuristic. The `source` field records where each label came from."""
    columns = list(df.columns)
    result = {c["column"]: {**c, "source": "llm"}
              for c in parse_llm_output(call(build_prompt(df, n_rows, seed), columns), columns)}
    for attempt in range(1, retries + 1):
        missing = [c for c in columns if result[c]["category"] == UNCLASSIFIED]
        if not missing:
            break
        sub = df[missing]
        for c in parse_llm_output(call(build_prompt(sub, n_rows, seed), missing), missing):
            if c["category"] != UNCLASSIFIED:
                result[c["column"]] = {**c, "source": f"llm_retry{attempt}"}
    missing = [c for c in columns if result[c]["category"] == UNCLASSIFIED]
    if missing:
        for c in classify_heuristic(df[missing]):
            result[c["column"]] = {**c, "source": "heuristic_fallback"}
    return [result[c] for c in columns]


# ---------------------------------------------------------------- run + score

def evaluate(columns: list[dict]) -> dict:
    """Compare with EXPECTED. Only scores columns present in the answer key."""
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
    retries: int = 1,
    allow_remote: bool = False,
) -> dict:
    """llm_call: function taking a prompt and returning text, so tests can replace Ollama."""
    shown, back = rename_columns(df) if rename else (df, {c: c for c in df.columns})
    if backend == "heuristic":
        cols = [{**c, "source": "heuristic"} for c in classify_heuristic(shown)]
    elif backend == "ollama":
        if llm_call:
            call = lambda p, cols: llm_call(p)  # noqa: E731
        else:
            call = lambda p, cols: call_ollama(p, model, host, schema=response_schema(cols),  # noqa: E731
                                                 allow_remote=allow_remote)
        cols = classify_llm(shown, call, n_rows, seed, retries)
    else:
        raise ValueError(f"unsupported backend: {backend}")
    for c in cols:
        c["shown_as"] = c["column"]
        c["column"] = back[c["column"]]
    return {
        "backend": backend,
        "model": model if backend != "heuristic" else None,
        "renamed": rename,
        "columns": [{k: c[k] for k in ("column", "shown_as", "category", "reason", "source")}
                    for c in cols],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--backend", choices=["heuristic", "ollama"], default="heuristic")
    ap.add_argument("--model", default=os.environ.get("REDGATE_MODEL", "qwen3:4b"))
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--allow-remote-llm", action="store_true",
                    help="allow an Ollama host on another machine (it receives raw sample rows)")
    ap.add_argument("--rows", type=int, default=20, help="sample rows shown to the LLM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rename", action="store_true", help="rename columns to f_00, f_01...")
    ap.add_argument("--retries", type=int, default=1, help="times to re-ask the LLM about skipped columns")
    ap.add_argument("--eval", action="store_true", help="score against the EXPECTED answer key")
    ap.add_argument("--out", type=Path, default=Path("reports/recon.json"))
    args = ap.parse_args()
    # Windows: piped stdout defaults to cp1252 and crashes on non-Latin text
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    host = args.host
    if args.backend == "ollama":
        try:
            host = resolve_host(host, args.allow_remote_llm)
        except ValueError as e:
            sys.exit(str(e))
    df = read_manifest(args.manifest)
    result = run_recon(df, args.backend, args.model, host, args.rows, args.seed, args.rename,
                       retries=args.retries, allow_remote=args.allow_remote_llm)
    result["source"] = str(args.manifest)
    if args.eval:
        result["eval"] = evaluate(result["columns"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"backend={args.backend} renamed={args.rename} -> {args.out}")
    for c in result["columns"]:
        src = "" if c["source"] in ("llm", "heuristic") else f" [{c['source']}]"
        print(f"  {c['column']:<24} {c['shown_as']:<6} {c['category']:<17} {c['reason'][:60]}{src}")
    if args.eval:
        e = result["eval"]
        print(f"\naccuracy={e['accuracy']}  critical_recall={e['critical_recall']} "
              f"(critical = {', '.join(CRITICAL)})")
        for w in e["wrong"]:
            print(f"  WRONG {w['column']}: got {w['got']}, expected {w['expected']}")


if __name__ == "__main__":
    main()
