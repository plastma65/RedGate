"""Attack: find raw VINs / phone numbers that slipped into ID columns, then use them to break tokens.

Step 1  probe: scan every string column; a value shaped like a VIN (17 characters, no I/O/Q) or a
        Vietnamese phone number is a finding (direct identity leak).
Step 2  guess the token scheme: for every raw value found, try unsalted md5/sha1/sha256 as
        "tok_" + hex cut to the token length. If the result exists in the same column, the token is
        just an unsalted hash, NOT a pseudonym: anyone with the VIN/phone can find all its clips.
Step 3  link: for every raw value, count how many other clips/trips it exposes (even tokenized ones).
Step 4  estimate a dictionary attack: phone numbers "09" + 8 digits are only 1e8 values, so measure
        the hash rate on this machine to estimate the time to reverse every driver_token.

Run:
  python -m agent.attacks.vin_probe data/manifest.csv --truth data/ground_truth.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

from redgate.config import add_config_argument
from redgate.manifest_io import normalize, open_manifest, raw_kind

TOKEN_RE = re.compile(r"^(?P<prefix>[a-z]+_)(?P<hex>[0-9a-f]{8,64})$")
KIND_TO_VULN = {"vin": "raw_vin", "phone": "raw_driver_id"}
ALGOS = ("md5", "sha1", "sha256")
PHONE_SPACE = 10 ** 8  # "09" + 8 digits


def mask(value: str, kind: str) -> str:
    """Never show any digit of a phone number: 098*****37 leaves only 1e5 candidates, and the unsalted
    tokens in the manifest confirm the right one. A VIN keeps only its public manufacturer prefix."""
    return "*" * 10 if kind == "phone" else normalize(value)[:3] + "*" * 14


def probe(df: pd.DataFrame, id_col: str = "clip_id", columns: list[str] | None = None) -> list[dict]:
    cols = columns or [c for c in df.columns
                       if c != id_col and pd.api.types.is_string_dtype(df[c])]
    hits = []
    for col in cols:
        for idx, v in df[col].dropna().astype(str).items():
            kind = raw_kind(v)
            if kind:
                hits.append({"clip_id": df.at[idx, id_col], "column": col, "kind": kind,
                             "value": v, "masked": mask(v, kind)})
    return hits


def guess_token_scheme(df: pd.DataFrame, hits: list[dict]) -> dict[str, dict]:
    """Column -> confirmed token scheme (a raw value hashes to a token present in that column)."""
    schemes = {}
    for col in {h["column"] for h in hits}:
        tokens = df[col].dropna().astype(str)
        m = tokens.str.extract(TOKEN_RE.pattern).dropna()
        if m.empty:
            continue
        prefix, length = m["prefix"].mode().iat[0], int(m["hex"].str.len().mode().iat[0])
        present = set(tokens)
        for algo in ALGOS:
            confirmed = [h["value"] for h in hits if h["column"] == col
                         and tokenize(h["value"], {"prefix": prefix, "algo": algo, "hex_len": length}) & present]
            if confirmed:
                schemes[col] = {"algo": algo, "prefix": prefix, "hex_len": length, "salted": False,
                                "confirmed_by": len(confirmed)}
                break
    return schemes


def tokenize(value: str, scheme: dict) -> set[str]:
    """Possible tokens of a raw value: hashed as written, or in canonical form."""
    return {scheme["prefix"] + hashlib.new(scheme["algo"], v.encode()).hexdigest()[:scheme["hex_len"]]
            for v in (value, normalize(value))}


def link(df: pd.DataFrame, hits: list[dict], schemes: dict[str, dict]) -> list[dict]:
    """Raw value -> every clip of the same vehicle/driver (raw rows + tokenized rows)."""
    out = []
    seen = set()
    for h in hits:
        key = (h["column"], h["value"])
        if key in seen:
            continue
        seen.add(key)
        col = h["column"]
        mask_rows = df[col] == h["value"]
        if col in schemes:
            mask_rows |= df[col].isin(tokenize(h["value"], schemes[col]))
        rows = df[mask_rows]
        out.append({"column": col, "kind": h["kind"], "masked": h["masked"],
                    "linked_clips": len(rows), "linked_trips": rows["trip_id"].nunique()})
    return sorted(out, key=lambda x: -x["linked_clips"])


def dictionary_estimate(scheme: dict, sample: int = 200_000) -> dict:
    """Measure single-core pure-Python hash rate -> time to exhaust the phone number space."""
    t = time.perf_counter()
    for i in range(sample):
        hashlib.new(scheme["algo"], f"09{i:08d}".encode()).hexdigest()
    rate = sample / (time.perf_counter() - t)
    return {"space": PHONE_SPACE, "hashes_per_s": int(rate),
            "est_minutes_single_core_python": round(PHONE_SPACE / rate / 60, 1),
            "note": "A GPU (hashcat) is thousands of times faster: the whole space takes seconds"}


def evaluate(hits: list[dict], truth: pd.DataFrame) -> dict:
    found = {(h["clip_id"], KIND_TO_VULN[h["kind"]]) for h in hits}
    out = {}
    for vuln in KIND_TO_VULN.values():
        t = set(map(tuple, truth.loc[truth["vuln"] == vuln, ["clip_id", "vuln"]].values))
        f = {x for x in found if x[1] == vuln}
        tp = len(f & t)
        out[vuln] = {"planted": len(t), "found": len(f), "tp": tp,
                     "recall": round(tp / len(t), 3) if t else None,
                     "precision": round(tp / len(f), 3) if f else None}
    return out


def attack(df: pd.DataFrame, bench: bool = True) -> dict:
    hits = probe(df)
    schemes = guess_token_scheme(df, hits)
    result = {
        "findings": [{k: h[k] for k in ("clip_id", "column", "kind", "masked")} for h in hits],
        "token_schemes": schemes,
        "linkage": link(df, hits, schemes),
    }
    phone_cols = {h["column"] for h in hits if h["kind"] == "phone"}
    phone_scheme = next((schemes[c] for c in phone_cols if c in schemes), None)
    if bench and phone_scheme:
        result["dictionary_attack"] = dictionary_estimate(phone_scheme)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--truth", type=Path, help="data/ground_truth.csv, used for scoring")
    ap.add_argument("--no-bench", action="store_true", help="skip the hash rate measurement")
    ap.add_argument("--out", type=Path, default=Path("reports/attacks/vin_probe.json"))
    add_config_argument(ap)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df, _ = open_manifest(args, ["clip_id", "trip_id"])
    result = {"attack": "vin_probe", "source": str(args.manifest), **attack(df, not args.no_bench)}
    if args.truth:
        hits = probe(df)
        result["eval"] = evaluate(hits, pd.read_csv(args.truth))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    f = result["findings"]
    print(f"vin_probe -> {args.out}")
    print(f"{len(f)} raw values: {sum(x['kind'] == 'vin' for x in f)} VINs, "
          f"{sum(x['kind'] == 'phone' for x in f)} phone numbers")
    for col, s in result["token_schemes"].items():
        print(f"  token {col}: {s['prefix']}{s['algo']}[:{s['hex_len']}] UNSALTED "
              f"(confirmed by {s['confirmed_by']} raw values)")
    for l in result["linkage"][:5]:
        print(f"  {l['column']:<14} {l['masked']:<18} -> {l['linked_clips']} clips / {l['linked_trips']} trips")
    if "dictionary_attack" in result:
        d = result["dictionary_attack"]
        print(f"  reversing driver_token: {d['space']:.0e} phone numbers, {d['hashes_per_s']:,} hash/s "
              f"-> ~{d['est_minutes_single_core_python']} min (1 core, Python)")
    if "eval" in result:
        for v, e in result["eval"].items():
            print(f"  {v:<14} planted={e['planted']} found={e['found']} "
                  f"recall={e['recall']} precision={e['precision']}")


if __name__ == "__main__":
    main()
