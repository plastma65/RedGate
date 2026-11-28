"""Attack: dò VIN / số điện thoại thô lọt vào các cột ID, rồi dùng chúng bẻ token giả danh.

Bước 1  probe: quét mọi cột chuỗi, dòng nào có giá trị khớp định dạng VIN (17 ký tự, không I/O/Q)
        hoặc SĐT Việt Nam là một finding (lộ danh tính trực tiếp).
Bước 2  đoán cách tạo token: với mỗi giá trị thô tìm được, thử md5/sha1/sha256 không salt,
        "tok_" + hex cắt đúng độ dài token. Nếu token tính ra có trong cùng cột -> token chỉ là
        hash không salt, KHÔNG phải giả danh: ai có VIN/SĐT là tìm được mọi clip của xe đó.
Bước 3  link: với mỗi giá trị thô, đếm bao nhiêu clip/chuyến khác lộ theo (dù đã token hóa).
Bước 4  ước lượng tấn công từ điển: không gian SĐT "09" + 8 số chỉ có 1e8 giá trị, đo tốc độ
        hash trên máy này để ước lượng thời gian dò ngược toàn bộ driver_token.

Chạy:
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

VIN_RE = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")
PHONE_RE = re.compile(r"^(0|\+?84)\d{9}$")
TOKEN_RE = re.compile(r"^(?P<prefix>[a-z]+_)(?P<hex>[0-9a-f]{8,64})$")
KIND_TO_VULN = {"vin": "raw_vin", "phone": "raw_driver_id"}
ALGOS = ("md5", "sha1", "sha256")
PHONE_SPACE = 10 ** 8  # "09" + 8 chữ số


def mask(value: str) -> str:
    """Không in nguyên giá trị nhạy cảm vào báo cáo."""
    return value[:3] + "*" * (len(value) - 5) + value[-2:] if len(value) > 6 else "***"


def probe(df: pd.DataFrame, id_col: str = "clip_id", columns: list[str] | None = None) -> list[dict]:
    cols = columns or [c for c in df.columns
                       if c != id_col and pd.api.types.is_string_dtype(df[c])]
    hits = []
    for col in cols:
        for idx, v in df[col].dropna().astype(str).items():
            kind = "vin" if VIN_RE.match(v) else "phone" if PHONE_RE.match(v) else None
            if kind:
                hits.append({"clip_id": df.at[idx, id_col], "column": col, "kind": kind,
                             "value": v, "masked": mask(v)})
    return hits


def guess_token_scheme(df: pd.DataFrame, hits: list[dict]) -> dict[str, dict]:
    """Cột -> cách tạo token đã được xác nhận (giá trị thô băm ra đúng token có trong cột)."""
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
                         and prefix + hashlib.new(algo, h["value"].encode()).hexdigest()[:length] in present]
            if confirmed:
                schemes[col] = {"algo": algo, "prefix": prefix, "hex_len": length, "salted": False,
                                "confirmed_by": len(confirmed)}
                break
    return schemes


def tokenize(value: str, scheme: dict) -> str:
    return scheme["prefix"] + hashlib.new(scheme["algo"], value.encode()).hexdigest()[:scheme["hex_len"]]


def link(df: pd.DataFrame, hits: list[dict], schemes: dict[str, dict]) -> list[dict]:
    """Mỗi giá trị thô -> mọi clip của cùng xe/tài xế (dòng thô + dòng đã token hóa)."""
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
            mask_rows |= df[col] == tokenize(h["value"], schemes[col])
        rows = df[mask_rows]
        out.append({"column": col, "kind": h["kind"], "masked": h["masked"],
                    "token": tokenize(h["value"], schemes[col]) if col in schemes else None,
                    "linked_clips": len(rows), "linked_trips": rows["trip_id"].nunique()})
    return sorted(out, key=lambda x: -x["linked_clips"])


def dictionary_estimate(scheme: dict, sample: int = 200_000) -> dict:
    """Đo tốc độ băm 1 nhân CPU bằng Python thuần -> thời gian dò hết không gian SĐT."""
    t = time.perf_counter()
    for i in range(sample):
        hashlib.new(scheme["algo"], f"09{i:08d}".encode()).hexdigest()
    rate = sample / (time.perf_counter() - t)
    return {"space": PHONE_SPACE, "hashes_per_s": int(rate),
            "est_minutes_single_core_python": round(PHONE_SPACE / rate / 60, 1),
            "note": "GPU (hashcat) nhanh hơn hàng nghìn lần: dò ngược toàn bộ trong vài giây"}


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
    ap.add_argument("--truth", type=Path, help="data/ground_truth.csv để chấm điểm")
    ap.add_argument("--no-bench", action="store_true", help="bỏ bước đo tốc độ băm")
    ap.add_argument("--out", type=Path, default=Path("reports/attacks/vin_probe.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df = pd.read_csv(args.manifest)
    result = {"attack": "vin_probe", "source": str(args.manifest), **attack(df, not args.no_bench)}
    if args.truth:
        hits = probe(df)
        result["eval"] = evaluate(hits, pd.read_csv(args.truth))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    f = result["findings"]
    print(f"vin_probe -> {args.out}")
    print(f"{len(f)} giá trị thô: {sum(x['kind'] == 'vin' for x in f)} VIN, "
          f"{sum(x['kind'] == 'phone' for x in f)} SĐT")
    for col, s in result["token_schemes"].items():
        print(f"  token {col}: {s['prefix']}{s['algo']}[:{s['hex_len']}] KHÔNG salt "
              f"(xác nhận bởi {s['confirmed_by']} giá trị thô)")
    for l in result["linkage"][:5]:
        print(f"  {l['column']:<14} {l['masked']:<18} -> {l['linked_clips']} clip / {l['linked_trips']} chuyến")
    if "dictionary_attack" in result:
        d = result["dictionary_attack"]
        print(f"  dò ngược driver_token: {d['space']:.0e} SĐT, {d['hashes_per_s']:,} hash/s "
              f"-> ~{d['est_minutes_single_core_python']} phút (1 nhân, Python)")
    if "eval" in result:
        for v, e in result["eval"].items():
            print(f"  {v:<14} planted={e['planted']} found={e['found']} "
                  f"recall={e['recall']} precision={e['precision']}")


if __name__ == "__main__":
    main()
