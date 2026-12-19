"""Chạy bộ luật Pandera lên manifest, xuất findings và so với ground truth.

Chạy:  python -m redgate.validate data/manifest.csv --truth data/ground_truth.csv
Exit code 1 nếu có finding -> cắm được vào CI.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from redgate.rule_templates import load_rules, run_rules
from redgate.schemas.manifest_schema import manifest_schema

# null trong consent_id / retention_until vẫn là lỗ hổng
NULL_RULES = {"consent_id": "missing_consent", "retention_until": "bad_retention"}


def run(manifest: Path) -> pd.DataFrame:
    df = pd.read_csv(manifest, dtype={"consent_id": str, "retention_until": str})
    findings = []
    try:
        manifest_schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases
        fc = fc[fc["index"].notna()]
        for _, r in fc.iterrows():
            findings.append({"clip_id": df.loc[int(r["index"]), "clip_id"], "vuln": r["check"]})
    for col, vuln in NULL_RULES.items():
        for cid in df.loc[df[col].isna(), "clip_id"]:
            findings.append({"clip_id": cid, "vuln": vuln})
    return pd.DataFrame(findings, columns=["clip_id", "vuln"]).drop_duplicates()


def score(found: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    f = set(map(tuple, found[["clip_id", "vuln"]].values))
    t = set(map(tuple, truth[["clip_id", "vuln"]].values))
    rows = []
    for v in sorted({x[1] for x in f | t}):
        fv, tv = {x for x in f if x[1] == v}, {x for x in t if x[1] == v}
        tp = len(fv & tv)
        rows.append({
            "vuln": v, "planted": len(tv), "found": len(fv), "tp": tp,
            "recall": round(tp / len(tv), 3) if tv else None,
            "precision": round(tp / len(fv), 3) if fv else None,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--truth", type=Path)
    ap.add_argument("--rules", type=Path,
                    help="chạy luật gate do agent.rulegen sinh ra thay cho bộ luật viết tay")
    ap.add_argument("--out", type=Path, default=Path("reports/findings.csv"))
    args = ap.parse_args()
    # Windows: console/pipe mặc định cp1252, crash khi in tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.rules:
        found = run_rules(pd.read_csv(args.manifest), load_rules(args.rules))
    else:
        found = run(args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    found.to_csv(args.out, index=False)
    print(f"{len(found)} findings trên {found['clip_id'].nunique()} clip -> {args.out}")

    if args.truth:
        print("\nSo với ground truth:")
        print(score(found, pd.read_csv(args.truth)).to_string(index=False))

    sys.exit(1 if len(found) else 0)


if __name__ == "__main__":
    main()
