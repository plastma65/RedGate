"""Rulegen (tuần 3): biến kết quả attack thành luật Pandera, rồi tự kiểm chứng luật đó.

Vòng lặp cho mỗi finding:
  1. đề xuất   heuristic hoặc LLM chọn 1 template trong redgate/rule_templates.py + điền tham số
  2. kiểm tra  tham số hợp lệ? luật có bắt đủ clip bằng chứng? có báo nhầm trên dữ liệu sạch?
  3. hỏng thì gửi lý do lại cho LLM (--retries lần), vẫn hỏng thì dùng heuristic
Cuối cùng cách ly các dòng vi phạm luật gate, chạy lại attack để đo phần còn lộ.

LLM không viết code và không thấy giá trị thô (chỉ thấy số đếm và tên cột).

Chạy (cần chạy 2 attack trước):
  python -m agent.rulegen data/manifest.csv --vehicles data/vehicles.csv
  python -m agent.rulegen data/manifest.csv --backend ollama --vehicles data/vehicles.csv
  python -m redgate.validate data/manifest.csv --rules rules/generated_rules.json --truth data/ground_truth.csv
"""
from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import secrets
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

from agent.attacks import reident_gps, vin_probe
from agent.recon import call_ollama
from redgate.gen_manifest import generate
from redgate.rule_templates import TEMPLATES, RuleError, check_spec, param_options, run_rules

SYSTEM_PROMPT = (
    "You are a data-security engineer. A red team attacked the metadata manifest of an "
    "autonomous-vehicle data pipeline. For one finding, choose the single rule template that "
    "stops it and fill in its parameters from the facts given. Answer only with JSON."
)
HIT_M = 300


# ---------------------------------------------------------------- attack report -> finding

def collect_findings(df: pd.DataFrame, vin: dict, gps: dict) -> list[dict]:
    """Gộp báo cáo attack thành finding. `name` trùng tên lỗ hổng trong ground truth nếu có."""
    out = []
    schemes = vin["token_schemes"]
    groups: dict[tuple[str, str], list[str]] = {}
    for f in vin["findings"]:
        groups.setdefault((f["column"], f["kind"]), []).append(f["clip_id"])
    for (col, kind), ids in sorted(groups.items()):
        s = schemes.get(col)
        fmt = f"Normal values are '{s['prefix']}' + {s['hex_len']} hex characters." if s else ""
        out.append({
            "name": vin_probe.KIND_TO_VULN[kind], "type": "raw_identifier", "severity": "high",
            "facts": {"column": col, "kind": kind, "token": s}, "evidence": ids,
            "summary": f"{len(ids)} rows of column '{col}' contain a raw {kind} instead of a token. {fmt}",
        })
    for col, s in sorted(schemes.items()):
        out.append({
            "name": f"weak_token_{col}", "type": "weak_token", "severity": "high",
            "facts": {"column": col, **s}, "evidence": [],
            "summary": f"Tokens in column '{col}' are unsalted {s['algo']} hashes cut to {s['hex_len']} "
                       "hex characters, so anyone who knows the raw identifier can recompute the token.",
        })
    edge = [p for p in gps["places"] if "edge" in p["methods"]]
    if edge:
        ids = sorted({c for p in edge for c in p["evidence_clip_ids"]})
        rows = df[df["clip_id"].isin(ids)]
        to_end = rows["trip_duration_s"] - rows["trip_offset_s"]
        worst = int(pd.concat([rows["trip_offset_s"], to_end], axis=1).min(axis=1).max())
        out.append({
            "name": "trip_edge_not_trimmed", "type": "trip_edge", "severity": "high",
            "facts": {"max_seconds_from_edge": worst}, "evidence": ids,
            "summary": f"{len(ids)} clips recorded close to the start or end of a trip reveal homes or "
                       f"workplaces. The leaking clips are up to {worst} seconds from the trip edge.",
        })
    extra = {p["entity"] for p in gps["places"] if "extrapolate" in p["methods"]}
    if extra:
        out.append({
            "name": "linkable_trips", "type": "linkable_trips", "severity": "medium",
            "facts": {"column": "vehicle_token", "vehicles": len(extra)}, "evidence": [],
            "summary": f"Even with trip edges removed, the same value of column 'vehicle_token' links many "
                       f"trips of one vehicle, and extrapolating them locates places of {len(extra)} vehicles.",
        })
    return out


# ---------------------------------------------------------------- đề xuất luật

def propose_heuristic(f: dict) -> dict:
    x = f["facts"]
    if f["type"] == "raw_identifier":
        if x["token"] and x["token"]["prefix"] == "tok_" and x["token"]["hex_len"] >= 16:
            return {"template": "token_format",
                    "params": {"column": x["column"], "hex_len": x["token"]["hex_len"]}}
        return {"template": "no_raw_identifier", "params": {"column": x["column"], "kind": x["kind"]}}
    if f["type"] == "weak_token":
        return {"template": "token_not_plain_hash",
                "params": {"column": x["column"], "algo": x["algo"], "hex_len": x["hex_len"]}}
    if f["type"] == "trip_edge":
        # làm tròn lên phút kế tiếp, lớn hơn hẳn mọi bằng chứng
        cut = 60 * (math.floor(x["max_seconds_from_edge"] / 60) + 1)
        return {"template": "trip_edge_trim", "params": {"cut_s": cut}}
    if f["type"] == "linkable_trips":
        return {"template": "max_trips_per_token", "params": {"column": x["column"], "max_trips": 1}}
    raise ValueError(f"loại finding lạ: {f['type']}")


def llm_schema(df: pd.DataFrame) -> dict:
    """JSON schema: mỗi template một nhánh, tham số bị giới hạn đúng như check_spec."""
    branches = []
    for name, t in TEMPLATES.items():
        props = {}
        for key, kind in t.params.items():
            opts = param_options(kind, df)
            props[key] = ({"type": "string", "enum": opts} if opts is not None
                          else {"type": "integer", "minimum": kind[1], "maximum": kind[2]})
        branches.append({
            "type": "object",
            "properties": {
                "template": {"type": "string", "enum": [name]},
                "params": {"type": "object", "properties": props, "required": list(props)},
                "reason": {"type": "string"}},
            "required": ["template", "params", "reason"]})
    return {"anyOf": branches}


def build_prompt(f: dict, feedback: str = "") -> str:
    lines = []
    for name, t in TEMPLATES.items():
        sig = ", ".join(f"{k}: int {v[1]}-{v[2]}" if v[0] == "int" else
                        f"{k}: {'|'.join(v[1])}" if v[0] == "enum" else f"{k}: column name"
                        for k, v in t.params.items())
        lines.append(f"- {name}({sig}): {t.description}")
    again = f"\nYour previous answer was rejected: {feedback}\nChoose differently.\n" if feedback else ""
    return ("Rule templates:\n" + "\n".join(lines) + f"\n\nFinding: {f['summary']}\n{again}\n"
            'Return JSON: {"template": "<name>", "params": {...}, "reason": "<at most 15 words>"}')


# ---------------------------------------------------------------- kiểm chứng

def verify(spec: dict, f: dict, df: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """RuleError nếu luật không dùng được. Finding kiểu dòng cần luật gate bắt đủ bằng chứng và
    không báo nhầm; finding kiểu thiết kế cần luật advisory thật sự báo động trên dữ liệu."""
    spec = check_spec(spec, df)
    want = "gate" if f["evidence"] else "advisory"
    if TEMPLATES[spec["template"]].level != want:
        raise RuleError(f"{spec['template']} is a {TEMPLATES[spec['template']].level} rule, but this "
                        f"finding needs {'a row-level' if want == 'gate' else 'a dataset-level'} rule")
    rule = [{"name": f["name"], **spec}]
    flagged = set(run_rules(df, rule, None)["clip_id"])
    if not flagged:
        raise RuleError("the rule flags nothing on the attacked data")
    ev = set(f["evidence"])
    missed = len(ev - flagged)
    if missed:
        raise RuleError(f"the rule misses {missed} of {len(ev)} evidence rows")
    fp = len(run_rules(clean, rule, None))
    if want == "gate" and fp:
        raise RuleError(f"the rule wrongly rejects {fp} of {len(clean)} known-clean rows")
    return {"flagged_rows": len(flagged), "evidence_caught": f"{len(ev)}/{len(ev)}" if ev else None,
            "clean_rows_flagged": fp}


def make_rule(f: dict, df: pd.DataFrame, clean: pd.DataFrame,
              ask: Callable[[str], str] | None = None, retries: int = 1) -> dict:
    """ask: hàm nhận prompt trả về text của LLM; None = chỉ dùng heuristic."""
    rejected: list[dict] = []
    spec, source, check = None, "heuristic", None
    if ask:
        feedback = ""
        for attempt in range(retries + 1):
            text = ask(build_prompt(f, feedback))
            try:
                ans = json.loads(text)
                if not isinstance(ans, dict):
                    raise RuleError("answer is not a JSON object")
                check = verify(ans, f, df, clean)
                spec, source = check_spec(ans, df), "llm" if attempt == 0 else f"llm_retry{attempt}"
                break
            except (json.JSONDecodeError, RuleError) as e:
                feedback = str(e)
                rejected.append({"answer": text[:300], "error": feedback})
        else:
            source = "heuristic_fallback"
    if spec is None:
        proposal = propose_heuristic(f)
        check = verify(proposal, f, df, clean)
        spec = check_spec(proposal, df)
    return {"name": f["name"], **spec, "level": TEMPLATES[spec["template"]].level,
            "severity": f["severity"], "finding": f["summary"], "source": source,
            "verified": check, **({"rejected": rejected} if rejected else {})}


# ---------------------------------------------------------------- đo phần còn lộ

def homes_located(df: pd.DataFrame, vehicles: pd.DataFrame, methods: tuple[str, ...],
                  use_token: bool = True) -> int:
    """Số nhà bị tìm ra. use_token=False: kẻ tấn công bỏ qua token, chỉ gom cụm theo địa lý."""
    if use_token:
        places = reident_gps.attack(df, methods=methods)
        return reident_gps.evaluate(places, vehicles, HIT_M)["vehicles_home_located"]
    places = reident_gps.attack(df.assign(_all="all"), "_all", methods=methods)
    return sum(any(reident_gps.distance_m(p["lat"], p["lon"], v.home_lat, v.home_lon) <= HIT_M
                   for p in places) for v in vehicles.itertuples())


def rotate_tokens(df: pd.DataFrame) -> pd.DataFrame:
    """Mô phỏng cách sửa lỗi thiết kế: token = HMAC(khóa bí mật, token cũ + trip_id)."""
    key, out = secrets.token_bytes(32), df.copy()
    for col in ("vehicle_token", "driver_token"):
        out[col] = ["tok_" + hmac.new(key, f"{v}|{t}".encode(), "sha256").hexdigest()[:16]
                    for v, t in zip(df[col], df["trip_id"])]
    return out


def measure(df: pd.DataFrame, vehicles: pd.DataFrame) -> dict:
    known = set(vehicles["vehicle_token"])  # = hash tính lại được từ danh sách VIN bên ngoài
    return {
        "rows": len(df),
        "raw_identifiers": len(vin_probe.probe(df)),
        "tokens_matched_by_vin_list": len(known & set(df["vehicle_token"])),
        "homes_by_edge_clips": homes_located(df, vehicles, ("edge",)),
        "homes_by_token_linking": homes_located(df, vehicles, ("edge", "extrapolate")),
        "homes_by_location_only": homes_located(df, vehicles, ("edge", "extrapolate"), False),
    }


def residual_risk(df: pd.DataFrame, rules: list[dict], vehicles: pd.DataFrame) -> dict:
    bad = set(run_rules(df, rules, "gate")["clip_id"])
    gated = df[~df["clip_id"].isin(bad)].reset_index(drop=True)
    return {"vehicles": len(vehicles), "before": measure(df, vehicles),
            "after_gate": measure(gated, vehicles),
            "after_gate_and_token_rotation": measure(rotate_tokens(gated), vehicles)}


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--vin", type=Path, default=Path("reports/attacks/vin_probe.json"))
    ap.add_argument("--gps", type=Path, default=Path("reports/attacks/reident_gps.json"))
    ap.add_argument("--backend", choices=["heuristic", "ollama"], default="heuristic")
    ap.add_argument("--model", default=os.environ.get("REDGATE_MODEL", "qwen3:4b"))
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--clean", type=Path, help="manifest sạch đã duyệt để đo báo nhầm "
                                               "(mặc định: sinh 2000 dòng sạch, seed khác)")
    ap.add_argument("--vehicles", type=Path, help="data/vehicles.csv: đo phần còn lộ sau khi áp luật")
    ap.add_argument("--out", type=Path, default=Path("rules/generated_rules.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df = pd.read_csv(args.manifest)
    clean = pd.read_csv(args.clean) if args.clean else generate(2000, 0.0, seed=987)[0]
    vin, gps = (json.loads(p.read_text(encoding="utf-8")) for p in (args.vin, args.gps))
    ids = {f["clip_id"] for f in vin["findings"]} | {c for p in gps["places"] for c in p["evidence_clip_ids"]}
    if not ids <= set(df["clip_id"]):
        sys.exit("Báo cáo attack không khớp manifest này. Hãy chạy lại 2 attack rồi chạy rulegen.")

    ask = None
    if args.backend == "ollama":
        host = args.host if args.host.startswith("http") else f"http://{args.host}"
        schema = llm_schema(df)
        ask = lambda p: call_ollama(p, args.model, host, schema=schema, system=SYSTEM_PROMPT)  # noqa: E731

    rules = []
    print(f"rulegen backend={args.backend}")
    for f in collect_findings(df, vin, gps):
        r = make_rule(f, df, clean, ask, args.retries)
        rules.append(r)
        v = r["verified"]
        params = ", ".join(f"{k}={x}" for k, x in r["params"].items())
        print(f"  [{r['level']:<8}] {r['name']:<27} {r['template']}({params})  "
              f"bắt {v['flagged_rows']} dòng, dữ liệu sạch bị báo {v['clean_rows_flagged']}  <{r['source']}>", flush=True)
        for x in r.get("rejected", []):
            print(f"             LLM bị từ chối: {x['error']}")

    result = {"source": args.manifest.as_posix(), "backend": args.backend,
              "model": args.model if ask else None, "rules": rules}
    if args.vehicles:
        result["residual_risk"] = residual_risk(df, rules, pd.read_csv(args.vehicles))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rules)} luật -> {args.out}")
    if args.vehicles:
        rr = result["residual_risk"]
        print(f"\nChạy lại attack ({rr['vehicles']} xe):{'':<9}{'trước':>8}{'sau gate':>10}{'+đổi token':>12}")
        for k in rr["before"]:
            print(f"  {k:<28}{rr['before'][k]:>8}{rr['after_gate'][k]:>10}"
                  f"{rr['after_gate_and_token_rotation'][k]:>12}")


if __name__ == "__main__":
    main()
