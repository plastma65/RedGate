"""Rulegen: turn attack results into Pandera rules, then verify those rules automatically.

Loop for every finding:
  1. propose   the heuristic or the LLM picks one template from redgate/rule_templates.py + parameters
  2. verify    valid parameters? catches every evidence clip? no false alarms on clean data?
  3. on failure, send the reason back to the LLM (--retries times), then fall back to the heuristic
Finally, quarantine the rows that break gate rules and rerun the attacks to measure what still leaks.

The LLM writes no code and never sees raw values (only counts and column names).

Run (after both attacks):
  python -m agent.rulegen data/manifest.csv --vehicles data/vehicles.csv
  python -m agent.rulegen data/manifest.csv --backend ollama --vehicles data/vehicles.csv
  python -m redgate.validate data/manifest.csv --rules rules/generated_rules.json --truth data/ground_truth.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

from agent.attacks import reident_gps, vin_probe
from agent.recon import call_ollama, resolve_host
from redgate.gen_manifest import generate
from redgate.config import add_config_argument
from redgate.manifest_io import open_manifest, read_manifest
from redgate.sanitize import rotate_tokens
from redgate.rule_templates import TEMPLATES, RuleError, check_spec, param_options, run_rules

SYSTEM_PROMPT = (
    "You are a data-security engineer. A red team attacked the metadata manifest of an "
    "autonomous-vehicle data pipeline. For one finding, choose the single rule template that "
    "stops it and fill in its parameters from the facts given. Answer only with JSON."
)
HIT_M = 300
USUAL_COLUMN = {"vin": "vehicle_token", "phone": "driver_token"}


# ---------------------------------------------------------------- attack report -> finding

def collect_findings(df: pd.DataFrame, vin: dict, gps: dict) -> list[dict]:
    """Merge attack reports into findings. `name` equals the ground-truth vulnerability name, if any."""
    out = []
    schemes = vin["token_schemes"]
    groups: dict[tuple[str, str], list[str]] = {}
    for f in vin["findings"]:
        groups.setdefault((f["column"], f["kind"]), []).append(f["clip_id"])
    for (col, kind), ids in sorted(groups.items()):
        s = schemes.get(col)
        fmt = f"Normal values are '{s['prefix']}' + {s['hex_len']} hex characters." if s else ""
        out.append({
            # one name per column, so findings of the same kind stay apart
            "name": vin_probe.KIND_TO_VULN[kind] + ("" if col == USUAL_COLUMN[kind] else f"_{col}"),
            "type": "raw_identifier", "severity": "high",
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


# ---------------------------------------------------------------- rule proposal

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
        # round up to the next minute, strictly above all the evidence
        cut = 60 * (math.floor(x["max_seconds_from_edge"] / 60) + 1)
        return {"template": "trip_edge_trim", "params": {"cut_s": cut}}
    if f["type"] == "linkable_trips":
        return {"template": "max_trips_per_token", "params": {"column": x["column"], "max_trips": 1}}
    raise ValueError(f"unknown finding type: {f['type']}")


def llm_schema(df: pd.DataFrame) -> dict:
    """JSON schema: one branch per template, with the same parameter limits as check_spec."""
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


# ---------------------------------------------------------------- verification

def verify(spec: dict, f: dict, df: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """Raise RuleError if the rule is unusable. Row findings need a gate rule that catches all evidence
    without false alarms; design findings need an advisory rule that really fires on the data."""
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
    column = spec["params"].get("column")
    # the clean reference cannot test a column that only exists in this manifest
    fp = len(run_rules(clean, rule, None)) if column is None or column in clean else None
    if want == "gate" and fp:
        raise RuleError(f"the rule wrongly rejects {fp} of {len(clean)} known-clean rows")
    return {"flagged_rows": len(flagged), "evidence_caught": f"{len(ev)}/{len(ev)}" if ev else None,
            "clean_rows_flagged": fp}


def make_rule(f: dict, df: pd.DataFrame, clean: pd.DataFrame,
              ask: Callable[[str], str] | None = None, retries: int = 1) -> dict:
    """ask: function taking a prompt and returning the LLM's text; None = heuristic only."""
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


# ---------------------------------------------------------------- residual leakage

def homes_located(df: pd.DataFrame, vehicles: pd.DataFrame, methods: tuple[str, ...],
                  use_token: bool = True) -> int:
    """Number of homes found. use_token=False: the attacker ignores tokens and clusters by geography."""
    if use_token:
        places = reident_gps.attack(df, methods=methods)
        return reident_gps.evaluate(places, vehicles, HIT_M)["vehicles_home_located"]
    places = reident_gps.attack(df.assign(_all="all"), "_all", methods=methods)
    return sum(any(reident_gps.distance_m(p["lat"], p["lon"], v.home_lat, v.home_lon) <= HIT_M
                   for p in places) for v in vehicles.itertuples())


def measure(df: pd.DataFrame, vehicles: pd.DataFrame) -> dict:
    known = set(vehicles["vehicle_token"])  # = hashes recomputed from an external VIN list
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
            "after_gate_and_token_rotation": measure(rotate_tokens(gated, secrets.token_bytes(32)), vehicles)}


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--vin", type=Path, default=Path("reports/attacks/vin_probe.json"))
    ap.add_argument("--gps", type=Path, default=Path("reports/attacks/reident_gps.json"))
    ap.add_argument("--backend", choices=["heuristic", "ollama"], default="heuristic")
    ap.add_argument("--model", default=os.environ.get("REDGATE_MODEL", "qwen3:4b"))
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    ap.add_argument("--allow-remote-llm", action="store_true", help="allow an Ollama host on another machine")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--clean", type=Path, help="approved clean manifest for false-alarm checks "
                                               "(default: generate 2000 clean rows with another seed)")
    ap.add_argument("--vehicles", type=Path, help="data/vehicles.csv: measure what still leaks after the rules")
    ap.add_argument("--out", type=Path, default=Path("rules/generated_rules.json"))
    add_config_argument(ap)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df, config = open_manifest(args, ["clip_id", "trip_id", "vehicle_token", "trip_offset_s", "trip_duration_s",
                                      "lat", "lon"])
    clean = read_manifest(args.clean, config) if args.clean else generate(2000, 0.0, seed=987)[0]
    vin, gps = (json.loads(p.read_text(encoding="utf-8")) for p in (args.vin, args.gps))
    ids = {f["clip_id"] for f in vin["findings"]} | {c for p in gps["places"] for c in p["evidence_clip_ids"]}
    if not ids <= set(df["clip_id"]):
        sys.exit("The attack reports do not match this manifest. Rerun both attacks, then rulegen.")

    ask = None
    if args.backend == "ollama":
        try:
            host = resolve_host(args.host, args.allow_remote_llm)
        except ValueError as e:
            sys.exit(str(e))
        schema = llm_schema(df)
        ask = lambda p: call_ollama(p, args.model, host, schema=schema, system=SYSTEM_PROMPT,  # noqa: E731
                                    allow_remote=args.allow_remote_llm)

    rules = []
    print(f"rulegen backend={args.backend}")
    for f in collect_findings(df, vin, gps):
        r = make_rule(f, df, clean, ask, args.retries)
        rules.append(r)
        v = r["verified"]
        params = ", ".join(f"{k}={x}" for k, x in r["params"].items())
        clean_flags = "?" if v["clean_rows_flagged"] is None else v["clean_rows_flagged"]
        print(f"  [{r['level']:<8}] {r['name']:<27} {r['template']}({params})  "
              f"catches {v['flagged_rows']} rows, flags {clean_flags} clean rows  <{r['source']}>", flush=True)
        for x in r.get("rejected", []):
            print(f"             LLM answer rejected: {x['error']}")

    result = {"source": args.manifest.as_posix(), "backend": args.backend,
              "model": args.model if ask else None, "rules": rules}
    if args.vehicles:
        result["residual_risk"] = residual_risk(df, rules, pd.read_csv(args.vehicles, dtype={"vehicle_token": str}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rules)} rules -> {args.out}")
    if args.vehicles:
        rr = result["residual_risk"]
        print(f"\nAttacks rerun ({rr['vehicles']} vehicles):{'':<6}{'before':>8}{'gated':>10}{'+rotation':>12}")
        for k in rr["before"]:
            print(f"  {k:<28}{rr['before'][k]:>8}{rr['after_gate'][k]:>10}"
                  f"{rr['after_gate_and_token_rotation'][k]:>12}")


if __name__ == "__main__":
    main()
