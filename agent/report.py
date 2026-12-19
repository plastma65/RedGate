"""Report: combine recon + attacks + rulegen into a Markdown pentest report.

Every number comes straight from the result files or is recomputed from the manifest. No LLM writes
any of it, so the report cannot invent figures. Raw VINs/phones, home coordinates and tokens are never
printed.

Run (after both attacks and rulegen --vehicles):
  python -m agent.report data/manifest.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from agent.recon import classify_heuristic
from agent.rulegen import collect_findings
from redgate.config import DEFAULT, Config, add_config_argument
from redgate.manifest_io import open_manifest
from redgate.rule_templates import run_rules
from redgate.validate import run_frame as run_manual_rules

SEVERITY = {"high": "High", "medium": "Medium"}
ORDER = list(SEVERITY)
CWE = {
    "359": "CWE-359 (exposure of private personal information)",
    "759": "CWE-759 (one-way hash without a salt)",
    "1230": "CWE-1230 (exposure of sensitive information through metadata)",
}
CATEGORY = {"pii": "Identifiers / pseudonymous tokens", "location": "Location",
            "quasi_identifier": "Re-identifying when combined", "governance": "Governance, compliance"}
BLOCKED, FIX_PIPELINE, REDUCED = "Blocked by a rule", "Pipeline fix needed", "Reducible, not eliminated"

# Handwritten text per finding type; build_findings() fills in the numbers.
TEXT = {
    "raw_identifier": {
        "title": "Raw {kind} in column `{column}`", "cwe": ["359"],
        "impact": "Anyone who can read the manifest learns the identity at once. One raw value also exposes "
                  "the other clips of the same vehicle/driver, even those already tokenized.",
        "fix": "Tokenize in the vehicle or at the ingestion gateway. Delete raw values already stored, "
               "including in backups and logs."},
    "weak_token": {
        "title": "Tokens in `{column}` are reversible", "cwe": ["759", "359"],
        "impact": "The tokens are not real pseudonyms: anyone with a list of VINs or phone numbers can "
                  "recompute them and find every related clip.",
        "fix": "Use HMAC with a secret key held in a KMS, with a key rotation plan, then regenerate all old "
               "tokens. A public salt is not enough, because phone numbers can still be exhausted."},
    "trip_edge": {
        "title": "Clips close to trip start/end are not trimmed", "cwe": ["1230", "359"],
        "impact": "These clips were recorded just after leaving or just before reaching a parking place. "
                  "Combining the trips of one vehicle reveals the home or workplace.",
        "fix": "Trim trip ends before upload and keep the rule below as a second layer."},
    "linkable_trips": {
        "title": "Fixed tokens link every trip of a vehicle", "cwe": ["1230"],
        "impact": "Even with trimmed trip ends, extrapolating many trips that share a token still finds the "
                  "home and workplace.",
        "fix": "Issue a different token per trip. Do any work that needs trip linking in a separate, "
               "access-controlled system."},
    "location_only": {
        "title": "Location alone still reveals homes", "cwe": ["1230"],
        "impact": "Clustering extrapolated trip ends by geography finds homes without knowing which vehicle "
                  "made the trip. Rotating tokens does not stop this.",
        "fix": "Release data through `redgate.sanitize`: it removes locations inside protected zones around "
               "sensitive places, displaces each zone center with a secret key, and drops `trip_offset_s` "
               "and `trip_duration_s`."},
}


def load(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"Missing {path}. Run both attacks and `agent.rulegen --vehicles` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def check_fresh(df: pd.DataFrame, vin: dict, gps: dict, rules: dict) -> None:
    """Result files must belong to this manifest, otherwise the report would mix in stale numbers."""
    ids = ({f["clip_id"] for f in vin["findings"]}
           | {c for p in gps["places"] for c in p["evidence_clip_ids"]})
    if not ids <= set(df["clip_id"]):
        raise ValueError("the attack reports do not match the manifest")
    if "residual_risk" not in rules:
        raise ValueError("the rules file lacks residual_risk, run rulegen with --vehicles")
    if rules["residual_risk"]["before"]["rows"] != len(df):
        raise ValueError("the rules file was generated from another manifest")
    for r in rules["rules"]:
        now = run_rules(df, [r], None)["clip_id"].nunique()
        if now != r["verified"]["flagged_rows"]:
            raise ValueError(f"rule {r['name']} catches {now} rows, the rules file says {r['verified']['flagged_rows']}")


def build_findings(df: pd.DataFrame, vin: dict, gps: dict, rules: dict) -> list[dict]:
    rr = rules["residual_risk"]
    n = rr["vehicles"]
    by_name = {r["name"]: r for r in rules["rules"]}
    out = []
    for f in collect_findings(df, vin, gps):
        x, kind, ev = f["facts"], f["type"], []
        fill = {"column": x.get("column"), "kind": {"vin": "VIN", "phone": "phone number"}.get(x.get("kind"))}
        if kind == "raw_identifier":
            links = [l for l in vin["linkage"] if l["column"] == x["column"] and l["kind"] == x["kind"]]
            ev.append(f"{len(f['evidence'])} rows contain a raw value, {len(links)} distinct values in total.")
            if links:
                top = max(links, key=lambda l: l["linked_clips"])
                ev.append(f"Worst case: one value exposes {top['linked_clips']} clips "
                          f"from {top['linked_trips']} trips.")
        elif kind == "weak_token":
            ev.append(f"Token = `{x['prefix']}` + first {x['hex_len']} hex characters of {x['algo']}, unsalted; "
                      f"confirmed by {x['confirmed_by']} rows holding a raw value.")
            if x["column"] == "vehicle_token":
                ev.append(f"A VIN list matches {rr['before']['tokens_matched_by_vin_list']}/{n} vehicles.")
            if x["column"] == "driver_token" and "dictionary_attack" in vin:
                d = vin["dictionary_attack"]
                ev.append(f"Trying all {d['space']:,} phone numbers takes about "
                          f"{d['est_minutes_single_core_python']} minutes on 1 CPU core (estimated from the measured rate).")
        elif kind == "trip_edge":
            ev.append(f"{len(f['evidence'])} evidence clips, at most {x['max_seconds_from_edge']} seconds "
                      "from a trip end.")
            ev.append(f"These clips alone reveal the homes of {rr['before']['homes_by_edge_clips']}/{n} vehicles.")
        elif kind == "linkable_trips":
            ev.append(f"After trip-end clips are blocked, the homes of "
                      f"{rr['after_gate']['homes_by_token_linking']}/{n} vehicles are still found.")
        out.append({**f, **TEXT[kind], "title": TEXT[kind]["title"].format(**fill),
                    "evidence_text": ev, "rule": by_name.get(f["name"])})
    left = rr["after_gate_and_token_rotation"]["homes_by_location_only"]
    if left:
        out.append({"name": "location_only", "type": "location_only", "severity": "medium", "evidence": [],
                    **TEXT["location_only"], "rule": None,
                    "evidence_text": [f"With rules applied and tokens rotated per trip, the homes of {left}/{n} "
                                      "vehicles are still found."]})
    out.sort(key=lambda f: ORDER.index(f["severity"]))
    for i, f in enumerate(out, 1):
        f["id"] = f"RG-{i:02d}"
    return out


def status(f: dict) -> str:
    if f["rule"] is None:
        return REDUCED
    return BLOCKED if f["rule"]["level"] == "gate" else FIX_PIPELINE


def table(head: list[str], rows: list[list]) -> str:
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(esc, r)) + " |" for r in rows])


def render(df: pd.DataFrame, vin: dict, gps: dict, rules: dict, manual: pd.DataFrame,
           source: str, sha256: str, today: date, sweep: dict | None = None,
           config: Config = DEFAULT, synthetic: bool = False) -> str:
    fs, rr = build_findings(df, vin, gps, rules), rules["residual_risk"]
    n, b, g, t = rr["vehicles"], rr["before"], rr["after_gate"], rr["after_gate_and_token_rotation"]
    count = {s: sum(f["severity"] == s for f in fs) for s in SEVERITY}
    out = [
        "# Pentest report: autonomous-vehicle data manifest (RedGate)",
        f"{today.isoformat()}." + (" **Synthetic data**, not from any manufacturer." if synthetic else ""),
        "## 1. Summary",
        f"With read access to the manifest alone ({len(df):,} clips, {n} vehicles), an attacker finds the homes of "
        f"**{b['homes_by_token_linking']}/{n} vehicles** and {b['raw_identifiers']} rows with raw VINs or phone numbers.",
        f"{len(fs)} findings: " + ", ".join(f"{c} {SEVERITY[s].lower()}" for s, c in count.items() if c) + ".",
        f"The generated rules remove {b['rows'] - g['rows']} rows and bring raw identifiers down to {g['raw_identifiers']}. "
        f"But blocking rows does not fix design flaws: after blocking, {g['homes_by_token_linking']}/{n} homes are "
        f"still exposed, and even with rotated tokens {t['homes_by_location_only']}/{n} are exposed by location alone.",
        table(["ID", "Finding", "Severity", "Status"],
              [[f["id"], f["title"], SEVERITY[f["severity"]], status(f)] for f in fs]),
        "## 2. Scope and method",
        f"- Target: `{source}`, SHA-256 `{sha256}`.\n"
        "- Assumption: the attacker can read the manifest, but has no video/lidar and no internal keys.\n"
        "- Steps: classify columns, find raw identifiers and break tokens (`vin_probe`), locate homes from GPS "
        "(`reident_gps`), generate rules, apply them, then attack again.\n"
        f"- A home counts as exposed when a located place is within {gps['radius_m']:.0f} m of it.\n"
        "- **High**: leaks from values written in the manifest, needing only simple matching. "
        "**Medium**: requires extrapolating positions that are not in the manifest.",
    ]
    if config.columns:
        out.append("Column names (this report uses the RedGate names):")
        out.append(table(["RedGate", "In the file"], [[f"`{k}`", f"`{v}`"] for k, v in config.columns.items()]))
    out.append("Sensitive columns (heuristic classification):")
    cats: dict[str, list[str]] = {}
    for c in classify_heuristic(df):
        cats.setdefault(c["category"], []).append(f"`{c['column']}`")
    out.append(table(["Group", "Columns"], [[v, ", ".join(cats[k])] for k, v in CATEGORY.items() if k in cats]))

    out.append("## 3. Findings")
    for f in fs:
        out.append(f"### {f['id']}. {f['title']}")
        lines = [f"- **Severity:** {SEVERITY[f['severity']]}. **Status:** {status(f)}.",
                 f"- **Weakness:** {', '.join(CWE[c] for c in f['cwe'])}.",
                 f"- **Evidence:** {' '.join(f['evidence_text'])}"]
        if f["evidence"]:
            lines.append("- **Sample clips:** " + ", ".join(f"`{c}`" for c in sorted(f["evidence"])[:3]) + ".")
        lines += [f"- **Impact:** {f['impact']}", f"- **Fix:** {f['fix']}"]
        r = f["rule"]
        if r:
            params = ", ".join(f"{k}={v}" for k, v in r["params"].items())
            v = r["verified"]
            if r["level"] != "gate":
                note = "warns only, blocks nothing"
            elif v["clean_rows_flagged"] is None:
                note = "not tested on clean data, which lacks this column"
            else:
                note = f"{v['clean_rows_flagged']} false alarms on clean data"
            lines.append(f"- **Rule:** `{r['template']}({params})`, catches {v['flagged_rows']} rows, {note}.")
        out.append("\n".join(lines))

    labels = {
        "rows": "Clips remaining", "raw_identifiers": "Rows with raw identifiers",
        "tokens_matched_by_vin_list": "Vehicles matched by a VIN list",
        "homes_by_edge_clips": "Homes exposed by trip-end clips",
        "homes_by_token_linking": "Homes exposed by linking trips through tokens",
        "homes_by_location_only": "Homes exposed by location alone"}
    out += ["## 4. Attacks rerun after the rules",
            table(["Metric", "Before", "After blocking rows", "Plus per-trip tokens"],
                  [[label, b[k], g[k], t[k]] for k, label in labels.items()]),
            "The last column is a simulation: tokens are replaced by HMAC with a random key, different per trip."]

    if sweep:
        by = {(r["variant"], r["radius_m"]): r for r in sweep["results"]}
        radii = sorted({r for v, r in by if v == "displaced"})
        pct = lambda x: f"{x:.0%}"  # noqa: E731
        out += ["### Hiding locations around sensitive places",
                f"Measured separately on {sweep['vehicles']} synthetic vehicles. The attacker is assumed to link every "
                f"trip of a vehicle, know the radius and guess optimally; a hit is within {sweep['hit_m']} m of home.",
                table(["Radius (m)", "Clips keeping location", "Homes exposed: secret displaced center",
                       "Homes exposed: center on the place*"],
                      [[r, pct(by["displaced", r]["clips_with_location"]), pct(by["displaced", r]["home_rate"]),
                        pct(by["centered", r]["home_rate"])] for r in radii]),
                "*The naive approach, for comparison: knowing the radius is enough to work back to the home. Clips that "
                "lose their location are still released, only unlinked from their trip."]

    auto = {r["name"] for r in rules["rules"]}
    rest = manual[~manual["vuln"].isin(auto)]["vuln"].value_counts()
    out.append("## 5. Other violations found by the handwritten rules")
    if len(rest):
        out += ["These have no attack scenario yet, so their severity is not rated.",
                table(["Rule", "Clips"], [[f"`{k}`", v] for k, v in rest.items()])]
    else:
        out.append("No other violations.")
    if config.unchecked_rules():
        out.append("**Not checked**, because the configuration turned these rules off or declared their columns "
                   "missing: " + ", ".join(f"`{r}`" for r in config.unchecked_rules()) + ".")

    todo = {BLOCKED: "Enable the rules at the ingestion gate and fix the source",
            FIX_PIPELINE: "Change how tokens are created",
            REDUCED: "Release data with locations hidden; choose the radius from the table in section 4"}
    steps = [(a, [f["id"] for f in fs if status(f) == s]) for s, a in todo.items()]
    out += ["## 6. Recommended order of work",
            "\n".join(f"{i}. {a} ({', '.join(ids)})." for i, (a, ids) in
                      enumerate([s for s in steps if s[1]], 1)),
            "## 7. Limitations",
            ("- The data is synthetic and routes are straight lines, so home exposure is higher than in reality. "
             "Measure again on real driving data before basing decisions on these numbers.\n" if synthetic else "")
            + "- Only 2 attack scenarios, on metadata. Image/lidar content, bucket permissions and APIs were not tested.\n"
            f"- \"{BLOCKED}\" means the rule was verified on test data, not that it is deployed."]
    return "\n\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--vin", type=Path, default=Path("reports/attacks/vin_probe.json"))
    ap.add_argument("--gps", type=Path, default=Path("reports/attacks/reident_gps.json"))
    ap.add_argument("--rules", type=Path, default=Path("rules/generated_rules.json"))
    ap.add_argument("--sweep", type=Path, default=Path("docs/privacy_sweep.json"),
                    help="agent.privacy_sweep results (section skipped if missing)")
    ap.add_argument("--out", type=Path, default=Path("docs/pentest_report.md"))
    ap.add_argument("--synthetic", action="store_true", help="state in the report that the data is synthetic")
    add_config_argument(ap)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df, config = open_manifest(args, ["clip_id", "trip_id", "vehicle_token"])
    vin, gps, rules = load(args.vin), load(args.gps), load(args.rules)
    try:
        check_fresh(df, vin, gps, rules)
    except ValueError as e:
        sys.exit(f"Stale results: {e}. Rerun both attacks and rulegen on this manifest.")
    text = render(df, vin, gps, rules, run_manual_rules(df, config), args.manifest.as_posix(),
                  hashlib.sha256(args.manifest.read_bytes()).hexdigest(), date.today(),
                  load(args.sweep) if args.sweep.exists() else None, config, args.synthetic)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Report written -> {args.out}")


if __name__ == "__main__":
    main()
