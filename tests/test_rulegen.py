import json

import pandas as pd
import pytest

from agent import rulegen
from agent.attacks import reident_gps, vin_probe
from redgate.gen_manifest import generate, make_fleet, tokenize
from redgate.rule_templates import RuleError, check_spec, run_rules
from redgate.validate import score

SEED, ROWS, FLEET = 5, 1500, 8


@pytest.fixture(scope="module")
def data():
    df, truth = generate(rows=ROWS, vuln_rate=0.15, seed=SEED, fleet_size=FLEET)
    clean, _ = generate(rows=500, vuln_rate=0.0, seed=99)
    findings = rulegen.collect_findings(
        df, vin_probe.attack(df, bench=False), {"places": reident_gps.attack(df)})
    return df, truth, clean, findings


@pytest.fixture(scope="module")
def rules(data):
    df, _, clean, findings = data
    return [rulegen.make_rule(f, df, clean) for f in findings]


def _finding(data, name):
    return next(f for f in data[3] if f["name"] == name)


def test_rules_generalize_to_unseen_manifest(rules):
    """Rules learned from seed 5 must catch all 3 matching vulnerabilities on an unseen manifest."""
    df, truth = generate(rows=2000, vuln_rate=0.2, seed=321)
    names = {"raw_vin", "raw_driver_id", "trip_edge_not_trimmed"}
    s = score(run_rules(df, rules), truth[truth["vuln"].isin(names)])
    assert set(s["vuln"]) == names
    assert (s["recall"] == 1.0).all() and (s["precision"] == 1.0).all(), s


def test_gate_removes_direct_leaks_but_not_design_flaws(data, rules):
    df = data[0]
    vehicles = pd.DataFrame(make_fleet(SEED, FLEET))
    vehicles["vehicle_token"] = vehicles["vin"].map(tokenize)
    rr = rulegen.residual_risk(df, rules, vehicles)
    assert rr["before"]["raw_identifiers"] > 0
    assert rr["after_gate"]["raw_identifiers"] == 0
    assert rr["after_gate"]["homes_by_edge_clips"] == 0
    assert rr["after_gate"]["tokens_matched_by_vin_list"] == FLEET  # gate rules cannot fix weak tokens
    assert rr["after_gate_and_token_rotation"]["tokens_matched_by_vin_list"] == 0


@pytest.mark.parametrize("spec", [
    {"template": "exec", "params": {"code": "import os"}},
    {"template": "trip_edge_trim", "params": {"cut_s": 0}},
    {"template": "trip_edge_trim", "params": {"cut_s": "120"}},
    {"template": "token_format", "params": {"column": "no_such_column", "hex_len": 16}},
    {"template": "token_format", "params": {"column": "vehicle_token"}},
    {"template": "max_decimals", "params": {"column": "vehicle_token", "decimals": 3}},
])
def test_bad_specs_are_rejected(data, spec):
    with pytest.raises(RuleError):
        check_spec(spec, data[0])


def test_missing_value_fails_token_format(data):
    df = data[2].copy()
    df.loc[0, "vehicle_token"] = None
    rule = {"name": "r", "template": "token_format", "params": {"column": "vehicle_token", "hex_len": 16}}
    assert list(run_rules(df, [rule])["clip_id"]) == [df.loc[0, "clip_id"]]


def test_llm_gets_feedback_then_succeeds(data):
    df, _, clean, _ = data
    f = _finding(data, "trip_edge_not_trimmed")
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        cut = 600 if len(prompts) == 1 else 120  # 600s also blocks clean data
        return json.dumps({"template": "trip_edge_trim", "params": {"cut_s": cut}, "reason": "x"})

    r = rulegen.make_rule(f, df, clean, llm)
    assert r["source"] == "llm_retry1" and r["params"] == {"cut_s": 120}
    assert "known-clean" in prompts[1]


def test_llm_garbage_falls_back_to_heuristic(data):
    df, _, clean, _ = data
    r = rulegen.make_rule(_finding(data, "raw_vin"), df, clean, lambda p: "sorry", retries=1)
    assert r["source"] == "heuristic_fallback" and r["template"] == "token_format"
    assert len(r["rejected"]) == 2


def test_prompt_never_contains_raw_identifiers(data):
    df, _, _, findings = data
    raw = {h["value"] for h in vin_probe.probe(df)}
    text = "".join(rulegen.build_prompt(f) for f in findings)
    assert raw and not any(v in text for v in raw)
