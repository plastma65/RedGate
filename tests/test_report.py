import copy
import re
from datetime import date

import pandas as pd
import pytest

from agent import report, rulegen
from agent.attacks import reident_gps, vin_probe
from redgate.gen_manifest import generate, make_fleet, tokenize
from redgate.validate import run

SEED, ROWS, FLEET = 5, 1500, 8


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("m") / "manifest.csv"
    generate(rows=ROWS, vuln_rate=0.15, seed=SEED, fleet_size=FLEET)[0].to_csv(path, index=False)
    df = pd.read_csv(path)
    clean, _ = generate(rows=500, vuln_rate=0.0, seed=99)
    vehicles = pd.DataFrame(make_fleet(SEED, FLEET))
    vehicles["vehicle_token"] = vehicles["vin"].map(tokenize)
    vin, gps = vin_probe.attack(df), {"places": reident_gps.attack(df), "radius_m": 300}
    rs = [rulegen.make_rule(f, df, clean) for f in rulegen.collect_findings(df, vin, gps)]
    rules = {"rules": rs, "residual_risk": rulegen.residual_risk(df, rs, vehicles)}
    text = report.render(df, vin, gps, rules, run(path), "manifest.csv", "ab" * 32, date(2026, 12, 20))
    return df, vin, gps, rules, text, vehicles


def test_report_leaks_no_identifier_token_or_coordinate(data):
    df, vin, gps, _, text, vehicles = data
    secrets = ({h["value"] for h in vin_probe.probe(df)} | set(vehicles["vin"]) | set(vehicles["phone"])
               | {f["masked"] for f in vin["findings"]} | set(vehicles["vehicle_token"]) | set(df["driver_token"])
               | {str(p[k]) for p in gps["places"] for k in ("lat", "lon")})
    assert not [s for s in secrets if s in text]


def test_every_finding_is_reported_with_its_rule(data):
    df, vin, gps, rules, text, _ = data
    fs = report.build_findings(df, vin, gps, rules)
    assert {r["name"] for r in rules["rules"]} <= {f["name"] for f in fs}
    assert all(f["rule"] for f in fs if f["name"] != "location_only")
    assert all(f"### {f['id']}. {f['title']}" in text for f in fs)
    assert "None" not in text and not re.search(r"\bnan\b", text, re.I)


def test_numbers_come_from_the_results(data):
    df, _, _, rules, text, _ = data
    b = rules["residual_risk"]["before"]
    assert f"**{b['homes_by_token_linking']}/{FLEET} vehicles**" in text
    assert f"| Rows with raw identifiers | {b['raw_identifiers']} | 0 | 0 |" in text


def test_stale_inputs_are_refused(data):
    df, vin, gps, rules, _, _ = data
    report.check_fresh(df, vin, gps, rules)
    other, _ = generate(rows=ROWS, vuln_rate=0.15, seed=77, fleet_size=FLEET)
    with pytest.raises(ValueError):
        report.check_fresh(other, vin, gps, rules)
    old = copy.deepcopy(rules)
    old["rules"][0]["verified"]["flagged_rows"] += 1
    with pytest.raises(ValueError):
        report.check_fresh(df, vin, gps, old)
