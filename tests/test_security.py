"""One regression test per issue found in the security review."""
import io
import json
import subprocess
import sys

import pandas as pd
import pytest

from agent import recon
from agent.attacks import vin_probe
from redgate import sanitize as sz
from redgate.gen_manifest import generate, make_fleet, tokenize
from redgate.manifest_io import raw_kind, read_manifest
from redgate.rule_templates import load_rules, run_rules
from redgate.validate import DATASET, run, run_frame

KEY = "0123456789abcdef" * 4
PHONE = "0900000000"


@pytest.fixture(scope="module")
def data():
    df, truth = generate(rows=1500, vuln_rate=0.2, seed=5, fleet_size=8)
    v = pd.DataFrame(make_fleet(5, 8))
    v["vehicle_token"] = v["vin"].map(tokenize)
    return df, truth, v


@pytest.fixture
def clean():
    return generate(rows=200, vuln_rate=0.0, seed=1)[0]


def save(df, tmp_path, name="m.csv"):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


def run_cli(module, *args, env=None):
    import os
    return subprocess.run([sys.executable, "-m", module, *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", env={**os.environ, **(env or {})})


# 1. unapproved columns must not be released
def test_release_drops_unapproved_columns(data):
    df, _, v = data
    out = sz.sanitize(sz.gate(df, []).assign(driver_name="Test Person", driver_phone=PHONE),
                      sz.as_places(v), 1000, KEY.encode())
    assert set(out.columns) == set(sz.APPROVED_COLUMNS) - set(sz.TIMING_COLUMNS)


# 2. a malformed file must fail validation
@pytest.mark.parametrize("change, expected", [
    (lambda d: d.assign(driver_name="Test Person"), "schema:column_in_schema:driver_name"),
    (lambda d: d.drop(columns="blurred"), "schema:column_in_dataframe:blurred"),
    (lambda d: d.drop(columns="consent_id"), "schema:column_in_dataframe:consent_id"),
    (lambda d: d.drop(columns="clip_id"), "schema:column_in_dataframe:clip_id"),
])
def test_structural_problems_are_findings(clean, tmp_path, change, expected):
    found = run(save(change(clean), tmp_path))
    assert expected in set(found.loc[found["clip_id"] == DATASET, "vuln"])


@pytest.mark.parametrize("value", ["unknown", "", "False", "0"])
def test_unclear_blur_flag_counts_as_not_blurred(clean, tmp_path, value):
    found = run(save(clean.assign(blurred=value), tmp_path))
    assert (found["vuln"] == "not_blurred").sum() == len(clean)


def test_cli_exit_code_fails_on_bad_structure(clean, tmp_path):
    bad = save(clean.assign(driver_name="Test Person"), tmp_path)
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps({"rules": []}), encoding="utf-8")
    out = ["--out", tmp_path / "f.csv"]
    assert run_cli("redgate.validate", bad, *out).returncode == 1
    assert run_cli("redgate.validate", bad, "--rules", rules, *out).returncode == 1
    assert run_cli("redgate.validate", save(clean, tmp_path, "ok.csv"), *out).returncode == 0


# 3. the release must satisfy every handwritten rule, whatever the generated rules cover
def test_gate_blocks_every_planted_vulnerability(data):
    df, truth, _ = data
    gated = sz.gate(df, [])
    assert len(gated) and not set(gated["clip_id"]) & set(truth["clip_id"])
    assert run_frame(gated).empty


def test_gate_blocks_raw_identifier_in_any_column(clean):
    clean.loc[0, "sensor"] = PHONE
    assert clean.loc[0, "clip_id"] not in set(sz.gate(clean, [])["clip_id"])


def test_gate_refuses_malformed_manifest(clean):
    with pytest.raises(ValueError, match="blurred"):
        sz.gate(clean.drop(columns="blurred"), [])


def test_release_cli_end_to_end(data, tmp_path):
    df, truth, v = data
    m, places = save(df.assign(driver_phone=PHONE), tmp_path), save(v, tmp_path, "places.csv")
    out = tmp_path / "release.csv"
    args = [m, "--places", places, "--rules", "rules/generated_rules.json", "--out", out]
    assert run_cli("redgate.sanitize", *args, env={"REDGATE_KEY": "your-long-secret-key"}).returncode != 0
    assert not out.exists()
    r = run_cli("redgate.sanitize", *args, env={"REDGATE_KEY": KEY})
    assert r.returncode == 0, r.stderr
    rel = pd.read_csv(out, dtype=str)
    assert "driver_phone" not in rel and len(rel)
    assert not set(rel["clip_id"]) & set(truth["clip_id"])


# 4. raw identifiers must be found whatever their type or spelling
def test_probe_finds_column_of_only_phone_numbers(clean, tmp_path):
    df = read_manifest(save(clean.assign(driver_token=PHONE, contact=PHONE), tmp_path))
    hits = vin_probe.probe(df)
    assert {h["column"] for h in hits} == {"driver_token", "contact"} and len(hits) == 2 * len(clean)


@pytest.mark.parametrize("value, kind", [
    ("000ABCDEFGH123456", "vin"), ("000abcdefgh123456", "vin"), (" 000ABCDEFGH123456 ", "vin"),
    ("0900000000", "phone"), ("+84 900 000 000", "phone"), ("0900.000.000", "phone"),
    ("tok_0123456789abcdef", None), ("2026-09-01", None), (None, None), (900000000, None),
])
def test_raw_kind(value, kind):
    assert raw_kind(value) == kind


def test_lowercase_vin_is_found_and_linked_to_its_token(data):
    df, _, v = data
    df = df[df["vehicle_token"].str.startswith("tok_")].reset_index(drop=True)
    vin = v["vin"][0]
    df.loc[df.index[df["vehicle_token"] == tokenize(vin)][0], "vehicle_token"] = vin.lower()
    result = vin_probe.attack(df[df["driver_token"].str.startswith("tok_")], bench=False)
    assert result["token_schemes"]["vehicle_token"]["algo"] == "sha256"
    assert result["linkage"][0]["linked_clips"] > 1
    rule = [{"name": "r", "template": "no_raw_identifier", "params": {"column": "vehicle_token", "kind": "vin"}}]
    assert len(run_rules(df, rule)) == 1


# 5. guessable keys must be rejected
@pytest.mark.parametrize("key", ["", "short", "your-long-secret-key", "a" * 64, "abc123" * 10,
                                 "your-long-secret-key-0123456789abcdef", "<secret string, at least 32 characters>"])
def test_weak_keys_are_rejected(key):
    with pytest.raises(ValueError):
        sz.load_key(key)


def test_random_key_is_accepted():
    assert sz.load_key(KEY) == KEY.encode()


# 6. consent_id must not link trips
def test_shared_consent_id_does_not_link_trips(data):
    df, _, v = data
    df = sz.gate(df, [])
    df = df.assign(consent_id="cst_" + df["driver_token"].str[-8:])
    out = sz.sanitize(df, sz.as_places(v), 1000, KEY.encode())
    shown = out[out["lat"].notna()]
    assert shown["trip_id"].nunique() > 1
    assert (shown.groupby("consent_id")["trip_id"].nunique() == 1).all()
    assert not set(out["consent_id"].dropna()) & set(df["consent_id"])


# 7. raw samples must not be sent to another machine
@pytest.mark.parametrize("host", ["http://10.0.0.5:11434", "llm.example.com", "http://localhost@evil.example",
                                  "http://localhost.evil.example:11434", "file:///etc/passwd"])
def test_remote_llm_is_refused_before_any_request(clean, monkeypatch, host):
    monkeypatch.setattr(recon.urllib.request, "build_opener", lambda *a: pytest.fail("a request was made"))
    with pytest.raises(ValueError):
        recon.run_recon(clean, "ollama", host=host)


def test_remote_llm_needs_explicit_opt_in():
    assert recon.resolve_host("http://10.0.0.5:11434", allow_remote=True) == "http://10.0.0.5:11434"


@pytest.mark.parametrize("host, url", [
    ("localhost:11434", "http://localhost:11434"), ("http://127.0.0.1:11434/", "http://127.0.0.1:11434"),
    ("0.0.0.0:11434", "http://127.0.0.1:11434"), ("http://[::1]:11434", "http://[::1]:11434"),
])
def test_local_llm_is_allowed(host, url):
    assert recon.resolve_host(host) == url


def test_local_llm_bypasses_proxy(monkeypatch):
    seen = []

    class Opener:
        def open(self, req, timeout):
            return io.BytesIO(b'{"message": {"content": "ok"}}')

    monkeypatch.setattr(recon.urllib.request, "build_opener", lambda *h: seen.extend(h) or Opener())
    assert recon.call_ollama("p", "m", "http://localhost:11434") == "ok"
    assert len(seen) == 1 and seen[0].proxies == {}


# 8. attack output must not help recover a phone number
def test_attack_output_hides_phone_digits_and_tokens(data):
    df, _, v = data
    text = json.dumps(vin_probe.attack(df, bench=False))
    assert vin_probe.mask(PHONE, "phone") == "*" * 10
    assert not any(p in text or p[:3] + "*" in text for p in v["phone"])
    assert not any(x[3:] in text for x in v["vin"]) and not any(tokenize(p) in text for p in v["phone"])
