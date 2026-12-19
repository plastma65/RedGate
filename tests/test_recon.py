import json

import pytest

from agent.recon import EXPECTED, evaluate, parse_llm_output, run_recon
from redgate.gen_manifest import generate


@pytest.fixture(scope="module")
def df():
    data, _ = generate(rows=400, vuln_rate=0.0, seed=3)
    return data


def _cats(result):
    return {c["column"]: c["category"] for c in result["columns"]}


@pytest.mark.parametrize("rename", [False, True])
def test_heuristic_finds_identity_and_location(df, rename):
    cats = _cats(run_recon(df, backend="heuristic", rename=rename))
    for col in ["vehicle_token", "driver_token"]:
        assert cats[col] == "pii", col
    for col in ["lat", "lon"]:
        assert cats[col] == "location", col


def test_rename_maps_back_to_original_names(df):
    result = run_recon(df, backend="heuristic", rename=True)
    assert [c["column"] for c in result["columns"]] == list(df.columns)
    assert all(c["shown_as"].startswith("f_") for c in result["columns"])


def test_parse_llm_output_is_forgiving():
    text = '```json\n{"columns": [' \
           '{"column": "lat", "category": "location", "reason": "coords"},' \
           '{"column": "vin", "category": "secret", "reason": "?"}]}\n```'
    out = {c["column"]: c for c in parse_llm_output(text, ["lat", "vin", "size"])}
    assert out["lat"]["category"] == "location"
    assert out["vin"]["category"] == "unclassified"
    assert out["size"]["category"] == "unclassified"
    assert parse_llm_output("not json", ["a"])[0]["category"] == "unclassified"


def test_ollama_backend_hides_real_names_when_renamed(df):
    seen = {}

    def fake_llm(prompt):
        seen["prompt"] = prompt
        mapping = {f"f_{i:02d}": c for i, c in enumerate(df.columns)}
        cols = [{"column": k, "category": sorted(EXPECTED[v])[0], "reason": "x"}
                for k, v in mapping.items()]
        return json.dumps({"columns": cols})

    result = run_recon(df, backend="ollama", rename=True, llm_call=fake_llm)
    assert "vehicle_token" not in seen["prompt"] and "f_02" in seen["prompt"]
    e = evaluate(result["columns"])
    assert e["accuracy"] == 1.0 and e["critical_recall"] == 1.0


def test_response_schema_forces_every_column():
    from agent.recon import response_schema
    arr = response_schema(["a", "b", "c"])["properties"]["columns"]
    assert arr["minItems"] == arr["maxItems"] == 3
    assert arr["items"]["properties"]["column"]["enum"] == ["a", "b", "c"]


def test_ollama_retries_columns_the_llm_skipped(df):
    calls = []

    def lazy_llm(prompt):
        calls.append(prompt)
        cols = list(df.columns)
        # skip the last 2 columns at first (a real qwen3:4b failure with size_bytes, checksum)
        keep = cols[:-2] if len(calls) == 1 else [c for c in cols if f"\"{c}\"" in prompt]
        return json.dumps({"columns": [
            {"column": c, "category": sorted(EXPECTED[c])[0], "reason": "x"} for c in keep]})

    result = run_recon(df, backend="ollama", llm_call=lazy_llm)
    assert len(calls) == 2
    assert "size_bytes" in calls[1] and "vehicle_token" not in calls[1]
    src = {c["column"]: c["source"] for c in result["columns"]}
    assert src["size_bytes"] == src["checksum"] == "llm_retry1"
    assert src["lat"] == "llm"
    assert evaluate(result["columns"])["accuracy"] == 1.0


def test_ollama_falls_back_to_heuristic_when_llm_keeps_failing(df):
    result = run_recon(df, backend="ollama", llm_call=lambda p: "sorry", retries=1)
    cats = _cats(result)
    assert all(c["source"] == "heuristic_fallback" for c in result["columns"])
    assert cats["vehicle_token"] == "pii" and cats["lat"] == "location"
