"""A manifest with other column names, absent columns and another policy must work end to end."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from redgate import sanitize as sz
from redgate.config import COLUMNS, DEFAULT, RULE_COLUMNS, ConfigError, load_config
from redgate.gen_manifest import VULNS, generate, make_fleet, tokenize
from redgate.manifest_io import read_manifest
from redgate.schemas.manifest_schema import build_manifest_schema
from redgate.validate import DATASET, run

EXAMPLE = Path("redgate.example.toml")
KEY = "0123456789abcdef" * 4
PHONE = "0900000000"


def foreign(df):
    """Rewrite a sample manifest so that it matches redgate.example.toml."""
    cfg = load_config(EXAMPLE)
    df = df.assign(
        vehicle_token=df["vehicle_token"].str.replace(r"^tok_(.{12}).*", r"car-\1", regex=True),
        driver_token=df["driver_token"].str.replace(r"^tok_(.{12}).*", r"drv-\1", regex=True),
        consent_id=df["consent_id"].str.replace("cst_", "consent-"),
        purpose="training",
        storage_uri=df["storage_uri"].str.replace("s3://av-ingest-internal/", "gs://fleet-internal/"),
        storage_region=df["storage_region"].replace(
            {"ap-southeast-1-vn": "europe-west3", "vn-hanoi-1": "europe-west3"}),
        weather="rain")
    return df.drop(columns=list(cfg.missing)).rename(columns=cfg.columns)


def save(df, path):
    df.to_csv(path, index=False)
    return path


def toml(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture(scope="module")
def data():
    df, truth = generate(rows=1500, vuln_rate=0.2, seed=5, fleet_size=8)
    v = pd.DataFrame(make_fleet(5, 8))
    v["vehicle_token"] = "car-" + v["vin"].map(tokenize).str[4:16]
    return foreign(df), truth, v


def test_names_stay_in_sync():
    assert set(RULE_COLUMNS) == set(VULNS)
    assert list(build_manifest_schema().columns) == COLUMNS


def test_foreign_manifest_gets_the_same_findings(data, tmp_path):
    df, truth, _ = data
    cfg = load_config(EXAMPLE)
    found = run(save(df, tmp_path / "m.csv"), cfg)
    assert DATASET not in set(found["clip_id"])
    expected = truth[~truth["vuln"].isin(cfg.unchecked_rules())]
    assert set(map(tuple, found.values)) == set(map(tuple, expected.values))


def test_without_config_the_foreign_manifest_fails(data, tmp_path):
    assert DATASET in set(run(save(data[0], tmp_path / "m.csv"))["clip_id"])


def test_whole_pipeline_from_the_command_line(data, tmp_path):
    df, _, v = data
    save(df.assign(contact=PHONE), tmp_path / "m.csv")  # also a raw phone in a column nobody declared
    save(v, tmp_path / "places.csv")
    env = {**os.environ, "REDGATE_KEY": KEY, "PYTHONPATH": str(Path.cwd()), "PYTHONIOENCODING": "utf-8"}

    def cli(module, *args):
        r = subprocess.run([sys.executable, "-m", module, "m.csv", "--config", str(EXAMPLE.resolve()), *args],
                           cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr
        return r.stdout

    assert "NOT checked" in cli("agent.attacks.vin_probe", "--no-bench")
    cli("agent.attacks.reident_gps")
    cli("agent.rulegen", "--vehicles", "places.csv")
    cli("agent.report")
    text = (tmp_path / "docs/pentest_report.md").read_text(encoding="utf-8")
    assert "| `vehicle_token` | `car` |" in text and "**Not checked**" in text
    assert "in column `contact`" in text and "None" not in text
    assert "synthetic" not in text.split("### Hiding")[0].lower()  # never claim that about real data
    assert "Removed 2 unapproved columns" in cli("redgate.sanitize", "--places", "places.csv",
                                                  "--rules", "rules/generated_rules.json")
    out = pd.read_csv(tmp_path / "data/manifest_release.csv", dtype=str)
    assert {"car", "driver", "gps_lat", "recording_id"} <= set(out.columns)
    assert not {"weather", "contact", "seconds_in_drive", "drive_seconds"} & set(out.columns)
    assert len(out) > 500 and not set(out["car"]) & set(df["car"])


def test_clashing_and_swapped_names(tmp_path):
    p = save(pd.DataFrame({"lat": [1.5], "lon": [2.5], "gps": [3.5]}), tmp_path / "m.csv")
    df = read_manifest(p, load_config(toml(tmp_path, '[columns]\nlat = "gps"')))
    assert df["lat"].tolist() == [3.5] and df["source:lat"].tolist() == [1.5]
    assert "source:lat" not in sz.approved(df)
    df = read_manifest(p, load_config(toml(tmp_path, '[columns]\nlat = "lon"\nlon = "lat"')))
    assert (df["lat"][0], df["lon"][0]) == (2.5, 1.5)


@pytest.mark.parametrize("text, message", [
    ('[columns]\nlatitude = "x"', "unknown RedGate columns"),
    ('[columns]\nlat = "x"\nlon = "x"', "twice"),
    ('[columns]\nlat = 3', "must be a column name"),
    ('[manifest]\nmissing_columns = ["vehicle_token"]', "not allowed"),
    ('[columns]\nmodel = "x"\n[manifest]\nmissing_columns = ["model"]', "both mapped"),
    ('[manifest]\nskip_rules = ["all"]', "not allowed"),
    ('[manifest]\nskip = ["raw_vin"]', "allows only"),
    ('[policy]\ngps_decimals = 9', "from 0 to 5"),
    ('[policy]\ngps_decimals = true', "integer"),
    ('[policy]\npurposes = []', "non-empty"),
    ('[policy]\nstorage_prefix = ""', "non-empty"),
    ('[policy]\ntoken_pattern = "("', "regular expression"),
    ('[polcy]\nx = 1', "sections"),
    ('lat = "x"', "sections"),
    ('[columns\n', "c.toml"),
])
def test_mistakes_are_explained(tmp_path, text, message):
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_config(toml(tmp_path, text))


def test_config_must_fit_the_file(tmp_path):
    p = save(pd.DataFrame({"lat": [1.5], "model": ["x"]}), tmp_path / "m.csv")
    with pytest.raises(ConfigError, match="does not have: nope"):
        read_manifest(p, load_config(toml(tmp_path, '[columns]\nlon = "nope"')))
    with pytest.raises(ConfigError, match="declared missing but present"):
        read_manifest(p, load_config(toml(tmp_path, '[manifest]\nmissing_columns = ["model"]')))
    with pytest.raises(ConfigError, match="--config"):
        read_manifest(p, DEFAULT, need=["trip_id"])


def test_file_saved_by_a_windows_editor(tmp_path):
    p = tmp_path / "c.toml"
    p.write_bytes(b"\xef\xbb\xbf[columns]\r\nlat = \"gps\"\r\n")
    assert load_config(p).columns == {"lat": "gps"}


# real manifests put identifiers in places the sample never does

@pytest.fixture
def release():
    df, _ = generate(rows=1500, vuln_rate=0.0, seed=5, fleet_size=8)
    v = pd.DataFrame(make_fleet(5, 8))
    v["vehicle_token"] = v["vin"].map(tokenize)
    places = sz.as_places(v)

    def go(**change):
        src, notes = df.assign(**change), []
        return src, sz.sanitize(src, places, 1000, KEY.encode(), notes=notes), notes
    go.df = df
    return go


def test_sample_release_needs_no_extra_hiding(release):
    src, out, notes = release()
    assert notes == [] and set(out["clip_id"]) == set(src["clip_id"])


@pytest.mark.parametrize("make", [
    lambda d: [f"clip{i:06d}" for i in range(len(d))],                   # sequential
    lambda d: [str(i) for i in range(len(d))],                           # sequential numbers
    lambda d: d["clip_id"].str[:8] + "_" + d["trip_id"],                 # contains the trip
    lambda d: d["clip_id"].str[:8] + "_" + d["vehicle_token"],           # contains the vehicle
])
def test_telling_clip_ids_are_replaced(release, make):
    src, out, notes = release(clip_id=make(release.df))
    assert any(n.startswith("clip_id") for n in notes)
    assert out["clip_id"].is_unique and not set(out["clip_id"]) & set(src["clip_id"])


def test_vehicle_inside_trip_id_or_path_is_removed(release):
    d = release.df
    src, out, notes = release(trip_id=d["vehicle_token"] + "-" + d["trip_id"],
                              storage_uri="s3://x/" + d["vehicle_token"] + "/" + d["clip_id"])
    assert len(notes) == 2
    text = out.to_csv()
    assert not any(t in text for t in set(d["vehicle_token"]))
    assert out["checksum"].isna().all()
    shown = out[out["lat"].notna()]
    assert 1 < shown["trip_id"].nunique() <= src["trip_id"].nunique()


@pytest.mark.parametrize("stamp, kept", [
    ("2026-09-01 08:15", "2026-09-01"), ("2026-09-01T08:15:00Z", "2026-09-01"), ("2026-09-01", "2026-09-01"),
    ("1788224100123", None), ("20260901T081500", None), ("1/9/2026 08:15", None), ("01.09.26 08:15", None),
])
def test_hidden_clips_never_keep_the_hour(release, stamp, kept):
    _, out, _ = release(captured_at=stamp)
    hidden = out[out["lat"].isna()]
    assert len(hidden) and (hidden["captured_at"].isna().all() if kept is None
                            else (hidden["captured_at"] == kept).all())
