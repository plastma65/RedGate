import pandas as pd
import pytest

from agent.attacks import reident_gps, vin_probe
from redgate.gen_manifest import generate, make_fleet, tokenize

SEED, ROWS, FLEET = 5, 1500, 8


@pytest.fixture(scope="module")
def data():
    df, truth = generate(rows=ROWS, vuln_rate=0.15, seed=SEED, fleet_size=FLEET)
    vehicles = pd.DataFrame(make_fleet(SEED, FLEET))
    vehicles["vehicle_token"] = vehicles["vin"].map(tokenize)
    return df, truth, vehicles


def test_fleet_vehicles_repeat_across_trips(data):
    df, _, _ = data
    per_vehicle = reident_gps.trip_entities(df, "vehicle_token").value_counts()
    assert len(per_vehicle) == FLEET and (per_vehicle >= 2).all()


def test_edge_clips_sit_near_home_or_work(data):
    df, truth, vehicles = data
    edge_ids = set(truth.loc[truth["vuln"] == "trip_edge_not_trimmed", "clip_id"])
    ent = reident_gps.trip_entities(df, "vehicle_token")
    v = vehicles.set_index("vehicle_token")
    for _, r in df[df["clip_id"].isin(edge_ids)].iterrows():
        car = v.loc[ent[r["trip_id"]]]
        d = min(reident_gps.distance_m(r["lat"], r["lon"], car["home_lat"], car["home_lon"]),
                reident_gps.distance_m(r["lat"], r["lon"], car["work_lat"], car["work_lon"]))
        assert d < 1000, (r["clip_id"], d)


def test_reident_locates_homes_and_never_points_at_wrong_place(data):
    df, _, vehicles = data
    places = reident_gps.attack(df)
    e = reident_gps.evaluate(places, vehicles)
    assert e["place_precision"] == 1.0
    assert e["home_rate"] >= 0.75


def test_clean_trimmed_data_has_no_edge_evidence(data):
    df, _, _ = data
    clean, _ = generate(rows=ROWS, vuln_rate=0.0, seed=SEED, fleet_size=FLEET)
    assert reident_gps.attack(clean, methods=("edge",)) == []


def test_vin_probe_recall_and_token_scheme(data):
    df, truth, _ = data
    hits = vin_probe.probe(df)
    for vuln, e in vin_probe.evaluate(hits, truth).items():
        if e["planted"]:
            assert e["recall"] == 1.0 and e["precision"] == 1.0, (vuln, e)
    schemes = vin_probe.guess_token_scheme(df, hits)
    assert schemes["vehicle_token"]["algo"] == "sha256"
    assert schemes["vehicle_token"]["salted"] is False


def test_vin_probe_links_raw_value_to_whole_vehicle_history(data):
    df, _, _ = data
    result = vin_probe.attack(df, bench=False)
    top = result["linkage"][0]
    assert top["linked_clips"] > 1 and top["linked_trips"] > 1
    assert all("*" in f["masked"] for f in result["findings"])  # reports never print raw values


def test_vin_probe_on_clean_data_finds_nothing():
    clean, _ = generate(rows=500, vuln_rate=0.0, seed=1)
    assert vin_probe.probe(clean) == []
