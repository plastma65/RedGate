import numpy as np
import pandas as pd
import pytest

from agent.privacy_sweep import home_errors, make_world, sweep
from redgate import sanitize as sz

KEY = b"test-key-0123456789"


@pytest.fixture(scope="module")
def world():
    df, vehicles = make_world(seed=11, rows=1500, fleet=8)
    return df, vehicles, sz.as_places(vehicles)


def test_zone_hides_place_sticky_and_depends_on_key():
    args = (21.0, 105.8, "car|home", 1000)
    a = sz.zone_center(*args, KEY)
    assert a == sz.zone_center(*args, KEY)
    assert a != sz.zone_center(*args, b"another-key-987654")
    centers = [sz.zone_center(21.0, 105.8, f"p{i}", 1000, KEY) for i in range(300)]
    d = [np.hypot((la - 21.0) * sz.METERS_PER_DEG,
                  (lo - 105.8) * sz.METERS_PER_DEG * np.cos(np.radians(21.0))) for la, lo in centers]
    assert max(d) <= 1001 and np.mean(d) > 500  # địa điểm luôn trong vùng, tâm hiếm khi trùng


def test_release_keeps_every_clip_but_unlinks_hidden_ones(world):
    df, _, places = world
    out = sz.sanitize(df, places, 1000, KEY)
    assert set(out["clip_id"]) == set(df["clip_id"])
    hidden, shown = out[out["lat"].isna()], out[out["lat"].notna()]
    assert len(hidden) and len(shown)
    assert not set(sz.TIMING_COLUMNS) & set(out.columns)
    assert not set(out["vehicle_token"]) & set(df["vehicle_token"])
    # clip bị che không được nối về chuyến gốc bằng bất cứ cột nào
    assert hidden["trip_id"].is_unique and not set(hidden["trip_id"]) & set(df["trip_id"])
    assert hidden["vehicle_token"].is_unique and hidden["driver_token"].is_unique
    assert hidden[["lon", *sz.LINKING_COLUMNS]].isna().all().all()
    assert hidden["captured_at"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert out["clip_id"].is_monotonic_increasing  # thứ tự dòng gốc gom các clip cùng chuyến


def test_drop_mode_matches_shown_rows(world):
    df, _, places = world
    out = sz.sanitize(df, places, 1000, KEY)
    dropped = sz.sanitize(df, places, 1000, KEY, drop=True)
    assert set(dropped["clip_id"]) == set(out.loc[out["lat"].notna(), "clip_id"])


def test_row_without_coordinates_is_hidden_not_leaked(world):
    df, _, places = world
    df = df.copy()
    df.loc[0, "lat"] = np.nan
    assert sz.in_zone(df, places, 300, KEY)[0]


def test_unknown_vehicle_stops_release(world):
    df, _, places = world
    missing = places[places["vehicle_token"] != df.loc[0, "vehicle_token"]]
    with pytest.raises(ValueError):
        sz.sanitize(df, missing, 1000, KEY)


def test_places_accepts_any_number_per_vehicle_and_rejects_bad_rows():
    t = pd.DataFrame({"vehicle_token": ["a"] * 3, "lat": [10.0, 10.1, 10.2], "lon": [106.0] * 3})
    assert len(sz.as_places(t)) == 3
    with pytest.raises(ValueError):
        sz.as_places(t.assign(lat=[10.0, 500.0, 10.2]))
    with pytest.raises(ValueError):
        sz.as_places(t.drop(columns="lon"))


def test_attack_finds_homes_without_protection(world):
    df, vehicles, _ = world
    err = home_errors(df, vehicles, np.arange(0, 600, 100))
    assert (err <= 300).mean(axis=0).max() >= 0.75


def test_displaced_zone_beats_centered_zone():
    res = {(r["variant"], r["radius_m"]): r["home_rate"]
           for r in sweep([1000], [1, 2, 3], rows=2000, fleet=10)["results"]}
    assert res["displaced", 1000] < res["centered", 1000] - 0.2
