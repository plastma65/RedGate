"""Generate a synthetic autonomous-vehicle manifest with planted vulnerabilities (ground truth).

Each row = one sensor clip (camera/lidar) recorded by a vehicle.
The fleet is fixed; every vehicle has a home + workplace and makes many trips between the two.
Clip positions follow the route by trip_offset_s, so clips at trip ends reveal home/work.
Fleet details (the answer key for the GPS attack) are written to data/vehicles.csv.

Vulnerabilities are planted at random and recorded in data/ground_truth.csv,
so we can measure how many the agent finds (recall).

Run:  python -m redgate.gen_manifest --rows 5000 --vuln-rate 0.08 --seed 42
"""
from __future__ import annotations

import argparse
import sys
import hashlib
import random
import string
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

# Synthetic collection areas (Hanoi, Ho Chi Minh City, Hai Phong)
CITIES = {
    "HN": (21.0285, 105.8542),
    "HCM": (10.7769, 106.7009),
    "HP": (20.8449, 106.6881),
}
MODELS = ["Model A", "Model B", "Model C", "Model D", "Model E", "Model F"]
SENSORS = ["cam_front", "cam_rear", "cam_left", "cam_right", "lidar_top"]
ALLOWED_REGIONS = ["ap-southeast-1-vn", "vn-hanoi-1"]
INTERNAL_BUCKET = "s3://av-ingest-internal"
MIN_ANON_VERSION = 3
GPS_DECIMALS = 3          # ~100 m, the allowed rounding
TRIP_EDGE_CUT_S = 120     # trim 2 minutes at each trip end
PLACE_SPREAD = 0.06       # homes/workplaces lie within ±0.06° of the city center

# Vulnerabilities that can be planted. Names match the rules in schemas.
VULNS = [
    "gps_high_precision",      # coordinates not rounded
    "trip_edge_not_trimmed",   # clip inside the trip start/end window (reveals home)
    "not_blurred",             # faces / plates not blurred
    "old_anon_version",        # outdated anonymization version
    "raw_vin",                 # raw VIN instead of a token
    "raw_driver_id",           # raw driver id (phone number)
    "missing_consent",         # no consent_id
    "bad_retention",           # retention date empty / expired
    "public_bucket",           # storage_uri points to a public bucket
    "region_not_allowed",      # stored outside the allowed regions
    "checksum_mismatch",       # checksum does not match (altered in transit)
    "unknown_schema_version",  # schema drift
]

VIN_CHARS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"  # VINs have no I, O, Q


def fake_vin(rng: random.Random) -> str:
    """VIN-shaped, but the prefix 000 belongs to no manufacturer."""
    return "000" + "".join(rng.choice(VIN_CHARS) for _ in range(14))


def tokenize(value: str) -> str:
    return "tok_" + hashlib.sha256(value.encode()).hexdigest()[:16]


def checksum(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:32]


def make_fleet(seed: int, size: int) -> list[dict]:
    """The fleet: each vehicle has a VIN, driver phone, city, home and workplace.
    Uses its own RNG, so the same seed/size always returns the same fleet (for scoring attacks)."""
    rng = random.Random(f"fleet-{seed}")
    fleet = []
    for i in range(size):
        city = rng.choice(list(CITIES))
        c_lat, c_lon = CITIES[city]
        place = lambda: (c_lat + rng.uniform(-PLACE_SPREAD, PLACE_SPREAD),  # noqa: E731
                         c_lon + rng.uniform(-PLACE_SPREAD, PLACE_SPREAD))
        home, work = place(), place()
        fleet.append({
            "vehicle_idx": i, "city": city, "vin": fake_vin(rng),
            "phone": "09" + "".join(rng.choices(string.digits, k=8)),
            "model": rng.choice(MODELS),
            "home_lat": home[0], "home_lon": home[1], "work_lat": work[0], "work_lon": work[1],
        })
    return fleet


def position(rng: random.Random, trip: dict, offset_s: int) -> tuple[float, float]:
    """Position along the route (straight line origin -> dest) + noise: small near both ends
    (parked at home), larger mid-trip."""
    frac = min(max(offset_s / trip["duration"], 0.0), 1.0)
    (o_lat, o_lon), (d_lat, d_lon) = trip["origin"], trip["dest"]
    jitter = 0.0003 + 0.006 * min(frac, 1 - frac)
    lat = o_lat + (d_lat - o_lat) * frac + rng.uniform(-jitter, jitter)
    lon = o_lon + (d_lon - o_lon) * frac + rng.uniform(-jitter, jitter)
    return round(lat, GPS_DECIMALS), round(lon, GPS_DECIMALS)


def make_clean_row(rng: random.Random, trip: dict, offset_s: int) -> dict:
    lat, lon = position(rng, trip, offset_s)
    ts = trip["start"] + timedelta(seconds=offset_s)
    clip_id = str(uuid.UUID(int=rng.getrandbits(128)))
    row = {
        "clip_id": clip_id,
        "trip_id": trip["trip_id"],
        "vehicle_token": tokenize(trip["vin"]),
        "driver_token": tokenize(trip["phone"]),
        "model": trip["model"],
        "sensor": rng.choice(SENSORS),
        "captured_at": ts.isoformat(timespec="minutes"),
        "trip_offset_s": offset_s,
        "trip_duration_s": trip["duration"],
        "lat": lat,
        "lon": lon,
        "blurred": True,
        "anonymization_version": rng.randint(MIN_ANON_VERSION, MIN_ANON_VERSION + 2),
        "consent_id": "cst_" + "".join(rng.choices(string.hexdigits.lower(), k=12)),
        "purpose": rng.choice(["adas_training", "perception_eval"]),
        "retention_until": (ts + timedelta(days=rng.randint(180, 720))).date().isoformat(),
        "storage_uri": f"{INTERNAL_BUCKET}/{trip['trip_id']}/{clip_id}.bin",
        "storage_region": rng.choice(ALLOWED_REGIONS),
        "schema_version": "1.2.0",
        "size_bytes": rng.randint(5_000_000, 80_000_000),
    }
    row["checksum"] = checksum(row["clip_id"], row["size_bytes"], row["storage_uri"])
    return row


def inject(rng: random.Random, row: dict, vuln: str, trip: dict) -> None:
    """Plant one vulnerability into row (in place)."""
    if vuln == "gps_high_precision":
        row["lat"] = round(row["lat"] + rng.uniform(0, 0.001), 6)
        row["lon"] = round(row["lon"] + rng.uniform(0, 0.001), 6)
    elif vuln == "trip_edge_not_trimmed":
        if rng.random() < 0.5:
            row["trip_offset_s"] = rng.randint(0, TRIP_EDGE_CUT_S - 1)
        else:
            row["trip_offset_s"] = trip["duration"] - rng.randint(0, TRIP_EDGE_CUT_S - 1)
        row["lat"], row["lon"] = position(rng, trip, row["trip_offset_s"])
    elif vuln == "not_blurred":
        row["blurred"] = False
    elif vuln == "old_anon_version":
        row["anonymization_version"] = rng.randint(1, MIN_ANON_VERSION - 1)
    elif vuln == "raw_vin":
        row["vehicle_token"] = trip["vin"]
    elif vuln == "raw_driver_id":
        row["driver_token"] = trip["phone"]
    elif vuln == "missing_consent":
        row["consent_id"] = None
    elif vuln == "bad_retention":
        row["retention_until"] = rng.choice([None, "2020-01-01"])
    elif vuln == "public_bucket":
        row["storage_uri"] = row["storage_uri"].replace(INTERNAL_BUCKET, "s3://av-share-public")
    elif vuln == "region_not_allowed":
        row["storage_region"] = rng.choice(["us-east-1", "eu-west-1"])
    elif vuln == "checksum_mismatch":
        row["size_bytes"] += rng.randint(1, 1000)  # checksum no longer matches
        return
    elif vuln == "unknown_schema_version":
        row["schema_version"] = rng.choice(["0.9.1", "2.0.0-dev"])
    # recompute the checksum for other vulnerabilities (only checksum_mismatch may break it)
    row["checksum"] = checksum(row["clip_id"], row["size_bytes"], row["storage_uri"])


def default_fleet_size(rows: int) -> int:
    return max(5, rows // 250)


def generate(rows: int, vuln_rate: float, seed: int,
             fleet_size: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    fleet = make_fleet(seed, fleet_size or default_fleet_size(rows))
    base = datetime(2026, 9, 1, tzinfo=timezone(timedelta(hours=7)))
    records, truth = [], []
    while len(records) < rows:
        v = rng.choice(fleet)
        home, work = (v["home_lat"], v["home_lon"]), (v["work_lat"], v["work_lon"])
        to_work = rng.random() < 0.5
        trip = {
            "trip_id": f"trip_{len(records):06d}",
            "city": v["city"], "vin": v["vin"], "phone": v["phone"], "model": v["model"],
            "origin": home if to_work else work,
            "dest": work if to_work else home,
            "start": base + timedelta(minutes=rng.randint(0, 60 * 24 * 60)),
            "duration": rng.randint(900, 5400),
        }
        for _ in range(rng.randint(5, 30)):
            if len(records) >= rows:
                break
            offset = rng.randint(TRIP_EDGE_CUT_S, trip["duration"] - TRIP_EDGE_CUT_S)
            row = make_clean_row(rng, trip, offset)
            if rng.random() < vuln_rate:
                picked = rng.sample(VULNS, k=rng.choice([1, 1, 1, 2]))
                # plant trip_edge first (it resets coordinates and must not erase gps_high_precision);
                # plant checksum_mismatch last so the checksum is not recomputed
                order = {"trip_edge_not_trimmed": -1, "checksum_mismatch": 1}
                picked.sort(key=lambda x: order.get(x, 0))
                for vuln in picked:
                    inject(rng, row, vuln, trip)
                    truth.append({"clip_id": row["clip_id"], "vuln": vuln})
            records.append(row)
    return pd.DataFrame(records), pd.DataFrame(truth, columns=["clip_id", "vuln"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--vuln-rate", type=float, default=0.08, help="share of rows with planted vulnerabilities")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fleet", type=int, default=None, help="number of vehicles (default rows/250, at least 5)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    # Windows: console/pipe defaults to cp1252 and crashes on non-Latin text
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    fleet_size = args.fleet or default_fleet_size(args.rows)
    df, truth = generate(args.rows, args.vuln_rate, args.seed, fleet_size)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "manifest.csv", index=False)
    truth.to_csv(args.out / "ground_truth.csv", index=False)
    fleet = pd.DataFrame(make_fleet(args.seed, fleet_size))
    fleet["vehicle_token"] = fleet["vin"].map(tokenize)
    fleet.to_csv(args.out / "vehicles.csv", index=False)
    print(f"Generated {len(df)} rows, {fleet_size} vehicles -> {args.out/'manifest.csv'}, {args.out/'vehicles.csv'}")
    print(f"Planted {len(truth)} vulnerabilities in {truth['clip_id'].nunique()} rows -> {args.out/'ground_truth.csv'}")
    print(truth["vuln"].value_counts().to_string())


if __name__ == "__main__":
    main()
