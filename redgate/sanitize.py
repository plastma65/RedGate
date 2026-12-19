"""Create a release manifest: violations blocked + sensitive places hidden + tokens rotated per trip.

--places is an internal CSV with 3 columns vehicle_token, lat, lon: one sensitive place per row
(home, workplace, parking lot...); a vehicle may have many rows. The synthetic vehicles.csv also works.

Protected zone: each place gets a circle of radius R. The vehicle's clips inside it are KEPT, but lose
their location and every link back to the original trip (--drop removes the clips entirely).
  - The center is DISPLACED at random from the place (which stays inside the zone). If the center were
    the home itself, anyone knowing R could work backwards to it.
  - The displacement comes from HMAC(secret key, vehicle + place), so it is the same for every trip and
    every release. If it changed each time, averaging many releases would reveal the home.
trip_offset_s and trip_duration_s are removed too: with them, extrapolating to second 0 finds the home
no matter how large R is.

Run (keep the key secret and reuse it for every release):
  $env:REDGATE_KEY = "<secret string, at least 16 characters>"
  python -m redgate.sanitize data/manifest.csv --places data/vehicles.csv --rules rules/generated_rules.json
"""
from __future__ import annotations

import argparse
import hmac
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from redgate.rule_templates import load_rules, run_rules

METERS_PER_DEG = 111_320
TIMING_COLUMNS = ["trip_offset_s", "trip_duration_s"]
# storage_uri contains trip_id; checksum is hashed from storage_uri, so each trip_id can be tested;
# consent_id may be shared by one person. To fetch a hidden clip's file, look it up internally by clip_id.
LINKING_COLUMNS = ["storage_uri", "checksum", "consent_id"]
DEFAULT_RADIUS_M = 2000


def _unit(key: bytes, msg: str) -> float:
    """Pseudo-random number in [0, 1), fixed by the key and msg."""
    return int.from_bytes(hmac.new(key, msg.encode(), "sha256").digest()[:8], "big") / 2 ** 64


def zone_center(lat: float, lon: float, place_id: str, radius_m: float, key: bytes,
                displaced: bool = True) -> tuple[float, float]:
    """Zone center: displaced from the place, uniformly distributed in a circle of radius R."""
    if not displaced:
        return lat, lon
    dist = radius_m * math.sqrt(_unit(key, place_id + "|dist"))
    angle = 2 * math.pi * _unit(key, place_id + "|angle")
    return (lat + dist * math.sin(angle) / METERS_PER_DEG,
            lon + dist * math.cos(angle) / (METERS_PER_DEG * math.cos(math.radians(lat))))


def load_places(path: Path) -> pd.DataFrame:
    return as_places(pd.read_csv(path))


def as_places(table: pd.DataFrame) -> pd.DataFrame:
    """Convert to long form (vehicle_token, lat, lon); splits home_*/work_* of the synthetic vehicles.csv."""
    if "home_lat" in table.columns:
        table = pd.concat([table[["vehicle_token", f"{k}_lat", f"{k}_lon"]]
                          .set_axis(["vehicle_token", "lat", "lon"], axis=1) for k in ("home", "work")])
    missing = {"vehicle_token", "lat", "lon"} - set(table.columns)
    if missing:
        raise ValueError(f"the list of places lacks columns {sorted(missing)}")
    out = table[["vehicle_token", "lat", "lon"]].reset_index(drop=True)
    if out.isna().any().any() or not (out["lat"].between(-90, 90) & out["lon"].between(-180, 180)).all():
        raise ValueError("the list of places has empty rows or invalid coordinates")
    return out


def in_zone(df: pd.DataFrame, places: pd.DataFrame, radius_m: float, key: bytes,
            displaced: bool = True) -> np.ndarray:
    """True = the clip must be hidden: inside a zone of its own vehicle, or without coordinates."""
    unknown = set(df["vehicle_token"]) - set(places["vehicle_token"])
    if unknown:
        # unknown places cannot be protected: stop instead of releasing unprotected data
        raise ValueError(f"{len(unknown)} vehicle_token values are not in the list of places")
    keep = np.ones(len(df), dtype=bool)
    token, lat, lon = df["vehicle_token"].to_numpy(), df["lat"].to_numpy(), df["lon"].to_numpy()
    for p in places.itertuples():
        place_id = f"{p.vehicle_token}|{p.lat:.6f}|{p.lon:.6f}"
        c_lat, c_lon = zone_center(p.lat, p.lon, place_id, radius_m, key, displaced)
        dy = (lat - c_lat) * METERS_PER_DEG
        dx = (lon - c_lon) * METERS_PER_DEG * math.cos(math.radians(c_lat))
        # compare with ">" so that missing coordinates (NaN) are hidden, not leaked
        keep &= (token != p.vehicle_token) | (np.hypot(dx, dy) > radius_m)
    return ~keep


def _token(key: bytes, msg: str) -> str:
    return "tok_" + hmac.new(key, msg.encode(), "sha256").hexdigest()[:16]


def rotate_tokens(df: pd.DataFrame, key: bytes, per: str = "trip_id") -> pd.DataFrame:
    """New token = HMAC(key, old token + trip_id): one token per trip, not reversible."""
    out = df.copy()
    for col in ("vehicle_token", "driver_token"):
        out[col] = [_token(key, f"{col}|{v}|{x}") for v, x in zip(df[col], df[per])]
    return out


def unlink(df: pd.DataFrame, key: bytes) -> pd.DataFrame:
    """Remove the location and everything linking the clip to its trip. The recording time would still
    reveal when the vehicle departed, so captured_at keeps only the date."""
    out = rotate_tokens(df, key, per="clip_id")
    out["trip_id"] = ["trip_" + _token(key, f"trip|{c}")[4:] for c in df["clip_id"]]
    out["captured_at"] = df["captured_at"].str[:10]
    out[["lat", "lon"]] = np.nan
    out[[c for c in LINKING_COLUMNS if c in out.columns]] = None
    return out


def sanitize(df: pd.DataFrame, places: pd.DataFrame, radius_m: float, key: bytes,
             drop: bool = False) -> pd.DataFrame:
    hide = in_zone(df, places, radius_m, key)
    parts = [rotate_tokens(df[~hide], key)] + ([] if drop else [unlink(df[hide], key)])
    # sort by clip_id (random): the original row order shows which clips belong together
    return (pd.concat(parts).drop(columns=TIMING_COLUMNS)
            .sort_values("clip_id").reset_index(drop=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--places", type=Path, required=True, help="sensitive places per vehicle (internal use only)")
    ap.add_argument("--rules", type=Path, required=True, help="gate rules applied before hiding places")
    ap.add_argument("--radius", type=float, default=DEFAULT_RADIUS_M, help="protected zone radius (m)")
    ap.add_argument("--drop", action="store_true", help="remove clips inside zones instead of only their location")
    ap.add_argument("--out", type=Path, default=Path("data/manifest_release.csv"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    key = os.environ.get("REDGATE_KEY", "").encode()
    if len(key) < 16:
        sys.exit("Set the REDGATE_KEY environment variable (at least 16 characters); reuse it for every release.")
    if args.radius <= 0:
        sys.exit("--radius must be greater than 0")
    df = pd.read_csv(args.manifest)
    bad = set(run_rules(df, load_rules(args.rules))["clip_id"])
    gated = df[~df["clip_id"].isin(bad)].reset_index(drop=True)
    out = sanitize(gated, load_places(args.places), args.radius, key, args.drop)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(df)} clips -> {len(gated)} after gate rules -> released {len(out)} clips, "
          f"{out['lat'].notna().sum()} with location (R={args.radius:.0f} m) -> {args.out}")


if __name__ == "__main__":
    main()
