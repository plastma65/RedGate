"""Create a release manifest: violations blocked + sensitive places hidden + tokens rotated per trip.

Only the columns listed in redgate/config.py are released; any other column is removed. A row is
blocked if it breaks a handwritten rule, a generated gate rule, or holds a raw VIN/phone in any column.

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

Run (create the key once, store it in a password manager and reuse it for every release):
  python -c "import secrets; print(secrets.token_hex(32))"
  Put the result in the REDGATE_KEY environment variable, then:
  python -m redgate.sanitize data/manifest.csv --places data/vehicles.csv --rules rules/generated_rules.json
"""
from __future__ import annotations

import argparse
import hmac
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from redgate.config import COLUMNS, DEFAULT, Config, add_config_argument
from redgate.manifest_io import open_manifest, raw_kind
from redgate.rule_templates import load_rules, run_rules
from redgate.validate import DATASET, run_frame

METERS_PER_DEG = 111_320
TIMING_COLUMNS = ["trip_offset_s", "trip_duration_s"]
# storage_uri contains trip_id; checksum is hashed from storage_uri, so each trip_id can be tested;
# consent_id may be shared by one person. To fetch a hidden clip's file, look it up internally by clip_id.
LINKING_COLUMNS = ["storage_uri", "checksum", "consent_id"]
DEFAULT_RADIUS_M = 2000
APPROVED_COLUMNS = COLUMNS
MIN_KEY_LENGTH = 32


def load_key(value: str) -> bytes:
    """Reject keys that can be guessed: with the key, anyone can recompute tokens and zone centers."""
    if (len(value) < MIN_KEY_LENGTH or len(set(value)) < 10
            or value.lower().startswith(("<", "your-", "your_", "changeme"))):
        raise ValueError(f"REDGATE_KEY must be a random secret of at least {MIN_KEY_LENGTH} characters. Create one "
                         'with: python -c "import secrets; print(secrets.token_hex(32))"')
    return value.encode()


def approved(df: pd.DataFrame) -> pd.DataFrame:
    """Allowlist: a column nobody reviewed (driver_name, phone...) must never be released."""
    return df[[c for c in df.columns if c in APPROVED_COLUMNS]]


def gate(df: pd.DataFrame, rules: list[dict], config: Config = DEFAULT) -> pd.DataFrame:
    """Keep only rows that pass every rule. Stop if the file itself is malformed."""
    df = approved(df)  # removed columns cannot leak, so they must not block rows either
    rules = [r for r in rules if r["params"].get("column", "clip_id") in df]
    found = run_frame(df, config)
    broken = sorted(found.loc[found["clip_id"] == DATASET, "vuln"])
    if broken:
        raise ValueError(f"the manifest structure is invalid: {', '.join(broken)}")
    raw = df.map(raw_kind).notna().any(axis=1)
    bad = set(found["clip_id"]) | set(run_rules(df, rules)["clip_id"])
    return df[~(df["clip_id"].isin(bad) | raw)].reset_index(drop=True)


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
    return as_places(pd.read_csv(path, dtype={"vehicle_token": str}))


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
    """New token = HMAC(key, old token + trip_id): one token per trip, not reversible. Same for consent_id."""
    out = df.copy()
    for col in df.columns.intersection(["vehicle_token", "driver_token"]):
        out[col] = [_token(key, f"{col}|{v}|{x}") for v, x in zip(df[col], df[per])]
    # one person may reuse a consent_id, which would link trips again
    if "consent_id" in df:
        out["consent_id"] = [None if pd.isna(v) else "cst_" + _token(key, f"consent|{v}|{x}")[4:]
                             for v, x in zip(df["consent_id"], df[per])]
    return out


def unlink(df: pd.DataFrame, key: bytes) -> pd.DataFrame:
    """Remove the location and everything linking the clip to its trip. The recording time would still
    reveal when the vehicle departed, so captured_at keeps only the date."""
    out = rotate_tokens(df, key, per="clip_id")
    out["trip_id"] = ["trip_" + _token(key, f"trip|{c}")[4:] for c in df["clip_id"]]
    if "captured_at" in df:
        # only a plain ISO date is safe: cutting any other format could keep the hour
        out["captured_at"] = df["captured_at"].str.extract(r"^(\d{4}-\d{2}-\d{2})(?!\d)", expand=False)
    out[["lat", "lon"]] = np.nan
    out[[c for c in LINKING_COLUMNS if c in out.columns]] = None
    return out


def _mentions(values: pd.Series, *ids: pd.Series) -> bool:
    """Does any cell contain one of the identifiers of its own row?"""
    return any(isinstance(v, str) and isinstance(x, str) and x and x in v
               and re.search(rf"(?<![A-Za-z0-9]){re.escape(x)}(?![A-Za-z0-9])", v)
               for col in ids for v, x in zip(values, col))


def _follows_trips(df: pd.DataFrame) -> bool:
    """Are clips of one trip neighbours when sorted by clip_id, far more often than by chance?"""
    number = pd.to_numeric(df["clip_id"], errors="coerce")
    order = df["clip_id"] if number.isna().any() else number
    trips = df["trip_id"].loc[order.sort_values().index]
    same = float((trips == trips.shift()).iloc[1:].mean()) if len(df) > 1 else 0.0
    return same > 2 * float((trips.value_counts(normalize=True) ** 2).sum()) + 0.05


def hide_embedded_ids(df: pd.DataFrame, key: bytes, notes: list[str]) -> pd.DataFrame:
    """Rotating tokens is useless if another column still spells out the old ones, or if clip_id shows
    which clips belong together."""
    ids = [df[c] for c in ("vehicle_token", "driver_token", "consent_id") if c in df]
    out = df.copy()
    if _mentions(df["clip_id"], *ids, df["trip_id"]) or _follows_trips(df):
        out["clip_id"] = ["clip_" + _token(key, f"clip|{c}")[4:] for c in df["clip_id"]]
        notes.append("clip_id revealed the trip or vehicle: replaced by keyed ids")
    if _mentions(df["trip_id"], *ids):
        out["trip_id"] = ["trip_" + _token(key, f"trip_id|{t}")[4:] for t in df["trip_id"]]
        notes.append("trip_id contained the vehicle, driver or consent id: replaced by keyed ids")
    for col in df.columns.difference(["clip_id", "trip_id", "vehicle_token", "driver_token", "consent_id"]):
        if pd.api.types.is_string_dtype(df[col]) and _mentions(df[col], *ids):
            # the checksum is derived from storage_uri, so it could confirm a guess
            blank = [c for c in ([col, "checksum"] if col == "storage_uri" else [col]) if c in df]
            out[blank] = None
            notes.append(f"{col} contained the vehicle, driver or consent id: emptied {', '.join(blank)}")
    return out


def sanitize(df: pd.DataFrame, places: pd.DataFrame, radius_m: float, key: bytes,
             drop: bool = False, notes: list[str] | None = None) -> pd.DataFrame:
    df = approved(df).reset_index(drop=True)
    hide = in_zone(df, places, radius_m, key)
    df = hide_embedded_ids(df, key, [] if notes is None else notes)
    parts = [rotate_tokens(df[~hide], key)] + ([] if drop else [unlink(df[hide], key)])
    # sort by clip_id (random): the original row order shows which clips belong together
    return (pd.concat(parts).drop(columns=TIMING_COLUMNS, errors="ignore")
            .sort_values("clip_id").reset_index(drop=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--places", type=Path, required=True, help="sensitive places per vehicle (internal use only)")
    ap.add_argument("--rules", type=Path, required=True, help="generated gate rules, applied on top of the handwritten ones")
    ap.add_argument("--radius", type=float, default=DEFAULT_RADIUS_M, help="protected zone radius (m)")
    ap.add_argument("--drop", action="store_true", help="remove clips inside zones instead of only their location")
    ap.add_argument("--out", type=Path, default=Path("data/manifest_release.csv"))
    add_config_argument(ap)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not args.radius > 0:
        sys.exit("--radius must be greater than 0")
    try:
        key = load_key(os.environ.get("REDGATE_KEY", ""))
        df, config = open_manifest(args)
        removed = [c for c in df.columns if c not in APPROVED_COLUMNS]
        if removed:
            print(f"Removed {len(removed)} unapproved columns: {', '.join(removed)}")
        gated = gate(df, load_rules(args.rules), config)
        if gated.empty:
            raise ValueError("every clip breaks a rule. Run redgate.validate to see which, and check that the "
                             "configuration describes your data")
        notes: list[str] = []
        out = sanitize(gated, load_places(args.places), args.radius, key, args.drop, notes)
    except ValueError as e:
        sys.exit(f"Nothing released: {e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.rename(columns=config.columns).to_csv(args.out, index=False)  # back to the names of the source file
    for n in notes:
        print(f"Note: {n}")
    print(f"{len(df)} clips -> {len(gated)} after all rules -> released {len(out)} clips, "
          f"{out['lat'].notna().sum()} with location (R={args.radius:.0f} m) -> {args.out}")


if __name__ == "__main__":
    main()
