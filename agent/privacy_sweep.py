"""Measure the protected-zone trade-off: which radius hides homes, and how many clips lose location.

The attacker gets every advantage, so the result is an upper bound within this model:
  - can link all trips of one vehicle (as if token rotation had been defeated)
  - knows the defence and the radius R
  - may pick the extension distance d that gives the best hit rate

Two attacks:
  timing    extrapolate on trip_offset_s (reident_gps); needs the timing columns
  boundary  take the outermost remaining clips along the home-work axis and extend by d

Measured on many fleets from different seeds, because 20 vehicles are too few to compare settings.

Run:  python -m agent.privacy_sweep
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from agent.attacks import reident_gps
from redgate.gen_manifest import generate, make_fleet, tokenize
from redgate.sanitize import METERS_PER_DEG, as_places, in_zone

HIT_M = 300
STEP_M = 100
# name -> (displace the zone center?, keep the timing columns?)
VARIANTS = {"centered_with_timing": (False, True), "centered": (False, False), "displaced": (True, False)}


def home_errors(df: pd.DataFrame, vehicles: pd.DataFrame, extend: np.ndarray) -> np.ndarray:
    """Matrix (vehicle, d): distance from the closest guess to the true home; inf if no guess."""
    err = np.full((len(vehicles), len(extend)), np.inf)
    groups = dict(tuple(df.groupby("vehicle_token")))
    for i, v in enumerate(vehicles.itertuples()):
        g = groups.get(v.vehicle_token)
        if g is None or len(g) < 3:
            continue
        kx = METERS_PER_DEG * math.cos(math.radians(g["lat"].mean()))
        xy = np.column_stack([g["lon"] * kx, g["lat"] * METERS_PER_DEG])
        mid = xy.mean(axis=0)
        axis = np.linalg.svd(xy - mid, full_matrices=False)[2][0]
        t = (xy - mid) @ axis
        home = np.array([v.home_lon * kx, v.home_lat * METERS_PER_DEG])
        for end in (t.min() - extend, t.max() + extend):
            guess = mid + end[:, None] * axis
            err[i] = np.minimum(err[i], np.hypot(*(guess - home).T))
    return err


def make_world(seed: int, rows: int, fleet: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df, _ = generate(rows, 0.0, seed, fleet)
    vehicles = pd.DataFrame(make_fleet(seed, fleet))
    vehicles["vehicle_token"] = vehicles["vin"].map(tokenize)
    return df, vehicles


def sweep(radii: list[int], seeds: list[int], rows: int = 5000, fleet: int = 20) -> dict:
    worlds = [(s, *make_world(s, rows, fleet)) for s in seeds]
    extend = np.arange(0, 2 * max(radii) + STEP_M, STEP_M)
    results = []
    for name, (displaced, timing) in VARIANTS.items():
        for r in radii:
            errs, by_timing, kept = [], 0, 0
            for s, df, vehicles in worlds:
                out = df[~in_zone(df, as_places(vehicles), r, f"sweep-key-{s}".encode(), displaced)] if r else df
                kept += len(out)
                errs.append(home_errors(out, vehicles, extend))
                if timing:
                    places = reident_gps.attack(out)
                    by_timing += reident_gps.evaluate(places, vehicles, HIT_M)["vehicles_home_located"]
            hit = (np.vstack(errs) <= HIT_M).mean(axis=0)
            n = len(seeds) * fleet
            rates = {"boundary": round(float(hit.max()), 3)}
            if timing:
                rates["timing"] = round(by_timing / n, 3)
            results.append({"variant": name, "radius_m": r, "clips_with_location": round(kept / (len(seeds) * rows), 3),
                            "home_rate": max(rates.values()), "by_attack": rates,
                            "best_extend_m": int(extend[hit.argmax()])})
    return {"hit_m": HIT_M, "vehicles": len(seeds) * fleet, "seeds": seeds, "rows_per_seed": rows,
            "results": results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radii", default="0,300,500,1000,1500,2000,3000")
    ap.add_argument("--worlds", type=int, default=15, help="number of fleets (20 vehicles each)")
    ap.add_argument("--out", type=Path, default=Path("docs/privacy_sweep.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    radii = [int(r) for r in args.radii.split(",")]
    res = sweep(radii, list(range(1000, 1000 + args.worlds)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"{res['vehicles']} vehicles, hit = within {HIT_M} m of home -> {args.out}")
    print(f"{'zone':<22}{'R (m)':>7}{'has location':>14}{'homes found':>13}   best attack")
    for x in res["results"]:
        best = max(x["by_attack"], key=x["by_attack"].get)
        extra = f" (d={x['best_extend_m']} m)" if best == "boundary" else ""
        print(f"{x['variant']:<22}{x['radius_m']:>7}{x['clips_with_location']:>14.1%}{x['home_rate']:>11.1%}   {best}{extra}")


if __name__ == "__main__":
    main()
