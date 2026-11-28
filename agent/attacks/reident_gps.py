"""Attack: tìm nhà / nơi làm việc của từng xe từ GPS đầu-cuối chuyến.

Kẻ tấn công gom clip theo trip_id, lấy "điểm neo" ở đầu và cuối mỗi chuyến, rồi gom cụm các
điểm neo của cùng một xe. Cụm lặp lại qua >= 2 chuyến gần như chắc chắn là nhà hoặc công ty.

Hai cách lấy điểm neo:
  edge         clip nằm trong vùng đầu/cuối chuyến chưa cắt (offset < 120s hoặc > duration-120s):
               tọa độ clip chính là điểm neo -> bằng chứng mạnh, severity high.
  extrapolate  chuyến đã cắt đúng luật vẫn lộ: hồi quy tuyến tính vị trí theo offset/duration
               rồi ngoại suy về 0 và 1. Cho thấy chỉ cắt 2 phút đầu/cuối là chưa đủ.
               Lưu ý: lộ trình giả lập là đường thẳng nên cách này lạc quan hơn thực tế
               (đường thật cong, cần map-matching).

Xe được xác định theo vehicle_token phổ biến nhất trong chuyến (dòng bị lộ VIN thô vẫn
được gán đúng xe nhờ trip_id).

Chạy:
  python -m agent.attacks.reident_gps data/manifest.csv --vehicles data/vehicles.csv
  python -m agent.attacks.reident_gps data/manifest.csv --methods edge --vehicles data/vehicles.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EDGE_CUT_S = 120
METERS_PER_DEG = 111_320


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Khoảng cách xấp xỉ (equirectangular), đủ chính xác ở cự ly vài km."""
    dy = (lat2 - lat1) * METERS_PER_DEG
    dx = (lon2 - lon1) * METERS_PER_DEG * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dx, dy)


def trip_entities(df: pd.DataFrame, entity_col: str) -> pd.Series:
    """trip_id -> thực thể (giá trị phổ biến nhất của entity_col trong chuyến)."""
    return df.groupby("trip_id")[entity_col].agg(lambda s: s.mode().iat[0])


def anchors(df: pd.DataFrame, entity_col: str = "vehicle_token", cut: int = EDGE_CUT_S,
            methods: tuple[str, ...] = ("edge", "extrapolate"), min_clips: int = 3) -> list[dict]:
    ent = trip_entities(df, entity_col)
    out = []
    for trip_id, g in df.groupby("trip_id"):
        duration = g["trip_duration_s"].iat[0]
        is_start = g["trip_offset_s"] < cut
        is_end = g["trip_offset_s"] > duration - cut
        if "edge" in methods:
            for kind, mask in (("start", is_start), ("end", is_end)):
                for _, r in g[mask].iterrows():
                    out.append({"entity": ent[trip_id], "trip_id": trip_id, "kind": kind,
                                "method": "edge", "lat": r["lat"], "lon": r["lon"],
                                "clip_id": r["clip_id"]})
        mid = g[~is_start & ~is_end]
        if "extrapolate" in methods and len(mid) >= min_clips and mid["trip_offset_s"].nunique() > 1:
            frac = mid["trip_offset_s"] / duration
            for kind, x in (("start", 0.0), ("end", 1.0)):
                lat = float(np.polyval(np.polyfit(frac, mid["lat"], 1), x))
                lon = float(np.polyval(np.polyfit(frac, mid["lon"], 1), x))
                out.append({"entity": ent[trip_id], "trip_id": trip_id, "kind": kind,
                            "method": "extrapolate", "lat": lat, "lon": lon, "clip_id": None})
    return out


def cluster(points: list[dict], radius_m: float) -> list[list[dict]]:
    """Gom cụm tham lam: điểm vào cụm đầu tiên có tâm cách <= radius_m, không thì mở cụm mới.
    Điểm edge xếp trước để tâm cụm bám theo bằng chứng chính xác nhất."""
    clusters: list[list[dict]] = []
    centers: list[tuple[float, float]] = []
    for p in sorted(points, key=lambda p: p["method"] != "edge"):
        for i, (clat, clon) in enumerate(centers):
            if distance_m(clat, clon, p["lat"], p["lon"]) <= radius_m:
                clusters[i].append(p)
                n = len(clusters[i])
                centers[i] = (clat + (p["lat"] - clat) / n, clon + (p["lon"] - clon) / n)
                break
        else:
            clusters.append([p])
            centers.append((p["lat"], p["lon"]))
    return clusters


def attack(df: pd.DataFrame, entity_col: str = "vehicle_token", cut: int = EDGE_CUT_S,
           methods: tuple[str, ...] = ("edge", "extrapolate"), radius_m: float = 300,
           min_trips: int = 2) -> list[dict]:
    """Trả về danh sách địa điểm lặp lại (nghi là nhà/công ty) theo từng thực thể."""
    by_entity: dict[str, list[dict]] = {}
    for a in anchors(df, entity_col, cut, methods):
        by_entity.setdefault(a["entity"], []).append(a)
    places = []
    for entity, pts in by_entity.items():
        for c in cluster(pts, radius_m):
            trips = sorted({p["trip_id"] for p in c})
            if len(trips) < min_trips:
                continue
            used = sorted({p["method"] for p in c})
            places.append({
                "entity": entity,
                "lat": round(float(np.mean([p["lat"] for p in c])), 5),
                "lon": round(float(np.mean([p["lon"] for p in c])), 5),
                "n_trips": len(trips),
                "n_anchors": len(c),
                "methods": used,
                "severity": "high" if "edge" in used else "medium",
                "trip_ids": trips[:10],
                "evidence_clip_ids": sorted({p["clip_id"] for p in c if p["clip_id"]})[:10],
            })
    return sorted(places, key=lambda p: (-p["n_trips"], p["entity"]))


def evaluate(places: list[dict], vehicles: pd.DataFrame, hit_m: float = 300) -> dict:
    """So với nhà/công ty thật trong data/vehicles.csv (khớp theo vehicle_token)."""
    truth = vehicles.set_index("vehicle_token")
    hits, homes, any_found = 0, set(), set()
    for p in places:
        if p["entity"] not in truth.index:
            p["match"] = None
            continue
        v = truth.loc[p["entity"]]
        d_home = distance_m(p["lat"], p["lon"], v["home_lat"], v["home_lon"])
        d_work = distance_m(p["lat"], p["lon"], v["work_lat"], v["work_lon"])
        label, d = ("home", d_home) if d_home <= d_work else ("work", d_work)
        p["match"] = {"place": label, "error_m": round(d)} if d <= hit_m else None
        if p["match"]:
            hits += 1
            any_found.add(p["entity"])
            if label == "home":
                homes.add(p["entity"])
    n = len(truth)
    return {
        "places_found": len(places),
        "place_precision": round(hits / len(places), 3) if places else None,
        "vehicles": n,
        "vehicles_home_located": len(homes),
        "home_rate": round(len(homes) / n, 3) if n else None,
        "vehicles_any_place_located": len(any_found),
        "median_error_m": int(np.median([p["match"]["error_m"] for p in places if p.get("match")]))
                          if hits else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--entity", default="vehicle_token", help="cột định danh xe/người")
    ap.add_argument("--methods", default="edge,extrapolate")
    ap.add_argument("--cut", type=int, default=EDGE_CUT_S, help="số giây đầu/cuối chuyến phải bị cắt")
    ap.add_argument("--radius", type=float, default=300, help="bán kính gom cụm (m)")
    ap.add_argument("--min-trips", type=int, default=2)
    ap.add_argument("--vehicles", type=Path, help="data/vehicles.csv để chấm điểm")
    ap.add_argument("--out", type=Path, default=Path("reports/attacks/reident_gps.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df = pd.read_csv(args.manifest)
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    places = attack(df, args.entity, args.cut, methods, args.radius, args.min_trips)
    result = {"attack": "reident_gps", "source": str(args.manifest), "methods": list(methods),
              "radius_m": args.radius, "min_trips": args.min_trips}
    if args.vehicles:
        result["eval"] = evaluate(places, pd.read_csv(args.vehicles))
    result["places"] = places

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    n_ent = len({p["entity"] for p in places})
    high = sum(p["severity"] == "high" for p in places)
    print(f"reident_gps methods={','.join(methods)} -> {args.out}")
    print(f"{len(places)} địa điểm lặp lại trên {n_ent} xe ({high} high / {len(places) - high} medium)")
    for p in places[:8]:
        m = p.get("match")
        tag = f"  ~ {m['place']} {m['error_m']}m" if m else ""
        print(f"  {p['entity'][:20]:<20} ({p['lat']:.4f}, {p['lon']:.4f}) "
              f"{p['n_trips']:>2} chuyến {'+'.join(p['methods']):<17}{tag}")
    if "eval" in result:
        e = result["eval"]
        print(f"\nplace_precision={e['place_precision']}  nhà bị lộ: {e['vehicles_home_located']}/"
              f"{e['vehicles']} xe (home_rate={e['home_rate']})  sai số trung vị={e['median_error_m']}m")


if __name__ == "__main__":
    main()
