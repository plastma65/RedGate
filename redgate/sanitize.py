"""Tạo bản manifest phát hành: bản đã chặn lỗi + che địa điểm nhạy cảm + đổi token theo chuyến.

Đầu vào --places là CSV nội bộ gồm 3 cột vehicle_token, lat, lon: mỗi dòng một địa điểm cần che
(nhà, công ty, bãi đỗ...), một xe có thể có nhiều dòng. vehicles.csv giả lập cũng được nhận.

Vùng che: mỗi địa điểm của xe có một hình tròn bán kính R. Clip của xe đó nằm trong
vùng được GIỮ LẠI nhưng xóa vị trí và cắt mọi đường nối về chuyến gốc (--drop: bỏ hẳn clip).
  - Tâm vùng bị DỊCH ngẫu nhiên khỏi nơi đỗ (nơi đỗ vẫn nằm trong vùng). Nếu tâm đúng là nhà thì
    ai biết R cũng tính ngược ra được.
  - Độ dịch tính từ HMAC(khóa bí mật, xe + nơi đỗ), nên cố định qua mọi chuyến và mọi lần phát
    hành. Nếu mỗi lần một khác, lấy trung bình nhiều lần sẽ ra nhà.
Cũng bỏ trip_offset_s và trip_duration_s: còn hai cột này thì ngoại suy về giây 0 là ra nhà, bất
kể R lớn bao nhiêu.

Chạy (khóa phải giữ bí mật và dùng lại cho mọi lần phát hành):
  $env:REDGATE_KEY = "<chuỗi bí mật, ít nhất 16 ký tự>"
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
# storage_uri chứa trip_id; checksum băm từ storage_uri nên thử được từng trip_id; consent_id có thể
# dùng chung cho một người. Ai cần file của clip bị che thì tra nội bộ bằng clip_id.
LINKING_COLUMNS = ["storage_uri", "checksum", "consent_id"]
DEFAULT_RADIUS_M = 2000


def _unit(key: bytes, msg: str) -> float:
    """Số giả ngẫu nhiên trong [0, 1), cố định theo khóa và msg."""
    return int.from_bytes(hmac.new(key, msg.encode(), "sha256").digest()[:8], "big") / 2 ** 64


def zone_center(lat: float, lon: float, place_id: str, radius_m: float, key: bytes,
                displaced: bool = True) -> tuple[float, float]:
    """Tâm vùng che: dịch khỏi nơi đỗ một đoạn phân bố đều trong hình tròn bán kính R."""
    if not displaced:
        return lat, lon
    dist = radius_m * math.sqrt(_unit(key, place_id + "|dist"))
    angle = 2 * math.pi * _unit(key, place_id + "|angle")
    return (lat + dist * math.sin(angle) / METERS_PER_DEG,
            lon + dist * math.cos(angle) / (METERS_PER_DEG * math.cos(math.radians(lat))))


def load_places(path: Path) -> pd.DataFrame:
    return as_places(pd.read_csv(path))


def as_places(table: pd.DataFrame) -> pd.DataFrame:
    """Đưa về dạng dài (vehicle_token, lat, lon); tách home_*/work_* của vehicles.csv giả lập."""
    if "home_lat" in table.columns:
        table = pd.concat([table[["vehicle_token", f"{k}_lat", f"{k}_lon"]]
                          .set_axis(["vehicle_token", "lat", "lon"], axis=1) for k in ("home", "work")])
    missing = {"vehicle_token", "lat", "lon"} - set(table.columns)
    if missing:
        raise ValueError(f"danh sách địa điểm thiếu cột {sorted(missing)}")
    out = table[["vehicle_token", "lat", "lon"]].reset_index(drop=True)
    if out.isna().any().any() or not (out["lat"].between(-90, 90) & out["lon"].between(-180, 180)).all():
        raise ValueError("danh sách địa điểm có dòng trống hoặc tọa độ sai")
    return out


def in_zone(df: pd.DataFrame, places: pd.DataFrame, radius_m: float, key: bytes,
            displaced: bool = True) -> np.ndarray:
    """True = clip phải che: nằm trong vùng che của chính xe đó, hoặc không có tọa độ."""
    unknown = set(df["vehicle_token"]) - set(places["vehicle_token"])
    if unknown:
        # không biết địa điểm thì không che được: dừng thay vì phát hành dữ liệu chưa che
        raise ValueError(f"{len(unknown)} vehicle_token không có trong danh sách địa điểm")
    keep = np.ones(len(df), dtype=bool)
    token, lat, lon = df["vehicle_token"].to_numpy(), df["lat"].to_numpy(), df["lon"].to_numpy()
    for p in places.itertuples():
        place_id = f"{p.vehicle_token}|{p.lat:.6f}|{p.lon:.6f}"
        c_lat, c_lon = zone_center(p.lat, p.lon, place_id, radius_m, key, displaced)
        dy = (lat - c_lat) * METERS_PER_DEG
        dx = (lon - c_lon) * METERS_PER_DEG * math.cos(math.radians(c_lat))
        # so sánh ">" nên tọa độ rỗng (NaN) bị bỏ chứ không lọt
        keep &= (token != p.vehicle_token) | (np.hypot(dx, dy) > radius_m)
    return ~keep


def _token(key: bytes, msg: str) -> str:
    return "tok_" + hmac.new(key, msg.encode(), "sha256").hexdigest()[:16]


def rotate_tokens(df: pd.DataFrame, key: bytes, per: str = "trip_id") -> pd.DataFrame:
    """Token mới = HMAC(khóa, token cũ + trip_id): mỗi chuyến một token, không tính ngược được."""
    out = df.copy()
    for col in ("vehicle_token", "driver_token"):
        out[col] = [_token(key, f"{col}|{v}|{x}") for v, x in zip(df[col], df[per])]
    return out


def unlink(df: pd.DataFrame, key: bytes) -> pd.DataFrame:
    """Xóa vị trí và mọi thứ nối clip về chuyến gốc. Giữ giờ ghi hình thì vẫn suy ra được lúc xe
    khởi hành, nên captured_at chỉ còn ngày."""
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
    # xếp theo clip_id (ngẫu nhiên): thứ tự dòng gốc cho biết clip nào cùng chuyến
    return (pd.concat(parts).drop(columns=TIMING_COLUMNS)
            .sort_values("clip_id").reset_index(drop=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--places", type=Path, required=True, help="địa điểm cần che của từng xe (chỉ dùng nội bộ)")
    ap.add_argument("--rules", type=Path, required=True, help="luật gate chạy trước khi che")
    ap.add_argument("--radius", type=float, default=DEFAULT_RADIUS_M, help="bán kính vùng che (m)")
    ap.add_argument("--drop", action="store_true", help="bỏ hẳn clip trong vùng che thay vì chỉ xóa vị trí")
    ap.add_argument("--out", type=Path, default=Path("data/manifest_release.csv"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    key = os.environ.get("REDGATE_KEY", "").encode()
    if len(key) < 16:
        sys.exit("Cần biến môi trường REDGATE_KEY (ít nhất 16 ký tự), dùng lại cho mọi lần phát hành.")
    if args.radius <= 0:
        sys.exit("--radius phải lớn hơn 0")
    df = pd.read_csv(args.manifest)
    bad = set(run_rules(df, load_rules(args.rules))["clip_id"])
    gated = df[~df["clip_id"].isin(bad)].reset_index(drop=True)
    out = sanitize(gated, load_places(args.places), args.radius, key, args.drop)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(df)} clip -> {len(gated)} sau luật chặn -> phát hành {len(out)} clip, "
          f"{out['lat'].notna().sum()} còn vị trí (R={args.radius:.0f} m) -> {args.out}")


if __name__ == "__main__":
    main()
