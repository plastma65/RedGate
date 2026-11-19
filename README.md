# RedGate — AI Red Team cho pipeline thu thập dữ liệu xe tự lái

Agent đóng vai kẻ tấn công đọc **manifest/metadata** để tìm đường làm lộ dữ liệu
(vị trí nhà, danh tính chủ xe, bucket public...), rồi biến mỗi phát hiện thành
luật **Pandera / Great Expectations** để chặn trước khi dữ liệu vào kho.

> Dữ liệu trong repo là **giả lập**, không phải dữ liệu thật của bất kỳ hãng nào.

## Tuần 1 — chạy thử

```bash
pip install -r requirements.txt
python -m redgate.gen_manifest --rows 5000 --vuln-rate 0.08 --seed 42
python -m redgate.validate data/manifest.csv --truth data/ground_truth.csv
pytest -q
```

## Cấu trúc

```
redgate/
  gen_manifest.py          # sinh manifest + cài 12 loại lỗ hổng (ground truth)
  schemas/manifest_schema.py  # luật Pandera, tên check = tên lỗ hổng
  validate.py              # chạy luật, xuất findings, chấm recall/precision
agent/                     # tuần 2–3: recon, attacks, rulegen, report
tests/
```

## 12 loại lỗ hổng cài sẵn

| Lỗ hổng | Rủi ro |
|---|---|
| gps_high_precision | Tọa độ chính xác -> lộ vị trí |
| trip_edge_not_trimmed | Đầu/cuối chuyến -> lộ nhà/công ty |
| not_blurred, old_anon_version | Mặt người, biển số chưa ẩn danh |
| raw_vin, raw_driver_id | Liên kết danh tính chủ xe/tài xế |
| missing_consent, bad_retention | Thiếu căn cứ pháp lý |
| public_bucket, region_not_allowed | Lưu sai chỗ / sai vùng |
| checksum_mismatch, unknown_schema_version | Bị sửa khi truyền / schema trôi |

## Roadmap
- Tuần 2: agent recon (LLM nhận diện cột nhạy cảm) + 2 kịch bản tấn công (GPS re-identification, VIN probe)
- Tuần 3: agent sinh luật GX từ finding, GX Data Docs, báo cáo pentest
- Sau MVP: k-anonymity, dữ liệu nuScenes/Waymo, CI, đối chiếu luật bảo vệ dữ liệu cá nhân VN
