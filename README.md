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

## Tuần 2 — recon + attacks

```bash
python -m agent.recon data/manifest.csv --backend heuristic --eval
python -m agent.recon data/manifest.csv --backend ollama --model qwen3:4b --eval   # cần `ollama serve`
python -m agent.attacks.reident_gps data/manifest.csv --vehicles data/vehicles.csv
python -m agent.attacks.vin_probe data/manifest.csv --truth data/ground_truth.csv
```

Kết quả trên manifest mặc định (5000 dòng, 20 xe, seed 42):

| Attack | Kết quả |
|---|---|
| `reident_gps --methods edge` (chỉ clip đầu/cuối chưa cắt) | lộ nhà 4/20 xe, precision 1.0 |
| `reident_gps` (edge + ngoại suy lộ trình) | lộ nhà 20/20 xe, sai số trung vị ~28 m* |
| `vin_probe` | 54 VIN + 39 SĐT thô, recall/precision 1.0; token = `sha256[:16]` không salt -> 1 VIN lộ kéo theo ~390 clip của xe đó; dò ngược toàn bộ SĐT ~1.3 phút trên 1 nhân CPU |

\* lộ trình giả lập là đường thẳng nên ngoại suy lạc quan hơn thực tế, nhưng vẫn cho thấy
chỉ cắt 2 phút đầu/cuối chuyến là chưa đủ.

## Tuần 3 — rulegen: attack -> luật -> kiểm chứng

```bash
python -m agent.rulegen data/manifest.csv --vehicles data/vehicles.csv                    # heuristic
python -m agent.rulegen data/manifest.csv --vehicles data/vehicles.csv --backend ollama   # LLM chọn template
python -m redgate.validate data/manifest.csv --rules rules/generated_rules.json --truth data/ground_truth.csv
```

Agent chỉ chọn template + tham số trong `redgate/rule_templates.py`. Luật phải bắt đủ bằng chứng và
không báo nhầm trên dữ liệu sạch mới được nhận. Luật `gate` chặn từng dòng, `advisory` báo lỗi thiết kế.

Chạy lại attack sau khi áp luật (20 xe):

| | Trước | Sau gate | + token HMAC theo chuyến |
|---|---|---|---|
| VIN/SĐT thô | 93 | 0 | 0 |
| Token khớp danh sách VIN bên ngoài | 20 | 20 | 0 |
| Nhà lộ qua clip đầu/cuối chuyến | 4 | 0 | 0 |
| Nhà lộ khi nối chuyến bằng token | 20 | 20 | 0 |
| Nhà lộ chỉ bằng vị trí, không cần token* | 20 | 20 | **20** |

Giới hạn: luật sinh ra chỉ phủ 3/12 lỗ hổng, vì hiện mới có 2 attack. Đổi token cũng chưa đủ, còn phải
che vị trí quanh nhà/công ty, xem mục dưới (*lộ trình giả lập là đường thẳng nên con số này lạc quan cho kẻ tấn công).

### Phát hành bản an toàn — che vị trí

```powershell
$env:REDGATE_KEY = "<chuỗi bí mật, ít nhất 16 ký tự, dùng lại cho mọi lần phát hành>"
python -m redgate.sanitize data/manifest.csv --places data/vehicles.csv --rules rules/generated_rules.json --radius 2000
python -m agent.privacy_sweep   # đo lại bảng dưới, khoảng 1 phút
```

`--places` là CSV nội bộ `vehicle_token, lat, lon`, mỗi dòng một địa điểm cần che. Clip trong vùng che vẫn
được phát hành nhưng mất vị trí và không nối được về chuyến gốc; thêm `--drop` để bỏ hẳn.

| Bán kính | Clip còn vị trí | Lộ nhà, tâm vùng dịch bí mật | Lộ nhà, tâm đúng nơi đỗ |
|---|---|---|---|
| 500 m | 86% | 68% | 93% |
| 1000 m | 71% | 38% | 89% |
| 2000 m (mặc định) | 46% | 21% | 68% |
| 3000 m | 30% | 13% | 40% |

Đo trên 300 xe giả lập, kẻ tấn công biết cách phòng thủ và nối được mọi chuyến. Chưa kiểm chứng trên dữ liệu
thật; cũng không che được nội dung ảnh/lidar.

### Báo cáo pentest

```bash
python -m agent.report data/manifest.csv   # -> docs/pentest_report.md
```

Báo cáo mẫu: [docs/pentest_report.md](docs/pentest_report.md). Số liệu lấy thẳng từ kết quả attack và luật,
không qua LLM; không in VIN, SĐT, token hay tọa độ. Kết quả cũ không khớp manifest thì bị từ chối.

## Cấu trúc

```
redgate/
  gen_manifest.py          # sinh manifest (đội xe có nhà/công ty) + cài 12 loại lỗ hổng
  schemas/manifest_schema.py  # luật Pandera, tên check = tên lỗ hổng
  rule_templates.py        # thư viện template luật cho agent chọn
  sanitize.py              # tạo bản phát hành: che vị trí, cắt liên kết, đổi token
  validate.py              # chạy luật (viết tay hoặc --rules), xuất findings, chấm recall/precision
agent/
  recon.py                 # phân loại cột nhạy cảm (heuristic / LLM qua Ollama)
  attacks/reident_gps.py   # tìm nhà/công ty từ GPS đầu-cuối chuyến
  attacks/vin_probe.py     # dò VIN/SĐT thô, bẻ token không salt
  rulegen.py               # finding -> luật đã kiểm chứng, đo phần còn lộ
  privacy_sweep.py         # đo bán kính che so với tỉ lệ lộ nhà
  report.py                # gộp kết quả thành báo cáo pentest
rules/generated_rules.json # luật do rulegen sinh ra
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
- ~~Tuần 2: agent recon (LLM nhận diện cột nhạy cảm) + 2 kịch bản tấn công (GPS re-identification, VIN probe)~~
- Tuần 3: ~~agent sinh luật từ finding (Pandera), báo cáo pentest~~, GX Data Docs
- Sau MVP: k-anonymity, dữ liệu nuScenes/Waymo, CI, đối chiếu luật bảo vệ dữ liệu cá nhân VN
