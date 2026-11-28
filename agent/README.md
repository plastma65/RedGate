# agent/ — tuần 2–3

Chỗ để xây AI Agent. Gợi ý các module:

- [x] `recon.py` — đưa schema + 20 dòng mẫu cho LLM, yêu cầu trả JSON: cột nào là PII / quasi-identifier / vị trí, lý do.
  *Mẹo kiểm thử:* đổi tên cột (`lat` -> `f_23`) xem LLM còn nhận ra không.
- [x] `attacks/reident_gps.py` — gom clip theo `trip_id`, lấy điểm gần đầu/cuối chuyến, xem có cụm lặp lại (nhà/công ty) không.
- [x] `attacks/vin_probe.py` — dò các cột ID có khớp định dạng VIN / số điện thoại không.
- [ ] `rulegen.py` — từ finding, cho LLM **chọn template luật** (không viết code tự do) + điền tham số -> sinh check Pandera/GX.
- [ ] `report.py` — xuất báo cáo pentest: finding, mức độ, bằng chứng, khắc phục.

Vòng lặp: recon -> attack -> rulegen -> validate lại -> report.
