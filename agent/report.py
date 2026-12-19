"""Report (tuần 3): gộp recon + attack + rulegen thành báo cáo pentest Markdown.

Mọi con số lấy thẳng từ file kết quả hoặc tính lại từ manifest, không nhờ LLM viết, nên báo cáo
không thể bịa số. Không in VIN/SĐT thô, tọa độ nhà hay token đầy đủ.

Chạy (sau 2 attack và rulegen --vehicles):
  python -m agent.report data/manifest.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from agent.recon import classify_heuristic
from agent.rulegen import collect_findings
from redgate.rule_templates import run_rules
from redgate.validate import run as run_manual_rules

SEVERITY = {"high": "Cao", "medium": "Trung bình"}
ORDER = list(SEVERITY)
CWE = {
    "359": "CWE-359 (lộ thông tin cá nhân)",
    "759": "CWE-759 (hash một chiều không salt)",
    "1230": "CWE-1230 (lộ thông tin nhạy cảm qua metadata)",
}
CATEGORY = {"pii": "Định danh / token giả danh", "location": "Vị trí",
            "quasi_identifier": "Ghép lại thì nhận diện được", "governance": "Quản trị, tuân thủ"}

# Nội dung viết tay theo loại finding; số liệu được điền ở build_findings().
TEXT = {
    "raw_identifier": {
        "title": "{kind} thô trong cột `{column}`", "cwe": ["359"],
        "impact": "Ai đọc được manifest là biết ngay danh tính. Một giá trị thô còn kéo theo các "
                  "clip khác của cùng xe/tài xế, dù những clip đó đã được token hóa.",
        "fix": "Token hóa ngay trên xe hoặc ở cổng nhận dữ liệu. Xóa giá trị thô đã lỡ lưu, kể cả "
               "trong bản sao lưu và log."},
    "weak_token": {
        "title": "Token trong `{column}` tính ngược lại được", "cwe": ["759", "359"],
        "impact": "Token không phải giả danh thật: ai có danh sách VIN hoặc số điện thoại đều tự "
                  "tính ra token và tìm được mọi clip liên quan.",
        "fix": "Thay bằng HMAC với khóa bí mật giữ trong KMS, có lịch xoay khóa, rồi tạo lại toàn "
               "bộ token cũ. Chỉ thêm salt công khai là chưa đủ, vì số điện thoại vẫn dò hết được."},
    "trip_edge": {
        "title": "Clip sát đầu/cuối chuyến chưa bị cắt", "cwe": ["1230", "359"],
        "impact": "Các clip này được ghi khi xe vừa rời hoặc sắp đến nơi đỗ. Gom các chuyến của "
                  "cùng một xe là ra nhà hoặc nơi làm việc.",
        "fix": "Cắt vùng đầu/cuối chuyến trước khi tải lên và giữ luật bên dưới làm lớp chặn thứ hai."},
    "linkable_trips": {
        "title": "Token cố định cho phép nối mọi chuyến của một xe", "cwe": ["1230"],
        "impact": "Dù đã cắt đầu/cuối, ngoại suy nhiều chuyến của cùng một token vẫn ra nhà và nơi làm việc.",
        "fix": "Cấp token khác nhau cho từng chuyến. Việc cần nối chuyến thì làm ở hệ thống riêng có "
               "kiểm soát truy cập."},
    "location_only": {
        "title": "Vị trí vẫn lộ nhà khi không dùng token", "cwe": ["1230"],
        "impact": "Chỉ gom cụm điểm đầu/cuối ngoại suy theo địa lý, không cần biết xe nào, vẫn ra vị "
                  "trí nhà. Đổi token không chặn được cách này.",
        "fix": "Phát hành bản đã qua `redgate.sanitize`: xóa vị trí trong vùng che quanh nhà/công ty, tâm "
               "vùng bị dịch bằng khóa bí mật, và bỏ `trip_offset_s`, `trip_duration_s`."},
}


def load(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"Thiếu {path}. Hãy chạy 2 attack và `agent.rulegen --vehicles` trước.")
    return json.loads(path.read_text(encoding="utf-8"))


def check_fresh(df: pd.DataFrame, vin: dict, gps: dict, rules: dict) -> None:
    """Các file kết quả phải thuộc đúng manifest này, nếu không báo cáo sẽ trộn số liệu cũ."""
    ids = ({f["clip_id"] for f in vin["findings"]}
           | {c for p in gps["places"] for c in p["evidence_clip_ids"]})
    if not ids <= set(df["clip_id"]):
        raise ValueError("báo cáo attack không khớp manifest")
    if "residual_risk" not in rules:
        raise ValueError("file luật thiếu residual_risk, hãy chạy rulegen với --vehicles")
    if rules["residual_risk"]["before"]["rows"] != len(df):
        raise ValueError("file luật được sinh từ manifest khác")
    for r in rules["rules"]:
        now = run_rules(df, [r], None)["clip_id"].nunique()
        if now != r["verified"]["flagged_rows"]:
            raise ValueError(f"luật {r['name']} bắt {now} dòng, file luật ghi {r['verified']['flagged_rows']}")


def build_findings(df: pd.DataFrame, vin: dict, gps: dict, rules: dict) -> list[dict]:
    rr = rules["residual_risk"]
    n = rr["vehicles"]
    by_name = {r["name"]: r for r in rules["rules"]}
    out = []
    for f in collect_findings(df, vin, gps):
        x, kind, ev = f["facts"], f["type"], []
        fill = {"column": x.get("column"), "kind": {"vin": "VIN", "phone": "Số điện thoại"}.get(x.get("kind"))}
        if kind == "raw_identifier":
            links = [l for l in vin["linkage"] if l["column"] == x["column"] and l["kind"] == x["kind"]]
            ev.append(f"{len(f['evidence'])} dòng chứa giá trị thô, thuộc {len(links)} giá trị khác nhau.")
            if links:
                top = max(links, key=lambda l: l["linked_clips"])
                # không in cả dạng che (098*****37): phần bị che của SĐT chỉ còn 1e5 khả năng
                ev.append(f"Nặng nhất: một giá trị kéo theo {top['linked_clips']} clip "
                          f"của {top['linked_trips']} chuyến.")
        elif kind == "weak_token":
            ev.append(f"Token = `{x['prefix']}` + {x['hex_len']} ký tự đầu của {x['algo']}, không salt; "
                      f"xác nhận bằng {x['confirmed_by']} dòng có giá trị thô.")
            if x["column"] == "vehicle_token":
                ev.append(f"Có danh sách VIN thì khớp được {rr['before']['tokens_matched_by_vin_list']}/{n} xe.")
            if x["column"] == "driver_token" and "dictionary_attack" in vin:
                d = vin["dictionary_attack"]
                ev.append(f"Dò hết {d['space']:,} số điện thoại mất khoảng "
                          f"{d['est_minutes_single_core_python']} phút trên 1 nhân CPU (ước lượng từ tốc độ đo được).")
        elif kind == "trip_edge":
            ev.append(f"{len(f['evidence'])} clip bằng chứng, cách đầu/cuối chuyến tối đa "
                      f"{x['max_seconds_from_edge']} giây.")
            ev.append(f"Riêng các clip này đủ lộ nhà của {rr['before']['homes_by_edge_clips']}/{n} xe.")
        elif kind == "linkable_trips":
            ev.append(f"Sau khi đã chặn clip đầu/cuối, vẫn tìm ra nhà của "
                      f"{rr['after_gate']['homes_by_token_linking']}/{n} xe.")
        out.append({**f, **TEXT[kind], "title": TEXT[kind]["title"].format(**fill),
                    "evidence_text": ev, "rule": by_name.get(f["name"])})
    left = rr["after_gate_and_token_rotation"]["homes_by_location_only"]
    if left:
        out.append({"name": "location_only", "type": "location_only", "severity": "medium", "evidence": [],
                    **TEXT["location_only"], "rule": None,
                    "evidence_text": [f"Sau khi áp luật và đổi token theo chuyến, vẫn tìm ra nhà của {left}/{n} xe."]})
    out.sort(key=lambda f: ORDER.index(f["severity"]))
    for i, f in enumerate(out, 1):
        f["id"] = f"RG-{i:02d}"
    return out


def status(f: dict) -> str:
    if f["rule"] is None:
        return "Giảm được, chưa hết"
    return "Có luật chặn" if f["rule"]["level"] == "gate" else "Cần sửa pipeline"


def table(head: list[str], rows: list[list]) -> str:
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(esc, r)) + " |" for r in rows])


def render(df: pd.DataFrame, vin: dict, gps: dict, rules: dict, manual: pd.DataFrame,
           source: str, sha256: str, today: date, sweep: dict | None = None) -> str:
    fs, rr = build_findings(df, vin, gps, rules), rules["residual_risk"]
    n, b, g, t = rr["vehicles"], rr["before"], rr["after_gate"], rr["after_gate_and_token_rotation"]
    count = {s: sum(f["severity"] == s for f in fs) for s in SEVERITY}
    out = [
        "# Báo cáo pentest: manifest dữ liệu xe tự lái (RedGate)",
        f"Ngày {today:%d/%m/%Y}. **Dữ liệu giả lập**, không thuộc hãng xe nào.",
        "## 1. Tóm tắt",
        f"Chỉ với quyền đọc manifest ({len(df):,} clip, {n} xe), kẻ tấn công tìm được nhà của "
        f"**{b['homes_by_token_linking']}/{n} xe** và {b['raw_identifiers']} dòng chứa VIN hoặc số điện thoại thô.",
        f"Có {len(fs)} phát hiện: " + ", ".join(f"{c} mức {SEVERITY[s].lower()}" for s, c in count.items() if c) + ".",
        f"Luật tự sinh loại {b['rows'] - g['rows']} dòng và đưa số định danh thô còn {g['raw_identifiers']}. "
        f"Nhưng chặn từng dòng không sửa được lỗi thiết kế: sau khi chặn vẫn lộ nhà "
        f"{g['homes_by_token_linking']}/{n} xe, và sau khi đổi cả token vẫn lộ {t['homes_by_location_only']}/{n} "
        "xe nếu chỉ dùng vị trí.",
        table(["Mã", "Phát hiện", "Mức độ", "Trạng thái"],
              [[f["id"], f["title"], SEVERITY[f["severity"]], status(f)] for f in fs]),
        "## 2. Phạm vi và cách làm",
        f"- Đối tượng: `{source}`, SHA-256 `{sha256}`.\n"
        "- Giả định: kẻ tấn công đọc được manifest, không có video/lidar và không có khóa nội bộ.\n"
        "- Các bước: phân loại cột, dò định danh thô và bẻ token (`vin_probe`), tìm nhà từ GPS "
        "(`reident_gps`), sinh luật, áp luật rồi tấn công lại.\n"
        f"- Một nhà được tính là bị lộ khi điểm tìm ra cách nhà thật không quá {gps['radius_m']:.0f} m.\n"
        "- Mức **Cao**: lộ từ chính giá trị được ghi trong manifest, chỉ cần đối chiếu đơn giản. "
        "Mức **Trung bình**: phải ngoại suy vị trí không có trong manifest.",
        "Cột nhạy cảm (phân loại bằng heuristic):",
    ]
    cats: dict[str, list[str]] = {}
    for c in classify_heuristic(df):
        cats.setdefault(c["category"], []).append(f"`{c['column']}`")
    out.append(table(["Nhóm", "Cột"], [[v, ", ".join(cats[k])] for k, v in CATEGORY.items() if k in cats]))

    out.append("## 3. Chi tiết phát hiện")
    for f in fs:
        out.append(f"### {f['id']}. {f['title']}")
        lines = [f"- **Mức độ:** {SEVERITY[f['severity']]}. **Trạng thái:** {status(f)}.",
                 f"- **Phân loại:** {', '.join(CWE[c] for c in f['cwe'])}.",
                 f"- **Bằng chứng:** {' '.join(f['evidence_text'])}"]
        if f["evidence"]:
            lines.append("- **Clip mẫu:** " + ", ".join(f"`{c}`" for c in sorted(f["evidence"])[:3]) + ".")
        lines += [f"- **Ảnh hưởng:** {f['impact']}", f"- **Khắc phục:** {f['fix']}"]
        r = f["rule"]
        if r:
            params = ", ".join(f"{k}={v}" for k, v in r["params"].items())
            v = r["verified"]
            note = (f"báo nhầm {v['clean_rows_flagged']} dòng trên dữ liệu sạch" if r["level"] == "gate"
                    else "chỉ cảnh báo, không chặn dòng")
            lines.append(f"- **Luật:** `{r['template']}({params})`, bắt {v['flagged_rows']} dòng, {note}.")
        out.append("\n".join(lines))

    labels = {
        "rows": "Số clip còn lại", "raw_identifiers": "Dòng có định danh thô",
        "tokens_matched_by_vin_list": "Xe khớp được bằng danh sách VIN",
        "homes_by_edge_clips": "Xe lộ nhà qua clip đầu/cuối chuyến",
        "homes_by_token_linking": "Xe lộ nhà khi nối chuyến bằng token",
        "homes_by_location_only": "Xe lộ nhà chỉ bằng vị trí"}
    out += ["## 4. Tấn công lại sau khi áp luật",
            table(["Chỉ số", "Trước", "Sau khi chặn dòng", "Thêm đổi token theo chuyến"],
                  [[label, b[k], g[k], t[k]] for k, label in labels.items()]),
            "Cột cuối là mô phỏng: token được thay bằng HMAC khóa ngẫu nhiên, khác nhau theo từng chuyến."]

    if sweep:
        by = {(r["variant"], r["radius_m"]): r for r in sweep["results"]}
        radii = sorted({r for v, r in by if v == "displaced"})
        pct = lambda x: f"{x:.0%}"  # noqa: E731
        out += ["### Che vị trí quanh nhà/công ty",
                f"Đo riêng trên {sweep['vehicles']} xe giả lập. Kẻ tấn công được giả định nối được mọi chuyến của "
                f"một xe, biết bán kính và đoán tối ưu; trúng khi cách nhà không quá {sweep['hit_m']} m.",
                table(["Bán kính (m)", "Clip còn vị trí", "Lộ nhà: tâm dịch bí mật", "Lộ nhà: tâm đúng nơi đỗ*"],
                      [[r, pct(by["displaced", r]["clips_with_location"]), pct(by["displaced", r]["home_rate"]),
                        pct(by["centered", r]["home_rate"])] for r in radii]),
                "*Cách đơn giản hay dùng, để so sánh: biết bán kính là cộng ngược ra nhà. Clip mất vị trí vẫn được "
                "phát hành, chỉ bị cắt liên kết với chuyến gốc."]

    auto = {r["name"] for r in rules["rules"]}
    rest = manual[~manual["vuln"].isin(auto)]["vuln"].value_counts()
    out.append("## 5. Vi phạm khác do luật viết tay phát hiện")
    if len(rest):
        out += ["Các lỗi này chưa có kịch bản tấn công riêng, nên chưa đánh giá mức độ.",
                table(["Luật", "Số clip"], [[f"`{k}`", v] for k, v in rest.items()])]
    else:
        out.append("Không có.")

    todo = {"Có luật chặn": "Bật luật ở cổng nhận dữ liệu và sửa nguồn phát sinh",
            "Cần sửa pipeline": "Sửa cách tạo token", "Giảm được, chưa hết": "Phát hành bản đã che vị trí, chọn bán kính theo bảng ở mục 4"}
    steps = [(a, [f["id"] for f in fs if status(f) == s]) for s, a in todo.items()]
    out += ["## 6. Thứ tự xử lý đề xuất",
            "\n".join(f"{i}. {a} ({', '.join(ids)})." for i, (a, ids) in
                      enumerate([s for s in steps if s[1]], 1)),
            "## 7. Giới hạn",
            "- Dữ liệu giả lập và lộ trình là đường thẳng, nên tỉ lệ lộ nhà cao hơn thực tế. Cần đo lại "
            "trên dữ liệu lái xe thật trước khi dùng con số này để quyết định.\n"
            "- Mới có 2 kịch bản tấn công trên metadata. Chưa kiểm tra nội dung ảnh/lidar, quyền truy cập "
            "bucket hay API.\n"
            "- \"Có luật chặn\" nghĩa là luật đã được kiểm chứng trên dữ liệu thử, không phải đã triển khai."]
    return "\n\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--vin", type=Path, default=Path("reports/attacks/vin_probe.json"))
    ap.add_argument("--gps", type=Path, default=Path("reports/attacks/reident_gps.json"))
    ap.add_argument("--rules", type=Path, default=Path("rules/generated_rules.json"))
    ap.add_argument("--sweep", type=Path, default=Path("docs/privacy_sweep.json"),
                    help="kết quả agent.privacy_sweep (không có thì bỏ qua mục này)")
    ap.add_argument("--out", type=Path, default=Path("docs/pentest_report.md"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df = pd.read_csv(args.manifest)
    vin, gps, rules = load(args.vin), load(args.gps), load(args.rules)
    try:
        check_fresh(df, vin, gps, rules)
    except ValueError as e:
        sys.exit(f"Số liệu không khớp: {e}. Hãy chạy lại 2 attack và rulegen trên manifest này.")
    text = render(df, vin, gps, rules, run_manual_rules(args.manifest), args.manifest.as_posix(),
                  hashlib.sha256(args.manifest.read_bytes()).hexdigest(), date.today(),
                  load(args.sweep) if args.sweep.exists() else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Đã ghi báo cáo -> {args.out}")


if __name__ == "__main__":
    main()
