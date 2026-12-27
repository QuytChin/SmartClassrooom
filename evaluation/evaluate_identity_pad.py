"""Công cụ ghi nhận & tính toán thực nghiệm Nhận diện khuôn mặt + Chống giả mạo (PAD).

Tách bạch rõ 3 nhóm sai số từ nhật ký phép thử (trial CSV):
1. Sai số nhận dạng sinh trắc (Biometric Verification / Identification trước PAD):
   - Bio-FRR (FNMR): Tỷ lệ người thật đã đăng ký (genuine) bị từ chối ở bước phát hiện/khớp mặt.
   - Bio-FAR (FMR):  Tỷ lệ người lạ chưa đăng ký (impostor) bị khớp nhầm >= ngưỡng cosine.
2. Sai số phát hiện giả mạo (PAD / Anti-Spoofing):
   - BPCER: Tỷ lệ người thật (genuine + khớp mặt) bị thuật toán liveness/bezel từ chối nhầm.
   - APCER (tổng & tách theo print_attack / screen_attack / replay_attack):
     Tỷ lệ lượt tấn công giả mạo vượt qua được bước kiểm tra PAD.
3. Sai số toàn hệ thống đầu-cuối (End-to-End System Acceptance):
   - System FRR trên người thật đúng lớp, System FAR trên impostor và trên các loại giả mạo,
     kèm phân rã theo điều kiện ánh sáng, khoảng cách, đeo kính và độ trễ (mean / median / p95 ms).

Không tự sinh số liệu giả: khi CSV chưa có dòng phép thử, xuất trạng thái "CHƯA ĐO".
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from typing import Dict, List

TRIAL_FIELDS = [
    "trial_id",
    "session_id",
    "subject_id",
    "claimed_id",
    "category",          # genuine | impostor | print_attack | screen_attack | replay_attack
    "lighting",          # sang_thuong | thieu_sang | nguoc_sang
    "distance_m",        # VD: 0.5, 1.5, 3.0
    "glasses",           # none | clear | thick_frame
    "face_detected",     # 0 | 1
    "identity_matched",  # 0 | 1
    "similarity",        # float [0..1]
    "pad_passed",        # 0 | 1
    "system_accepted",   # 0 | 1
    "latency_ms",        # float >= 0
    "notes",
]

VALID_CATEGORIES = {
    "genuine",
    "impostor",
    "print_attack",
    "screen_attack",
    "replay_attack",
}


def init_trial_template(csv_path: Path) -> Path:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
    return csv_path


def _to_bool(val: str) -> bool:
    return str(val).strip().lower() in {"1", "true", "yes", "ok"}


def _rate(num: int, den: int):
    return round(num / den, 4) if den > 0 else None


def _percentile(values: List[float], p: float):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def evaluate_trials(csv_path: Path) -> dict:
    csv_path = Path(csv_path)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        raw_rows = list(csv.DictReader(f))

    rows = []
    for i, r in enumerate(raw_rows, start=1):
        cat = str(r.get("category", "")).strip()
        if not cat:
            continue
        if cat not in VALID_CATEGORIES:
            raise ValueError(f"Dòng {i}: category không hợp lệ '{cat}' (cần thuộc {sorted(VALID_CATEGORIES)})")
        rows.append(
            {
                "trial_id": str(r.get("trial_id") or i),
                "category": cat,
                "lighting": str(r.get("lighting") or "unspecified").strip(),
                "distance_m": str(r.get("distance_m") or "unspecified").strip(),
                "glasses": str(r.get("glasses") or "unspecified").strip(),
                "face_detected": _to_bool(r.get("face_detected", "0")),
                "identity_matched": _to_bool(r.get("identity_matched", "0")),
                "similarity": float(r.get("similarity") or 0.0),
                "pad_passed": _to_bool(r.get("pad_passed", "0")),
                "system_accepted": _to_bool(r.get("system_accepted", "0")),
                "latency_ms": float(r.get("latency_ms") or 0.0),
            }
        )

    if not rows:
        return {"status": "CHƯA ĐO", "total_trials": 0}

    genuine = [r for r in rows if r["category"] == "genuine"]
    impostor = [r for r in rows if r["category"] == "impostor"]
    attacks = [r for r in rows if r["category"] in {"print_attack", "screen_attack", "replay_attack"}]

    # 1. Biometric recognition metrics (independent of PAD)
    det_recall_genuine = _rate(sum(1 for r in genuine if r["face_detected"]), len(genuine))
    bio_frr = _rate(sum(1 for r in genuine if not (r["face_detected"] and r["identity_matched"])), len(genuine))
    bio_far = _rate(sum(1 for r in impostor if r["face_detected"] and r["identity_matched"]), len(impostor))

    # 2. PAD metrics
    genuine_matched = [r for r in genuine if r["face_detected"] and r["identity_matched"]]
    bpcer = _rate(sum(1 for r in genuine_matched if not r["pad_passed"]), len(genuine_matched))
    apcer_overall = _rate(sum(1 for r in attacks if r["pad_passed"]), len(attacks))
    apcer_by_attack: Dict[str, dict] = {}
    for atk_type in ("print_attack", "screen_attack", "replay_attack"):
        subset = [r for r in attacks if r["category"] == atk_type]
        apcer_by_attack[atk_type] = {
            "trials": len(subset),
            "pad_bypassed": sum(1 for r in subset if r["pad_passed"]),
            "system_accepted": sum(1 for r in subset if r["system_accepted"]),
            "apcer": _rate(sum(1 for r in subset if r["pad_passed"]), len(subset)),
            "e2e_spoof_far": _rate(sum(1 for r in subset if r["system_accepted"]), len(subset)),
        }

    # 3. End-to-end system metrics & condition slices
    sys_frr = _rate(sum(1 for r in genuine if not r["system_accepted"]), len(genuine))
    sys_impostor_far = _rate(sum(1 for r in impostor if r["system_accepted"]), len(impostor))
    latencies = [r["latency_ms"] for r in rows if r["latency_ms"] > 0]

    condition_slices: Dict[str, dict] = {}
    for key in ("lighting", "distance_m", "glasses"):
        values = sorted({r[key] for r in genuine})
        for v in values:
            g_sub = [r for r in genuine if r[key] == v]
            condition_slices[f"{key}={v}"] = {
                "genuine_trials": len(g_sub),
                "system_frr": _rate(sum(1 for r in g_sub if not r["system_accepted"]), len(g_sub)),
                "bio_frr": _rate(sum(1 for r in g_sub if not (r["face_detected"] and r["identity_matched"])), len(g_sub)),
            }

    return {
        "status": "ĐÃ ĐO",
        "total_trials": len(rows),
        "counts": {
            "genuine": len(genuine),
            "impostor": len(impostor),
            "attacks": len(attacks),
        },
        "biometric": {
            "detection_recall_genuine": det_recall_genuine,
            "bio_frr": bio_frr,
            "bio_far_impostor": bio_far,
        },
        "pad": {
            "bpcer_on_matched_genuine": bpcer,
            "apcer_overall": apcer_overall,
            "by_attack": apcer_by_attack,
        },
        "end_to_end": {
            "system_frr_genuine": sys_frr,
            "system_far_impostor": sys_impostor_far,
        },
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "median": round(median(latencies), 2) if latencies else None,
            "p95": _percentile(latencies, 95.0),
        },
        "condition_slices_genuine": condition_slices,
    }


def format_markdown(summary: dict) -> str:
    if summary.get("status") != "ĐÃ ĐO":
        return (
            "# Kết quả Thực nghiệm Nhận diện & PAD\n\n"
            "- **Trạng thái:** `CHƯA ĐO` (chưa có dữ liệu phép thử thực tế trong file CSV).\n"
            "- Không suy diễn hoặc công bố độ chính xác khi chưa thu thập mẫu người thật và mẫu tấn công.\n"
        )
    fmt = lambda x: "CHƯA ĐO" if x is None else f"{x * 100:.2f}%"
    bio = summary["biometric"]
    pad = summary["pad"]
    e2e = summary["end_to_end"]
    lat = summary["latency_ms"]
    lines = [
        "# Kết quả Thực nghiệm Nhận diện & PAD",
        "",
        f"- Tổng số phép thử: **{summary['total_trials']}** "
        f"(Genuine: {summary['counts']['genuine']}, Impostor: {summary['counts']['impostor']}, "
        f"Spoof attacks: {summary['counts']['attacks']})",
        "",
        "## 1. Sai số Nhận dạng Sinh trắc (tách riêng trước PAD)",
        "",
        f"- Detection Recall (người thật đã đăng ký): **{fmt(bio['detection_recall_genuine'])}**",
        f"- Biometric FRR (từ chối nhầm mặt người thật): **{fmt(bio['bio_frr'])}**",
        f"- Biometric FAR (nhận nhầm người lạ chưa đăng ký): **{fmt(bio['bio_far_impostor'])}**",
        "",
        "## 2. Sai số Phát hiện Giả mạo (PAD / Liveness & Bezel Heuristic)",
        "",
        f"- BPCER (người thật khớp mặt nhưng bị liveness từ chối): **{fmt(pad['bpcer_on_matched_genuine'])}**",
        f"- APCER tổng (giả mạo vượt qua PAD): **{fmt(pad['apcer_overall'])}**",
        "",
        "| Loại tấn công | Số lượt | Vượt PAD | Hệ thống chấp nhận | APCER | E2E Spoof FAR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for atk, info in pad["by_attack"].items():
        lines.append(
            f"| `{atk}` | {info['trials']} | {info['pad_bypassed']} | {info['system_accepted']} "
            f"| {fmt(info['apcer'])} | {fmt(info['e2e_spoof_far'])} |"
        )
    lines.extend(
        [
            "",
            "## 3. Hiệu năng Đầu-Cuối & Độ trễ",
            "",
            f"- End-to-End System FRR (người thật): **{fmt(e2e['system_frr_genuine'])}**",
            f"- End-to-End System FAR (người lạ): **{fmt(e2e['system_far_impostor'])}**",
            f"- Độ trễ xử lý: mean **{lat['mean'] or 'CHƯA ĐO'} ms**, "
            f"median **{lat['median'] or 'CHƯA ĐO'} ms**, p95 **{lat['p95'] or 'CHƯA ĐO'} ms**",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá FAR/FRR sinh trắc và APCER/BPCER chống giả mạo.")
    parser.add_argument("--trials", type=Path, required=True, help="Đường dẫn file CSV nhật ký phép thử.")
    parser.add_argument("--init-template", action="store_true", help="Khởi tạo file CSV mẫu rỗng đúng cột.")
    parser.add_argument("--json-out", type=Path, default=None, help="Đường dẫn ghi kết quả JSON.")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Đường dẫn ghi báo cáo Markdown.")
    args = parser.parse_args()

    if args.init_template:
        init_trial_template(args.trials)
        print(f"Đã tạo template phép thử tại: {args.trials}")
        return

    summary = evaluate_trials(args.trials)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = format_markdown(summary)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
