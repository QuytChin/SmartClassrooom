"""Ablation tiền xử lý ảnh số trên pipeline phát hiện & nhận diện khuôn mặt YuNet + SFace.

So sánh 4 biến thể tiền xử lý trên cùng tập ground-truth và cùng ngưỡng Cosine cố định:
  1. original          : Ảnh BGR gốc
  2. gamma_only        : Chỉnh sáng Adaptive Gamma trên kênh L (CIELAB), tắt CLAHE
  3. clahe_only        : Cân bằng tương phản cục bộ CLAHE trên kênh L (CIELAB), tắt Gamma
  4. adaptive_pipeline : Pipeline thích ứng đầy đủ (Adaptive Gamma + CLAHE có điều kiện)

Kiểm soát chống rò rỉ dữ liệu (Data Leakage Guard):
  - Tập ảnh đăng ký (gallery) và tập ảnh kiểm thử (probes) phải tách rời hoàn toàn theo cả
    đường dẫn file lẫn cặp (subject_id, session_group/video_id). Nếu phát hiện trùng session_group
    giữa gallery và probe của cùng một người, công cụ từ chối chạy bằng ValueError.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

from config import (
    ADAPTIVE_GAMMA_MAX,
    ADAPTIVE_GAMMA_MIN,
    LOW_LIGHT_LUMINANCE_THRESHOLD,
    SFACE_COSINE_THRESHOLD,
)
from vision.preprocess import ImagePreprocessor

VARIANTS = ("original", "gamma_only", "clahe_only", "adaptive_pipeline")

GALLERY_FIELDS = ["image_path", "subject_id", "session_group"]
PROBE_FIELDS = [
    "image_path",
    "subject_id",
    "is_registered",  # 1 = đã đăng ký trong gallery, 0 = người lạ (unregistered impostor)
    "session_group",
    "split",          # val | test
    "lighting",
    "distance_m",
    "glasses",
]


def init_ablation_templates(target_dir: Path) -> Tuple[Path, Path]:
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    gallery_csv = target_dir / "gallery_manifest.csv"
    probes_csv = target_dir / "probes_manifest.csv"
    with gallery_csv.open("w", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=GALLERY_FIELDS).writeheader()
    with probes_csv.open("w", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=PROBE_FIELDS).writeheader()
    return gallery_csv, probes_csv


def validate_no_leakage(gallery_rows: List[dict], probe_rows: List[dict]) -> None:
    """Chặn rò rỉ frame cùng video/phiên quay giữa gallery đăng ký và tập probe đánh giá."""
    gallery_paths = set()
    gallery_subject_sessions = set()
    for row in gallery_rows:
        p = str(row["image_path"]).strip().replace("\\", "/")
        sid = str(row["subject_id"]).strip()
        grp = str(row.get("session_group") or "").strip()
        if not p or not sid or not grp:
            raise ValueError("Mỗi dòng gallery phải có đủ image_path, subject_id và session_group.")
        gallery_paths.add(p)
        gallery_subject_sessions.add((sid, grp))

    for row in probe_rows:
        p = str(row["image_path"]).strip().replace("\\", "/")
        sid = str(row["subject_id"]).strip()
        grp = str(row.get("session_group") or "").strip()
        if p in gallery_paths:
            raise ValueError(f"Leakage: ảnh probe '{p}' trùng trực tiếp với ảnh trong gallery!")
        if sid and grp and (sid, grp) in gallery_subject_sessions:
            raise ValueError(
                f"Leakage: probe của '{sid}' dùng chung session_group/video '{grp}' với gallery!"
            )


def apply_variant(preprocessor: ImagePreprocessor, bgr: np.ndarray, variant: str) -> np.ndarray:
    if variant == "original":
        return bgr
    if variant == "adaptive_pipeline":
        enh, _ = preprocessor.enhance_illumination(bgr)
        return enh
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if variant == "gamma_only":
        mean_l = float(cv2.mean(l_ch)[0])
        if mean_l < LOW_LIGHT_LUMINANCE_THRESHOLD:
            norm_mean = max(mean_l / 255.0, 0.05)
            gamma = max(ADAPTIVE_GAMMA_MIN, min(ADAPTIVE_GAMMA_MAX, math.log(0.5) / math.log(norm_mean)))
            l_ch = cv2.LUT(l_ch, preprocessor._get_gamma_lut(gamma))
        return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    if variant == "clahe_only":
        l_ch = preprocessor.clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    raise ValueError(f"Biến thể tiền xử lý không được hỗ trợ: {variant}")


def evaluate_ablation(
    gallery_rows: List[dict],
    probe_rows: List[dict],
    image_loader: Callable[[str], np.ndarray],
    face_engine,
    threshold: float = SFACE_COSINE_THRESHOLD,
    split: str = "test",
) -> dict:
    """Chạy đánh giá 4 biến thể tiền xử lý trên tập probe đã kiểm định không leakage."""
    validate_no_leakage(gallery_rows, probe_rows)
    selected_probes = [r for r in probe_rows if str(r.get("split") or "test").strip() == split]
    if not gallery_rows or not selected_probes:
        return {"status": "CHƯA ĐO", "split": split, "threshold": threshold, "variants": {}}

    preprocessor = ImagePreprocessor()
    old_threshold = getattr(face_engine, "cosine_threshold", threshold)
    face_engine.cosine_threshold = float(threshold)
    try:
        results_by_variant: Dict[str, dict] = {}
        for variant in VARIANTS:
            # 1. Xây gallery theo đúng biến thể tiền xử lý để so khớp đồng nhất miền đặc trưng
            gallery: Dict[str, dict] = {}
            for g in gallery_rows:
                img = image_loader(g["image_path"])
                proc = apply_variant(preprocessor, img, variant)
                dets = face_engine.detect_faces(proc)
                if not dets:
                    continue
                _, emb = face_engine.align_and_extract(proc, dets[0]["raw"])
                sid = str(g["subject_id"]).strip()
                entry = gallery.setdefault(sid, {"student_id": sid, "full_name": sid, "embeddings": []})
                entry["embeddings"].append(emb)

            reg_total = 0
            unreg_total = 0
            detected_total = 0
            reg_detected = 0
            reg_wrong_id = 0
            reg_unknown = 0
            reg_frr_errors = 0
            unreg_far_errors = 0
            latencies_ms: List[float] = []

            for p in selected_probes:
                img = image_loader(p["image_path"])
                is_reg = str(p.get("is_registered", "1")).strip().lower() in {"1", "true", "yes"}
                true_sid = str(p["subject_id"]).strip()
                if is_reg:
                    reg_total += 1
                else:
                    unreg_total += 1

                t0 = time.perf_counter()
                proc = apply_variant(preprocessor, img, variant)
                dets = face_engine.detect_faces(proc)
                pred_sid = None
                if dets:
                    _, emb = face_engine.align_and_extract(proc, dets[0]["raw"])
                    pred_sid, _, _ = face_engine.match_embedding(emb, gallery)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                if dets:
                    detected_total += 1
                if is_reg:
                    if not dets:
                        reg_frr_errors += 1
                    else:
                        reg_detected += 1
                        if pred_sid is None:
                            reg_unknown += 1
                            reg_frr_errors += 1
                        elif pred_sid != true_sid:
                            reg_wrong_id += 1
                            reg_frr_errors += 1
                else:
                    if dets and pred_sid is not None:
                        unreg_far_errors += 1

            total_probes = len(selected_probes)
            mean_ms = sum(latencies_ms) / max(len(latencies_ms), 1)
            results_by_variant[variant] = {
                "probes": total_probes,
                "registered_probes": reg_total,
                "unregistered_probes": unreg_total,
                "detection_recall": round(detected_total / total_probes, 4) if total_probes else None,
                "id_mismatch_rate": round(reg_wrong_id / reg_detected, 4) if reg_detected else None,
                "unknown_rate_on_detected_reg": round(reg_unknown / reg_detected, 4) if reg_detected else None,
                "frr": round(reg_frr_errors / reg_total, 4) if reg_total else None,
                "far": round(unreg_far_errors / unreg_total, 4) if unreg_total else None,
                "mean_latency_ms": round(mean_ms, 2),
                "throughput_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else None,
            }
        return {
            "status": "ĐÃ ĐO",
            "split": split,
            "threshold": float(threshold),
            "variants": results_by_variant,
        }
    finally:
        face_engine.cosine_threshold = old_threshold


def format_ablation_markdown(report: dict) -> str:
    if report.get("status") != "ĐÃ ĐO":
        return (
            "# Ablation Tiền xử lý Khuôn mặt (YuNet + SFace)\n\n"
            f"- **Trạng thái:** `CHƯA ĐO` (split=`{report.get('split', 'test')}`, "
            f"threshold=`{report.get('threshold', SFACE_COSINE_THRESHOLD)}`).\n"
            "- Cần chuẩn bị manifest ảnh đã xin phép (tách riêng phiên quay giữa gallery và probe) rồi chạy CLI.\n"
        )
    fmt = lambda x: "N/A" if x is None else f"{x * 100:.2f}%"
    lines = [
        "# Ablation Tiền xử lý Khuôn mặt (YuNet + SFace)",
        "",
        f"- Split đánh giá: `{report['split']}` | Ngưỡng Cosine cố định: `{report['threshold']}`",
        "",
        "| Biến thể | Detection Recall | Unknown Rate (Reg) | ID Mismatch Rate | FRR | FAR | Latency (ms) | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["variants"].items():
        lines.append(
            f"| `{name}` | {fmt(m['detection_recall'])} | {fmt(m['unknown_rate_on_detected_reg'])} "
            f"| {fmt(m['id_mismatch_rate'])} | {fmt(m['frr'])} | {fmt(m['far'])} "
            f"| {m['mean_latency_ms']:.2f} | {m['throughput_fps']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation tiền xử lý YuNet + SFace chống rò rỉ dữ liệu.")
    parser.add_argument("--init-template", type=Path, default=None, help="Tạo thư mục chứa 2 file CSV manifest mẫu.")
    parser.add_argument("--gallery", type=Path, default=None, help="CSV manifest ảnh gallery đăng ký.")
    parser.add_argument("--probes", type=Path, default=None, help="CSV manifest ảnh probe đánh giá.")
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--threshold", type=float, default=SFACE_COSINE_THRESHOLD)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args()

    if args.init_template is not None:
        g_csv, p_csv = init_ablation_templates(args.init_template)
        print(f"Đã tạo manifest mẫu:\n  - {g_csv}\n  - {p_csv}")
        return

    if not args.gallery or not args.probes:
        raise SystemExit("Cần truyền --gallery và --probes (hoặc dùng --init-template).")

    with args.gallery.open("r", newline="", encoding="utf-8-sig") as f:
        gallery_rows = list(csv.DictReader(f))
    with args.probes.open("r", newline="", encoding="utf-8-sig") as f:
        probe_rows = list(csv.DictReader(f))

    if not gallery_rows or not probe_rows:
        report = {"status": "CHƯA ĐO", "split": args.split, "threshold": args.threshold, "variants": {}}
    else:
        from vision.face_recognizer import FaceRecognitionEngine

        def _load_bgr(rel_path: str) -> np.ndarray:
            img = cv2.imread(str(Path(rel_path)), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Không đọc được ảnh: {rel_path}")
            return img

        engine = FaceRecognitionEngine(cosine_threshold=args.threshold)
        report = evaluate_ablation(gallery_rows, probe_rows, _load_bgr, engine, args.threshold, args.split)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = format_ablation_markdown(report)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
