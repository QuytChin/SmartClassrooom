"""Evaluate one head detector on the official SCUT-HEAD Part A test split."""
import argparse
import csv
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_lop_hoc import PersonDetector


def annotation_count(path):
    root = ET.parse(path).getroot()
    return len(root.findall("object"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/SCUT_HEAD_Part_A")
    parser.add_argument("--model", default="v8s-head.pt")
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--preprocess", choices=("original", "gaussian3", "gaussian5", "gamma", "clahe", "adaptive"), default="original")
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates the entire official test split")
    parser.add_argument("--no-roi-filter", action="store_true", help="Disable the post-detection ROI segmentation/morphology filter")
    parser.add_argument("--no-tiling", action="store_true", help="Disable automatic overlapping crops for wide images")
    parser.add_argument("--output", default="outputs/scut_part_a_test.csv")
    args = parser.parse_args()

    if not 0.01 <= args.confidence <= 0.99:
        parser.error("--confidence phải nằm trong khoảng 0.01–0.99")
    if args.limit < 0:
        parser.error("--limit không được âm")
    if args.imgsz < 32:
        parser.error("--imgsz cần từ 32 pixel trở lên")

    root = Path(args.data)
    split = (root / f"ImageSets/Main/{args.split}.txt").read_text(encoding="utf-8").split()
    if args.limit:
        split = split[:args.limit]
    if not split:
        parser.error(f"Split {args.split!r} không có ảnh trong {root}")
    rows = []
    with PersonDetector(
        args.model,
        enable_roi_filter=not args.no_roi_filter,
        enable_tiling=not args.no_tiling,
    ) as detector:
        for idx, sample_id in enumerate(split, 1):
            image_path = root / "JPEGImages" / f"{sample_id}.jpg"
            xml_path = root / "Annotations" / f"{sample_id}.xml"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Không đọc được ảnh {image_path}")
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            started = time.perf_counter()
            detections = detector.process(
                rgb,
                confidence=args.confidence,
                preprocess=args.preprocess,
                imgsz=args.imgsz,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            count_gt = annotation_count(xml_path)
            rows.append({
                "sample_id": sample_id,
                "count_gt": count_gt,
                "count_pred": len(detections),
                "abs_error": abs(len(detections) - count_gt),
                "inference_ms": round(elapsed_ms, 3),
                "preprocess": args.preprocess,
                "confidence": args.confidence,
                "imgsz": args.imgsz,
                "model": args.model,
                "roi_filter": not args.no_roi_filter,
                "tiling": "auto" if not args.no_tiling else "off",
            })
            if idx % 25 == 0 or idx == len(split):
                print(f"Processed {idx}/{len(split)} {args.split} images", flush=True)

    errors = [row["abs_error"] for row in rows]
    latency = [row["inference_ms"] for row in rows]
    metrics = {
        "dataset": f"SCUT-HEAD Part A official {args.split} split",
        "samples": len(rows),
        "model": args.model,
        "confidence": args.confidence,
        "imgsz": args.imgsz,
        "preprocess": args.preprocess,
        "roi_filter": not args.no_roi_filter,
        "tiling": "auto" if not args.no_tiling else "off",
        "mae": mean(errors),
        "exact_count_percent": 100 * sum(error == 0 for error in errors) / len(errors),
        "mean_inference_ms": mean(latency),
        "inference_fps": 1000 / mean(latency),
        "count_gt_total": sum(row["count_gt"] for row in rows),
        "count_pred_total": sum(row["count_pred"] for row in rows),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    metrics_path = output.with_suffix(".json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Per-image results: {output}")
    print(f"Aggregate metrics: {metrics_path}")


if __name__ == "__main__":
    main()
