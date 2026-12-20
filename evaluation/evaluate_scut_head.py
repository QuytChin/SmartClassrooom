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
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_lop_hoc import PersonDetector


def annotation_boxes(path):
    return [tuple(float(obj.findtext("bndbox/" + key))
                  for key in ("xmin", "ymin", "xmax", "ymax"))
            for obj in ET.parse(path).getroot().findall("object")]


class BoxMetrics:
    """One class, one match per annotation at each IoU threshold."""

    thresholds = np.arange(50, 100, 5) / 100

    def __init__(self):
        self.total = 0
        self.scores = []
        self.matches = []

    def add(self, truth, detections):
        self.total += len(truth)
        ordered = sorted(detections, key=lambda pair: -pair[1])
        self.scores.extend(score for _, score in ordered)
        matched = np.zeros((len(ordered), len(self.thresholds)), dtype=bool)
        if truth and ordered:
            gt = np.asarray(truth, dtype=float)
            pred = np.asarray([box for box, _ in ordered], dtype=float)[:, None]
            lower = np.maximum(gt[:, :2], pred[:, :, :2])
            upper = np.minimum(gt[:, 2:], pred[:, :, 2:])
            inter = np.maximum(upper - lower, 0).prod(axis=2)
            union = ((gt[:, 2:] - gt[:, :2]).prod(axis=1)
                     + (pred[:, :, 2:] - pred[:, :, :2]).prod(axis=2) - inter)
            iou = inter / np.maximum(union, 1e-12)
            used = np.zeros((len(self.thresholds), len(gt)), dtype=bool)
            columns = np.arange(len(self.thresholds))
            for i, overlap in enumerate(iou):
                available = np.where(used, -1, overlap)
                best = available.argmax(axis=1)
                valid = available[columns, best] >= self.thresholds
                matched[i] = valid
                used[columns[valid], best[valid]] = True
        self.matches.append(matched)
        return int(matched[:, 0].sum())

    def summary(self):
        n = len(self.scores)
        order = np.argsort(-np.asarray(self.scores), kind="stable")
        hits = np.concatenate(self.matches)[order].cumsum(axis=0)
        tp = int(hits[-1, 0]) if n else 0
        aps = []
        if self.total:
            grid = np.arange(101) / 100
            for counts in hits.T:
                precision = counts / np.arange(1, n + 1)
                envelope = np.maximum.accumulate(precision[::-1])[::-1]
                indices = np.searchsorted(counts / self.total, grid)
                aps.append(float(np.append(envelope, 0)[indices].mean()))
        return dict(tp50=tp, fp50=n-tp, fn50=self.total-tp,
                    precision50=tp/n if n else None,
                    recall50=tp/self.total if self.total else None,
                    ap50=aps[0] if aps else None,
                    map50_95=mean(aps) if aps else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/SCUT_HEAD_Part_A")
    parser.add_argument("--model", default="yolo26n-head-person.pt")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--imgsz", type=int, default=960)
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
    boxes = BoxMetrics()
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
            truth = annotation_boxes(xml_path)
            count_gt = len(truth)
            tp = boxes.add(truth, detections)
            rows.append({
                "sample_id": sample_id,
                "tp50": tp,
                "fp50": len(detections) - tp,
                "fn50": count_gt - tp,
                "count_gt": count_gt,
                "count_pred": len(detections),
                "abs_error": abs(len(detections) - count_gt),
                "inference_ms": round(elapsed_ms, 3),
                "preprocess": args.preprocess,
                "confidence": args.confidence,
                "imgsz": args.imgsz,
                "model": args.model,
                "roi_filter": detector.enable_roi_filter,
                "tiling": "enabled" if detector.enable_tiling else "off",
            })
            if idx % 25 == 0 or idx == len(split):
                print(f"Processed {idx}/{len(split)} {args.split} images", flush=True)

    errors = [row["abs_error"] for row in rows]
    latency = [row["inference_ms"] for row in rows]
    metrics = {
        **boxes.summary(),
        "dataset": f"SCUT-HEAD Part A official {args.split} split",
        "samples": len(rows),
        "model": args.model,
        "confidence": args.confidence,
        "imgsz": args.imgsz,
        "preprocess": args.preprocess,
        "roi_filter": detector.enable_roi_filter,
        "tiling": "enabled" if detector.enable_tiling else "off",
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
