"""Sweep Head confidence thresholds on SCUT-HEAD VOC splits.

Thresholds can be selected on validation and then reported on the untouched
test split. The optional count range isolates classroom-like low-density images.
"""
import argparse
import csv
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_lop_hoc import PersonDetector
from evaluation.evaluate_counts import counting_accuracy_percent
from evaluation.evaluate_scut_head import BoxMetrics


def parse_thresholds(value):
    thresholds = sorted({float(item) for item in value.split(",")})
    if not thresholds or thresholds[0] <= 0 or thresholds[-1] > 0.99:
        raise ValueError("Thresholds must be in (0, 0.99].")
    return thresholds


def read_head_boxes(path):
    root = ET.parse(path).getroot()
    boxes = []
    for obj in root.findall("object"):
        bounds = obj.find("bndbox")
        if bounds is None:
            continue
        box = tuple(float(bounds.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax"))
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    return boxes


def evaluate(data, split, model, thresholds, imgsz, count_range=None):
    root = Path(data)
    ids = (root / "ImageSets" / "Main" / f"{split}.txt").read_text(encoding="utf-8").split()
    examples = []
    inference_ms = []
    minimum = min(thresholds)
    with PersonDetector(model, enable_roi_filter=False, enable_tiling=False) as detector:
        for index, sample_id in enumerate(ids, 1):
            truth = read_head_boxes(root / "Annotations" / f"{sample_id}.xml")
            if count_range and not count_range[0] <= len(truth) <= count_range[1]:
                continue
            image_path = root / "JPEGImages" / f"{sample_id}.jpg"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(image_path)
            started = time.perf_counter()
            predicted = detector.process(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                confidence=minimum, preprocess="original", imgsz=imgsz,
            )
            inference_ms.append((time.perf_counter() - started) * 1000)
            examples.append((sample_id, truth, predicted))
            if index % 100 == 0:
                print(f"Read {index}/{len(ids)} {split} ids", flush=True)
    if not examples:
        raise ValueError(f"No images in {split} satisfy count range {count_range}.")

    rows = []
    for threshold in thresholds:
        metric = BoxMetrics()
        predicted_counts, gt_counts = [], []
        for _, truth, predictions in examples:
            chosen = [(box, score) for box, score in predictions if score >= threshold]
            metric.add(truth, chosen)
            predicted_counts.append(len(chosen))
            gt_counts.append(len(truth))
        errors = [abs(pred - gt) for pred, gt in zip(predicted_counts, gt_counts)]
        summary = metric.summary()
        rows.append({
            "confidence": threshold, **summary,
            "count_mae": mean(errors),
            "counting_accuracy_percent": counting_accuracy_percent(predicted_counts, gt_counts),
            "exact_count_percent": 100 * sum(error == 0 for error in errors) / len(errors),
            "samples": len(examples),
            "ground_truth_heads": sum(gt_counts),
        })
    return {
        "dataset": "SCUT-HEAD Part A",
        "split": split,
        "images_scored": len(examples),
        "count_range": list(count_range) if count_range else None,
        "model": str(model),
        "imgsz": imgsz,
        "minimum_inference_confidence": minimum,
        "mean_inference_ms": mean(inference_ms),
        "inference_fps": 1000 / mean(inference_ms),
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/SCUT_HEAD_Part_A"))
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--model", type=Path, default=Path("models/yolo26n-head-person.pt"))
    parser.add_argument("--thresholds", default="0.005,0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3,0.4,0.5")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--count-range", type=int, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    thresholds = parse_thresholds(args.thresholds)
    result = evaluate(args.data, args.split, args.model, thresholds, args.imgsz, args.count_range)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["results"][0]))
        writer.writeheader()
        writer.writerows(result["results"])
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, indent=2))
    print(f"Threshold results: {args.output}")


if __name__ == "__main__":
    main()
