"""Evaluate a head detector on an image split with YOLO-format head boxes."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_scut_head import BoxMetrics
from demo_lop_hoc import PersonDetector
from evaluation.evaluate_counts import counting_accuracy_percent


def read_yolo_boxes(path, width, height, class_id=0):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = [float(value) for value in line.split()]
        if len(values) != 5 or int(values[0]) != class_id:
            continue
        _, center_x, center_y, box_width, box_height = values
        boxes.append((
            (center_x - box_width / 2) * width,
            (center_y - box_height / 2) * height,
            (center_x + box_width / 2) * width,
            (center_y + box_height / 2) * height,
        ))
    return boxes


def evaluate(data, split, model, confidence, imgsz, preprocess, limit, output):
    root = Path(data)
    image_dir, label_dir = root / "images" / split, root / "labels" / split
    images = sorted(path for path in image_dir.iterdir()
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if limit:
        images = images[:limit]
    if not images:
        raise ValueError(f"No images under {image_dir}")
    class_ids_by_name = {"head": 0, "person": 1}
    annotated_class_ids = set()
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 5:
                    annotated_class_ids.add(int(float(parts[0])))
    class_metrics = {
        name: BoxMetrics() for name, class_id in class_ids_by_name.items()
        if class_id in annotated_class_ids
    }
    rows = []
    with PersonDetector(model, enable_roi_filter=False, enable_tiling=False) as detector:
        for index, image_path in enumerate(images, 1):
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(f"Could not read {image_path}")
            height, width = frame.shape[:2]
            label_path = label_dir / f"{image_path.stem}.txt"
            truth = {name: read_yolo_boxes(label_path, width, height, class_id)
                     for name, class_id in class_ids_by_name.items()
                     if name in class_metrics}
            started = time.perf_counter()
            predictions = detector.process(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                confidence=confidence,
                preprocess=preprocess,
                imgsz=imgsz,
            )
            inference_ms = (time.perf_counter() - started) * 1000
            predicted = {
                "head": predictions,
                "person": list(detector.last_people),
            }
            tp50 = {name: class_metrics[name].add(truth[name], predicted[name])
                    for name in class_metrics}
            count_pred = len(predicted["head"])
            row = {
                "image_id": image_path.stem,
                "head_count_gt": len(truth["head"]),
                "head_count_pred": count_pred,
                "head_abs_error": abs(count_pred - len(truth["head"])),
                "person_count_pred": len(predicted["person"]),
                "head_tp50": tp50["head"],
                "head_fp50": len(predicted["head"]) - tp50["head"],
                "head_fn50": len(truth["head"]) - tp50["head"],
                "inference_ms": round(inference_ms, 3),
            }
            if "person" in class_metrics:
                row.update({
                    "person_count_gt": len(truth["person"]),
                    "person_abs_error": abs(len(predicted["person"]) - len(truth["person"])),
                    "person_tp50": tp50["person"],
                    "person_fp50": len(predicted["person"]) - tp50["person"],
                    "person_fn50": len(truth["person"]) - tp50["person"],
                })
            else:
                row.update({"person_count_gt": None, "person_abs_error": None,
                            "person_tp50": None, "person_fp50": None, "person_fn50": None})
            rows.append(row)
            if index % 25 == 0 or index == len(images):
                print(f"Processed {index}/{len(images)} {split} images", flush=True)
    head_errors = [row["head_abs_error"] for row in rows]
    person_errors = [row["person_abs_error"] for row in rows
                     if row["person_abs_error"] is not None]
    timings = [row["inference_ms"] for row in rows]
    summary = {
        "classes": {name: metrics.summary() for name, metrics in class_metrics.items()},
        "unscored_classes": [name for name in class_ids_by_name if name not in class_metrics],
        "dataset": str(root.resolve()),
        "split": split,
        "images": len(rows),
        "model": str(model),
        "confidence": confidence,
        "imgsz": imgsz,
        "preprocess": preprocess,
        "roi_filter": False,
        "tiling": False,
        "head_count_mae": mean(head_errors),
        "head_counting_accuracy_percent": counting_accuracy_percent(
            [row["head_count_pred"] for row in rows],
            [row["head_count_gt"] for row in rows],
        ),
        "head_exact_count_percent": 100 * sum(error == 0 for error in head_errors) / len(rows),
        "person_count_mae": mean(person_errors) if person_errors else None,
        "person_counting_accuracy_percent": counting_accuracy_percent(
            [row["person_count_pred"] for row in rows if row["person_count_gt"] is not None],
            [row["person_count_gt"] for row in rows if row["person_count_gt"] is not None],
        ),
        "person_exact_count_percent": (100 * sum(error == 0 for error in person_errors) / len(person_errors)
                                       if person_errors else None),
        "mean_inference_ms": mean(timings),
        "inference_fps": 1000 / mean(timings),
        "head_count_gt_total": sum(row["head_count_gt"] for row in rows),
        "head_count_pred_total": sum(row["head_count_pred"] for row in rows),
        "person_count_gt_total": (sum(row["person_count_gt"] for row in rows
                                       if row["person_count_gt"] is not None)
                                  if person_errors else None),
        "person_count_pred_total": sum(row["person_count_pred"] for row in rows),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Per-image results: {output}")
    print(f"Aggregate metrics: {output.with_suffix('.json')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--model", required=True)
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--preprocess", choices=("original", "gaussian3", "gaussian5", "gamma", "clahe", "adaptive"), default="original")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.01 <= args.confidence <= 0.99 or args.imgsz < 32 or args.limit < 0:
        parser.error("Invalid confidence, image size, or limit")
    evaluate(args.data, args.split, args.model, args.confidence, args.imgsz,
             args.preprocess, args.limit, args.output)


if __name__ == "__main__":
    main()
