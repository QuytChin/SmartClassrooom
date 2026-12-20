"""Evaluate frame-local board-direction labels with one-to-one box matching."""
import argparse
import csv
import math
from pathlib import Path

from evaluation.evaluate_counts import read_csv
from evaluation.region import Region

LABELS = ("board", "other", "unknown")
KNOWN = ("board", "other")
FULL_REGION = str(Region())


def box(row):
    values = tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    if (not all(map(math.isfinite, values)) or values[0] < 0 or values[1] < 0
            or values[0] >= values[2] or values[1] >= values[3]):
        raise ValueError("Box tọa độ không hợp lệ.")
    return values


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2-x1) * max(0., y2-y1)
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    return inter / max(area_a + area_b - inter, 1e-12)


def validate_meta(gt, pred):
    if any(r.get("record_type") not in ("head", "frame", "session") for r in gt):
        raise ValueError("record_type phải là head, frame hoặc session.")
    sessions = {r.get("session_id") for r in gt if r.get("record_type") != "session"}
    splits = {r.get("split") for r in gt if r.get("record_type") != "session"}
    regions = {r.get("region") or FULL_REGION for r in gt}
    if len(sessions) != 1 or len(splits) != 1 or len(regions) != 1:
        raise ValueError("Ground truth phải có đúng một session, split và ROI.")
    if any(r.get("target") != "heads" for r in gt if r.get("record_type") != "session"):
        raise ValueError("Ground truth orientation phải dùng target=heads.")
    for r in pred:
        if r.get("target") != "heads":
            raise ValueError("Prediction phải dùng target=heads.")
        if (r.get("region") or FULL_REGION) not in regions:
            raise ValueError("ROI của prediction khác ground truth.")
    if any(r.get("annotation_status") == "incomplete" for r in gt):
        raise ValueError("Ground truth annotation incomplete.")
    markers = [r for r in gt if r.get("record_type") == "session"]
    if len(markers) != 1 or markers[0].get("annotation_status") != "complete":
        raise ValueError("Thiếu session marker complete.")
    gt_frames = {}
    gt_instances = {}
    gt_timestamps = {}
    for row in gt:
        if row.get("record_type") not in ("head", "frame"):
            continue
        frame = int(row["frame"])
        if frame < 1:
            raise ValueError("Frame phải dương.")
        timestamp = float(row["timestamp_seconds"])
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"Timestamp không hợp lệ ở frame {frame}.")
        if frame in gt_timestamps and abs(gt_timestamps[frame] - timestamp) > .00051:
            raise ValueError(f"Ground truth có timestamp khác nhau ở frame {frame}.")
        gt_timestamps[frame] = timestamp
        if row.get("record_type") == "frame":
            if frame in gt_frames:
                raise ValueError(f"Frame marker trùng ở frame {frame}.")
            gt_frames[frame] = row
        else:
            if row.get("pose_label") not in LABELS:
                raise ValueError("GT pose_label phải là board, other hoặc unknown.")
            box(row)
            gt_instances.setdefault(frame, []).append(row)
            if frame not in gt_frames:
                gt_frames[frame] = row
    pred_frames = {}
    pred_timestamps = {}
    for r in pred:
        if r.get("pose_label") not in LABELS:
            raise ValueError("Prediction pose_label phải là board, other hoặc unknown.")
        frame = int(r["frame"])
        timestamp = float(r["timestamp_seconds"])
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"Timestamp dự đoán không hợp lệ ở frame {frame}.")
        if frame in pred_timestamps and abs(pred_timestamps[frame] - timestamp) > .00051:
            raise ValueError(f"Prediction có timestamp khác nhau ở frame {frame}.")
        pred_timestamps[frame] = timestamp
        pred_frames.setdefault(frame, []).append(r)
    if not gt_frames:
        raise ValueError("Không có frame-reviewed trong ground truth.")
    for frame in gt_frames.keys() & pred_frames.keys():
        if abs(gt_timestamps[frame] - pred_timestamps[frame]) > .00051:
            raise ValueError(f"Timestamp lệch ở frame {frame}.")
    return gt_frames, gt_instances, pred_frames


def evaluate(ground_truth_path, prediction_path, threshold=.5):
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold phải trong (0, 1].")
    gt, pred = read_csv(ground_truth_path), read_csv(prediction_path)
    gt_frames, gt_instances, pred_frames = validate_meta(gt, pred)
    confusion = {a: {b: 0 for b in LABELS} for a in KNOWN}
    known_total = unknown_total = matched_known = missed_known = 0
    unmatched_predictions = 0
    frame_results = []
    for frame, truth_frame in gt_frames.items():
        truths = gt_instances.get(frame, [])
        predictions = pred_frames.get(frame, [])
        pairs = sorted(((iou(box(t), box(p)), ti, pi)
                        for ti, t in enumerate(truths)
                        for pi, p in enumerate(predictions)
                        if iou(box(t), box(p)) >= threshold), reverse=True)
        used_t, used_p = set(), set()
        matched = []
        for overlap, ti, pi in pairs:
            if ti not in used_t and pi not in used_p:
                used_t.add(ti); used_p.add(pi)
                matched.append((truths[ti], predictions[pi], overlap))
        for t, p, overlap in matched:
            label = t["pose_label"]
            if label not in LABELS or p.get("pose_label") not in LABELS:
                raise ValueError("pose_label phải là board, other hoặc unknown.")
            if label == "unknown":
                unknown_total += 1
            else:
                known_total += 1
                matched_known += 1
                prediction_label = (p["pose_label"] if p.get("pose_status") == "calibrated"
                                    else "unknown")
                confusion[label][prediction_label] += 1
        for ti, t in enumerate(truths):
            if ti in used_t:
                continue
            if t["pose_label"] == "unknown":
                unknown_total += 1
            else:
                known_total += 1; missed_known += 1
        unmatched_predictions += len(predictions) - len(used_p)
        frame_results.append(dict(frame=frame, gt_heads=len(truths),
                                  pred_heads=len(predictions), matched=len(matched)))
    tp = {label: confusion[label][label] for label in KNOWN}
    precision = {label: tp[label] / sum(confusion[other][label] for other in KNOWN)
                 if sum(confusion[other][label] for other in KNOWN) else 0. for label in KNOWN}
    recall = {label: tp[label] / sum(confusion[label].values()) if sum(confusion[label].values()) else 0.
              for label in KNOWN}
    f1 = {label: 2*precision[label]*recall[label]/(precision[label]+recall[label])
          if precision[label]+recall[label] else 0. for label in KNOWN}
    return dict(frames_reviewed=len(gt_frames), known_gt_heads=known_total,
                unknown_gt_heads=unknown_total, matched_known_heads=matched_known,
                missed_known_heads=missed_known,
                model_unknown_rate=(sum(confusion[x]["unknown"] for x in KNOWN)/known_total
                                    if known_total else None),
                model_missed_gt_rate=missed_known/known_total if known_total else None,
                unmatched_predictions=unmatched_predictions,
                accuracy=sum(tp.values())/known_total if known_total else None,
                macro_f1=sum(f1.values())/len(KNOWN) if known_total else None,
                per_class={x: dict(precision=precision[x], recall=recall[x], f1=f1[x]) for x in KNOWN},
                confusion=confusion, iou_threshold=threshold, frame_results=frame_results)


def write_markdown(result, output):
    def percent(value):
        return "—" if value is None else f"{100 * value:.2f}%"

    lines = ["# Đánh giá hướng đầu", "",
             f"Frame đã duyệt: {result['frames_reviewed']}. Nhãn xác định: {result['known_gt_heads']}. "
             f"Nhãn ground truth unknown: {result['unknown_gt_heads']}. Ngưỡng ghép IoU: {result['iou_threshold']:.2f}.",
             "", f"Accuracy (board/other; unknown hoặc miss tính là sai): {percent(result['accuracy'])}.",
             f"Macro-F1 (board, other): {percent(result['macro_f1'])}.",
             f"Unknown rate của mô hình trên nhãn xác định: {percent(result['model_unknown_rate'])}. "
             f"Miss rate: {percent(result['model_missed_gt_rate'])}. "
             f"Dự đoán dư không ghép được: {result['unmatched_predictions']}.",
             "Nhãn GT unknown được báo riêng và loại khỏi accuracy/macro-F1.",
             "", "| Lớp thật \\ lớp dự đoán | board | other | unknown |",
             "|---|---:|---:|---:|"]
    for label, counts in result["confusion"].items():
        lines.append(f"| {label} | {counts['board']} | {counts['other']} | {counts['unknown']} |")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--iou", type=float, default=.5)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = evaluate(args.ground_truth, args.predictions, args.iou)
        write_markdown(result, args.markdown)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
