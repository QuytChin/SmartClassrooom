"""Compare a frame-count log to manually labeled counts without inventing labels.

Ground truth CSV schema: frame,count_gt. Prediction CSV is emitted by the app
with --frame-log and contains frame,detected_count,smoothed_count,inference_ms.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def counting_accuracy_percent(predictions, ground_truth):
    """Mean relative count accuracy on paired predictions and labels.

    Each sample contributes max(0, 1 - |pred - truth| / max(truth, 1)) * 100.
    Empty inputs have no defined accuracy and return None.
    """
    if len(predictions) != len(ground_truth):
        raise ValueError("Predictions and ground truth must have equal length.")
    if not predictions:
        return None
    return mean(
        max(0.0, 1 - abs(int(predicted) - int(truth)) / max(int(truth), 1)) * 100
        for predicted, truth in zip(predictions, ground_truth)
    )


def evaluate(ground_truth_path, prediction_path, use_smoothed=False):
    truth_rows = read_csv(ground_truth_path)
    prediction_rows = read_csv(prediction_path)
    for rows in (truth_rows, prediction_rows):
        if any(r.get("annotation_status") == "incomplete" for r in rows):
            raise ValueError("Ground truth chưa gán nhãn hết video.")
        rows[:] = [row for row in rows if row.get("frame", "").strip()]
        if len({int(row["frame"]) for row in rows}) != len(rows):
            raise ValueError("Frame trùng trong cùng một file.")
        for key in ("session_id", "split", "source", "preprocess", "region", "target"):
            if len({r.get(key) for r in rows}) > 1:
                raise ValueError(f"Không trộn nhiều {key} trong cùng một file.")
    labels = {}
    for row in truth_rows:
        flag = row.get("ambiguous", "").strip().lower()
        if flag in ("true", "1"):
            continue
        if flag not in ("", "false", "0") or int(row["count_gt"]) < 0:
            raise ValueError("Nhãn count_gt hoặc ambiguous không hợp lệ.")
        labels[int(row["frame"])] = row
    truth = {i: int(row["count_gt"]) for i, row in labels.items()}
    prediction_key = "smoothed_count" if use_smoothed else "detected_count"
    predictions = {int(row["frame"]): int(row[prediction_key]) for row in prediction_rows}
    prediction_rows_by_frame = {int(row["frame"]): row for row in prediction_rows}
    frames = sorted(truth.keys() & predictions.keys())
    if not frames:
        raise ValueError("Không có frame trùng giữa nhãn và log dự đoán.")
    for i in frames:
        if labels[i].get("target", "heads") != prediction_rows_by_frame[i].get("target", "heads"):
            raise ValueError("Khác đối tượng đếm giữa nhãn và dự đoán.")
        full = "0.0,0.0,1.0,1.0"
        if labels[i].get("region", full) != prediction_rows_by_frame[i].get("region", full):
            raise ValueError(f"Vùng đếm của nhãn và dự đoán khác nhau ở frame {i}.")
        a = labels[i].get("timestamp_seconds")
        b = prediction_rows_by_frame[i].get("timestamp_seconds")
        if a and b and abs(float(a) - float(b)) > .00051:
            raise ValueError(f"Lệch thời gian frame {i}. Kiểm tra lại video và FPS.")
    def summarize(selected_frames, selected_rows):
        errors = [abs(predictions[frame] - truth[frame]) for frame in selected_frames]
        selected_predictions = [predictions[frame] for frame in selected_frames]
        selected_truth = [truth[frame] for frame in selected_frames]
        latency = [float(row["inference_ms"]) for row in selected_rows if row.get("inference_ms")]
        processing_fps = [
            float(row["processing_fps"])
            for row in selected_rows
            if row.get("processing_fps") and float(row["processing_fps"]) > 0
        ]
        return {
            "frames_evaluated": len(selected_frames),
            "mae": mean(errors) if errors else None,
            "counting_accuracy_percent": counting_accuracy_percent(selected_predictions, selected_truth),
            "exact_count_percent": 100 * sum(error == 0 for error in errors) / len(errors) if errors else None,
            "mean_inference_ms": mean(latency) if latency else None,
            "inference_fps": 1000 / mean(latency) if latency and mean(latency) > 0 else None,
            "mean_processing_fps": mean(processing_fps) if processing_fps else None,
        }

    result = summarize(frames, [prediction_rows_by_frame[frame] for frame in frames])
    result["conditions"] = {}
    for key in ("lighting", "distance", "occlusion", "posture"):
        groups = {}
        for i in frames:
            if labels[i].get(key):
                groups.setdefault(labels[i][key], []).append(i)
        for name, ids in groups.items():
            result["conditions"][f"{key}={name}"] = summarize(ids, [prediction_rows_by_frame[i] for i in ids])
    result.update({
        "target": labels[frames[0]].get("target", "heads"),
        "region": labels[frames[0]].get("region", full),
        "excluded_ambiguous": len(truth_rows) - len(truth),
        "prediction_column": prediction_key,
        "unmatched_ground_truth_frames": len(truth.keys() - predictions.keys()),
        "unmatched_prediction_frames": len(predictions.keys() - {int(r["frame"]) for r in truth_rows}),
        "preprocess": prediction_rows[0].get("preprocess", "not_recorded") if prediction_rows else "not_recorded",
    })
    return result


def markdown(runs):
    unit = "người" if next(iter(runs.values()))["target"] == "visible_people" else "đầu"
    lines = [f"# Đánh giá số {unit} theo video", "",
             f"MAE tính bằng {unit}/frame. FPS chỉ tính detector trên frame có nhãn rõ.", "",
             "| Lượt | Nhóm | Frame | MAE | Đúng (%) | FPS | ΔMAE | ΔFPS |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for index, run in enumerate(runs.values(), 1):
        for group, metrics in [("Tất cả", run), *run["conditions"].items()]:
            label = run.get("display_name", run["preprocess"])
            cells = [f"{index}. {label}", group, str(metrics["frames_evaluated"])]
            for key in ("mae", "exact_count_percent", "inference_fps",
                        "delta_mae_vs_original", "delta_fps_vs_original"):
                cells.append("—" if metrics.get(key) is None else f"{metrics[key]:.3f}")
            lines.append("| " + " | ".join(cells) + " |")
    first = next(iter(runs.values()))
    lines.extend(["", f"Vùng đếm `{first['region']}`. Cột dự đoán dùng để chấm là `{first['prediction_column']}`. "
                  f"Loại {first['excluded_ambiguous']} mẫu mơ hồ. "
                  f"Có {first['unmatched_ground_truth_frames']} nhãn rõ thiếu dự đoán.",
                  "", "ΔMAE dương nghĩa là giảm lỗi. ΔFPS dương nghĩa là nhanh hơn. "
                  "Khoảng cách tính bằng mét. Các nhóm có thể dùng chung frame."])
    return "\n".join(lines) + "\n"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", help="CSV có cột frame,count_gt")
    parser.add_argument("predictions", nargs="+", help="Một hoặc nhiều CSV frame log của ứng dụng")
    parser.add_argument("--smoothed", action="store_true", help="Đánh giá số đếm sau lọc median")
    parser.add_argument("--output", help="Tùy chọn ghi kết quả JSON")
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    runs = {}
    reference = None
    for prediction_path in args.predictions:
        if Path(prediction_path).stem in runs:
            parser.error("Cần tên log khác nhau.")
        keys = {(int(r["frame"]), r.get("timestamp_seconds")) for r in read_csv(prediction_path)}
        if reference is not None and keys != reference:
            parser.error("Các log phải có cùng frame và timestamp.")
        reference = keys
        result = evaluate(args.ground_truth, prediction_path, args.smoothed)
        result["source"] = Path(prediction_path).name
        runs[Path(prediction_path).stem] = result
    originals = [v for v in runs.values() if v.get("preprocess") == "original"]
    baseline = originals[0] if len(originals) == 1 else None
    for value in runs.values():
        if baseline:
            value["delta_mae_vs_original"] = baseline["mae"] - value["mae"]
            if value["inference_fps"] and baseline["inference_fps"]:
                value["delta_fps_vs_original"] = value["inference_fps"] - baseline["inference_fps"]
    rendered = json.dumps(runs, ensure_ascii=False, indent=2)
    print(rendered)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown(runs), encoding="utf-8")
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
