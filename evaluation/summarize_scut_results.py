"""Summarize existing per-image SCUT evaluation logs by image count density."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read_run(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    counts = [(int(r["count_gt"]), int(r["count_pred"])) for r in rows]
    errors = [pred - gt for gt, pred in counts]
    latency = [float(r["inference_ms"]) for r in rows]

    def stats(indices):
        selected = [errors[i] for i in indices]
        return {
            "samples": len(selected),
            "mae": mean(abs(e) for e in selected) if selected else None,
            "exact_count_percent": 100 * sum(e == 0 for e in selected) / len(selected) if selected else None,
            "undercount_percent": 100 * sum(e < 0 for e in selected) / len(selected) if selected else None,
            "mean_bias_pred_minus_gt": mean(selected) if selected else None,
        }

    bands = {"0-19": [], "20-49": [], "50+": []}
    for i, (gt, _) in enumerate(counts):
        bands["0-19" if gt < 20 else "20-49" if gt < 50 else "50+"].append(i)
    return {
        "source": Path(path).name,
        "samples": len(rows),
        "count_gt_total": sum(gt for gt, _ in counts),
        "count_pred_total": sum(pred for _, pred in counts),
        "mae": mean(abs(e) for e in errors),
        "exact_count_percent": 100 * sum(e == 0 for e in errors) / len(errors),
        "undercount_percent": 100 * sum(e < 0 for e in errors) / len(errors),
        "overcount_percent": 100 * sum(e > 0 for e in errors) / len(errors),
        "mean_bias_pred_minus_gt": mean(errors),
        "inference_fps": 1000 / mean(latency),
        "count_gt_bands": {band: stats(indices) for band, indices in bands.items()},
        "preprocess": rows[0]["preprocess"] if rows else None,
        "confidence": float(rows[0]["confidence"]) if rows and rows[0].get("confidence") else None,
        "model": rows[0].get("model", "yolo26n-head-person.pt" if "yolo26n" in Path(path).stem else "unknown") if rows else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Per-image CSV logs")
    parser.add_argument("--output", default="results/scut_head_aggregate.json")
    args = parser.parse_args()
    runs = {Path(path).stem: read_run(path) for path in args.runs}
    baselines = {
        value["confidence"]: value
        for key, value in runs.items()
        if value["preprocess"] == "original" and value["model"] == "v8s-head.pt"
    }
    for value in runs.values():
        baseline = baselines.get(value["confidence"])
        if baseline:
            value["delta_mae_vs_v8s_original_same_confidence"] = baseline["mae"] - value["mae"]
            value["delta_fps_vs_v8s_original_same_confidence"] = value["inference_fps"] - baseline["inference_fps"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
