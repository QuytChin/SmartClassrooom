# YOLO26n Head benchmark on low-density SCUT-HEAD

Updated 2026-12-22. This supplements the 100-image Open Images 4–5-person holdout with an official classroom-derived SCUT-HEAD Part A split. SCUT-HEAD Part A contains classroom-monitor images and Head boxes; it has no Person boxes. The dataset release says it is free to the academic community for research use only ([official release and terms](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release)). No SCUT files or images are committed.

## 4–5-head subset

The YOLO26n dual-class baseline was evaluated at 960 px, original image input, with ROI filtering and tiling disabled. Threshold selection used only the 25 validation images containing 4 or 5 annotated heads. The tested confidence grid was `0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5`; `0.15` maximized validation Counting Accuracy (64.0%). That threshold was fixed before scoring the 27 matching official test images.

| Split | Images | Confidence | Head Precision | Head Recall | mAP50 | Count MAE | Counting Accuracy | Exact Count Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 25 | 0.15 | 73.3% | 50.9% | 47.8% | 1.56 | 64.0% | 28.0% |
| Test | 27 | 0.15 | 72.5% | 54.5% | 49.5% | 1.63 | 62.8% | 22.2% |

The test subset contains 121 annotated heads. Counting Accuracy is the per-image average of `max(0, 1 - abs(predicted - ground_truth) / max(ground_truth, 1))`; Exact Count Rate requires the count to match exactly. The `22.2%` exact-match figure is not the Counting Accuracy. Neither metric reaches 80%, and Head Precision/Recall do not reach 80% together.

## Full SCUT-HEAD Part A test split

At confidence `0.05` and the same 960 px input, all 500 official test images gave Head Precision 81.1%, Recall 70.7%, mAP50 67.0%, Count MAE 6.43, Counting Accuracy 69.3%, and Exact Count Rate 9.8%. This split is much denser (17,218 annotated heads total) than the target 4–5-person room, so it is a separate stress test rather than the primary acceptance set. Average measured inference time was 57.9 ms/image (17.3 images/s); this is detector-loop timing on the laptop CPU and excludes camera capture, tracking and dashboard rendering.

## Reproduction

```powershell
.\.venv\Scripts\python.exe evaluation\sweep_scut_head_thresholds.py --split val --count-range 4 5 --output .codex-build\results\scut_head_4_5_val_sweep.csv
.\.venv\Scripts\python.exe evaluation\sweep_scut_head_thresholds.py --split test --count-range 4 5 --output .codex-build\results\scut_head_4_5_test_sweep.csv
.\.venv\Scripts\python.exe evaluation\evaluate_scut_head.py --data data\SCUT_HEAD_Part_A --model models\yolo26n-head-person.pt --confidence 0.05 --imgsz 960 --split test --preprocess original --no-roi-filter --no-tiling --output .codex-build\results\yolo26n_scut_part_a_test_960.csv
```

The sweep script computes confidence metrics over the cached detections using the requested split only. Use validation output to select a threshold; do not select from test output. SCUT evaluates Head only and cannot establish Person performance.
