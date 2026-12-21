# YOLO26n fine-tune 960 px — epoch 2 A/B

Updated 2026-12-22. The experiment fine-tuned the shipped YOLO26n dual-class baseline on the existing Open Images v3 dataset at 960 px, batch 2, CPU, seed 2026. It ran two full epochs (2,216 seconds in the Ultralytics results log) and was stopped during epoch 3 after target-validation metrics failed to improve enough to justify more CPU time. No new dataset was downloaded and the shipped baseline was not modified.

- Training split: 1,570 images; general validation: 585 images / 2,245 boxes.
- Epoch 2 aggregate general-val P/R/mAP50/mAP50–95: 58.2/57.1/51.6/27.6%.
- Local best checkpoint: `.codex-build/training_runs/yolo26n_head_person_baseline_highdensity_960_v1/weights/best.pt`.
- SHA-256: `512b38ef1ba7a77c0ec11bcaada6d6af38e2f87d97d12ec21e07a1aaf866d2c4`.
- Checkpoint and training outputs remain ignored by Git.

## Threshold selection on target validation

The target validation split has 59 images (219 Head and 255 Person boxes). For each class/model, the confidence threshold was selected by maximizing the minimum of Precision, Recall and Counting Accuracy across the tested grid. The independent 100-image test (405 Head and 450 Person boxes) was not used for threshold selection.

| Model | Class / confidence | Precision | Recall | AP50 | AP50–95 | Count MAE | Counting Accuracy | Exact Count Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Head / 0.49 | 84.7% | 78.5% | 75.0% | 38.5% | 0.75 | 77.29% | 50.8% |
| Epoch-2 candidate | Head / 0.30 | 75.5% | 75.8% | 70.4% | 37.2% | 0.90 | 75.20% | 52.5% |
| Baseline | Person / 0.35 | 54.3% | 51.8% | 33.4% | 16.0% | 1.32 | 70.59% | 30.5% |
| Epoch-2 candidate | Person / 0.15 | 56.1% | 59.2% | 39.5% | 18.7% | 1.76 | 61.19% | 18.6% |

## Independent holdout

The same validation-selected thresholds were used on all 100 official Open Images test images at 960 px.

| Model | Class / confidence | Precision | Recall | AP50 | AP50–95 | Count MAE | Counting Accuracy | Exact Count Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Head / 0.49 | 82.0% | 66.4% | 61.2% | 34.5% | 1.09 | 72.23% | 43.0% |
| Epoch-2 candidate | Head / 0.30 | 69.9% | 64.2% | 55.1% | 34.3% | 1.21 | 67.35% | 37.0% |
| Baseline | Person / 0.35 | 53.7% | 45.3% | 29.9% | 14.5% | 1.48 | 67.65% | 30.0% |
| Epoch-2 candidate | Person / 0.15 | 57.7% | 57.3% | 41.7% | 21.7% | 1.55 | 66.85% | 24.0% |

The candidate improves Person detection metrics on test but lowers its Counting Accuracy. Head detection and counting regress. Neither class reaches all three 80% targets. Retain the original baseline and app thresholds.

The validation and test threshold CSV/JSON files, raw data, and weights stay under ignored `.codex-build/`. The A/B uses the local evaluator's IoU 0.50 matching and the same public still-image protocol for both checkpoints. It does not establish performance on webcam video.
