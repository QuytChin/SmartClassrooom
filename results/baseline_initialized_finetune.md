# Baseline initialized YOLO26n fine-tune — Head + Person

Updated 2026-12-22. This experiment started from the shipped YOLO26n P2 dual-class baseline and reused the existing Open Images high-density dataset. It did not create a second architecture or download additional data. The shipped weights were not overwritten.

## Training and validation

- Training: 8 epochs, 1,570 train images, imgsz 640, batch 4, seed 2026, deterministic CPU run on Intel Core i7-13620H; 3,919 seconds (65.3 minutes) in the training log.
- General validation: 585 images, 2,245 boxes. Head P/R/mAP50/mAP50–95: 73.2/71.8/70.7/42.6%. Person: 52.7/57.6/42.7/24.4%.
- Candidate checkpoint SHA-256: `d9c7e8a6cbc7331ba6e51a1d18bfe84a6ed0a2a043eae09c379077e24104dcdc`.
- Candidate weights and all data remain in ignored `.codex-build/`; neither is included in Git.

## Threshold selection

Confidence thresholds below were selected on the independent 59-image 4–5-person validation split. The 100-image official Open Images test split (50 images with four people and 50 with five) was evaluated afterward. Images, sources, and split manifests are local and were not changed by this run.

At imgsz 640, the baseline validation maxima among the tested thresholds were Head conf 0.45 (Counting Accuracy 80.11%) and Person conf 0.20 (70.76%). The candidate maxima were Head conf 0.45 (76.23%) and Person conf 0.30 (70.76%). At imgsz 960, candidate Head conf 0.30 produced its best tested Count Accuracy (77.85%), and candidate Person conf 0.25 produced 66.78%. The baseline 960 comparison uses the previously validation-selected Head conf 0.44 and Person conf 0.40.

## Independent holdout results

| Runtime size | Model / validation-selected confidence | Class | Precision | Recall | mAP50 | Count MAE | Counting Accuracy | Exact Count Rate |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 640 | Shipped baseline / 0.45 | Head | 80.6% | 67.7% | 62.3% | 1.09 | 70.73% | 40% |
| 640 | Baseline initialized candidate / 0.45 | Head | 77.3% | 66.4% | 58.0% | 1.09 | 72.46% | 42% |
| 640 | Shipped baseline / 0.20 | Person | 49.9% | 48.2% | 30.0% | 1.37 | 70.40% | 31% |
| 640 | Baseline initialized candidate / 0.30 | Person | 68.3% | 53.6% | 38.4% | 1.57 | 66.00% | 27% |
| 960 | Shipped baseline / 0.44 | Head | 81.5% | 68.4% | 62.8% | 1.01 | 73.79% | 49% |
| 960 | Baseline initialized candidate / 0.30 | Head | 68.9% | 67.9% | 58.9% | 1.04 | 71.78% | 36% |
| 960 | Shipped baseline / 0.40 | Person | 56.1% | 44.0% | 26.3% | — | 65.85% | — |
| 960 | Baseline initialized candidate / 0.25 | Person | 63.8% | 56.9% | 39.5% | 1.51 | 67.00% | 23% |

Detection metrics use one-to-one IoU 0.50 matching. Counting Accuracy is the mean per-image `max(0, 1 - abs(predicted - ground_truth) / max(ground_truth, 1))`; Exact Count Rate separately means a count exactly matching on an image. Head and Person are counted independently. The 960 baseline Person MAE and exact-count row are omitted because this report only carries the verified values from the existing 960 benchmark.

## Decision

Do not switch the default. The candidate improves Person precision, recall, and mAP50 on this holdout at selected settings, but worsens Person count accuracy. For Head, it loses precision, recall, and mAP50 at both sizes; its small 640 counting gain does not offset the 960 regression or meet the 80% counting target. No Head setting on the independent test meets Precision, Recall, and Counting Accuracy ≥80% together. The holdout is public still-image data, not classroom-camera video; no claim is made about real classroom performance.
