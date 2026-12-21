# Extended fine-tune benchmark — YOLO26n Head + Person

Updated 22/12/2026. This additional experiment follows the 3-epoch candidate in [training_report.md](training_report.md). Baseline weights remained untouched; dataset v3 was reused without downloading more data.

## Run

- Initialized from `.codex-build/training_runs/yolo26n_head_person_highdensity_clean_v1/weights/best.pt`; this is a new fine-tune run, not optimizer-state resume.
- 8 epochs, imgsz 640, batch 4, seed 2026, deterministic, CPU, 1,570 train / 585 general-validation images. Logged training time: 3,885 seconds (64.8 minutes).
- Best checkpoint: `.codex-build/training_runs/yolo26n_head_person_highdensity_stage2/weights/best.pt`, SHA-256 `a21993aa774f22ee2e36adbce505ad5ef99089228ab402049c7af96f4a7f933e`.
- General validation per class: Head P/R/mAP50/mAP50–95 = 74.4/69.6/69.3/41.9%; Person = 51.8/57.7/43.7/25.0%.

## Target validation: 59 images with 4–5 people

Thresholds were swept on target validation. Each class uses its own threshold; “best count” is the highest Counting Accuracy among tested thresholds.

| Model / imgsz | Class | Threshold | P | R | mAP50 | MAE | Counting Accuracy | Exact Count Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline / 640 | Head | 0.46 | 81.1% | 78.5% | 74.9% | 0.66 | 80.11% | 55.93% |
| Extended candidate / 640 | Head | 0.40 | 77.8% | 76.7% | 69.5% | 0.80 | 76.55% | 50.85% |
| Baseline / 640 | Person | 0.46 | 55.8% | 47.1% | 30.7% | 1.29 | 71.27% | 32.20% |
| Extended candidate / 640 | Person | 0.30 | 65.4% | 59.2% | 42.5% | 1.32 | 70.25% | 33.90% |

At imgsz 960 the baseline Head reached P/R 84.7/78.5% and Counting Accuracy 77.29% at conf 0.50. It did not improve Head counting over imgsz 640. The candidate at 960 did not exceed baseline at 640 on Head or Person counting, so 960 was not selected.

A finer 0.01 threshold sweep at imgsz 960 found Head P and R both above 80% on this validation subset from conf 0.42 to 0.45. At conf 0.44 they were 80.8/80.8%, while Counting Accuracy was 74.89%. On the independent test at that preselected setting, Head P/R were 81.5/68.4%, MAE 1.01, Counting Accuracy 73.79% and Exact Count Rate 49%. Validation P/R did not transfer to test; do not claim that Head detection meets both 80% targets.

## Independent test: 100 images

Thresholds were selected from the 59-image validation sweep by maximizing each class’s Counting Accuracy among tested thresholds. Test images were not used for training or threshold selection.

| Model / threshold | Class | P | R | mAP50 | MAE | Counting Accuracy | Exact Count Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline / 0.46 | Head | 81.0% | 67.2% | 62.3% | 1.11 | 70.32% | 41% |
| Extended candidate / 0.40 | Head | 74.4% | 65.2% | 56.6% | 1.16 | 67.94% | 37% |
| Baseline / 0.46 | Person | 57.6% | 41.1% | 26.3% | 1.73 | 62.25% | 19% |
| Extended candidate / 0.30 | Person | 66.9% | 54.9% | 38.1% | 1.63 | 64.90% | 24% |
| Baseline / 0.44, imgsz 960 | Head | 81.5% | 68.4% | 62.8% | 1.01 | 73.79% | 49% |

At common conf 0.05, the candidate improves Person P/R/mAP50 from 37.0/52.7/31.8% to 42.6/73.6/48.9%, while Head mAP50 falls from 68.7% to 63.9%. The candidate improves Person detection, modestly improves Person counting at selected thresholds, and regresses Head detection/counting. No class reaches all three 80% target metrics on the independent test.

## Decision

Keep `models/yolo26n-head-person.pt` as default. The independent test does not support switching to the extended candidate. Head Counting Accuracy is 70.32% at the validation-selected threshold, despite 80.11% on target validation. Real classroom webcam performance remains unverified because no 4–5-person ground-truth clip is available.
