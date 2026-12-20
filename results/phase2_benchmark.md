# Phase 2 — YOLO26n Head + Person benchmark

Date: 2026-12-21 (local time). Branch: `smart`, based on `7bb433a`. The default model remains `models/yolo26n-head-person.pt`.

## Scope and checks

- Loaded the default checkpoint with Ultralytics 8.4.250: detection task, `nc=2`, class 0 `head`, class 1 `person`, architecture `yolo26n-p2.yaml`, scale `n`. SHA-256: `89d38ea81f025d2260799a6cdc943a2501b232db700af41c80a5d66b1ad4a0ed`.
- `demo_lop_hoc.py` performs one model prediction for both classes. In video mode it creates separate `PersonTracker` and `TemporalCountFilter` instances for heads and persons. `smart_room.py` likewise uses separate trackers and filters. Existing unit tests exercise tracker isolation and recovery after a short occlusion.
- The earlier local fine-tuned `best.pt` and `last.pt` were each 26,118,100 bytes. `last.pt` contained epoch index 0 (one completed epoch), optimizer state (467 entries), scaler, EMA/model and `train_args`; its checkpoint was structurally resumeable.

## Public holdout

Prepared 100 still images from the official [Open Images V6 download page](https://storage.googleapis.com/openimages/web/download_v6.html) and official test split: 50 images with exactly 4 annotated people and 50 with exactly 5. Image metadata was filtered to CC BY 2.0; Open Images bounding-box annotations are CC BY 4.0. Images containing target-class group-of or depiction annotations were excluded; occluded and truncated boxes were retained. The selected set has 405 head boxes and 450 person boxes. The image IDs and per-image attribution are in the local ignored dataset manifest; the dataset and weights are not committed.

This test split is separate from the train/validation split and gives an independent Person test. It is public still-image data, not a classroom-camera video. Its exact 4/5-person composition does not imply an in-domain classroom distribution.

## A/B results on laptop CPU

Both checkpoints ran on the same 100 images with confidence 0.05, input size 640, original preprocessing, no ROI filter and no tiling. Box precision/recall use one-to-one matching at IoU 0.50; mAP50 is AP at IoU 0.50. Counting Accuracy follows the project goal: per image, `max(0, 1 - abs(predicted - annotated) / max(annotated, 1)) * 100`, averaged over images. Exact Count Rate separately means the percentage of images where predicted and annotated counts match. Counting uses raw detector outputs, before temporal tracking/smoothing.

| Model | Class | Precision | Recall | mAP50 | mAP50–95 | Count MAE | Counting Accuracy | Exact Count Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26n baseline | Head | 54.9% | 76.3% | 68.7% | 38.1% | 2.16 | 54.3% | 30% |
| YOLO26n baseline | Person | 37.0% | 52.7% | 31.8% | 15.0% | 2.47 | 54.4% | 16% |
| Fine-tuned epoch 1 | Head | 46.1% | 75.8% | 61.2% | 34.7% | 2.77 | 42.9% | 19% |
| Fine-tuned epoch 1 | Person | 35.1% | 66.2% | 44.6% | 23.3% | 4.13 | 33.4% | 7% |

Mean detector latency was 58.94 ms/image (16.97 FPS) for baseline and 63.57 ms/image (15.73 FPS) for fine-tuned. The machine reports Intel Core i7-13620H, 16 logical CPUs, 15.74 GiB RAM and Intel UHD; runtime was PyTorch 2.16 CPU with CUDA unavailable. Timing is detector pipeline latency per still image, not end-to-end classroom camera FPS. The four count numbers expose poor exact-count performance on this holdout; neither model is shown to meet an 80% Person threshold.

The epoch-1 candidate improves Person mAP50 by 12.8 percentage points and recall by 13.6 points, but lowers Head precision by 8.8 points and Head mAP50 by 7.5 points. It also worsens count MAE, goal-defined Counting Accuracy and Exact Count Rate for both classes. It is therefore not a safe default switch. The existing SCUT Part A Head validation also favored the baseline (see [Phase 1 audit](head_person_phase1_audit.md)); SCUT has no Person labels.

## Follow-up: density-filtered fine-tune and OpenVINO

A local, license-filtered high-density Open Images train split (1,570 images; 491 added images with 4–8 people) was used to continue fine-tuning from the previous candidate's `best.pt` for three epochs on the i7-13620H CPU. The validation split remained 585 general Open Images validation images. The new candidate was kept under ignored `.codex-build/`; it did not replace the shipped checkpoint. On the general validation split, the final candidate reached Head P/R/mAP50 71.7/68.7/68.0% and Person 51.5/49.8/40.4%. It remained below the 80% detection target.

On the separate 59-image 4–5-person validation subset, baseline Head at confidence 0.40 reached P/R 79.2/79.9%, mAP50 75.7%, MAE 0.71 and goal-defined Counting Accuracy 79.3%. The new candidate's best sampled counting result was 80.1% at confidence 0.30, but its P/R were only 75.3/76.7% and its mAP50 was 70.7%. Person remained below 80% for both checkpoints. This validation subset is small and was used for threshold selection, not as final test evidence.

The selected validation thresholds (baseline 0.40; new candidate 0.30) were then evaluated on the same independent 100-image holdout. At their respective thresholds, baseline Head P/R was 78.4/68.9%, MAE 1.05 and Counting Accuracy 72.1%; the candidate was 71.7/67.4%, MAE 1.06 and 69.3%. Baseline Person was 56.0/43.8%, MAE 1.50 and 67.3%; candidate Person was 66.9/48.9%, MAE 1.79 and 61.2%. At the common 0.05 threshold, the candidate improved Person mAP50 (46.3% vs 31.8%) and recall (70.2% vs 52.7%), while lowering Head precision/mAP50 and worsening count metrics for both classes. The overall 80% target is not met, so the baseline remains the default.

An FP32 OpenVINO export of the baseline loaded successfully with class names `{0: head, 1: person}`. On the 59-image target validation run, its mean measured inference time was 135.59 ms/image (7.38 images/s) including the first run; at confidence 0.42, Head P/R was 72.0/82.2%, mAP50 77.9%, MAE 0.68 and Counting Accuracy 80.1%. This is an alternate runtime measurement, not a model-quality improvement over the PyTorch baseline. Exported files and detailed per-image runs remain local in ignored `.codex-build/`.

## Verification and limits

- Full test command: `\.venv\Scripts\python.exe -m unittest discover -s tests -q` — 72 tests passed after adding label-rounding, count-metric, OpenVINO-path and camera-telemetry coverage.
- `py_compile` passed for the detector, evaluation and data preparation scripts; `git diff --check` passed.
- No project classroom video with ground truth was available. These results do not verify classroom camera performance, tracking accuracy over long occlusions, or counts for a real class of 50 students.
- The public test is small and selected for exact person counts 4/5. It is useful for a controlled A/B check, not a population-level accuracy claim.
- Per-image A/B CSV and JSON files, downloaded images and checkpoint remain under ignored `.codex-build/` and are not tracked.
