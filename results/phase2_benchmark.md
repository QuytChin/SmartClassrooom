# Phase 2 — YOLO26n Head + Person benchmark

Date: 2026-12-21 (local time). Branch: `smart`, based on `7bb433a`. The default model remains `models/yolo26n-head-person.pt`.

## Scope and checks

- Loaded the default checkpoint with Ultralytics 8.4.250: detection task, `nc=2`, class 0 `head`, class 1 `person`, architecture `yolo26n-p2.yaml`, scale `n`. SHA-256: `89d38ea81f025d2260799a6cdc943a2501b232db700af41c80a5d66b1ad4a0ed`.
- `demo_lop_hoc.py` performs one model prediction for both classes. In video mode it creates separate `PersonTracker` and `TemporalCountFilter` instances for heads and persons. `smart_room.py` likewise uses separate trackers and filters. Existing unit tests exercise tracker isolation and recovery after a short occlusion.
- The local fine-tuned `best.pt` and `last.pt` are each 26,118,100 bytes. `last.pt` contains epoch index 0 (the log records completed epoch 1), optimizer state (467 state entries), scaler, EMA/model and `train_args`. The original dataset YAML and images still exist locally. Resume is structurally supported; this phase did not resume or train.
- The fine-tune log records one completed epoch in 1,102.12 seconds on CPU. The candidate was evaluated as saved; no additional model was created.

## Public holdout

Prepared 100 still images from the official [Open Images V6 download page](https://storage.googleapis.com/openimages/web/download_v6.html) and official test split: 50 images with exactly 4 annotated people and 50 with exactly 5. Image metadata was filtered to CC BY 2.0; Open Images bounding-box annotations are CC BY 4.0. Images containing target-class group-of or depiction annotations were excluded; occluded and truncated boxes were retained. The selected set has 405 head boxes and 450 person boxes. The image IDs and per-image attribution are in the local ignored dataset manifest; the dataset and weights are not committed.

This test split is separate from the train/validation split and gives an independent Person test. It is public still-image data, not a classroom-camera video. Its exact 4/5-person composition does not imply an in-domain classroom distribution.

## A/B results on laptop CPU

Both checkpoints ran on the same 100 images with confidence 0.05, input size 640, original preprocessing, no ROI filter and no tiling. Box precision/recall use one-to-one matching at IoU 0.50; mAP50 is AP at IoU 0.50. Count Accuracy means exact per-image count (`predicted count == annotated count`). Counting uses raw detector outputs, before temporal tracking/smoothing.

| Model | Class | Precision | Recall | mAP50 | mAP50–95 | Count MAE | Exact count accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n baseline | Head | 54.9% | 76.3% | 68.7% | 38.1% | 2.16 | 30% |
| YOLO26n baseline | Person | 37.0% | 52.7% | 31.8% | 15.0% | 2.47 | 16% |
| Fine-tuned epoch 1 | Head | 46.1% | 75.8% | 61.2% | 34.7% | 2.77 | 19% |
| Fine-tuned epoch 1 | Person | 35.1% | 66.2% | 44.6% | 23.3% | 4.13 | 7% |

Mean detector latency was 58.94 ms/image (16.97 FPS) for baseline and 63.57 ms/image (15.73 FPS) for fine-tuned. The machine reports Intel Core i7-13620H, 16 logical CPUs, 15.74 GiB RAM and Intel UHD; runtime was PyTorch 2.16 CPU with CUDA unavailable. Timing is detector pipeline latency per still image, not end-to-end classroom camera FPS. The four count numbers expose poor exact-count performance on this holdout; neither model is shown to meet an 80% Person threshold.

The candidate improves Person mAP50 by 12.8 percentage points and recall by 13.6 points, but lowers Head precision by 8.8 points and Head mAP50 by 7.5 points. It also worsens count MAE and exact count accuracy for both classes. It is therefore not a safe default switch. The existing SCUT Part A Head validation also favored the baseline (see [Phase 1 audit](head_person_phase1_audit.md)); SCUT has no Person labels.

## Verification and limits

- Full test command: `\.venv\Scripts\python.exe -m unittest discover -s tests -q` — 68 tests passed.
- `py_compile` passed for both Open Images preparation scripts; `git diff --check` passed.
- No project classroom video with ground truth was available. These results do not verify classroom camera performance, tracking accuracy over long occlusions, or counts for a real class of 50 students.
- The public test is small and selected for exact person counts 4/5. It is useful for a controlled A/B check, not a population-level accuracy claim.
- Per-image A/B CSV and JSON files, downloaded images and checkpoint remain under ignored `.codex-build/` and are not tracked.
