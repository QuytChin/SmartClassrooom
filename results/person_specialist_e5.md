# YOLO26n Person specialist E5

Updated 2026-12-21. This is an optional one-class Person specialist candidate. It does not replace the dual-class production model, and it does not meet the 80% goal.

## Fine-tune

- Started from the local YOLO26n Person-only E4 checkpoint; architecture stayed YOLO26n-p2.
- Data: 2,570 Person-labeled training images and 59 Open Images target-validation images with 4–5 people. Head is not a class in this one-class model.
- One CPU epoch, 640 px, batch 4, AdamW, `lr0=1e-5`, seed 2026. Training completed in 12 minutes 51 seconds.
- Checkpoint: `runs/detect/.codex-build/training_runs/yolo26n_person_only_coco_oi_e5_640_lr1e5_v1/weights/best.pt` (local/ignored), SHA-256 `49168522df1572518251d2f84f5e982272a582539bfc8a6464da78f4ea8fc6a4`.

## Validation and frozen threshold

The confidence sweep used only the 59-image validation split. At confidence 0.23, E5 had Person Precision 60.6%, Recall 61.6%, Counting Accuracy 71.1%, and MAE 1.25. This was the candidate's best minimum across the three required metrics; 0.23 was frozen before test evaluation.

## Independent Open Images test

The 100-image test split was evaluated once at the frozen 0.23 threshold, with one-to-one matching at IoU 0.50. E5 produced 256 TP, 140 FP and 194 FN across 450 Person boxes: Precision 64.6%, Recall 56.9%, Counting Accuracy 72.7%, MAE 1.28. It remains well below the 80% target. The default Head model/threshold were not changed. The optional Person specialist remains E4 because E5 did not clearly improve all metrics over the existing candidate.

No holdout data was used for training or threshold selection. Raw images and weights remain local and ignored by Git.
