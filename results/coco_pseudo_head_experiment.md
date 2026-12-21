# COCO 4–5 Person pseudo-Head fine-tune

Updated 2026-12-21. This experiment used only the Open Images target validation for candidate selection and threshold tuning. The 100-image Open Images test split was evaluated once after freezing candidate thresholds.

## Data quality and pseudo-label rules

- COCO source: `.codex-build/datasets/coco_person_4_5_v1`, 1,000 images with Person ground-truth labels and no Head ground truth.
- Teacher: local YOLO26n Head+Person alpha-0.25 Person-transfer checkpoint.
- Head pseudo-label rule: confidence at least 0.65 at 960 px; each retained image must have exactly one Head box with at least 80% of its area inside every Person GT box. Images missing a confident Head for any Person or having ambiguous multiple Head predictions were excluded.
- 92/1,000 images passed; 402 Person GT boxes and 402 pseudo Head boxes were retained. 908 images were excluded. The threshold-0.80 QC run retained only 9 images (40 pairs), so it was not used for training.
- This image-level exclusion is necessary because standard YOLO class loss would treat an unannotated Head as background. COCO images without a complete set of constrained pseudo-heads were not exposed to training.
- Pseudo labels are identified in `.codex-build/datasets/openimages_coco_pseudo_head_065_v1/pseudo_label_manifest.csv`; all source images/checkpoints and generated dataset remain ignored by Git.

## Fine-tune

Started from the alpha-0.25 person-transfer YOLO26n checkpoint; retained the two-class YOLO26n architecture. One CPU epoch, 640 px, batch 4, AdamW, `lr0=0.0002`, seed 2026, 1,662 training images (1,570 Open Images GT + 92 COCO pseudo-labeled), and 585 Open Images validation images with GT. No holdout images were used for training or threshold choice.

General validation after training: Head P/R/mAP50 = 65.5/72.2/64.9%; Person = 51.6/53.7/41.6%. The validation thresholds were then frozen at Head 0.35 and Person 0.25. For reference, the supplied production thresholds are Head 0.40 and Person 0.35.

On the 59-image target validation, baseline at 0.40/0.35 scored Head P/R/count accuracy 79.2/79.9/79.3% and Person 53.9/51.0/69.7%. Candidate at 0.35/0.25 scored Head 76.0/75.3/80.1% and Person 64.9/53.7/73.1%.

## Frozen holdout result

One-to-one box matching at IoU 0.50 on 100 Open Images test images (405 Head GT, 450 Person GT), at the frozen per-class thresholds:

| Model / class | Confidence | Precision | Recall | mAP50 | Count MAE | Counting Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Baseline / Head | 0.40 | 78.4% | 68.9% | 63.1% | 1.08 | 72.1% |
| Candidate / Head | 0.35 | 73.9% | 65.7% | 56.4% | 1.05 | 73.0% |
| Baseline / Person | 0.35 | 54.6% | 44.4% | 27.9% | 1.46 | 68.2% |
| Candidate / Person | 0.25 | 67.8% | 51.1% | 36.8% | 1.59 | 65.7% |

The baseline row reproduces the supplied production holdout figures at the same 640 px evaluation size. Candidate Head Precision and Recall were lower by 4.5 and 3.2 points, with Counting Accuracy 0.9 points higher. Person Precision and Recall improved by 13.2 and 6.7 points, while Person Counting Accuracy fell by 2.5 points. The experiment did not reach 80% for every metric in either class. Given the Head decline and Person count regression, the candidate is **not** made the default; production thresholds/model remain unchanged.

## Verification and artifacts

- Full test suite: `python -m unittest discover -v` — 77 tests passed.
- Fine-tune command: `training/train_head_detector.py` with the dataset and arguments recorded in `.codex-build/training_runs/yolo26n_coco_pseudohead_065_e1_v1/args.yaml`.
- Target-validation and frozen holdout sweeps are saved under `.codex-build/yolo26n_coco_pseudohead_065_*.csv/.json` and are ignored by Git.
- Candidate checkpoint remains under `.codex-build/training_runs/yolo26n_coco_pseudohead_065_e1_v1/weights/best.pt`; no checkpoint, dataset, private video, or credential was added to Git.

## Limitations

The retained COCO subset is only 92 images. Its Head boxes are teacher-generated pseudo-labels, not ground truth, and the strong completeness filter may select easy views. This experiment demonstrates no validated path to 80% on both classes; additional ground-truth Head annotations in a target-like domain would be more informative than broadening these pseudo-labels.
