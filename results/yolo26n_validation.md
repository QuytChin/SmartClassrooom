# YOLO26n Head/Person: validation and training record

## Initial checkpoint validation

Model: `wesjos/YOLO26n-Crowdhuman-Head-FullBody-Detection` (`best.pt`), class 0 `head`, class 1 `person`. Evaluation used the official SCUT-HEAD Part A validation split (400 still images, 14,431 head annotations). This split is external to the checkpoint's documented CrowdHuman train/validation data. SCUT contains head annotations only, so this experiment evaluates the head class, not Person.

The detector was run once per image at each setting. The two-class runtime disables overlapping tiling and the saturation/morphology box filter. Reported speed is detector processing time on this laptop CPU; it excludes camera, tracking, display and file I/O. Matching metrics use IoU 0.50 for P/R and AP50, and average AP over IoU 0.50:0.95 for mAP50–95.

| imgsz | confidence | P@0.50 | R@0.50 | mAP50 | mAP50–95 | Count MAE (heads/image) | Exact count (%) | Detector FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 0.10 | 0.833 | 0.556 | 0.525 | 0.220 | 12.38 | 12.00 | 26.09 |
| 640 | 0.15 | 0.877 | 0.493 | 0.474 | 0.202 | 15.91 | 11.00 | 26.98 |
| 640 | 0.20 | 0.903 | 0.442 | 0.430 | 0.187 | 18.53 | 7.50 | 26.49 |
| 960 | 0.05 | 0.808 | 0.689 | 0.649 | 0.272 | **7.07** | 13.75 | 17.04 |
| 960 | 0.10 | 0.877 | 0.613 | 0.590 | 0.251 | 11.30 | 14.25 | 17.10 |

The validation sweep selected `imgsz=960`, `confidence=0.05` for the next test because it had the lowest count MAE and highest recall among the measured settings. It still missed about 31% of annotated heads at IoU 0.50 and counted exactly on only 13.75% of frames; this does not establish reliable counting in a 50-student classroom.

Per-image CSV and JSON from the sweep are in ignored `outputs/` under `yolo26n_scut_a_val_*.csv` / `.json`. They were collected before correcting the evaluator's metadata fields for forced-off tiling and ROI filtering; model outputs and metric values correspond to the same one-pass, no-tiling runtime, but the JSON's `roi_filter` / `tiling` flags are inaccurate. Re-run the selected setting after fine-tuning with the corrected evaluator before treating its artifacts as final evidence.

## Two-class training data and run

`training/prepare_openimages_head_person.py` intersects the existing CC BY 2.0 Open Images head subset with non-group `Person` boxes. It omits images lacking either class instead of treating missing annotations as negatives:

- Train: 1,858 images, 5,533 Head boxes, 4,743 Person boxes.
- Validation: 815 images, 1,942 Head boxes, 1,553 Person boxes.
- Dataset YAML: ignored `.codex-build/openimages_head_person_v1/dataset.yaml`.

Fine-tuning started from the two-class CrowdHuman checkpoint on CPU (`Intel Core i7-13620H`, PyTorch 2.16.0+cpu, Ultralytics 8.4.250), seed 2026, batch 4, imgsz 640, 10 epochs. At the first 12 batches the observed moving estimate was roughly 65–80 minutes per epoch; this run is still in progress. Do not use its output as a result until validation finishes and the checkpoint has been evaluated on held-out data.

## Next evaluation gate

After the training run, compare the original and fine-tuned checkpoints on SCUT Part A validation at the same configuration. Keep the original if fine-tuning does not improve the validation objective. Then evaluate the selected checkpoint once on SCUT Part A test and the separate official SCUT Part B test. These datasets contain Head labels only; Person-class quality needs a two-class annotated held-out set. No project-owned classroom clip with independent count or orientation labels is available yet.
