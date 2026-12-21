# Person-channel transfer within YOLO26n

Updated 2026-12-22. This experiment tests whether the Person gains from the existing high-density fine-tune can be combined with the Head baseline while keeping a single YOLO26n inference model.

## Method

The candidate starts from a linear interpolation between the shipped YOLO26n baseline and the existing eight-epoch high-density candidate. At alpha 0.25, floating-point weights are interpolated as `baseline + 0.25 * (candidate - baseline)`. For each of the four detection feature scales, the final Head class output row is copied from baseline and the final Person output row from the fine-tuned candidate. The candidate remains the same YOLO26n two-class architecture. It is a local weights file and was not put in Git.

Checkpoint: `.codex-build/training_runs/yolo26n_person_transfer_weight_soup_v1/yolo26n_head_base_person_finetuned_alpha_0.25.pt`, SHA-256 `8b6376355b03c19e61263ca9bb983268436b08e6f6c68defee5d17778395540f`.

## Threshold selection: Open Images target validation

Confidence thresholds were chosen separately for Head and Person on the 59-image, 4–5-person Open Images validation subset. Matching uses one-to-one IoU 0.50.

| Model / class | Confidence | Precision | Recall | Counting Accuracy | MAE |
|---|---:|---:|---:|---:|---:|
| Baseline / Head | 0.42 | 79.9% | 79.9% | 79.7% | 0.68 |
| Alpha 0.25 / Head | 0.42 | 78.8% | 78.1% | 80.1% | 0.68 |
| Baseline / Person | 0.35 | 53.9% | 51.0% | 69.7% | 1.36 |
| Alpha 0.25 / Person | 0.25 | 58.6% | 58.8% | 69.9% | 1.34 |

The candidate improved Person precision and recall by 4.7 and 7.8 percentage points while Head changed by about 1–2 points. Neither class met all three 80% targets on validation.

## Independent public test

The thresholds above were frozen before scoring the separate 100-image Open Images test split. The test contains 405 Head and 450 Person boxes.

| Model / class | Confidence | Precision | Recall | mAP50 | MAE | Counting Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Baseline / Head | 0.42 | 79.2% | 68.6% | 63.1% | 1.08 | 71.1% |
| Alpha 0.25 / Head | 0.42 | 78.1% | 67.7% | 61.4% | 1.06 | 71.5% |
| Baseline / Person | 0.35 | 54.6% | 44.4% | 27.9% | 1.46 | 68.2% |
| Alpha 0.25 / Person | 0.25 | 61.2% | 53.6% | 35.9% | 1.42 | 69.4% |

Person improved on this holdout by 6.6 points in precision, 9.2 points in recall and 1.2 points in Counting Accuracy. Head precision and recall were 1.1 and 0.9 points lower, while Counting Accuracy was 0.4 points higher. These gains are real but remain well below the required 80% per metric.

On the separate SCUT-HEAD Part A 4–5-head test subset at confidence 0.15, the candidate scored Head P/R/mAP50/MAE/Counting Accuracy 80.2/57.0/53.5/1.59/63.9%, compared with baseline 72.5/54.5/49.5/1.63/62.8%. This confirms the blend did not erase the baseline Head result on this small public classroom-derived subset; SCUT has no Person labels.

## Decision

The alpha-0.25 merge is a better balanced local candidate than the unmerged high-density checkpoint, especially for Person, with only a small Head change on the Open Images target. It still fails the full acceptance thresholds and its checkpoint is not distributed, so the repository continues to use the tracked baseline as the default. Detailed result CSV/JSON and the local checkpoint remain under ignored `.codex-build/`.
