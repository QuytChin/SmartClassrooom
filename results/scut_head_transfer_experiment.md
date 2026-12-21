# SCUT Head transfer experiment

Updated 2026-12-22. This experiment tests whether the existing YOLO26n Head + Person baseline can improve classroom-style Head detection using the locally available SCUT-HEAD Part A training split. All SCUT assets and resulting checkpoints stay local because the dataset is released for academic research use. No SCUT test images were used for training or threshold selection.

## Data and protocol

- Start checkpoint: `models/yolo26n-head-person.pt`, class 0 Head and class 1 Person.
- Open Images v3: 1,570 train / 585 validation images with both classes labeled.
- SCUT Part A: 1,100 official train images, Head labels only. The SCUT Part A validation split (400 images) and official test split (500 images) were excluded from training.
- Primary low-density SCUT subset: 25 validation and 27 official test images with 4–5 annotated heads. Confidence was selected on the 25 validation images, then frozen for the 27 test images.
- Open Images target subset: 59 validation images with 4–5 people, evaluated for Head and Person. It is separate from the 100-image official Open Images test holdout.
- Matching: one-to-one IoU 0.50. Counting Accuracy is the project metric averaged per image. Detection and counting are reported per class.

## Main SCUT-mix candidate

The baseline was fine-tuned for one epoch on a combined training set of 1,570 Open Images and 1,100 SCUT images (2,670 total), imgsz 640, batch 4, CPU, Ultralytics 8.4.250 and automatic optimizer settings. This is a local continuation checkpoint of the existing dual-class YOLO26n, not a second architecture. Its local checkpoint SHA-256 is `0f1617e36871b72c2f0b6455c350a2695461586d04e8f6129427481a38dd943c`. Its general Open Images validation was Head P/R/mAP50 62.9/60.8/59.7% and Person 39.5/33.6/25.9%, showing substantial regression outside the classroom Head domain.

| SCUT Part A low-density split | Images | Confidence | Head Precision | Head Recall | mAP50 | MAE | Counting Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline validation | 25 | 0.15 | 73.3% | 50.9% | 47.8% | 1.56 | 64.0% |
| SCUT-mix validation | 25 | 0.10 | 80.9% | 82.4% | 80.8% | 0.72 | 84.6% |
| Baseline official test | 27 | 0.15 | 72.5% | 54.5% | 49.5% | 1.63 | 62.8% |
| SCUT-mix official test | 27 | 0.10 | 83.7% | 89.3% | 85.7% | 0.67 | 84.4% |

The confidence threshold 0.10 was selected on SCUT validation by maximizing the minimum of Head precision, recall and Counting Accuracy. This is independent public test evidence that the SCUT-mix candidate clears 80% for Head on this small classroom-derived 4–5-head subset. SCUT has no Person annotations, so it provides no Person acceptance result.

On the separate Open Images target validation (59 images, 640 px), the baseline at its validation-selected threshold 0.42 had Head P/R/Counting Accuracy 79.9/79.9/79.7% and Person 53.9/51.0/69.7%. The SCUT-mix candidate's best sampled thresholds reached Head 72.9/73.5/73.5% (confidence 0.30) and Person 49.8/47.5/68.1% (confidence 0.15). This confirms the SCUT gain did not transfer to the other public target set and that the candidate regressed Person. It is not eligible to replace the baseline default.

## Follow-up candidates

### Open Images recovery fine-tune

The SCUT-mix checkpoint was fine-tuned for one more epoch on the original two-class Open Images v3 data at 640 px, batch 4, CPU, AdamW `lr0=0.0002`. Its local checkpoint SHA-256 is `de233adc1cf930a5e048f9ebaa3ff23fca41a2cda33784532bfb554b6f405efa`. General validation reached Head P/R/mAP50 61.3/66.3/63.0% and Person 44.4/43.1/33.8%, still below baseline. On Open Images target validation, best Head P/R/Counting Accuracy was 75.7/72.6/72.4%; Person was 52.1/53.7/72.9%. On SCUT low-density validation, confidence 0.125 produced Head 80.6/80.6/84.6%, but the independent SCUT test at that frozen threshold gave 80.3/84.3/78.3%. The recovery candidate therefore did not meet all three Head criteria on SCUT test.

### Lower SCUT image proportion and learning rate

A separate one-epoch run started from the baseline with 1,570 Open Images plus 367 deterministically sampled SCUT images (19% of training images), imgsz 640, batch 4, CPU, AdamW `lr0=0.0002`. Its local checkpoint SHA-256 is `e4aa1a63886317ca92b9bbe727a6a6e1e8b6eef4ee0d3cd22d85721c4c8ac610`. General validation reached Head P/R/mAP50 62.4/71.5/62.9% and Person 46.5/44.0/34.5%. On Open Images target validation, best Head P/R/Counting Accuracy was 75.8/75.8/76.4%; Person was 56.5/54.5/70.1%. SCUT low-density validation Head was 76.8/79.6/75.6%. This candidate was rejected at validation and was not run on test.

### Same-model multi-scale fusion

The baseline predicted at both 640 and 960 px on the 59-image Open Images target validation set; the two prediction lists were fused using cross-scale NMS. Best sampled Head P/R/Counting Accuracy was 82.0/79.0/79.5%, versus 79.9/79.9/79.7% for single-scale 640. It did not satisfy all three Head criteria. Person improved slightly at the best fused setting (53.8/53.3/70.9% versus 53.4/52.5/69.5% for the best single-scale setting), still far below target. Two-scale CPU inference averaged about 143 ms/image, so this path was not integrated.

## Decision and limits

Keep the shipped baseline as default for the dual-class application. The SCUT-mix candidate is evidence of a useful classroom-domain Head improvement, but it does not meet the full Head + Person objective across the public validation domains. The SCUT result does not verify a live project classroom camera, and its 27-image test subset is small. A correctly labeled classroom dataset that includes both head and full-person boxes is needed to improve this trade-off without teaching Person as background on SCUT images.

All candidate weights, mixed datasets, predictions and detailed CSV/JSON results remain under ignored `.codex-build/`. No dataset, checkpoint, private media or credentials are committed.

## Class-channel-preserving weight interpolation

To test whether the Head transfer could coexist better with the original Person class, same-architecture YOLO26n weights were interpolated between baseline and the SCUT-mix checkpoint at candidate fractions 0.25, 0.50, 0.75 and 1.00. The final Person output channel at each of the four feature scales was copied from baseline; other floating-point tensors were linearly interpolated. Alpha 0.75 retained a strong SCUT validation result (Head P/R/Counting Accuracy 83.0/81.5/82.8% at confidence 0.125) and scored 86.3/83.5/86.3% on the 27-image SCUT test subset at that frozen threshold.

On the 59-image Open Images target validation, alpha 0.75 scored Head 75.3/75.3/75.5% at confidence 0.30 and Person 53.6/56.1/66.4% at 0.10. These validation-selected thresholds were then fixed for the independent 100-image Open Images test: Head P/R/mAP50/MAE/Counting Accuracy was 70.4/65.9/55.1/1.12/70.4%; Person was 48.1/53.6/36.7/1.73/63.7%. The baseline's previously selected-threshold result on the same holdout was Head 79.2/68.6/71.1% and Person 54.6/44.4/68.2% for P/R/Counting Accuracy. Weight interpolation therefore did not close the cross-domain or Person gap; keep the shipped baseline as default.
