# SCUT-HEAD Part A results

`scut_head_part_a_test.json` contains per-run summary metrics produced from 500 images in the archive's `test.txt` split. Only runs with a recorded confidence threshold are included; earlier exploratory runs lacked that field and were left out. Image pixels and per-image logs stay local under ignored `data/` and `outputs/` directories.

## Model comparison at confidence 0.10

| Weights | MAE (heads/image) | Exact count (%) | Inference FPS | Undercount images (%) |
|---|---:|---:|---:|---:|
| v8s-head.pt | 8.95 | 11.6 | 16.33 | 74.8 |
| 11n-head.pt | 7.35 | 10.2 | 34.28 | 71.8 |

Both runs use the same test split, input size (`imgsz=640`), class mapping, preprocessing (`original`), confidence (0.10), NMS configuration, and CPU runtime. The confidence threshold came from the separate 400-image `val.txt` split using v8s. This is an equal-threshold model comparison, not independently tuned thresholds for each model.

The recorded run configuration keeps the ROI segmentation/morphology filter on. Tiling is set to `auto`; none of the 500 test or 400 validation images reaches the 1,600-pixel width trigger, so these aggregate results do not exercise tiling.

## Ablations

- ROI segmentation/morphology and tiling on validation: [roi_filter_tiling_ablation.md](roi_filter_tiling_ablation.md).
- Inference input sizes 640, 960, and 1280 on validation: [input_size_validation.md](input_size_validation.md). The 640 setting had the lowest MAE and highest inference FPS in this run.

## Preprocessing at v8s, confidence 0.10

| Method | MAE | Exact count (%) | FPS | ΔMAE vs original |
|---|---:|---:|---:|---:|
| Original | 8.95 | 11.6 | 16.33 | 0.00 |
| Gaussian 3×3 | 12.86 | 11.4 | 15.98 | -3.91 |
| Gaussian 5×5 | 16.89 | 9.4 | 15.31 | -7.94 |
| Gamma 0.85 | 9.02 | 14.2 | 13.69 | -0.07 |
| CLAHE, clip 1.5, 8×8 | 8.55 | 11.4 | 13.58 | +0.40 |
| Adaptive | 9.01 | 12.6 | 13.94 | -0.06 |

Positive ΔMAE means the variant lowered error. CLAHE has the lowest MAE, with a slower inference rate and slightly lower exact-count rate. Original remains the runtime default because it preserves throughput and exact-count while keeping MAE close to CLAHE. Gaussian blur worsens MAE in this dataset.

## Validation and test interpretation

On `val.txt` (400 images), v8s confidence 0.10 yielded MAE 9.77. The selected threshold then yielded MAE 8.95 on `test.txt`. The model card for the pretrained weights does not identify its training dataset, so overlap with SCUT-HEAD cannot be ruled out. Report these as benchmark measurements with possible pretraining leakage, not a clean independent generalization estimate.

Part A test has 272 images with 0–19 heads, 31 with 20–49, and 197 with 50+. Both models have larger errors at higher counts. At confidence 0.10, v8s MAE is 2.21 for 0–19 and 17.72 for 50+, while 11n MAE is 2.61 and 13.34. The head detector is not ready to serve as verified live classroom occupancy without further calibration/data.

## Reproduction

Download the academic-use archive using the link in `data/README.md`, extract the official `test.txt` and `val.txt` samples into ignored `data/SCUT_HEAD_Part_A`, then run:

```powershell
python evaluation/evaluate_scut_head.py --split val --confidence 0.10 --output outputs/val_v8s_010.csv
python evaluation/evaluate_scut_head.py --split test --confidence 0.10 --output outputs/test_v8s_010.csv
python evaluation/evaluate_scut_head.py --split test --model 11n-head.pt --confidence 0.10 --output outputs/test_11n_010.csv
```

The inference FPS measures detector processing only. It excludes image decode and preview rendering. Dataset terms restrict use to academic research; do not redistribute the images.
