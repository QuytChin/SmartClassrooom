# Data

Public classroom-head benchmark files are stored locally under `data/raw/` and ignored by Git. Do not add classroom video or identifiable images here.

## SCUT-HEAD Part A

- Source: [HCIILAB/SCUT-HEAD-Dataset-Release](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release), Google Drive Part A archive.
- The authors describe Part A as 2,000 classroom-monitor images with 67,321 visible head boxes, split into 1,500 trainval and 500 test images. The archive's `train.txt` has 1,100 images and `val.txt` has 400. These val images belong to the trainval pool and do not overlap the test set.
- The dataset page says academic research use only. Keep it local and cite the dataset paper if used. Do not republish images.
- `evaluation/scut_head_counts.py` converts the official Pascal VOC annotations into a count manifest; it never copies image pixels into the manifest.

Do not use SCUT-HEAD to claim performance for the project's intended camera placement or live video. It is a static classroom benchmark from another domain. Report it as an external benchmark and keep any consenting local classroom evaluation separate.
