# Dữ liệu

Ảnh/annotation benchmark được giữ cục bộ dưới `data/SCUT_HEAD_Part_A/` và Git ignore; file archive tải về đặt tại `data/raw/` (cũng bị ignore). Không thêm video lớp hoặc ảnh có thể nhận dạng vào Git.

## SCUT-HEAD Part A

- Source: [HCIILAB/SCUT-HEAD-Dataset-Release](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release), Google Drive Part A archive.
- The authors describe Part A as 2,000 classroom-monitor images with 67,321 visible head boxes, split into 1,500 trainval and 500 test images. The archive's `train.txt` has 1,100 images and `val.txt` has 400. These val images belong to the trainval pool and do not overlap the test set.
- The [authors' repository README](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release#remark) says the database is free to the academic community for research purposes only. Keep it local, cite the dataset paper if used, and do not republish images.
- Evaluator đọc trực tiếp XML Pascal VOC, chỉ ghi count/metric ra `outputs/`; không sao chép pixel ảnh vào manifest hay Git.
- The local archive is `data/raw/SCUT_HEAD_Part_A.zip` (SHA-256 `2A1A0E2A588B10248456FA24ABD483D8655AADDDBE17628E319CB5E7216A61C9`). Only the 400-image val and 500-image test splits are extracted locally; both image/XML manifests were checked complete. The 1,100 train images are not needed for this pretrained-model evaluation.

Do not use SCUT-HEAD to claim performance for the project's intended camera placement or live video. It is a static classroom benchmark from another domain. Report it as an external benchmark and keep any consenting local classroom evaluation separate.
