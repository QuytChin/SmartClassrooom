# Dữ liệu

Ảnh/annotation benchmark được giữ cục bộ dưới `data/SCUT_HEAD_Part_A/` và Git ignore; các archive tải về đặt tại `data/raw/` (cũng bị ignore). Không thêm video lớp hoặc ảnh có thể nhận dạng vào Git.

## SCUT-HEAD Part A

- Source: [HCIILAB/SCUT-HEAD-Dataset-Release](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release), Google Drive Part A archive.
- The authors describe Part A as 2,000 classroom-monitor images with 67,321 visible head boxes, split into 1,500 trainval and 500 test images. The archive's `train.txt` has 1,100 images and `val.txt` has 400. These val images belong to the trainval pool and do not overlap the test set.
- The [authors' repository README](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release#remark) says the database is free to the academic community for research purposes only. Keep it local, cite the dataset paper if used, and do not republish images.
- Evaluator đọc trực tiếp XML Pascal VOC, chỉ ghi count/metric ra `outputs/`; không sao chép pixel ảnh vào manifest hay Git.
- The local archive is `data/raw/SCUT_HEAD_Part_A.zip` (SHA-256 `2A1A0E2A588B10248456FA24ABD483D8655AADDDBE17628E319CB5E7216A61C9`). The benchmark extraction includes the 400-image validation split and 500-image test split. The separate training preparation extracts the 1,100 official train images to ignored `.codex-build`.

## SCUT-HEAD Part B

- Downloaded from the [authors' release page](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release) Google Drive link. The archive is `data/raw/SCUT_HEAD_Part_B.zip` (SHA-256 `02AFEDC58065ACA9CB5F28333963A818E37564D75D8420F9BCB94D1E6C340A98`). `zipfile.testzip()` found no corrupt members.
- Archive split counts: 1,443 train, 462 validation and 500 test. XML counts: 26,272 train, 8,212 validation and 9,446 test boxes. The 36 train, 17 validation and 9 test XML files with width/height recorded as zero use dimensions read from the corresponding JPEG. Part B is included as additional train/validation data only; its test split remains excluded from fine-tuning.
- The archive contains 43,930 annotated objects, matching the part-specific count in the release text. The repository overview also has a 43,940 figure, a 10-box discrepancy. Use counts recomputed from the downloaded official split files and XML in experiment records.
- Part B images were crawled from the Internet. The author release permits academic research only. Do not republish the images or redistribute a derivative checkpoint until that scope is clarified.

## Combined training split

`training/prepare_scut_head_combined.py` combines only official A/B train and validation partitions, prefixes image IDs by part, and writes to ignored `.codex-build/scut_head_combined_v2`. Prepared counts: train 2,543 images and 61,943 valid boxes; validation 862 images and 22,642 valid boxes. Both official test partitions remain disjoint and are not listed in the YOLO training YAML.

The SCUT Part A archive has a small number of malformed/degenerate box entries: the converter retained 35,671 of 35,675 train XML objects, 14,430 of 14,431 validation objects, and 17,217 of 17,218 test objects. It drops boxes with non-positive clipped width or height. The existing evaluator reads the source test XML directly, so benchmark counts can differ by these degenerate entries.

Do not use SCUT-HEAD to claim performance for the project's intended camera placement or live video. It is a static classroom benchmark from another domain. Report it as an external benchmark and keep any consenting local classroom evaluation separate.
