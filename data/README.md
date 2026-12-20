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
- For a held-out benchmark, `training/prepare_scut_part_b_test.py` extracts only the official 500-image test partition to ignored `.codex-build/scut_part_b_test_v1`; it contains 9,446 boxes. This test split is not part of the combined training YAML.

## Combined training split

`training/prepare_scut_head_combined.py` combines official A/B train and validation partitions with the train/validation movie groups from Hollywood Heads, Open Images head boxes and UCO-LAEO frame boxes. The prepared dataset is local under ignored `.codex-build/scut_head_combined_v4`; IDs are prefixed by source. A/B official test partitions, Hollywood's movie-disjoint test group and the UCO-LAEO held-out show are excluded from the YOLO training YAML. Prepared v4 counts: 14,777 train images/107,849 boxes and 4,328 validation images/30,754 boxes. Open Images has 10,000 train images/41,171 boxes and 2,500 validation images/5,894 boxes. UCO-LAEO train/validation are sampled at frame stride 5, yielding 1,457/3,270 and 794/1,904 respectively.

The VGG Oxford [Hollywood Heads release](https://www.robots.ox.ac.uk/~vgg/software/headmview/) contains 1,122 annotated keyframes extracted from films, with head and upper-body labels. The downloaded archive is `data/raw/hollywood-heads.zip`, SHA-256 `a8427d1713801b98e8a7fc366ebed89c3fed534ed6e0dd523ba433253097e767`; all 1,129 ZIP members passed integrity checking. The author release does not state a formal redistribution license on the dataset page. Keep the archive, extracted frames and derivative weights local; do not redistribute them. The project divides the 33 film-name groups deterministically into 24 train films (777 frames, 1,465 valid head boxes), 5 validation films (172 frames, 314 boxes) and 4 held-out test films (173 frames, 288 boxes). Splitting by film prevents near-duplicate frames from crossing partitions.

The combined train/validation counts from A/B and Hollywood Heads are 3,320 images and 63,408 valid boxes for training, and 1,034 images and 22,956 valid boxes for validation. The Hollywood test films and SCUT official test partitions remain excluded from training and validation.

## Open Images V6

The [official Open Images V6 download page](https://storage.googleapis.com/openimages/web/download_v6.html) provides per-class bounding boxes and image/license metadata. The project filters class MID `/m/04hgtk` (Human head), ignores group-of boxes, and allows only images whose metadata says CC BY 2.0. Raw annotation and metadata CSVs are complete under ignored `data/raw/`. Images use the public S3 bucket `open-images-dataset`, as in the official downloader; the older `storage.googleapis.com/open-images-dataset` URL returned 403 and is no longer used. A one-image S3 smoke download passed; the selected subset is now being downloaded to ignored `.codex-build/openimages_head_v2`. Record final valid-image and box counts after preparation. Do not use the full image set's public CC label as a substitute for checking each selected image's metadata.

For two-class fine-tuning, `training/prepare_openimages_head_person.py` intersects the local selected images with non-group Human head (`/m/04hgtk`) and Person (`/m/01g317`) boxes. It excludes an image unless both classes are labeled, preventing an incomplete class list from being treated as negative ground truth. The local CC BY 2.0 subset produced 1,858 train images (5,533 head, 4,743 person boxes) and 815 validation images (1,942 head, 1,553 person boxes). These images and labels remain under ignored `.codex-build/openimages_head_person_v1`; no test split is claimed.

## UCO-LAEO video

The [University of Córdoba AVA UCO-LAEO release](https://www.uco.es/investiga/grupos/ava/portfolio/uco-laeo/) includes TV-show clips, per-frame head boxes and pair-level looking-at-each-other labels. The downloaded official frame/annotation archive is `data/raw/ucolaeodb_v1.1.tgz` (4,066,161,261 bytes); video archive is `data/raw/ucolaeodb_videos_v1.1.tgz` (140,974,413 bytes). `training/prepare_ucolaeo_head.py` parsed 100 annotated clip files. Three clips have a frame/annotation count mismatch and are excluded instead of guessed: 97 clips remain, split by show prefix into 42 train clips (7,198 frames, 16,162 boxes), 26 validation clips (3,917 frames, 9,397 boxes) and 29 held-out test clips (5,953 frames, 13,814 boxes). The train/validation merger samples one frame in five to reduce highly adjacent duplicates; the held-out test preparation keeps all matched frames. The source page does not state a formal data license. Keep video, frames, annotations and derivative weights local; do not redistribute them.

The SCUT Part A archive has a small number of malformed/degenerate box entries: the converter retained 35,671 of 35,675 train XML objects, 14,430 of 14,431 validation objects, and 17,217 of 17,218 test objects. It drops boxes with non-positive clipped width or height. The existing evaluator reads the source test XML directly, so benchmark counts can differ by these degenerate entries.

Do not use SCUT-HEAD to claim performance for the project's intended camera placement or live video. It is a static classroom benchmark from another domain. Report it as an external benchmark and keep any consenting local classroom evaluation separate.
