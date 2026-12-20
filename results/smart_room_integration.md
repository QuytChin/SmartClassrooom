# SMART ROOM integration and local detector training

## Scope

Integrated the reference SMART ROOM implementation from the `demo` branch into the working code branch. The phone remains the primary attendance path. The classroom camera counts heads, observes head direction and associates a name only with a locally enrolled, approved database profile. Camera attendance is off by default.

## Local checks

- Automated suite: 61 tests passed on Python 3.12.10 (including UCO-LAEO frame parsing and stride sampling).
- `git diff --check`: no whitespace errors after guide cleanup.
- Database identity test uses a disposable temporary SQLite database with a synthetic 128D embedding. It checks approved-profile matching and one attendance record per session. No real student or face data was added to the application database.
- No production/local student database existed to test against. Enroll consenting participants on the phone and approve them on the dashboard to test real names.
- Phone, Camo and classroom camera end-to-end have not been exercised in this run.

## Head detector training

Source stage 1: SCUT-HEAD Part A, official author release. The archive checksum was verified. The project prepared 1,100 official training images (35,671 boxes) and 400 validation images (14,430 boxes); the 500-image official test split stays untouched until model/config selection. Fine-tuning starts from `models/11n-head.pt`, CPU only, 960px, batch 2, deterministic seed 2026, up to 80 epochs with early stopping.

Additional data: VGG Oxford Hollywood Heads, 1,122 labeled video keyframes. A deterministic movie-disjoint split gives 777 train frames/1,465 boxes, 172 validation frames/314 boxes, and 173 held-out test frames/288 boxes across 24/5/4 movie groups. SCUT A/B train and validation plus Hollywood Heads train/validation are prepared locally under ignored `.codex-build/scut_head_combined_v3`; no test split is included. The Hollywood archive's source page has no formal redistribution license, so archive, extracted frames, and derivative checkpoints remain local.

Open Images V6 `Human head` boxes and per-image license metadata are downloaded from Google's official endpoints. The preparation script filters to images marked CC BY 2.0 before downloading. A first image-download attempt used an old GCS URL and all selected requests returned 403; the code now uses the public `open-images-dataset` S3 bucket specified by the official Open Images downloader. A one-image download smoke check passed and the train/validation subset is being fetched again; discard the failed GCS attempt when reading counts. The UCO-LAEO official University of Córdoba archives are downloaded and checked. Its parser produced 7,198 train, 3,917 validation and 5,953 held-out test frames with 16,162, 9,397 and 13,814 head boxes from 97 clips. Three clips with mismatched frame/annotation counts are excluded. Clips are separated by show prefix (GOT/MR train, SV validation, TWD test); train/validation frames are sampled at stride 5 when merged. The source page does not state a formal license for UCO-LAEO, so it and its derivative weights remain local; only CC BY 2.0 Open Images samples are downloaded.

YOLO26s from official Ultralytics v8.4.0 assets is downloaded to `models/yolo26s.pt` (SHA-256 recorded in `docs/model_sources.md`). It was previewed as a COCO person detector and showed duplicate person boxes, so that was not an accuracy result. The attempted head fine-tune was stopped at epoch 1, batch 117/3695, before validation and without a checkpoint. The app has returned to `models/11n-head.pt` as its head-specific default.

The mixed v4 dataset is ready: 14,777 train images/107,849 boxes and 4,328 validation images/30,754 boxes. This includes 10,000/2,500 CC BY 2.0 Open Images samples and UCO-LAEO stride-5 frames; test splits are excluded. The prior SCUT A-only YOLO11 run stopped after 12 epochs with best validation mAP50 0.930. YOLO26s fine-tuning was tried on CPU (640 px, batch 4) and stopped before finishing epoch 1 because the measured rate projected roughly 20 hours for 10 epochs. It produced no checkpoint or validation metrics. Current runtime uses the existing 11n-head model.

SCUT Part B's official test split is prepared locally as 500 images/9,446 boxes and remains outside v4. A one-image evaluator smoke check confirmed the Part B path/label format; its one-image metrics are not reported as a benchmark.

Video pipeline smoke check: extracted one official UCO-LAEO `Got01.mp4` clip to ignored local storage and ran 100 frames through the current 11n head detector (`imgsz=640`, confidence 0.10). The session CSV reports 0.14 minutes, mean predicted count 4.41 and maximum 5. This clip run has no aligned per-frame metric attached and is only an inference-path check, not an accuracy result.

Laptop webcam smoke check after restoring the YOLO11n-head default: OpenCV opened camera 0 at 1280×720. At confidence 0.10 and `imgsz=640`, the original-preprocessing session logged 183 frames with detections in 5 frames; a separate dim-room CLAHE session logged 492 frames with detections in 320 frames. The sessions covered different frame intervals and were not a controlled A/B comparison. A later nearly black preview had zero detections; another strongly overexposed preview logged zero detections for 106 frames. In the latest original-preprocessing run, the fullscreen window stayed `true` for all 259 frames; detections were present in 196 frames and the tracked count was 1 in 190 frames. One person was visible. No manually aligned ground-truth sequence was collected, so these are webcam-path smoke observations, not an accuracy benchmark. No webcam image/video was saved. Frame logs include `window_fullscreen` so future runs can be grouped by display mode.

No public face collection or identity training was performed. Identity comes from local enrollment only.

## Run configuration

Set `SMART_ROOM_HEAD_MODEL` to the local best checkpoint path to use the fine-tuned detector in SMART ROOM after evaluation. Keep server tokens private. Use `CAMERA_CLASSROOM_GUIDE.md` for the three-terminal local runbook.
- Live in-process API smoke check with a disposable SQLite DB: anonymous dashboard `401`, authorized teacher dashboard `200`, camera observation without Bearer token `401`, QR endpoint without staff credentials `401`. The temporary DB is under ignored `.codex-build`.
