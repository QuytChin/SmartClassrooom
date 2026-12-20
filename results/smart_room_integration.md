# SMART ROOM integration and local detector training

## Scope

Integrated the reference SMART ROOM implementation from the `demo` branch into the working code branch. The phone remains the primary attendance path. The classroom camera counts heads, observes head direction and associates a name only with a locally enrolled, approved database profile. Camera attendance is off by default.

## Local checks

- Automated suite: 52 tests passed on Python 3.12.10.
- `git diff --check`: no whitespace errors after guide cleanup.
- Database identity test uses a disposable temporary SQLite database with a synthetic 128D embedding. It checks approved-profile matching and one attendance record per session. No real student or face data was added to the application database.
- No production/local student database existed to test against. Enroll consenting participants on the phone and approve them on the dashboard to test real names.
- Phone, Camo and classroom camera end-to-end have not been exercised in this run.

## Head detector training

Source stage 1: SCUT-HEAD Part A, official author release. The archive checksum was verified. The project prepared 1,100 official training images (35,671 boxes) and 400 validation images (14,430 boxes); the 500-image official test split stays untouched until model/config selection. Fine-tuning starts from `models/11n-head.pt`, CPU only, 960px, batch 2, deterministic seed 2026, up to 80 epochs with early stopping.

Additional data: VGG Oxford Hollywood Heads, 1,122 labeled video keyframes. A deterministic movie-disjoint split gives 777 train frames/1,465 boxes, 172 validation frames/314 boxes, and 173 held-out test frames/288 boxes across 24/5/4 movie groups. SCUT A/B train and validation plus Hollywood Heads train/validation are prepared locally under ignored `.codex-build/scut_head_combined_v3`; no test split is included. The Hollywood archive's source page has no formal redistribution license, so archive, extracted frames, and derivative checkpoints remain local.

Further acquisition is in progress: the Open Images V6 `Human head` box annotation subset and per-image license metadata are being downloaded from Google's official storage endpoints. The preparation script filters to images marked CC BY 2.0 before downloading. The UCO-LAEO official University of Córdoba video and annotation archives are also downloading; they will not be used until their frame/box structure and sequence split are verified. Both datasets remain outside Git.

YOLO26s from official Ultralytics v8.4.0 assets is downloaded to `models/yolo26s.pt` (SHA-256 recorded in `docs/model_sources.md`). It is COCO-pretrained with a person class, not a head detector. It will be fine-tuned on the same combined split as a candidate and compared with the current head model using the same validation/test protocol. It will replace the application default only if the head-specific benchmark improves.

Training is running. A progress snapshot after startup showed epoch 1 at about 1.2 batches/second (550 batches/epoch), so full training may take many hours. Do not treat it as completed until the process ends and the best checkpoint is evaluated. Planned evaluation: compare baseline and fine-tuned on validation to choose confidence/size; then run each selected configuration on the official test split and report MAE, precision, recall, AP and latency. If the fine-tuned checkpoint does not improve held-out results, keep the existing detector.

No public face collection or identity training was performed. Identity comes from local enrollment only.

## Run configuration

Set `SMART_ROOM_HEAD_MODEL` to the local best checkpoint path to use the fine-tuned detector in SMART ROOM after evaluation. Keep server tokens private. Use `CAMERA_CLASSROOM_GUIDE.md` for the three-terminal local runbook.
- Live in-process API smoke check with a disposable SQLite DB: anonymous dashboard `401`, authorized teacher dashboard `200`, camera observation without Bearer token `401`, QR endpoint without staff credentials `401`. The temporary DB is under ignored `.codex-build`.
