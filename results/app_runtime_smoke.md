# SMART ROOM and detector app runtime smoke

Updated 2026-12-21. These checks use an isolated SQLite database and do not establish classroom accuracy.

## Backend and session flow

Started `server.py` on loopback port 18080 with a temporary database in ignored `.codex-build/app_runtime_smoke/` and test-only credentials.

- `/api/health` and `/checkin`: HTTP 200.
- Dashboard and QR without staff authentication: HTTP 401; authenticated dashboard: HTTP 200.
- Camera state with Bearer token: HTTP 200; missing/incorrect token rejection is covered by the authentication contract tests.
- Camera observation for the active session: HTTP 200.
- After opening a new session, stale observation and stale event: HTTP 409; current-session observation: HTTP 200.
- A follow-up runtime check confirmed dashboard telemetry resets to camera offline, Head 0, Person 0, and empty model name while the new session waits for a fresh camera update.
- Posting the same behavior event twice with one `event_id` returned HTTP 200 both times and produced one dashboard row, confirming server/SQLite idempotency across an ambiguous retry.
- With temporary CLASS_A/CLASS_B student records, the CLASS_A dashboard showed only A001, preflight rejected B001 with `WRONG_CLASS`, and opening CLASS_B switched the dashboard roster to B001. CLASS_A camera attendance did not expose a legacy CLASS_B attendance record.

## Local webcam detector smoke

Ran the documented detector entrypoint for 30 source frames with YOLO26n Head+Person at confidence 0.05 and `imgsz=640`; input camera 0 was 1280×720 and the driver reported 30 FPS.

| Measurement | Observed |
|---|---:|
| Frames processed | 30 |
| Mean raw Head detections | 1.0/frame |
| Mean raw Person detections | 1.0/frame |
| Frames with a confirmed Head track | 27/30 |
| Frames with a confirmed Person track | 27/30 |
| Mean inference time | 36.2 ms/frame |
| Mean processing rate | 9.7 FPS |

The short smoke run wrote only aggregate session/frame CSV under ignored `.codex-build`; it did not save video or image frames. The scene was one person close to a laptop webcam, there was no manual ground truth, and the measurements do not prove classroom detection or count accuracy.

## Automated checks

At the time of the original smoke run, `.venv/Scripts/python.exe -B -m unittest discover -s tests -q` passed 96 tests. This was superseded by the 120-test follow-up below.

The full runtime requirements now declare `opencv-contrib-python` (FaceRecognizerSF), MediaPipe (server pose/liveness), and the app/API dependencies together. `pip install --dry-run --no-index -r requirements_demo.txt` resolved against the current environment and `pip check` reported no broken requirements. A brand-new environment was not installed in this run.

Camera events and check-ins are written to a local SQLite outbox before delivery and retry with capped exponential backoff. Event retries retain the same `event_id`; check-ins use `(session_id, student_id)` as their key. A new camera client reloads pending items after restart. Each kind is limited to 64 pending items; overflow and local outbox write errors are surfaced. Unit tests cover recovery through client reinitialization, but not abrupt power loss or storage-device failure.

## Still unverified

- A complete real mobile check-in/teacher approval flow.
- Recognition and liveness performance on consenting real users, including false accepts/rejects.
- Head/Person count accuracy on a permitted, independently labeled classroom video.

## Follow-up verification (2026-12-21)

- Re-ran the full suite after adding sustained-frame-loss detection and reconnect/rescan behavior for the Camo virtual webcam: `.venv\Scripts\python.exe -B -m pytest -q` passed 120 tests (167 subtests); `.codex-build\clean_app_env\Scripts\python.exe -B -m unittest discover -s tests -q` passed 120 tests.
- `git diff --check` passed. The browser check-in network-loss case was exercised with stubbed media and a simulated failed/recovered health request; it does not verify real mobile check-in.
- Camo Studio 2.10.2 showed the connected iPhone preview. OpenCV DirectShow opened camera index 1 at 1280×720. SMART ROOM started with `SMART_ROOM_CAMERA_INDEX=1` against an isolated SQLite backend on port 18081; at the verification snapshot after repeated checks, the backend had received 171 successful `/api/camera/observation` requests. No image or video was written. This confirms the phone-to-PC camera transport and app plumbing, not classroom accuracy or identity/check-in correctness.
- The Camo runtime smoke and its temporary backend were started in this session and left running for the user. Dataset/model artifacts and the temporary database are under ignored `.codex-build/` paths.
