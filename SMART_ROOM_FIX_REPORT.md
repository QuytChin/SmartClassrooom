# SMART ROOM — Báo Cáo Triển Khai Khắc Phục & Kiểm Thử (`SMART_ROOM_FIX_REPORT.md`)

- **Ngày thực hiện:** `2026-12-22` (UTC+7)
- **Nhánh & Commit gốc trước khi sửa:** `ui-camera-studio` @ `831d259` (giữ nguyên toàn bộ thay đổi local có sẵn, không reset/checkout/commit/push, không chạm dữ liệu thật trong `outputs/`).
- **`AGENTS.md`:** Đã kiểm tra, không tồn tại tại gốc repo.

---

## 1. Xác nhận trạng thái từng nhóm vấn đề trước khi sửa

| Nhóm vấn đề | Trạng thái xác minh đầu vào | Bằng chứng thực tế trước khi sửa |
|---|---|---|
| **1. Nhiều lớp – buổi học – chốt vắng/có phép – CSV** | **Xác nhận còn lỗi** | `database/attendance_db.py` mới có `students.class_name` đơn lẻ (1 SV không học được ≥2 lớp), thiếu `class_members` & `session_members`; đóng buổi chưa đối chiếu người `Vắng`/`Có phép`; CSV chỉ xuất người đã check-in. Trong khi đó `outputs/smart_room.db` trên đĩa có sẵn bảng `classes`, `enrollments` và cột `sessions` mở rộng từ nhánh cũ nhưng code chưa đọc/hợp nhất. |
| **2. Quan sát hành vi, spam sự kiện & tổng hợp CSV** | **Xác nhận còn lỗi** | `AttentionMonitor` (`vision/head_pose.py`) coi `CUI DAU` là `distracted`, bắn sự kiện sau 4s không có cooldown/hysteresis (mất pose 1 frame là reset timer), `server.py` nhận cả sự kiện `Unknown`, còn `record_inattentive()` không bao giờ được gọi khiến 2 cột hành vi trong CSV luôn bằng `0`. |
| **3. Phân giải danh tính toàn cục & tách khóa chớp mắt** | **Một phần đã sửa local, phần cốt lõi còn lỗi** | Thay đổi local trên `smart_room.py` đã bỏ nhãn `CHUA XAC MINH NGUOI THAT` trên UI, **nhưng** `vision/tracker.py` (`update_identity`) vẫn xử lý từng track độc lập (2 track có thể cùng giữ 1 `student_id`) và `vision/liveness.py` vẫn gắn cờ `NGHI ANH TINH (KHONG CHOP MAT)` sau 4s không chớp mắt. |
| **4. Bộ test tự động (baseline 131 test)** | **Xác nhận tái hiện 4 errors** | Chạy baseline đạt `127 pass / 4 errors`: `tests/test_camera_connection.py` tìm chuỗi cứng `elif action == "open_image":` đã bị gỡ; `tests/test_labels.py` (2 test) và `tests/test_pose_evaluation.py` (1 test) mở trực tiếp `outputs/smoke.avi` không có trong repo. |
| **5. Dọn repo & xóa hồ sơ đủ vòng đời** | **Xác nhận còn lỗi** | `vision/classroom_ui.py` và `tests/test_classroom_ui.py` là file untracked không được bất kỳ module runtime/eval nào gọi (đã thay bằng `vision/camera_ui.py`). Các model cũ trong `models/` được giữ vì có vai trò đối chứng (`compare_detectors.py`, `test_training_data.py`), nhưng `docs/model_sources.md` còn thiếu vài mục. `DELETE /api/students/{id}` chỉ xóa `{id}.jpg` mà bỏ sót thư mục 5 ảnh `{id}/pose_1..5.jpg` và chưa tách với thao tác "Gỡ khỏi lớp". |
| **6. Luồng check-in web 1:1 & nút duyệt thủ công** | **Xác nhận còn lỗi** | `web/checkin.html` ẩn ô MSSV ở chế độ check-in, gửi `student_id=""` (chạy 1:N nhưng ghi `mobile_1to1`) và không bao giờ hiển thị `manualBtn` sau 3 lần thất bại. |
| **7. Công cụ & protocol thực nghiệm FAR/FRR/PAD & Ablation YuNet/SFace** | **Xác nhận còn thiếu** | Đã có benchmark YOLO26n trên ảnh tĩnh công khai, nhưng chưa có CLI/protocol tách sai số sinh trắc vs PAD và chưa có CLI ablation 4 bước (`original` → `gamma` → `clahe` → `adaptive`) kèm kiểm tra chống leakage cho YuNet + SFace. |

---

## 2. Chi tiết các file đã sửa / bổ sung, nguyên nhân và hành vi mới

| File | Nguyên nhân gốc | Hành vi mới sau khi sửa |
|---|---|---|
| [database/attendance_db.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/database/attendance_db.py) | Quan hệ 1-lớp qua chuỗi `students.class_name`; thiếu snapshot danh sách buổi; thiếu `Vắng`/`Có phép`; 2 nguồn cộng hành vi rời rạc. | Chuẩn hóa `classes`, `class_members` (nhiều-nhiều, dùng chung `students` + `face_embeddings`), `session_members` (snapshot thành viên tại buổi học để đổi lớp hôm nay không làm sai lịch sử buổi cũ). Hỗ trợ `Chua diem danh` (đang mở), `Vang` (khi đóng, không tạo `checked_in_at` giả), `Co phep` kèm lý do. Chọn `behavior_events` làm **nguồn tổng hợp duy nhất** (idempotent theo `event_id`, cập nhật thời lượng chốt khi kết thúc episode) cho cả Dashboard và CSV. |
| [server.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/server.py) | Phân quyền lớp dựa trên chuỗi đơn; xóa sinh viên sót thư mục ảnh tư thế và chưa kiểm tra path traversal/lịch sử; ghi `mobile_1to1` cho cả lượt 1:N; lưu cả sự kiện `Unknown`. | Thêm API đa lớp & buổi (`/api/classes`, `/api/classes/{id}/members`, `DELETE /api/classes/{id}/members/{sid}`, `/api/sessions`, `/api/session/select`, `/api/session/{id}/excuse`). Tách rõ `mobile_1to1` vs `mobile_1toN`. Bỏ qua sự kiện camera không có `student_id` xác nhận. Kiểm tra `relative_to(FACES_PREVIEW_DIR.resolve())` chống path traversal, cảnh báo `409` khi xóa toàn hệ thống hồ sơ có lịch sử/đa lớp (`force=false`), xóa sạch cả `{id}.jpg` và `{id}/`, trả `500 FILE_CLEANUP_FAILED` (`retryable=true`) nếu lỗi I/O để không báo thành công giả. |
| [web/dashboard.html](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/web/dashboard.html) | Chưa có UI chọn lớp/phòng/buổi, chưa chấm phép, chưa thêm/gỡ sinh viên đa lớp, spam log hành vi thô và reload ảnh đại diện mỗi 3 giây. | Bổ sung khung mở buổi theo lớp/phòng/mốc đi muộn, bộ chọn xem lại buổi cũ, cảnh báo buổi mở từ ngày cũ, bảng điểm danh đầy đủ thành viên kèm nút **Chấm Có phép / Hủy phép**, thêm SV từ lớp khác / **Gỡ khỏi lớp** tách riêng với **Xóa hẳn**, bảng **Tổng hợp quan sát hành vi theo sinh viên** + nhật ký episode thu gọn, bỏ `?t=Date.now()` gây nháy ảnh. |
| [web/checkin.html](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/web/checkin.html) | Ẩn ô MSSV khi check-in, bỏ qua `/api/checkin/preflight` và không bật `manualBtn` sau 3 lần lỗi. | Hiện ô nhập MSSV cho xác minh 1:1 (`preflight` kiểm tra đúng lớp/trạng thái trước khi thu 12 frame); tự bật nút **Gửi yêu cầu giảng viên xác nhận thủ công** khi thất bại đủ `MAX_RETRIES = 3`. |
| [vision/tracker.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/vision/tracker.py) | `update_identity()` chạy riêng từng track, cho phép 2 track cùng giữ 1 tên. | Tích lũy bằng chứng (số lần khớp, độ mới, độ nét, similarity, lịch sử track) và thêm `arbitrate_track_identities()`: đảm bảo mỗi `student_id` chỉ thuộc tối đa 1 track tại một thời điểm; nếu 2 track tranh chấp ngang nhau thì chuyển cả hai sang `conflicted` và dừng gắn hành vi theo tên; tự thu hồi tên khi hồ sơ bị gỡ khỏi gallery hoặc track hết hạn. |
| [vision/head_pose.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/vision/head_pose.py) | `CUI DAU` bị gán `distracted`; mất pose 1 frame làm reset toàn bộ timer; thiếu cooldown và không chốt tổng thời lượng episode. | Tách `CUI DAU` (có thể ghi bài) và chớp mắt ngắn (`< 1.2s`) khỏi cảnh báo; chỉ gom `QUAY NGANG` / `NHAM MAT KEO DAI` thành episode có grace khi mất pose ngắn (`1.2s`, **không** cộng thời gian `unknown` vào thời lượng), hysteresis hồi phục (`0.8s`), cooldown (`12.0s`) và `flush_open_episodes()` chốt tổng thời lượng thực trên cùng `event_id`. |
| [vision/liveness.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/vision/liveness.py) | Gắn nhãn giả mạo `NGHI ANH TINH (KHONG CHOP MAT)` chỉ vì 4s không chớp mắt trên camera xa. | Bỏ kết luận ảnh giả từ việc thiếu chớp mắt trên camera tổng thể; chỉ giữ tín hiệu heuristic viền khung màn hình lặp lại bền vững (`bezel_hits >= 4`) để tạm dừng gắn hành vi theo tên. |
| [vision/camera_connection.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/vision/camera_connection.py) & [smart_room.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/smart_room.py) | Thứ tự xử lý tính hành vi trước khi phân giải trùng tên; còn dead code `enroll_state`/`draw_buttons`; thiếu hàm chính sách reconnect khi đang xem ảnh quét tĩnh. | Chuẩn hóa thứ tự `nhận diện -> arbitrate_track_identities -> attention_monitor -> render/sync`; chốt episode khi đổi buổi/đổi cam/thoát app; fallback tìm webcam khi Camo chưa mở; thêm `should_attempt_reconnect()` và dọn dead code; xóa 2 file không dùng `vision/classroom_ui.py` & `tests/test_classroom_ui.py`. |
| [evaluation/evaluate_identity_pad.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/evaluation/evaluate_identity_pad.py), [evaluation/ablate_face_preprocessing.py](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/evaluation/ablate_face_preprocessing.py), [docs/face_pad_ablation_protocol.md](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/docs/face_pad_ablation_protocol.md), [docs/model_sources.md](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/docs/model_sources.md) | Thiếu công cụ đo tách biệt Bio vs PAD, thiếu CLI ablation YuNet+SFace chống leakage, thiếu vai trò một số model trong manifest. | Bổ sung 2 CLI đánh giá (xuất `CHƯA ĐO` khi chưa có mẫu thật, tự động chặn leakage trùng `session_group`), tài liệu protocol chi tiết và cập nhật manifest model đầy đủ. |

---

## 3. Cơ chế Migration, Tương thích ngược và Cách khôi phục

### 3.1. Cơ chế Migration Idempotent (`AttendanceDB._migrate_schema`)
- **Tương thích với cả 3 dạng DB:** (a) DB tạo mới từ đầu, (b) DB nhánh cũ chỉ có `students.class_name` và bảng `sessions` 6 cột, (c) `outputs/smart_room.db` / `outputs/smart_branch.db` đã có sẵn bảng `classes`, `enrollments` và các cột mở rộng trên `sessions`.
- **Các bước chuyển đổi an toàn (chạy lại N lần không đổi kết quả):**
  1. Bổ sung cột còn thiếu (`source`, `note`, `event_id`, `profile_status`, `class_id`, `room`, `session_date`, `scheduled_start`, `scheduled_end`, `late_after_min`, `status`).
  2. Nếu có bảng `enrollments` cũ: chèn toàn bộ lớp sang `classes` và thành viên hợp lệ sang `class_members` (`INSERT OR IGNORE`), sau đó `DROP TABLE enrollments` để không tồn tại hai bảng thành viên trùng nhau.
  3. Ánh xạ mọi `students.class_name` khác rỗng sang `classes` và `class_members`.
  4. Đồng bộ `sessions.class_id`, `session_date`, `scheduled_start`, `late_after_min` và sửa `sessions.status = 'closed'` cho các buổi đã có `ended_at`.
  5. **Giới hạn dữ liệu lịch sử & chống bịa lịch sử:** Với các buổi đã đóng trong quá khứ (`ended_at IS NOT NULL`), chỉ backfill vào `session_members` những bản ghi điểm danh thực tế của buổi đó và những thành viên có `enrolled_at <= ended_at` (không áp đặt sinh viên mới đăng ký hôm nay thành "Vắng" ở các buổi đã đóng từ nhiều ngày trước).

### 3.2. Đã kiểm chứng trên bản sao & Cách sao lưu / khôi phục
- Trong quá trình triển khai, **không mở hay ghi vào `outputs/smart_room.db` và `outputs/smart_branch.db`**. Toàn bộ kiểm thử migration 2 lần liên tiếp được chạy trên bản sao độc lập trong thư mục tạm và xác nhận `PRAGMA foreign_key_check` rỗng, bảo toàn 100% sinh viên, 9 embeddings, điểm danh và sự kiện.
- **Cách sao lưu trước khi chạy thật lần đầu & cách khôi phục:**
  ```powershell
  # Sao lưu trước khi mở hệ thống:
  Copy-Item outputs\smart_room.db outputs\smart_room.pre_multiclass.bak.db

  # Khôi phục nếu cần quay lại bản cũ:
  # (Đóng server.py và smart_room.py trước)
  Remove-Item outputs\smart_room.db-wal, outputs\smart_room.db-shm -ErrorAction SilentlyContinue
  Copy-Item outputs\smart_room.pre_multiclass.bak.db outputs\smart_room.db -Force
  ```

---

## 4. Kết quả Kiểm thử Tự động & Giới hạn

- **Lệnh chạy (cô lập hoàn toàn DB thật):**
  ```powershell
  $env:SMART_ROOM_DB_PATH = "$env:TEMP\smart_room_unit_test.db"
  .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
  ```
- **Kết quả thực tế:**
  - Tổng số test: **140 tests**
  - Đạt (PASS): **140**
  - Lỗi / Thất bại (FAIL / ERROR): **0**
  - Bỏ qua (SKIP): **0**
- **Các nhóm test mới đã bổ sung:**
  - `tests/test_multiclass_sessions_and_deletion.py`: 1 sinh viên thuộc 2 lớp điểm danh độc lập; mở/đóng buổi idempotent, chốt `Vắng` không tạo `checked_in_at` giả, sửa `Có phép` kèm lý do, cô lập lịch sử buổi đóng khi đổi danh sách lớp, xuất CSV đủ thành viên; restart giữ nguyên `scheduled_start` & `late_after_min`; migration chạy 2 lần trên DB cũ có `enrollments`; gỡ khỏi lớp vs xóa toàn hệ thống (chặn path traversal `../`, chặn xóa `409` khi có lịch sử, báo `500` retryable khi xóa file lỗi và dọn sạch ở lần gọi lại).
  - `tests/test_identity_arbitration_and_episodes.py`: 2 track tranh cùng 1 `student_id` (track tích lũy mạnh thắng track yếu; 2 track ngang nhau khi giao cắt cùng vào `conflicted` và dừng ghi hành vi); track hết hạn và hồ sơ bị thu hồi giải phóng tên; không chớp mắt không bị gắn cờ giả mạo; `CUI DAU` và chớp mắt thường không báo lỗi; episode hành vi bỏ qua khoảng `unknown`, chốt tổng thời lượng thực trên cùng `event_id` idempotent khi retry, có cooldown chống spam; kiểm tra công cụ PAD & chống leakage ablation.
- **Giới hạn của kiểm thử tự động:** Các test chạy trên SQLite tạm, khung hình/embedding tổng hợp và kiểm tra hợp đồng API/UI; **không thay thế** cho phép đo quang học trên camera thật, điện thoại thật và người thật trong phòng học.

---

## 5. Checklist Kiểm thử Thủ công trên Điện thoại thật + Camo

1. [ ] **Sao lưu DB & Khởi động:** Sao lưu `outputs/smart_room.db`, mở Camo Studio ghép điện thoại làm camera lớp, bật `.\cloudflared.exe tunnel --url http://127.0.0.1:8080`, chạy `.\run_smart_room.ps1 -Port 8080 -CameraIndex 1 -OpenDashboard`.
2. [ ] **Cấu hình buổi học mới:** Đăng nhập `teacher` / `admin123`, dán link HTTPS Cloudflare vào mục QR, đóng buổi cũ từ ngày trước (nếu có banner cảnh báo cam), mở buổi mới cho `XLAS_2026` (ghi rõ phòng & mốc đi muộn).
3. [ ] **Đăng ký & Đa lớp:** Quét QR trên điện thoại sinh viên → đăng ký 5 tư thế → duyệt trên Dashboard → mở thêm lớp thứ 2 (`AI_2026`), dùng mục **+ Thêm vào lớp hiện tại** kiểm tra sinh viên dùng chung được hồ sơ ở cả 2 lớp mà không phải chụp lại mặt.
4. [ ] **Check-in 1:1 & Fallback thủ công:** Nhập MSSV trên điện thoại, chớp mắt 1 lần để check-in thành công; thử với 1 tài khoản khác cố tình che mặt 3 lần để kiểm tra nút **Gửi yêu cầu giảng viên xác nhận thủ công** hiện ra và duyệt được trên Dashboard.
5. [ ] **Camera tổng thể & Giao cắt 2 người:** Cho 2 sinh viên đã đăng ký ngồi trong khung Camo, thử cúi đầu ghi bài (nhãn `CUI DAU`, không báo lỗi), thử đi ngang giao cắt nhau (kiểm tra một tên không bao giờ hiện đồng thời trên 2 người).
6. [ ] **Thử giả mạo thực tế:** Giơ ảnh trên màn hình điện thoại và video quay sẵn trước web check-in và trước camera lớp; ghi nhận kết quả thật vào `outputs/eval_pad_trials.csv` (cả trường hợp chặn được lẫn trường hợp lọt nếu có).
7. [ ] **Đóng buổi & Xuất CSV:** Bấm **Đóng buổi & Chốt vắng**, thử chấm **Có phép** cho 1 sinh viên vắng, bấm **Xuất CSV đầy đủ** và mở bằng Excel kiểm tra đủ cả người có mặt, đi muộn, vắng, có phép và thời lượng hành vi.

---

## 6. Những phần còn thiếu dữ liệu / thiết bị thực tế (Chưa công bố số liệu)

- **Số liệu FAR / FRR sinh trắc và APCER / BPCER chống giả mạo trên người thật & vật thể tấn công thật:** Đã có công cụ `evaluation/evaluate_identity_pad.py` và protocol tại [docs/face_pad_ablation_protocol.md](file:///d:/tool/THIRD%20YEAR/XLAS/SmartClassrooom/docs/face_pad_ablation_protocol.md), trạng thái hiện tại: **`CHƯA ĐO`**. Hệ thống kiểm tra chớp mắt EAR + viền màn hình Canny/Hough chỉ là heuristic, chưa phải mô hình PAD chống video replay hoàn chỉnh.
- **Bảng số liệu Ablation tiền xử lý YuNet + SFace trên tập ảnh lớp học thật thiếu sáng/ngược sáng:** Đã có CLI `evaluation/ablate_face_preprocessing.py` kèm bộ chặn leakage `session_group`, trạng thái hiện tại: **`CHƯA ĐO`** (cần chụp tập gallery và tập probe ở 2 phiên độc lập từ các thành viên đồng ý tham gia).
- **Độ chính xác đếm Head/Person & Tracking trên video lớp học mục tiêu có gán nhãn độc lập:** Các báo cáo hiện có trong `results/` là trên tập ảnh tĩnh công khai (Open Images V6, SCUT-HEAD Part A), chưa phải accuracy vận hành tại phòng học thật.
