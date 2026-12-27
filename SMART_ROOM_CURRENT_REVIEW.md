# SMART ROOM — Báo Cáo Audit Hiện Trạng (Nhánh `smart`)

## 1. Kết luận hiện trạng

- **Mức độ sẵn sàng tổng thể:** Hệ thống đã có khung kiến trúc đầy đủ (FastAPI backend + SQLite WAL + Dashboard giảng viên + Web check-in/đăng ký + Camera lớp YOLO26n/YuNet/SFace/MediaPipe + outbox đồng bộ), nhưng **chưa sẵn sàng bảo vệ hoặc vận hành thực tế nhiều lớp/nhiều buổi** vì còn các lỗi cốt lõi đã xác nhận trực tiếp trên mã nguồn và kết quả chạy test.
- **Hệ thống thực sự làm được ở thời điểm audit:**
  - Khởi động đồng bộ server + dashboard + camera qua `START_SMART_ROOM.cmd` → `run_smart_room.ps1`, có xác thực HTTP Basic cho giảng viên (`teacher` + random token) và Bearer token cho tiến trình camera.
  - Quản lý hồ sơ khuôn mặt (đăng ký 5 tư thế có hướng dẫn, chống trùng MSSV/họ tên/vector khuôn mặt, giảng viên duyệt `pending` → `active`, sửa MSSV/tên, xóa) và check-in web có kiểm tra chớp mắt (EAR trajectory) + phát hiện viền màn hình (Canny + Contour/Hough) + chống trùng `(session_id, student_id)`.
  - Camera lớp (`smart_room.py`) chạy YOLO26n hai lớp `head`/`person` (`models/yolo26n-head-person.pt`), ghép khuôn mặt YuNet + SFace 128D, ước lượng hướng đầu MediaPipe + `solvePnP`, có cơ chế tự kết nối lại Camo/webcam và outbox SQLite chống mất sự kiện khi mất mạng tạm thời.
  - Có bộ đánh giá thực nghiệm trên ảnh tĩnh công khai (Open Images V6, SCUT-HEAD Part A) được ghi nhận trung thực trong `results/`, không thổi phồng thành độ chính xác lớp học thật.
- **Những điểm nghẽn lớn nhất chặn demo/bảo vệ:**
  1. **Camera tổng thể vẫn khóa tên bằng bắt buộc chớp mắt (`CHUA XAC MINH NGUOI THAT`)** và không xử lý xung đột một tên gán đồng thời cho nhiều track.
  2. **Luồng check-in web bị đứt gãy với yêu cầu thủ công & nhãn 1:1:** `web/checkin.html` ẩn ô MSSV ở chế độ check-in, gửi `student_id: ""` (thực tế chạy 1:N nhưng DB/UI vẫn ghi `mobile_1to1` / `1:1`), và nút **Yêu cầu giảng viên duyệt thủ công** không bao giờ được bật lên sau 3 lần thất bại.
  3. **Chưa có mô hình dữ liệu nhiều lớp – lịch học – buổi học:** `students` chỉ có 1 cột `class_name` đơn (1 sinh viên không thể học nhiều lớp), `sessions` không có ngày/khung giờ/phòng/trạng thái vắng, còn `outputs/smart_room.db` trên đĩa đang chứa schema cũ lệch với code nhánh `smart` và còn phiên `#3` mở từ `2026-12-19`.
  4. **Bộ test tự động đang lỗi 4/126 test** (1 lỗi do code `smart_room.py` xóa action `open_image` nhưng test chưa cập nhật; 3 lỗi do test hard-code `outputs/smoke.avi` không tồn tại trên đĩa).

---

## 2. Phiên bản và phạm vi audit

- **Ngày audit:** `2026-12-21` (giờ Việt Nam, UTC+7).
- **Nhánh Git:** `smart` (theo dõi `origin/smart`).
- **Commit HEAD:** `f3e5bb3` — `Improve student enrollment checks and dashboard` (`2026-12-21 22:17:04 +07:00`).
- **5 commit gần nhất trên nhánh `smart`:**
  - `f3e5bb3` — Improve student enrollment checks and dashboard
  - `bb07910` — Redesign classroom dashboard and camera overlays
  - `a3b7653` — Improve mobile face check-in and QR flow
  - `a18a2b3` — Improve SMART ROOM camera startup, session sync and guided kiosk verification
  - `7f6be3a` — Document balanced person channel transfer benchmark
- **Working tree trước audit:** Sạch (`git status --short` trống), không có thay đổi local chưa commit.
- **`AGENTS.md`:** Không tồn tại ở gốc repo.
- **Môi trường Python đã kiểm tra (`.venv`):** Python `3.12.10`, `opencv-contrib-python 5.1.0.95`, `ultralytics 8.4.247`, `fastapi 0.168.3`, `uvicorn 0.58.0`, `mediapipe 1.5.0`, `qrcode 8.3.1`, `psutil 7.2.2`.
- **Trạng thái database trên đĩa (kiểm tra chế độ chỉ đọc `mode=ro`, không ghi/migrate):**
  - `outputs/smart_room.db` (73.728 bytes, WAL đang mở): có `classes` (1 dòng), `enrollments` (2 dòng), `sessions` (3 dòng, có các cột mở rộng `class_id, room, session_date, scheduled_start, scheduled_end, late_after_min, status`), **chưa có** bảng `camera_outbox` và **chưa có** cột `behavior_events.event_id`. Phiên `#3` (`XLAS_2026`, `2026-12-19 16:08:37`) đang ở trạng thái `ended_at = NULL`.
  - `outputs/smart_branch.db` (90.112 bytes): bản sao đã chạy migration của nhánh `smart` (có thêm `camera_outbox` và `behavior_events.event_id`), vẫn chứa 2 sinh viên (`24110050 - Quân`, `24110165 - Lâm Huy Bách`), 9 embeddings, 3 sessions, 2 attendance_records, 6 behavior_events.
- **Launcher thực tế đang chạy gì:**
  - `START_SMART_ROOM.cmd` gọi `run_smart_room.ps1 -Port 8080 -CameraIndex 1 -OpenDashboard`.
  - `run_smart_room.ps1` sinh ngẫu nhiên `SMART_ROOM_ADMIN_TOKEN` và `SMART_ROOM_CAMERA_TOKEN`, chạy ngầm `server.py` (dùng `DB_PATH` mặc định là `outputs/smart_room.db` nếu không set `SMART_ROOM_DB_PATH`), mở `http://127.0.0.1:8080/dashboard`, rồi chạy `smart_room.py` với `SMART_ROOM_CAMERA_INDEX=1` và model mặc định `models/yolo26n-head-person.pt`. Khi tắt cửa sổ `smart_room.py`, launcher tự tắt `server.py`.
- **Phạm vi tuân thủ:** Chỉ đọc mã nguồn, đọc DB ở chế độ `mode=ro`, chạy bộ test với `SMART_ROOM_DB_PATH` trỏ ra thư mục tạm ngoài workspace. Không sửa mã nguồn, cấu hình, dependency, DB thật hay báo cáo cũ; không tải dataset/model, không train, không commit/push.

---

## 3. Kiến trúc và sơ đồ luồng thực tế

### 3.1. Vai trò từng entrypoint

| Entrypoint | Vai trò thực tế | Người dùng nên chạy? | Ghi chú / Rủi ro |
|---|---|---|---|
| `START_SMART_ROOM.cmd` / `run_smart_room.ps1` | Launcher trọn gói: khởi động `server.py`, mở dashboard, chạy `smart_room.py` | **Có (khuyến nghị cho demo)** | Hard-code `-CameraIndex 1` trong `.cmd`; nếu máy chỉ có webcam 0, camera khởi động vào chế độ ảnh tĩnh và phải chờ rescan 10s. |
| `server.py` | Backend FastAPI + phục vụ `web/dashboard.html`, `web/checkin.html` + chủ sở hữu ghi SQLite | **Có (khi chạy tách terminal)** | Khởi tạo `AttendanceDB()` ngay ở mức module (side-effect tạo/migrate DB khi import). Bind `127.0.0.1:8080` (cần tunnel HTTPS cho điện thoại). |
| `smart_room.py` | Ứng dụng camera toàn lớp OpenCV (YOLO26n + YuNet/SFace + MediaPipe + đồng bộ server) | **Có (chạy sau `server.py`)** | Đọc gallery trực tiếp từ SQLite cục bộ (`db.load_gallery`) nhưng đẩy telemetry/event/check-in qua HTTP tới `server.py` kèm SQLite `camera_outbox`. |
| `demo_lop_hoc.py` | Công cụ CLI độc lập để benchmark/đếm Head & Person trên webcam/video và xuất log CSV | Chỉ dùng cho thực nghiệm / benchmark | Không kết nối `server.py`, không nhận diện danh tính, không điểm danh. |
| `orientation.py` | Công cụ hiệu chuẩn góc nhìn hướng bảng từ 2 clip video (`board.json`) | Chỉ dùng cùng `demo_lop_hoc.py --board-profile` | Không được `smart_room.py` hay `server.py` gọi; dùng ma trận `facial_transformation_matrixes` khác với `solvePnP` trong `vision/head_pose.py`. |

### 3.2. Sơ đồ luồng thực tế trong mã nguồn hiện tại

```mermaid
flowchart LR
    subgraph Mobile["Điện thoại / Kiosk (web/checkin.html)"]
        M1["Tab Đăng ký<br/>Nhập MSSV + Họ tên<br/>5 tư thế YuNet (POST /api/enroll)"]
        M2["Tab Check-in<br/>ẨN ô MSSV, gửi student_id=''<br/>12 frame / 3s (POST /api/checkin/verify)"]
    end

    subgraph Server["Backend (server.py - FastAPI 127.0.0.1:8080)"]
        S1["Auth: Basic (teacher) / Bearer (camera) / HMAC QR 5 phút"]
        S2["Vision Lock: CIELAB + YuNet + SFace + MediaPipe EAR + Canny/Hough"]
        S3["Active Session (in-memory + SQLite)"]
    end

    subgraph DB["SQLite WAL (outputs/smart_room.db)"]
        D1["students / face_embeddings"]
        D2["sessions / attendance_records / manual_requests / behavior_events"]
        D3["camera_outbox (camera ghi trực tiếp)"]
    end

    subgraph Cam["Camera lớp (smart_room.py)"]
        C1["Camo/Webcam -> Resize <= 960px"]
        C2["YOLO26n Head+Person (0.4s/lần) + YuNet + SFace"]
        C3["PersonTracker + AttentionMonitor + ClassroomLivenessTracker"]
        C4["ClassroomSync (background thread + SQLite outbox)"]
    end

    subgraph Dash["Dashboard GV (web/dashboard.html)"]
        G1["Duyệt / Sửa / Xóa hồ sơ"]
        G2["Mở/Đóng buổi, QR, Duyệt thủ công, Xuất CSV/JSON"]
    end

    M1 -->|"pending"| S2 --> D1
    G1 -->|"active"| S1 --> D1
    M2 -->|"1:N thực tế (nhưng lưu source=mobile_1to1)"| S2 --> D2
    C1 --> C2 --> C3 --> C4
    C4 -->|"GET /api/camera/state<br/>POST observation/event/checkin"| S1 --> D2
    C4 <-->|"read/write outbox"| D3
    C2 <-->|"read gallery mỗi 5s"| D1
    G2 <-->|"poll 3s /api/dashboard"| S1 --> D2
```

### 3.3. Nguồn dữ liệu chính thức, đồng bộ và phần code thừa/lệch mô tả

- **Nguồn ghi (Single-writer bị vi phạm nhẹ):** `server.py` là nơi ghi chính cho `students`, `face_embeddings`, `sessions`, `attendance_records`, `behavior_events`, `manual_requests`. Tuy nhiên, `smart_room.py` vẫn mở `AttendanceDB()` trực tiếp để đọc `gallery` và **ghi/xóa bảng `camera_outbox`** (chạy SQLite WAL + `busy_timeout=5000`).
- **Đồng bộ gallery & `session_id`:**
  - `smart_room.py` poll `/api/camera/state` mỗi 2 giây qua `ClassroomSync`, phát hiện đổi `session_id` để reset tracker và reload gallery theo `class_name`.
  - Mỗi 5 giây, `smart_room.py` gọi `db.get_gallery_signature(session_class_name)` (SHA-256 trên danh sách `student_id:embedding_count` đang `active`) để tự nạp lại hồ sơ mới duyệt từ Dashboard.
- **Khác biệt giữa mô tả / code thừa và thực tế chạy:**
  - `smart_room.py` docstring (dòng 9, 12) vẫn ghi phím `E` (Đăng ký) và `I` (Nạp ảnh), hàm `prompt_enroll_student()`, `choose_image_file()` và khối `enroll_state` (dòng 752–795) vẫn còn trong file, nhưng phím `E`/`I` và nút `open_image` đã bị xóa khỏi vòng lặp sự kiện — trở thành **dead code** và làm hỏng `tests/test_camera_connection.py`.
  - `vision/liveness.py:30` có hàm `check_eye_sequence()` nhưng `server.py` không hề gọi (chỉ gọi `verify_true_blink_sequence()`).
  - `database/attendance_db.py:561` có hàm `record_inattentive()` cập nhật `inattentive_events` và `inattentive_seconds`, nhưng **không có bất kỳ chỗ nào trong `server.py` hay `smart_room.py` gọi hàm này** → hai cột báo cáo mất tập trung trong file CSV xuất ra luôn bằng `0`.
  - `server.py:617` có endpoint `/api/checkin/preflight` nhưng `web/checkin.html` không gọi nữa vì đã chuyển sang check-in không nhập MSSV.
  - Thư mục `models/` còn nhiều model cũ/không dùng trong runtime `SMART ROOM`: `v8s-head.pt`, `yolo26s.pt`, `efficientdet_lite0.tflite`, `efficientdet_lite2.tflite`, `haarcascade_*.xml`, và file `yolo11n.pt` ở gốc repo.

---

## 4. Bảng tiến độ

### 4.1. Cách tính phần trăm tiến độ (công bố minh bạch)

Tách rõ hai chỉ số theo 10 nhóm chức năng cốt lõi (tổng trọng số = `100%`):
- **Mức triển khai mã nguồn (Implementation):** đánh giá dựa trên code thực sự được nối luồng (không tính dead code hay UI chưa nối).
- **Mức đã kiểm chứng (Verified):** chỉ tính điểm cho phần đã có bằng chứng kiểm thử chạy thật (unit/integration/smoke); phần chưa test trên thiết bị thật hoặc chưa có ground truth lớp học không được tính là đã kiểm chứng.

| # | Chức năng (Trọng số) | Mục tiêu | Hiện trạng | Bằng chứng | Thiếu / lỗi | Ưu tiên | Điều kiện nghiệm thu |
|---|---|---|---|---|---|---|---|
| 1 | **Khởi động, cấu hình & bảo mật API (8%)** | Chạy 1 lệnh ổn định, tách quyền GV/camera/SV, QR gắn đúng buổi | Triển khai: **85%**<br/>Kiểm chứng: **65%** | Tĩnh: `run_smart_room.ps1`, `server.py:165-183`; Test pass: `test_server_auth.py` | `START_SMART_ROOM.cmd` hard-code `-CameraIndex 1`; `ADMIN_TOKEN` đổi mỗi lần chạy nhưng không có UI đổi mật khẩu; chưa có phân quyền nhiều giảng viên | P1 | Chạy được trên cả laptop 1 cam (index 0) và Camo (index 1); auth 401/200 test HTTP thật |
| 2 | **Quản lý lớp, thành viên, lịch & buổi học (12%)** | Nhiều lớp, 1 SV nhiều lớp, lịch học theo ngày/giờ, phân biệt chưa điểm danh vs vắng | Triển khai: **35%**<br/>Kiểm chứng: **25%** | Tĩnh: `database/attendance_db.py:45-83`, đọc DB `outputs/smart_room.db` | Thiếu bảng `classes`, `class_members`, `schedules`; 1 SV chỉ có 1 `class_name`; không có trạng thái `Vắng`/`Có phép`; CSV bỏ qua SV vắng; DB thật lệch schema với code | P0 | 1 SV thuộc ≥2 lớp; mở buổi theo lịch/phòng; đóng buổi tự chốt vắng; CSV đủ cả sĩ số lớp |
| 3 | **Đăng ký khuôn mặt & duyệt hồ sơ (12%)** | Đăng ký 5 góc có hướng dẫn, chống trùng, GV duyệt/sửa/xóa, đồng bộ camera | Triển khai: **85%**<br/>Kiểm chứng: **55%** | Tĩnh: `server.py:669-773`, `vision/enrollment.py`, `web/dashboard.html`; Test pass: `test_guided_enrollment.py`, `test_attendance_db.py` | `DELETE /api/students/{id}` không xóa thư mục `outputs/faces/{id}/` (5 ảnh `pose_*.jpg` tồn dư); dashboard reload lại ảnh đại diện mỗi 3s (`?t=Date.now()`); chưa test end-to-end trên điện thoại thật | P1 | Xóa SV sạch cả DB và thư mục ảnh; đăng ký + duyệt + nhận diện trên cam thật thành công |
| 4 | **Check-in web & yêu cầu duyệt thủ công (12%)** | Xác minh 1:1 nhất quán + chống giả mạo + fallback gửi duyệt thủ công khi fail 3 lần | Triển khai: **65%**<br/>Kiểm chứng: **40%** | Tĩnh: `web/checkin.html:426-530`, `server.py:776-950`; Test pass: `test_blink_sequence.py`, `test_class_membership_api.py` | Ô MSSV bị ẩn khi check-in (gửi `student_id=""` → chạy 1:N nhưng DB/UI vẫn ghi `mobile_1to1`); nút duyệt thủ công `manualBtn` **không bao giờ hiện**; `check_eye_sequence()` bị bỏ quên | P0 | Chọn rõ 1:1 (có MSSV) hoặc sửa nhãn 1:N; fail 3 lần hiện form gửi duyệt thủ công hoạt động end-to-end |
| 5 | **Camera tổng thể: nguồn, detector & đếm Head/Person (12%)** | Nhận Camo/webcam, tự reconnect, đếm Head/Person độc lập, không đếm nhầm | Triển khai: **85%**<br/>Kiểm chứng: **55%** | Tĩnh: `smart_room.py:114-149, 250-325`; Smoke: `results/app_runtime_smoke.md` (Camo 171 obs) | Target 80% trên holdout công khai chưa đạt (Head R=68,4%, Person P/R <70%); `test_camera_connection.py` lỗi vì xóa `open_image`; chưa có ground truth video lớp thật | P1 | Pass 100% test camera; đo đạc thật trên video lớp 4–5 người có nhãn độc lập |
| 6 | **Camera tổng thể: theo dõi danh tính & tách liveness (14%)** | Xác nhận tên bằng nhiều frame ổn định, giữ tên khi cúi/quay đầu, không kẹt `CHUA XAC MINH NGUOI THAT`, chống 1 tên trên 2 track | Triển khai: **45%**<br/>Kiểm chứng: **30%** | Tĩnh: `smart_room.py:808-896`, `vision/liveness.py:210-283`, `vision/tracker.py:21-45` | **Vẫn bắt buộc chớp mắt mới hiện tên** → kẹt `CHUA XAC MINH NGUOI THAT`; không ngăn 1 `student_id` gán đồng thời cho 2 track; `obs_students` dùng sai cờ `can_trust_identity` thay vì `identity_locked` | P0 | Tách danh tính khỏi chớp mắt; xác nhận tên bằng tích lũy chất lượng; xử lý xung đột 2 track; pass bộ test trạng thái danh tính |
| 7 | **Quan sát hành vi & hướng đầu (10%)** | Đo hướng đầu độc lập với danh tính, có hysteresis/TTL, không quy chụp cúi đầu là mất tập trung | Triển khai: **60%**<br/>Kiểm chứng: **45%** | Tĩnh: `vision/head_pose.py:194-302`, `smart_room.py:725-736, 834-842`; Test pass: `test_head_pose_monitor.py` | `bad_since` reset ngay chỉ sau 1 frame `facing`/`unknown` (thiếu hysteresis); `CUI DAU` vẫn gán `distracted` và bắn cảnh báo sau 8s; chưa cập nhật `inattentive_events`/`inattentive_seconds` vào CSV | P1 | Có hysteresis chống nhấp nháy; tách nhãn quan sát `cúi đầu` khỏi `quay ngang`; ghi đúng thời lượng thực vào DB/CSV |
| 8 | **Dashboard giảng viên & xuất báo cáo (8%)** | Theo dõi realtime, duyệt hồ sơ/ngoại lệ, xuất CSV/JSON chính xác | Triển khai: **80%**<br/>Kiểm chứng: **50%** | Tĩnh: `web/dashboard.html`, `server.py:482-614`, `database/attendance_db.py:604-649` | CSV chỉ xuất người đã check-in (thiếu người vắng) và 2 cột `so_lan_mat_tap_trung`/`tong_giay_mat_tap_trung` luôn bằng `0`; ảnh thumb reload liên tục mỗi 3s | P1 | CSV đầy đủ sĩ số (Có mặt/Đi muộn/Vắng) + số liệu quan sát đúng; hết nháy ảnh mỗi 3s |
| 9 | **Pipeline Xử lý ảnh số & trực quan hóa học thuật (6%)** | Tiền xử lý CIELAB/Gamma/CLAHE, Sobel/Adaptive/Morphology/Laplacian/Hough, debug panel | Triển khai: **90%**<br/>Kiểm chứng: **60%** | Tĩnh: `vision/preprocess.py`, `vision/liveness.py:109-197`, `smart_room.py:953-963`; `results/README.md` | Có ablation tiền xử lý cho detector cũ (`v8s-head.pt`), chưa có ablation tương đương cho pipeline YuNet+SFace thiếu sáng/mờ | P2 | Có bảng ablation định lượng (ảnh tối/mờ trước & sau CIELAB+CLAHE) phục vụ bảo vệ |
| 10 | **Kiểm thử tự động & tài liệu bàn giao (6%)** | Bộ test tái lập 100%, tài liệu/slide khớp code hiện tại | Triển khai: **70%**<br/>Kiểm chứng: **50%** | Tái hiện: `unittest` chạy 126 test → 122 pass, **4 errors**; `docs/project_status.md` | 4 test đang lỗi; nhiều test UI/auth chỉ là static string/AST check; tài liệu DOCX/PDF cũ (`reports/` không tồn tại trong repo) và chưa có slide | P1 | 100% test pass không phụ thuộc file ngoài; có test HTTP integration thật + slide/báo cáo khớp YOLO26n |

- **Tổng kết định lượng (theo trọng số trên):**
  - **Mức triển khai mã nguồn:** **~68,7%**
  - **Mức đã kiểm chứng thực tế:** **~46,0%**

---

## 5. Phát hiện chi tiết

### [F-01] `P0` — Camera tổng thể vẫn bắt buộc chớp mắt mới hiện tên (`CHUA XAC MINH NGUOI THAT`)
- **File / Hàm / Dòng:** `vision/liveness.py` (`ClassroomLivenessTracker.update`, dòng 244–273); `smart_room.py` (`main`, dòng 808–815, 858–860, 893–896).
- **Bằng chứng:** Xác nhận tĩnh (và khớp trực tiếp lỗi người dùng đã gặp khi chạy thực tế).
- **Điều kiện xảy ra:** Bất kỳ sinh viên nào ngồi xa camera lớp, đeo kính, hoặc FPS thấp khiến MediaPipe không bắt được chuỗi `Mở -> Nhắm -> Mở` rõ ràng trong `ears` (`deque(maxlen=45)`).
- **Nguyên nhân gốc:** `vision/liveness.py:272` đặt `can_trust_identity = (not is_spoof) and st["live_confirmed"]`, mà `live_confirmed` chỉ bật khi `verify_true_blink_sequence()` trả `True`. Sau đó `smart_room.py:808-814` chỉ khóa `ref["identity_locked"] = True` khi `can_trust_identity` là `True`, và dòng 858–859 hiển thị `CHUA XAC MINH NGUOI THAT #{tr['id']}` cho mọi track chưa `can_trust_id`. Đồng thời dòng 893–896 gửi `obs_students` lên dashboard lại kiểm tra `liveness_map[tid]["can_trust_identity"]` thay vì `identity_locked`.
- **Ảnh hưởng:** Cả lớp bị kẹt nhãn `CHUA XAC MINH NGUOI THAT`, camera không thể giữ tên ổn định, không gửi được sự kiện hành vi theo tên, và dashboard không hiện danh sách sinh viên đang quan sát.
- **Giải pháp cụ thể:** Tách hẳn máy trạng thái danh tính (`unidentified` → `candidate` → `confirmed` → `conflicted/revoked`) dựa trên tích lũy nhiều frame SFace đủ nét/đủ cosine similarity theo thời gian thực (không phụ thuộc `live_confirmed`). `ClassroomLivenessTracker` chỉ giữ vai trò tín hiệu heuristic nghi ngờ màn hình (`suspected_spoof` khi tích lũy đủ thời gian), chỉ tạm dừng gắn sự kiện hành vi theo tên khi nghi ngờ kéo dài chứ không chặn hiển thị tên cả lớp.
- **Phụ thuộc & rủi ro khi sửa:** Cần cập nhật `tests/test_camera_render.py` (hiện đang assert chuỗi `CHUA XAC MINH NGUOI THAT`) và đảm bảo không bật `auto_cam_checkin` mặc định.
- **Tiêu chí kiểm thử sau sửa:** Unit test xác nhận track không chớp mắt vẫn lên trạng thái `confirmed` sau N quan sát nhất quán, giữ tên khi cúi/quay đầu, và thu hồi khi xung đột liên tiếp với người khác.

---

### [F-02] `P0` — Không ngăn chặn một danh tính gán đồng thời cho nhiều track trên camera lớp
- **File / Hàm / Dòng:** `vision/tracker.py` (`update_identity`, dòng 21–45); `smart_room.py` (`main`, dòng 797–816).
- **Bằng chứng:** Xác nhận tĩnh.
- **Điều kiện xảy ra:** Hai người ngồi cạnh nhau giao cắt, hoặc một người dùng ảnh/điện thoại trùng mặt người đã ngồi trong lớp, hoặc hai track có khuôn mặt tương tự nhau cùng vượt ngưỡng SFace `0.40`.
- **Nguyên nhân gốc:** `update_identity()` xử lý độc lập từng `track` mà không có bước đối chiếu toàn cục trên tất cả `active_tracks`.
- **Ảnh hưởng:** Cùng một MSSV/họ tên có thể hiển thị trên 2 người khác nhau cùng lúc, làm sai lệch log sự kiện hành vi và danh sách quan sát.
- **Giải pháp cụ thể:** Thêm bước `resolve_duplicate_identities(active_tracks)` sau vòng lặp nhận diện: nếu ≥2 track cùng giữ 1 `student_id`, chỉ giữ lại track có độ tin cậy tích lũy/similarity cao hơn rõ rệt (hoặc chuyển cả hai về trạng thái xung đột để xác nhận lại nếu chênh lệch nhỏ).
- **Phụ thuộc & rủi ro khi sửa:** Liên quan trực tiếp đến `[F-01]`; cần cẩn thận không làm nhấp nháy tên khi 1 track cũ vừa mất và track mới vừa sinh ra.
- **Tiêu chí kiểm thử sau sửa:** Unit test mô phỏng 2 track cùng match `student_id="A"` chứng minh không bao giờ tồn tại đồng thời 2 track `confirmed` cùng giữ `"A"`.

---

### [F-03] `P0` — Luồng check-in web bị lệch 1:1 ↔ 1:N và nút yêu cầu duyệt thủ công bị chết
- **File / Hàm / Dòng:** `web/checkin.html` (dòng 196–207, 426–530); `server.py` (dòng 617–656, 868–950); `web/dashboard.html` (dòng 126).
- **Bằng chứng:** Xác nhận tĩnh.
- **Điều kiện xảy ra:** Sinh viên mở trang `/checkin`, chọn tab Check-in và xác minh thất bại 3 lần liên tiếp (hoặc muốn xác minh 1:1 theo MSSV).
- **Nguyên nhân gốc:**
  1. `switchMode('checkin')` ẩn `#enrollmentFields` và `#studentId`; `startProcess()` gửi `student_id: ""` (dòng 466), khiến backend chạy nhánh 1:N (`server.py:868-887`), nhưng backend vẫn ghi `source="mobile_1to1"` (`server.py:937`) và Dashboard vẫn ghi `Đã Check-in (1:1)` (`dashboard.html:126`).
  2. Khi thất bại (`web/checkin.html:490-505`), biến `retryCount` tăng lên nhưng **không có dòng code nào set `manualBtn.style.display = "block"`**.
  3. Ngay cả khi hiện nút `manualBtn`, hàm `requestManualApproval()` (dòng 522) đọc `document.getElementById("studentId").value.trim()` — vốn luôn rỗng vì ô input đang bị ẩn!
- **Ảnh hưởng:** Sinh viên bị lỗi camera/ánh sáng không thể gửi yêu cầu duyệt thủ công cho giảng viên; endpoint `/api/checkin/preflight` bị bỏ hoang; log hệ thống ghi sai bản chất thuật toán (`mobile_1to1` cho lượt 1:N).
- **Giải pháp cụ thể:** Khôi phục ô nhập MSSV ở tab Check-in (hoặc cho phép nhập MSSV khi chuyển sang yêu cầu thủ công) để chạy đúng luồng `preflight` → xác minh 1:1 (`mobile_1to1`), và khi `retryCount >= MAX_RETRIES` thì bật `manualBtn.style.display = "block"` kèm ô nhập MSSV/lý do rõ ràng.
- **Phụ thuộc & rủi ro khi sửa:** Cần kiểm tra lại `tests/test_checkin_ui.py` sau khi chỉnh `web/checkin.html`.
- **Tiêu chí kiểm thử sau sửa:** Test tích hợp giả lập 3 lần verify thất bại → nút duyệt thủ công xuất hiện → gửi `POST /api/manual-request` thành công → xuất hiện trên dashboard và giảng viên duyệt được.

---

### [F-04] `P0` — Thiếu mô hình quản lý nhiều lớp, thành viên nhiều lớp, lịch học và trạng thái vắng; DB thật lệch schema với code
- **File / Hàm / Dòng:** `database/attendance_db.py` (dòng 44–138, 604–649); `server.py` (dòng 97–125, 420–480); file trên đĩa `outputs/smart_room.db` và `outputs/smart_branch.db`.
- **Bằng chứng:** Xác nhận tĩnh + tái hiện đọc trực tiếp `outputs/smart_room.db` (`mode=ro`).
- **Điều kiện xảy ra:**
  1. Một sinh viên đăng ký học từ 2 lớp trở lên.
  2. Giảng viên dạy nhiều lớp/nhiều ca trong cùng ngày hoặc khởi động lại server sau ngày hôm trước.
- **Nguyên nhân gốc:**
  1. `students` dùng `student_id PRIMARY KEY` và 1 cột scalar `class_name` → không thể gắn 1 sinh viên vào 2 lớp.
  2. `sessions` không có `room`, `session_date`, `scheduled_start`, `scheduled_end`, `late_after_min`, `status`. Đi muộn tính cố định theo `LATE_AFTER_MINUTES = 15` từ `started_at` của buổi.
  3. `outputs/smart_room.db` trên đĩa còn chứa bảng `classes`, `enrollments` và các cột mở rộng trên `sessions` từ nhánh cũ, nhưng code `smart` hiện tại không đọc/ghi chúng, đồng thời phiên `#3` (`2026-12-19 16:08:37`) vẫn đang `ended_at IS NULL` → mở server lên là dùng lại buổi cách đây 2 ngày và mọi check-in mới đều thành `Di muon`.
  4. Không có trạng thái phân biệt `Chưa điểm danh` (khi buổi đang mở) với `Vắng` / `Có phép` (khi đóng buổi); `export_session_csv()` chỉ xuất người đã có trong `attendance_records`.
- **Ảnh hưởng:** Sai nghiệp vụ điểm danh đại học; mở lại server dễ ghi nhầm vào buổi học ngày cũ; báo cáo CSV thiếu toàn bộ danh sách sinh viên vắng mặt.
- **Giải pháp cụ thể:** Áp dụng thiết kế chuẩn hóa SQLite ở **Mục 8** (bảng `classes`, `class_members`, `class_schedules`, mở rộng `sessions`, chốt danh sách `Vắng` khi đóng buổi và xuất đủ sĩ số trong CSV).
- **Phụ thuộc & rủi ro khi sửa:** Cần viết migration an toàn tương thích ngược với cả `outputs/smart_room.db` hiện có (đã sẵn bảng `classes`, `enrollments`) và DB tạo mới từ đầu; phải sao lưu DB trước khi migrate.
- **Tiêu chí kiểm thử sau sửa:** Unit test trên bản sao tạm của `outputs/smart_room.db`: 1 SV thuộc 2 lớp, mở buổi theo ngày/ca khác nhau không dùng lại điểm danh cũ, đi muộn tính theo `scheduled_start`, đóng buổi chốt đúng số `Vắng`, CSV đủ 100% thành viên lớp.

---

### [F-05] `P1` — Bộ test tự động lỗi 4/126 test (1 lỗi lệch code sản phẩm, 3 lỗi phụ thuộc file không tồn tại)
- **File / Hàm / Dòng:** `tests/test_camera_connection.py:31`; `tests/test_labels.py:31, 156`; `tests/test_pose_evaluation.py:114`; `smart_room.py` (đã xóa `open_image`).
- **Bằng chứng:** **Tái hiện trực tiếp** bằng lệnh `unittest discover -s tests -v` (`Ran 126 tests in 6.221s — FAILED (errors=4)`).
- **Điều kiện xảy ra:** Chạy `python -m unittest discover -s tests` trên bản pull mới nhất của nhánh `smart`.
- **Nguyên nhân gốc:**
  1. Commit `bb07910` gỡ nút/action `open_image` khỏi `smart_room.py`, khiến `tests/test_camera_connection.py:31` tìm chuỗi `'elif action == "open_image":'` bị `ValueError: substring not found`.
  2. `tests/test_labels.py` và `tests/test_pose_evaluation.py` mở trực tiếp file `outputs/smoke.avi` (bị `.gitignore`, không tồn tại trong repo).
- **Ảnh hưởng:** Mất độ tin cậy của bộ kiểm thử hồi quy; không thể dùng `unittest` làm cổng kiểm tra tự động trước demo.
- **Giải pháp cụ thể:** (a) Quyết định rõ giữ hay bỏ hẳn tính năng nạp ảnh tĩnh trong `smart_room.py` (nếu bỏ thì dọn sạch `choose_image_file`, `enroll_state`, docstring và cập nhật `test_camera_connection.py`); (b) Trong `test_labels.py` và `test_pose_evaluation.py`, tự tạo video tạm vài frame trong `tempfile.TemporaryDirectory()` (hoặc mock `cv2.VideoCapture`) thay vì phụ thuộc `outputs/smoke.avi`.
- **Phụ thuộc & rủi ro khi sửa:** Thấp, chỉ động phần test và dead code.
- **Tiêu chí kiểm thử sau sửa:** Chạy `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` trên thư mục sạch (không có `outputs/smoke.avi`) đạt 100% PASS, 0 errors, 0 failures.

---

### [F-06] `P1` — Dữ liệu hành vi mất tập trung không được tổng hợp vào báo cáo CSV và thiếu hysteresis
- **File / Hàm / Dòng:** `vision/head_pose.py` (`AttentionMonitor.update`, dòng 239–295); `database/attendance_db.py` (`record_inattentive`, dòng 561–578; `export_session_csv`, dòng 604–649); `smart_room.py` (dòng 834–842).
- **Bằng chứng:** Xác nhận tĩnh.
- **Điều kiện xảy ra:** Sinh viên quay ngang/cúi đầu quá ngưỡng `INATTENTIVE_AFTER_SECONDS = 8.0s`, sau đó giảng viên xuất báo cáo CSV.
- **Nguyên nhân gốc:**
  1. `AttentionMonitor.update()` đặt `state["bad_since"] = None` ngay lập tức chỉ sau 1 frame `facing` hoặc `unknown` → mất pose 1 frame do nhiễu sẽ reset toàn bộ bộ đếm 8 giây.
  2. `classify_pose()` vẫn gộp `CUI DAU` (`pitch < -15°`) vào `distracted` và bắn sự kiện cảnh báo sau 8 giây, mâu thuẫn với yêu cầu không mặc định cúi đầu ghi chép là mất tập trung.
  3. `smart_room.py` chỉ gọi `sync.event(...)` 1 lần tại thời điểm chạm ngưỡng 8s (`behavior_events`), không có đường nào gọi `db.record_inattentive()` → `attendance_records.inattentive_events` và `inattentive_seconds` mãi bằng `0` trong CSV.
- **Ảnh hưởng:** Báo cáo CSV xuất ra luôn hiển thị `0` lần và `0.0` giây mất tập trung dù bảng `behavior_events` có sự kiện; cảnh báo dễ nhiễu/đứt quãng khi FPS thấp hoặc học sinh cúi ghi bài.
- **Giải pháp cụ thể:** Thêm bộ đệm hysteresis (ví dụ cho phép tối đa `1.0s` `unknown`/dao động ngắn trước khi reset timer); tách nhãn quan sát `CUI DAU (CO THE GHI CHEP)` khỏi cảnh báo quay ngang/nhắm mắt kéo dài; tổng hợp số sự kiện và tổng thời lượng thực của từng episode từ `behavior_events` (hoặc cập nhật khi kết thúc episode) khi xuất CSV.
- **Phụ thuộc & rủi ro khi sửa:** Cần đảm bảo không cộng trùng thời gian khi camera gửi retry event (`event_id` idempotent).
- **Tiêu chí kiểm thử sau sửa:** Unit test xác nhận 1 frame `unknown` không reset timer, cúi đầu không tự kích hoạt cảnh báo mất tập trung, và xuất CSV phản ánh đúng số sự kiện/thời lượng đã ghi nhận.

---

### [F-07] `P1` — Xóa sinh viên để sót 5 ảnh khuôn mặt trên đĩa và Dashboard tải lại ảnh mỗi 3 giây
- **File / Hàm / Dòng:** `server.py` (`delete_student`, dòng 570–578); `web/dashboard.html` (`refreshDashboard`, dòng 277).
- **Bằng chứng:** Xác nhận tĩnh.
- **Điều kiện xảy ra:** Giảng viên xóa hồ sơ sinh viên đã đăng ký qua luồng 5 tư thế (`/api/enroll`), hoặc để Dashboard mở liên tục.
- **Nguyên nhân gốc:**
  1. `_save_face_enrollment_samples()` lưu 5 ảnh vào `outputs/faces/{safe_id}/pose_1..5.jpg`, nhưng `delete_student()` chỉ xóa file `outputs/faces/{safe_id}.jpg` mà quên `shutil.rmtree(FACES_PREVIEW_DIR / safe_id, ignore_errors=True)`.
  2. `web/dashboard.html:277` gắn `?t=${Date.now()}` vào `<img src="/api/faces/...">` trong mỗi chu kỳ polling 3 giây, ép trình duyệt tải lại toàn bộ ảnh đại diện sinh viên liên tục.
- **Ảnh hưởng:** Dữ liệu sinh trắc học (ảnh mặt) không được xóa triệt để khi thu hồi hồ sơ (rủi ro quyền riêng tư); giao diện dashboard nhấp nháy ảnh và tốn băng thông cục bộ vô ích.
- **Giải pháp cụ thể:** Xóa cả thư mục `FACES_PREVIEW_DIR / safe_id` trong `delete_student()`; dùng version/ETag hoặc chỉ đổi query `?v=` khi sửa/cập nhật sinh viên thay vì `Date.now()` mỗi 3 giây.
- **Phụ thuộc & rủi ro khi sửa:** Rất thấp.
- **Tiêu chí kiểm thử sau sửa:** Test gọi `DELETE /api/students/{id}` xác nhận cả `{id}.jpg` và thư mục `{id}/` đều không còn trên đĩa.

---

### [F-08] `P2` — Launcher hard-code `-CameraIndex 1` và kiến trúc camera vẫn chạy đơn luồng
- **File / Hàm / Dòng:** `START_SMART_ROOM.cmd` (dòng 3); `smart_room.py` (dòng 137–148, 636–740).
- **Bằng chứng:** Xác nhận tĩnh.
- **Điều kiện xảy ra:** Chạy `START_SMART_ROOM.cmd` trên laptop không bật Camo Studio (chỉ có camera index `0`), hoặc chạy trên CPU yếu với nhiều khuôn mặt trong khung.
- **Nguyên nhân gốc:**
  1. `START_SMART_ROOM.cmd` truyền `-CameraIndex 1` → `find_next_camera(-1)` chỉ thử đúng `SMART_ROOM_CAMERA_INDEX=1` và trả `(None, None)` mà không fallback sang index `0`, khiến cửa sổ mở vào màn hình đen chế độ ảnh và phải đợi vòng rescan (`CAMERA_RESCAN_INTERVAL_SECONDS = 10s`).
  2. Capture, tiền xử lý, YOLO26n, YuNet, SFace, MediaPipe và render UI chạy tuần tự trên 1 luồng chính (`while True` ở `smart_room.py:617`); mới chỉ tách luồng mạng (`ClassroomSync`).
- **Ảnh hưởng:** Trải nghiệm khởi động dễ gây hiểu nhầm "mất camera" khi demo chỉ dùng webcam laptop; FPS hiển thị bị tụt mạnh theo chu kỳ chạy YOLO26n/MediaPipe.
- **Giải pháp cụ thể:** Trong `find_next_camera(-1)`, nếu `SMART_ROOM_CAMERA_INDEX` mở thất bại thì tự fallback quét `0..MAX_CAMERA_INDEX` ngay lúc khởi động (ghi log rõ đang dùng fallback); về trung hạn tách luồng đọc camera (`latest-frame buffer`) khỏi vòng suy luận.
- **Phụ thuộc & rủi ro khi sửa:** Cần giữ đúng hành vi không tự cướp camera khi đang ở chế độ xem ảnh chụp (`capture_scan`).
- **Tiêu chí kiểm thử sau sửa:** Tắt Camo, chạy `START_SMART_ROOM.cmd` → tự mở webcam laptop (index 0) trong <3 giây.

---

### [F-09] `P2` — Giới hạn thực tế của thuật toán chống giả mạo và sai khác nhỏ ở bộ đếm frame/thời gian
- **File / Hàm / Dòng:** `vision/liveness.py` (`verify_true_blink_sequence`, dòng 68–106; `detect_phone_screen_bezel`, dòng 109–197); `server.py` (dòng 776–950).
- **Bằng chứng:** Rủi ro kỹ thuật xác nhận từ mã nguồn.
- **Điều kiện xảy ra:** Kẻ giả mạo dùng **video phát lại (video replay)** có sẵn động tác chớp mắt trên màn hình lớn/không lộ viền trong vùng crop 2x, hoặc người thật đeo kính gọng dày/ngược sáng bị `EAR` giảm/nhiễu.
- **Nguyên nhân gốc:** Check-in hiện chỉ kiểm tra chớp mắt thụ động (`verify_true_blink_sequence`) + heuristic viền chữ nhật Canny/Hough. Không có thách thức ngẫu nhiên (challenge-response) hay mô hình PAD chuyên dụng (texture/depth/rPPG). Ngoài ra `server.py` dùng `vision_lock` toàn cục cho cả `/api/enroll` và `/api/checkin/verify`, nên khi nhiều sinh viên gửi đồng thời sẽ phải xếp hàng tuần tự trên CPU.
- **Ảnh hưởng:** Không thể tuyên bố "chống được mọi giả mạo video replay" trước hội đồng phản biện; khi 20–30 sinh viên bấm check-in cùng lúc có thể tăng độ trễ phản hồi.
- **Giải pháp cụ thể:** Ghi nhận trung thực giới hạn trong tài liệu/bảo vệ; trước mắt kích hoạt `check_eye_sequence()` hoặc bổ sung kiểm tra ổn định tư thế/chớp mắt theo tín hiệu ngẫu nhiên (ví dụ yêu cầu chớp mắt sau tiếng bíp đúng cửa sổ thời gian) và đo thực nghiệm FAR/FRR trên ≥5 người thật + ảnh in + màn hình + video replay.
- **Phụ thuộc & rủi ro khi sửa:** Tăng yêu cầu khắt khe quá mức có thể làm tăng FRR (từ chối nhầm người thật đeo kính).
- **Tiêu chí kiểm thử sau sửa:** Bảng đo thực nghiệm FAR/FRR thực tế có ghi rõ số lượt thử trên người thật, ảnh in, màn hình điện thoại và video phát lại.

---

### [F-10] `P3` — Dọn dẹp dead code, model không dùng và cập nhật báo cáo DOCX/PDF/Slide
- **File / Hàm / Dòng:** `smart_room.py` (dòng 9, 12, 151–178, 752–795); `models/` (`v8s-head.pt`, `yolo26s.pt`, `efficientdet_*.tflite`, `haarcascade_*.xml`); `yolo11n.pt`; `docs/project_status.md:14`.
- **Bằng chứng:** Xác nhận tĩnh.
- **Điều kiện xảy ra:** Hội đồng xem mã nguồn hoặc kiểm tra dung lượng/nguồn gốc model trong repo.
- **Nguyên nhân gốc:** Tích tụ từ các giai đoạn thử nghiệm cũ (Haar Cascade → EfficientDet → YOLO11 → YOLO26n).
- **Ảnh hưởng:** Gây rối khi giải trình kiến trúc; tăng rủi ro hỏi vặn về bản quyền/mục đích các file model không dùng.
- **Giải pháp cụ thể:** Xóa dead code trong `smart_room.py`, dọn hoặc tách riêng thư mục `models/archive/` (ngoài runtime), và đồng bộ toàn bộ báo cáo/slide theo kiến trúc YOLO26n + YuNet/SFace + MediaPipe hiện hành.
- **Phụ thuộc & rủi ro khi sửa:** Chỉ làm sau khi hoàn tất các mốc P0/P1.
- **Tiêu chí kiểm thử sau sửa:** Mọi file model trong `models/` đều có chỗ gọi rõ ràng trong code hoặc được ghi chú vai trò đối chứng trong `docs/model_sources.md`.

---

## 6. Kết quả kiểm thử và giới hạn

### 6.1. Lệnh chạy và kết quả thực tế trong vòng audit

- **Lệnh chạy (cô lập hoàn toàn DB thật bằng `SMART_ROOM_DB_PATH` trỏ tới thư mục tạm):**
  ```powershell
  $env:SMART_ROOM_DB_PATH = '<scratch>\audit_test.db'
  .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
  ```
- **Kết quả:** Chạy **126 tests** trong `6.221s` → **122 PASS**, **0 FAIL**, **4 ERRORS**.
- **Chi tiết 4 test bị ERROR:**

| Test bị lỗi | File & dòng | Phân loại nguyên nhân | Chi tiết lỗi tái hiện |
|---|---|---|---|
| `test_smart_room_retries_camo_and_does_not_retry_over_user_image` | `tests/test_camera_connection.py:31` | **Lỗi lệch code sản phẩm / test lỗi thời** | `ValueError: substring not found` khi tìm `'elif action == "open_image":'` trong `smart_room.py` (đã bị gỡ ở commit `bb07910`). |
| `test_annotation_status_and_reversed_range` | `tests/test_labels.py:37` | **Test phụ thuộc fixture local không có trong repo** | `label_video` mở `outputs/smoke.avi` (không tồn tại) → ném `ValueError` trước khi ghi `labels.csv` → `FileNotFoundError`. |
| `test_labeler_can_run_only_blind_manifest_frames` | `tests/test_labels.py:156` | **Test phụ thuộc fixture local không có trong repo** | `ValueError: Video phải đọc được và có FPS hợp lệ.` vì `outputs/smoke.avi` không tồn tại. |
| `test_orientation_labeler_writes_head_and_one_complete_marker` | `tests/test_pose_evaluation.py:114` | **Test phụ thuộc fixture local không có trong repo** | `ValueError: Video không mở được hoặc FPS không hợp lệ.` vì `outputs/smoke.avi` không tồn tại. |

### 6.2. Phân loại chất lượng kiểm thử (Mock/Static vs Thực tế)

- **Đã kiểm thử thành công ở mức unit/logic (dùng SQLite tạm, vector tổng hợp, mock):**
  - `test_attendance_db.py`, `test_classroom_sync.py`, `test_blink_sequence.py`, `test_liveness.py`, `test_head_pose_monitor.py`, `test_identity_lock.py`, `test_guided_enrollment.py`, `test_preview.py`, `test_core.py`, `test_orientation.py`, `test_training_data.py`, `test_smart_room_detector.py`.
- **Chỉ là kiểm tra tĩnh theo chuỗi / AST (chưa chạy HTTP server hay trình duyệt thật):**
  - `test_server_auth.py` (dùng `ast.parse` trích hàm từ `server.py`), `test_checkin_ui.py` và `test_dashboard_ui.py` (tìm chuỗi trong HTML/JS), `test_camera_render.py` và `test_camera_connection.py` (tìm chuỗi trong `smart_room.py`).
- **Đã triển khai nhưng phát hiện lỗi (xác nhận tĩnh / tái hiện):**
  - Khóa danh tính bằng chớp mắt trên camera lớp (`[F-01]`), xung đột 2 track (`[F-02]`), nút duyệt thủ công & luồng 1:1 trên `web/checkin.html` (`[F-03]`), quản lý nhiều lớp/lịch/vắng (`[F-04]`), tổng hợp hành vi vào CSV (`[F-06]`), xóa sót ảnh mẫu (`[F-07]`).
- **Chưa kiểm thử được trong vòng audit này (do quy định không mở camera/sửa DB thật và thiếu tập dữ liệu lớp thật):**
  - Luồng end-to-end trên điện thoại thật qua HTTPS Cloudflare Tunnel (đăng ký → duyệt → check-in → camera lớp cùng buổi).
  - FAR / FRR của YuNet + SFace + PAD trên người thật (có kính, thiếu sáng, góc nghiêng) và tấn công thật (ảnh in, màn hình điện thoại, video replay).
  - Độ chính xác đếm Head/Person, tracking ID (IDF1/ID switches) và hướng đầu (accuracy/macro-F1) trên video lớp học thật có nhãn độc lập.
  - Hiệu năng FPS/latency đa người trên cấu hình laptop mục tiêu (không công bố số liệu chưa đo).

---

## 7. Đánh giá Computer Vision / Xử lý ảnh số

### 7.1. Phân tách phần tự triển khai (Xử lý ảnh số) và phần Pretrained AI

| Thành phần | Loại | File & hàm thực tế | Đánh giá học thuật (XLAS) |
|---|---|---|---|
| **CIELAB Adaptive Gamma + CLAHE** | Tự triển khai (OpenCV) | `vision/preprocess.py` (`enhance_illumination`) | Chuẩn bài toán tăng sáng không lệch màu (chỉ xử lý kênh `L`), có cache LUT Gamma. |
| **Laplacian Variance (đo độ nét)** | Tự triển khai (Chương 5) | `vision/preprocess.py` (`compute_sharpness`) | Dùng để lọc khung mờ khi đăng ký & check-in; thực tế và có ý nghĩa định lượng. |
| **Sobel + Adaptive Gaussian + Morphology + Connected Components** | Tự triển khai (Chương 5) | `vision/preprocess.py` (`segment_ch5_edge_and_mask`, `validate_roi_ch5`) | Có chạy thật trên ROI YuNet trong `smart_room.py:667` và trực quan hóa ở phím `D` (`build_debug_panel`). |
| **Canny + Morphology Close + Contour tứ giác + HoughLinesP** | Tự triển khai (Chương 5) | `vision/liveness.py` (`detect_phone_screen_bezel`) | Ứng dụng thực tế biến đổi Hough/Contour để phát hiện viền màn hình điện thoại; là tín hiệu heuristic, không phải PAD hoàn chỉnh. |
| **Hình học 3D-2D `solvePnP` + `RQDecomp3x3` + EAR** | Tự triển khai toán học trên landmark pretrained | `vision/head_pose.py` (`HeadPoseEstimator.process`, `_eye_aspect_ratio`) | Có chuẩn hóa góc wrap `[-90°, +90°]` và ghép 1-1 track–pose. |
| **YuNet (`face_detection_yunet_2023mar.onnx`) & SFace (`face_recognition_sface_2021dec.onnx`)** | Pretrained (OpenCV Zoo) | `vision/face_recognizer.py` | Phát hiện mặt 5 điểm mốc + căn chỉnh Affine 112×112 + embedding 128D + Cosine Similarity. |
| **YOLO26n Head+Person (`models/yolo26n-head-person.pt`)** | Pretrained (CrowdHuman, `wesjos`) | `smart_room.py` (`_detect_yolo_classes`), `demo_lop_hoc.py` | 2 lớp `0=head`, `1=person`, chạy 1 lần mỗi `0.4s` ở `imgsz=960`. |
| **MediaPipe FaceLandmarker (`models/face_landmarker.task`)** | Pretrained (Google) | `vision/head_pose.py`, `orientation.py` | Trích 478 điểm mốc khuôn mặt (`VIDEO` mode cho camera, `IMAGE` mode cho server/ảnh tĩnh). |

### 7.2. Đối chiếu Model / Dataset có thật trên đĩa vs chỉ có trong tài liệu

- **Có thật trên đĩa (`models/`):** `yolo26n-head-person.pt` (5,6 MB), `face_detection_yunet_2023mar.onnx` (232 KB), `face_recognition_sface_2021dec.onnx` (38,7 MB), `face_landmarker.task` (3,76 MB), cùng các model đối chứng/cũ `v8s-head.pt`, `yolo26s.pt`, `efficientdet_lite0/2.tflite`, `haarcascade_*.xml`.
- **Không có trên đĩa tại thời điểm audit (bị `.gitignore` / chỉ tồn tại trên máy train trước đó):** `data/raw/`, `data/SCUT_HEAD_Part_A/`, `.codex-build/` (các checkpoint fine-tune Open Images/SCUT và OpenVINO export), `reports/` (các file DOCX/PDF nhắc trong `docs/project_status.md`).
- **Tính khớp giữa báo cáo `results/` và thực tế:**
  - Các báo cáo Markdown trong `results/` (`final_acceptance.md`, `app_runtime_smoke.md`, `phase2_benchmark.md`, `README.md`) **rất trung thực và nhất quán** với code hiện tại: thừa nhận rõ baseline `yolo26n-head-person.pt` chưa đạt mục tiêu 80% đồng thời trên holdout Open Images 4–5 người (Head P/R/Counting Acc = 81,5% / 68,4% / 73,8%; Person <70%), giải thích rõ vì sao giữ baseline thay vì các bản fine-tune bị tụt Head, và khẳng định không dùng kết quả dataset công khai làm accuracy lớp học thật.
  - **Cảnh báo rò rỉ dữ liệu (leakage) đã được nhận diện:** `docs/model_sources.md` và `results/README.md` đã ghi nhận rõ model card CrowdHuman có thể trùng video ID giữa train/val và có thể overlap với SCUT-HEAD; các script chuẩn bị Hollywood Heads/UCO-LAEO (`training/`) đã tách split theo phim/show để tránh leakage giữa các frame kề nhau.
  - **Điểm yếu học thuật còn thiếu cho môn Xử lý ảnh số:**
    1. Ablation tiền xử lý (`results/README.md`: Original / Gaussian / Gamma / CLAHE / Adaptive) mới đo trên `v8s-head.pt` cho bài toán đếm đầu (nơi Gaussian làm xấu MAE), **chưa có bảng ablation đo tác động của `ImagePreprocessor` (CIELAB Gamma + CLAHE) lên tỷ lệ phát hiện mặt YuNet và độ ổn định Cosine SFace** trong điều kiện ngược sáng/thiếu sáng.
    2. Chưa có chỉ số **FAR / FRR** của hệ thống nhận diện & liveness, chưa có **IDF1 / ID switches** của `PersonTracker`, chưa có **Macro-F1** của `HeadPoseEstimator` trên tập video lớp có nhãn thật.
    3. **Không cần train/fine-tune lại model nhận diện khuôn mặt (SFace)** và cũng **chưa cần tiếp tục fine-tune YOLO26n trên ảnh công khai** ở giai đoạn này — bằng chứng từ `results/final_acceptance.md` cho thấy 4 lượt fine-tune trên Open Images đều làm tụt Head trên holdout; nút thắt thực sự hiện tại nằm ở logic hệ thống (`[F-01]`–`[F-04]`) và việc thu thập 1 tập kiểm thử lớp học nhỏ có gán nhãn độc lập.

---

## 8. Thiết kế quản lý lớp – lịch – buổi đề xuất (giữ nguyên SQLite)

Không cần đổi sang PostgreSQL/MySQL cho bản demo trên 1 laptop; SQLite ở chế độ `WAL` + `FOREIGN KEY` đáp ứng tốt. Cần nâng cấp schema tương thích ngược với `outputs/smart_room.db` hiện có:

### 8.1. Lược đồ bảng chuẩn hóa

```sql
-- 1. Danh mục lớp học phần
CREATE TABLE IF NOT EXISTS classes (
    class_id TEXT PRIMARY KEY,              -- VD: "XLAS_2026_N01"
    class_name TEXT NOT NULL,               -- VD: "Xử lý ảnh số - Nhóm 01"
    default_room TEXT DEFAULT '',           -- VD: "A5-302"
    default_late_after_min INTEGER DEFAULT 15,
    created_at TEXT NOT NULL
);

-- 2. Hồ sơ sinh viên (tách khỏi class_name để 1 SV học được nhiều lớp)
-- Giữ nguyên bảng students(student_id PK, full_name, profile_status, created_at)
-- Cột students.class_name giữ làm fallback đọc ngược trong quá trình chuyển đổi.

-- 3. Bảng trung gian thành viên lớp (nhiều-nhiều)
CREATE TABLE IF NOT EXISTS class_members (
    class_id TEXT NOT NULL,
    student_id TEXT NOT NULL,
    enrolled_at TEXT NOT NULL,
    PRIMARY KEY (class_id, student_id),
    FOREIGN KEY (class_id) REFERENCES classes(class_id) ON DELETE CASCADE,
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

-- 4. Lịch học định kỳ / kế hoạch buổi học (tùy chọn tạo nhanh buổi từ lịch)
CREATE TABLE IF NOT EXISTS class_schedules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id TEXT NOT NULL,
    weekday INTEGER NOT NULL CHECK(weekday BETWEEN 0 AND 6), -- 0=T2..6=CN
    start_time TEXT NOT NULL,               -- "07:00"
    end_time TEXT NOT NULL,                 -- "09:30"
    room TEXT NOT NULL,
    late_after_min INTEGER DEFAULT 15,
    FOREIGN KEY (class_id) REFERENCES classes(class_id) ON DELETE CASCADE
);

-- 5. Buổi học cụ thể theo ngày/giờ/phòng (mở rộng bảng sessions hiện có)
-- Các cột bổ sung: class_id, room, session_date (YYYY-MM-DD),
-- scheduled_start (YYYY-MM-DD HH:MM:SS), scheduled_end, late_after_min,
-- status ('scheduled' | 'open' | 'closed')
```

### 8.2. Quy tắc nghiệp vụ bắt buộc gắn với schema

1. **Chọn buổi tường minh khi mở server / dashboard:** Khi restart `server.py`, nếu buổi đang `open` thuộc ngày cũ (quá `scheduled_end` hoặc khác ngày), hiển thị rõ cảnh báo "Buổi cũ từ ngày X đang mở" với 2 nút tường minh: **Tiếp tục buổi cũ** hoặc **Đóng & Mở buổi mới** — không tự động lấy nhầm buổi cũ để check-in ca mới.
2. **Tính đi muộn cố định theo buổi:** So sánh `checked_in_at` với `scheduled_start + late_after_min` (lưu trong `sessions`), hoàn toàn bất biến khi restart server hay camera.
3. **Kiểm tra thành viên nhiều lớp:** Khi check-in (`preflight` / `verify` / `manual-request`) hoặc tải gallery cho camera, kiểm tra `EXISTS (SELECT 1 FROM class_members WHERE class_id = session.class_id AND student_id = ?)`.
4. **Phân biệt Chưa điểm danh vs Vắng vs Có phép:**
   - Khi `session.status == 'open'`: sinh viên trong `class_members` chưa có dòng trong `attendance_records` hiển thị trạng thái **`Chưa điểm danh`**.
   - Khi giảng viên bấm **Đóng buổi** (`status = 'closed'`): đối chiếu `class_members` với `attendance_records`, ghi nhận (hoặc hiển thị & xuất CSV) trạng thái **`Vắng`** cho những sinh viên chưa check-in (có nút chuyển sang **`Có phép`** kèm ghi chú).
5. **Khóa chống trùng & Migration an toàn:** Giữ `UNIQUE(session_id, student_id)` trong `attendance_records`; khi migrate `outputs/smart_room.db`, tự sao lưu file `.bak` trước khi chạy `ALTER TABLE`, đồng thời migrate dữ liệu từ bảng `enrollments` (nếu có sẵn trong DB cũ) sang `class_members`.

---

## 9. Lộ trình sửa theo ưu tiên (5 mốc)

### Mốc 1: Chạy ổn định và đúng dữ liệu (`P0` / `P1` nền tảng)
- **Đầu việc:**
  1. Sửa 4 test lỗi (`tests/test_camera_connection.py`, `tests/test_labels.py`, `tests/test_pose_evaluation.py`) và dọn dead code `open_image` / `enroll_state` trong `smart_room.py`.
  2. Sửa `find_next_camera()` để fallback tự động sang webcam index `0` khi `-CameraIndex 1` (Camo) chưa bật.
  3. Sửa `delete_student()` xóa sạch thư mục `outputs/faces/{id}/` và bỏ `?t=${Date.now()}` gây reload ảnh 3s/lần trên Dashboard.
- **Phụ thuộc:** Không có.
- **Đầu ra:** Bộ test `unittest` pass 100% không phụ thuộc file ngoài; khởi động mượt trên mọi laptop.
- **Cổng nghiệm thu:** `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v` báo `OK` (0 errors, 0 failures).

### Mốc 2: Hoàn thiện đăng ký / check-in và quản lý nhiều lớp – buổi (`P0`)
- **Đầu việc:**
  1. Triển khai schema `classes`, `class_members`, `class_schedules`, mở rộng `sessions` trong `database/attendance_db.py` kèm script migration an toàn cho `outputs/smart_room.db`.
  2. Cập nhật `server.py` và `web/dashboard.html`: chọn lớp/ngày/giờ/phòng khi mở buổi, cảnh báo buổi cũ khi restart, đóng buổi chốt `Vắng`/`Có phép`, xuất CSV đầy đủ sĩ số lớp.
  3. Sửa `web/checkin.html`: khôi phục luồng xác minh 1:1 (có MSSV + `preflight`), bật nút **Gửi yêu cầu giảng viên duyệt thủ công** sau 3 lần lỗi, đồng bộ chính xác nhãn nguồn `mobile_1to1` / `manual`.
- **Phụ thuộc:** Mốc 1.
- **Đầu ra:** Luồng lớp–lịch–buổi hoạt động đầy đủ; 1 sinh viên thuộc ≥2 lớp; check-in + duyệt thủ công chạy trơn tru.
- **Cổng nghiệm thu:** Pass bộ test mới về đa lớp/chuyển buổi/chốt vắng/CSV + chạy thử 1 phiên thực tế bằng điện thoại qua Cloudflare Tunnel.

### Mốc 3: Danh tính camera tổng thể và hành vi ổn định (`P0` / `P1`)
- **Đầu việc:**
  1. Tách máy trạng thái danh tính (`unidentified → candidate → confirmed → revoked`) khỏi `ClassroomLivenessTracker` trong `vision/tracker.py`, `vision/liveness.py`, `smart_room.py` — bỏ khóa bắt buộc chớp mắt toàn lớp và bỏ nhãn `CHUA XAC MINH NGUOI THAT`.
  2. Thêm cơ chế xử lý xung đột 1 tên trên 2 track (`resolve_duplicate_identities`) và dùng thời gian thực (`monotonic`) thay vì chỉ đếm frame.
  3. Cập nhật `AttentionMonitor` (`vision/head_pose.py`): thêm hysteresis (chống reset vì 1 frame `unknown`), tách nhãn quan sát `Cúi đầu` khỏi cảnh báo quay ngang, và nối tổng hợp thời lượng/số lần quan sát vào `attendance_records` / CSV.
- **Phụ thuộc:** Mốc 2 (để lọc gallery đúng theo `class_members` của buổi đang mở).
- **Đầu ra:** Camera hiển thị tên ổn định cho người thật ngồi xa/đeo kính, không tự điểm danh khi tắt `auto_cam_checkin`, hành vi không nhấp nháy và khớp số liệu CSV.
- **Cổng nghiệm thu:** Pass đầy đủ các unit test trạng thái danh tính (xác nhận, giữ tên khi cúi/quay, thu hồi khi xung đột, 2 người giao cắt, đổi buổi/camera, thu hồi hồ sơ, nghi giả mạo kéo dài) + kiểm thử thủ công với người thật & ảnh/video trên điện thoại.

### Mốc 4: Đánh giá thực nghiệm và hiệu năng (`P1` / `P2`)
- **Đầu việc:**
  1. Quay 1–2 clip lớp học ngắn (4–5 người tự nguyện, 2 điều kiện sáng thường & thiếu sáng), gán nhãn độc lập bằng `evaluation/label_video.py` và đo thực tế MAE đếm Head/Person, FAR/FRR nhận diện + liveness (người thật vs ảnh in/màn hình/video replay), FPS nguồn / FPS suy luận / FPS hiển thị và độ trễ.
  2. Chạy ablation tiền xử lý (`ImagePreprocessor` ON vs OFF trên ảnh thiếu sáng) cho pipeline YuNet + SFace để bổ sung giá trị học thuật môn Xử lý ảnh số.
- **Phụ thuộc:** Mốc 3.
- **Đầu ra:** Bảng số liệu thực nghiệm trung thực trong `results/classroom_pilot_eval.md` (ghi rõ phần cứng, độ phân giải, số người, điều kiện sáng).
- **Cổng nghiệm thu:** Mọi con số đưa vào slide/báo cáo đều truy xuất được về log/CSV đo thực tế.

### Mốc 5: Bàn giao, demo và bảo vệ (`P2` / `P3`)
- **Đầu việc:**
  1. Cập nhật báo cáo DOCX/PDF và slide thuyết trình theo đúng kiến trúc hiện tại (YOLO26n Head+Person, YuNet+SFace, MediaPipe, CIELAB/Sobel/Laplacian/Hough).
  2. Dọn `models/` dư thừa, chuẩn bị kịch bản demo dự phòng (mạng, Camo, ánh sáng).
- **Phụ thuộc:** Mốc 4.
- **Đầu ra:** Bộ tài liệu bảo vệ khớp 100% mã nguồn + kịch bản demo 5 phút đã diễn tập.
- **Cổng nghiệm thu:** Chạy trơn tru toàn bộ checklist mục 10 mà không lỗi phát sinh.

---

## 10. Checklist demo và câu hỏi phản biện

### 10.1. Checklist chuẩn bị trước khi demo 15 phút
- [ ] Sao lưu `outputs/smart_room.db` và đóng mọi buổi thử nghiệm cũ từ hôm trước.
- [ ] Bật `cloudflared.exe tunnel --url http://127.0.0.1:8080`, copy URL `https://*.trycloudflare.com`.
- [ ] Khởi động `START_SMART_ROOM.cmd`, đăng nhập Dashboard (`teacher` + token trong terminal), dán URL HTTPS vào mục **Cài đặt địa chỉ QR** và xác nhận cảnh báo `localhost` đã tắt.
- [ ] Mở đúng buổi học cho lớp demo (kiểm tra ngày, giờ, phòng, danh sách sinh viên).
- [ ] Quét QR bằng điện thoại thật (dùng 4G hoặc Wi-Fi ổn định): kiểm tra 3 đèn xanh `Server`, `HTTPS: OK`, `Cam: ...`.
- [ ] Test nhanh 1 lượt: Đăng ký (5 góc) → Duyệt trên Dashboard → Check-in (chớp mắt) → Kiểm tra tên hiện trên Camera tổng thể (Camo/webcam) → Nhấn `D` bật cửa sổ Debug Xử lý ảnh số → Xuất CSV kiểm tra đủ cột.
- [ ] Chuẩn bị sẵn 1 ảnh tĩnh lớp học để demo dự phòng nếu camera/Camo gặp sự cố.

### 10.2. Câu hỏi phản biện trọng tâm từ giảng viên Xử lý ảnh số & Software Engineering

1. **Hỏi:** *“Đề tài này có thực sự áp dụng Xử lý ảnh số không, hay chỉ gọi model AI có sẵn (YOLO, MediaPipe, SFace)?”*
   - **Gợi ý trả lời trung thực:** AI đảm nhận phát hiện/trích xuất đặc trưng, nhưng toàn bộ tầng tiền xử lý, kiểm định chất lượng và chống giả mạo heuristic được tự triển khai bằng kỹ thuật XLAS: chuyển không gian màu CIELAB + Adaptive Gamma + CLAHE (`vision/preprocess.py`) để cứu ảnh thiếu sáng không lệch màu; Laplacian Variance đo độ nét lọc ảnh mờ; Sobel + Adaptive Gaussian + Morphology + Connected Components kiểm định ROI và trực quan hóa trực tiếp qua phím `D`; Canny + Contour/HoughLinesP phát hiện viền màn hình điện thoại; và bài toán hình học 3D-2D `solvePnP` tính góc Yaw/Pitch.
2. **Hỏi:** *“Vì sao không dùng camera tổng thể để tự động điểm danh luôn mà phải làm thêm web check-in trên điện thoại?”*
   - **Gợi ý trả lời:** Camera tổng thể đặt xa lớp có độ phân giải khuôn mặt thấp, dễ bị che khuất/đeo kính/nghiêng góc và rất khó kiểm tra liveness tin cậy. Tách Check-in cận mặt 1:1 (có QR xoay 5 phút + kiểm tra chớp mắt) làm nguồn điểm danh chính thức giúp đảm bảo tính chính xác, trong khi camera tổng thể làm nhiệm vụ đối chiếu sĩ số (Head/Person) và quan sát hành vi.
3. **Hỏi:** *“Nếu sinh viên dùng video quay sẵn khuôn mặt đang chớp mắt phát trên điện thoại thì hệ thống có chặn được không?”*
   - **Gợi ý trả lời:** Trình bày thẳng giới hạn: kiểm tra EAR thụ động chặn tốt ảnh tĩnh và ảnh in không biến dạng, còn Hough/Contour chặn được trường hợp lộ viền màn hình điện thoại trong vùng mở rộng 2x. Tuy nhiên với video replay chất lượng cao che kín viền màn hình, hệ thống hiện tại chưa chặn triệt để — đó là giới hạn đã ghi nhận và hướng phát triển tiếp theo là challenge-response ngẫu nhiên hoặc mô hình PAD chuyên dụng.
4. **Hỏi:** *“Tại sao fine-tune YOLO26n trên Open Images lại không dùng làm model mặc định?”*
   - **Gợi ý trả lời:** Dẫn chứng trực tiếp từ `results/final_acceptance.md`: các lượt fine-tune trên Open Images cải thiện Person nhưng làm giảm Head Precision/Recall/Counting Accuracy trên tập holdout độc lập (do phân bố kích thước hộp đầu nhỏ khác biệt). Giữ baseline dựa trên bằng chứng thực nghiệm thay vì chọn cảm tính.
5. **Hỏi:** *“Làm sao đảm bảo hệ thống không bị mất dữ liệu khi mạng nội bộ chập chờn hoặc tắt nhầm camera giữa tiết?”*
   - **Gợi ý trả lời:** Backend là chủ sở hữu phiên học (`sessions`) trên SQLite WAL; đóng camera không đóng buổi học. Tiến trình camera lưu sự kiện vào bảng `camera_outbox` kèm `event_id` duy nhất và retry exponential backoff, đảm bảo idempotent (không ghi trùng sự kiện khi timeout).

---

## 11. Năm việc nên làm ngay tiếp theo (theo đúng thứ tự)

1. **Sửa 4 lỗi trong bộ test tự động (`[F-05]`)** để có lưới an toàn chạy `unittest` 100% pass trước khi chạm vào code nghiệp vụ.
2. **Sửa luồng check-in trên `web/checkin.html` (`[F-03]`)**: khôi phục nhập MSSV + `preflight` (1:1 thực sự) và bật nút **Yêu cầu giảng viên duyệt thủ công** sau 3 lần lỗi.
3. **Tách danh tính camera lớp khỏi khóa chớp mắt (`[F-01]`, `[F-02]`)**: bỏ kẹt nhãn `CHUA XAC MINH NGUOI THAT`, xác nhận tên theo nhiều quan sát nhất quán và chặn 1 tên gán cho 2 track.
4. **Nâng cấp schema nhiều lớp – lịch – buổi & chốt vắng (`[F-04]`)**: hoàn thiện `classes`, `class_members`, `sessions` (ngày/ca/phòng/đi muộn cố định), migrate an toàn `outputs/smart_room.db` và xuất đủ sĩ số trong CSV.
5. **Chạy 1 phiên kiểm thử thực tế có ghi log (Mốc 4)**: test end-to-end bằng điện thoại thật + Camo trên 4–5 người (kèm ảnh/màn hình thử giả mạo) và chạy bảng ablation tiền xử lý thiếu sáng để đưa số liệu thật vào slide bảo vệ.
