# SMART ROOM — Hướng dẫn Chạy & Vận hành (Phiên bản Đa lớp – Buổi học – Studio Camera)

## 1. Cách chạy nhanh

### Chạy trọn gói trên Laptop (Webcam hoặc Camo)
Mở PowerShell tại thư mục gốc `SmartClassrooom`:

```powershell
# Dùng webcam laptop (index 0):
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_smart_room.ps1 -Port 8080 -CameraIndex 0 -OpenDashboard

# Hoặc dùng Camo Studio (camera điện thoại ở index 1):
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_smart_room.ps1 -Port 8080 -CameraIndex 1 -OpenDashboard
```
*(Nếu nhấp đúp `START_SMART_ROOM.cmd`, launcher ưu tiên camera index 1 cho Camo và tự động fallback sang webcam có sẵn nếu Camo chưa bật).*

- **Dashboard giảng viên:** `http://127.0.0.1:8080/dashboard`
- **Tài khoản mặc định:** `teacher` / `admin123` (có thể ghi đè qua biến môi trường `SMART_ROOM_ADMIN_TOKEN`).
- **Tắt hệ thống:** bấm `Q` hoặc `ESC` trên cửa sổ camera `SMART ROOM` (launcher tự động dừng backend).

### Kết nối điện thoại sinh viên quét QR qua HTTPS (Cloudflare Tunnel)
Khi cần điện thoại thật mở camera trình duyệt từ ngoài máy tính:
```powershell
.\cloudflared.exe tunnel --url http://127.0.0.1:8080
```
Copy đường dẫn `https://xxxx.trycloudflare.com` → dán vào mục **Cài đặt địa chỉ HTTPS cho QR** trên Dashboard → bấm **Lưu**.

### Chạy trên Database tạm để thử nghiệm cô lập
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_smart_room.ps1 -Port 8081 -CameraIndex 0 -DatabasePath .codex-build\test\demo.db -OpenDashboard
```

---

## 2. Nghiệp vụ Đa lớp – Buổi học – Điểm danh & Vắng/Có phép

1. **Một sinh viên học nhiều lớp (`classes` + `class_members`):**
   - Hỗ trợ **Import danh sách lớp (CSV)** (`MSSV, Họ tên`) ngay trên Dashboard; sinh viên mới được tạo ở trạng thái **`Chưa đăng ký mặt`** (`unregistered`), còn sinh viên đã có hồ sơ sẽ tự động dùng chung dữ liệu khuôn mặt giữa các lớp.
   - Khi lớp đã import danh sách, trang tự đăng ký khuôn mặt trên điện thoại (`/api/enroll`) chỉ cho phép đúng MSSV trong lớp hoàn tất đăng ký mẫu mặt.
   - Trên Dashboard mục **Hồ sơ sinh viên**, giảng viên có thể chọn sinh viên đã có hồ sơ từ lớp khác để **+ Thêm vào lớp hiện tại**, hoặc bấm **Gỡ khỏi lớp** mà không làm mất hồ sơ khuôn mặt dùng ở lớp khác.
   - Nút **Xóa hẳn** chỉ dùng khi muốn xóa hoàn toàn sinh viên và toàn bộ ảnh khuôn mặt khỏi hệ thống (có cảnh báo bảo vệ khi sinh viên đang có lịch sử điểm danh hoặc thuộc nhiều lớp).
2. **Mở buổi – Đóng buổi – Chốt Vắng / Có phép (`sessions` + `session_members`):**
   - Bấm **Mở buổi mới / Chọn lớp** để nhập/chọn `Mã lớp`, `Tên lớp`, `Phòng`, `Mốc đi muộn (phút)`.
   - Khi buổi **đang mở**: sinh viên thuộc buổi chưa check-in hiển thị **`Chưa điểm danh`**.
   - Khi bấm **Đóng buổi & Chốt vắng**: danh sách thành viên của buổi đó được khóa cố định (thay đổi danh sách lớp vào ngày hôm sau không làm sai lịch sử buổi cũ); người chưa check-in chuyển sang **`Vắng`** (không tạo giờ check-in giả). Giảng viên có thể bấm **Chấm Có phép** kèm lý do cho từng sinh viên hoặc chuyển xem lại các buổi trước ở thanh **Buổi học**.
   - Nếu quên đóng buổi từ ngày hôm trước, Dashboard hiện **Cảnh báo buổi cũ** màu cam ngay đầu trang.
3. **Check-in Web & Yêu cầu duyệt thủ công (`web/checkin.html`):**
   - Sinh viên nhập `MSSV` để kiểm tra điều kiện trước (`preflight`) và xác minh `1:1` (`mobile_1to1`) kèm kiểm tra chớp mắt thật (`EAR`) + viền màn hình (`Canny/Hough`).
   - Sau 3 lần xác minh không thành công, nút **Gửi yêu cầu giảng viên xác nhận thủ công** tự động hiện ra để gửi yêu cầu lên Dashboard.

---

## 3. Hành vi Camera tổng thể & Báo cáo CSV

- **Giao diện Studio `1440×900` (`vision/camera_ui.py`):** hiển thị bằng font TrueType tiếng Việt rõ nét, tự co giãn bằng `INTER_AREA`/`INTER_CUBIC`.
- **Phân giải danh tính toàn cục (`vision/tracker.py`):**
  - Không bắt cả lớp phải chớp mắt mới hiện tên; xác nhận tên bằng nhiều quan sát SFace nhất quán và giữ ổn định khi cúi/quay đầu.
  - Mỗi `MSSV` chỉ thuộc tối đa **một track** tại một thời điểm. Khi hai người giao cắt khó phân biệt, hệ thống chuyển tạm sang `Đang xác minh` và dừng gắn sự kiện hành vi theo tên để tránh gán nhầm.
  - Chế độ camera tự điểm danh mặc định **TẮT** (`A` để bật/tắt khi thử nghiệm).
- **Quan sát hành vi theo kịch bản & đợt (`vision/head_pose.py`):**
  - Chọn **Kịch bản tiết học** trên Dashboard (`Nghe giảng` / `Làm bài cá nhân` / `Thảo luận nhóm`). Trong chế độ **`Thảo luận nhóm`**, quay ngang nói chuyện nhóm không bị gắn cảnh báo làm riêng.
  - Cộng dồn theo từng sinh viên thời gian có mặt trên camera (`presence_seconds`), hướng bảng (`facing_seconds`), cúi đầu ghi bài (`head_down_seconds`), làm riêng/lệch hướng (`off_task_seconds`) và tỷ lệ tập trung tham khảo; đối chiếu chéo điểm danh và camera để cảnh báo `CHECKIN_KHONG_HIEN_DIEN_CAM` / `CO_TREN_CAM_CHUA_CHECKIN`.
  - Cúi đầu (`CUI DAU`) và chớp mắt bình thường **không** tính là cảnh báo lệch hướng.
  - Chỉ gom các đợt `QUAY NGANG` hoặc `NHAM MAT KEO DAI` vượt ngưỡng thành **1 episode duy nhất** có hysteresis (không mất bộ đếm vì hụt pose ngắn, không cộng thời gian `unknown`) và cooldown chống spam.
  - Khi đổi buổi, đổi camera hoặc bấm `Q` thoát, các đợt đang mở được chốt thời lượng thực và đồng bộ qua `camera_outbox` idempotent.
- **Xuất CSV buổi học & Báo cáo tổng hợp theo lớp:**
  - `Xuất CSV đầy đủ` trên Dashboard hoặc phím `R` trên Camera xuất đủ 100% thành viên buổi học (`Co mat`, `Di muon`, `Vang`, `Co phep`, `Chua diem danh`) kèm thời gian có mặt, làm riêng, tỷ lệ tập trung tham khảo, cờ cảnh báo kịch bản và số đợt/giây quan sát hành vi từ một nguồn duy nhất.
  - Mục **Báo cáo tổng hợp theo lớp** và nút **Xuất báo cáo lớp (CSV)** tổng hợp chuyên cần, tổng phút có mặt, thời gian làm riêng và tỷ lệ tập trung tham khảo xuyên suốt nhiều buổi của lớp (`bao_cao_lop_<class_id>_<stamp>.csv`).

---

## 4. Kiểm thử tự động & Công cụ đo thực nghiệm

```powershell
# Chạy toàn bộ unit & integration tests (không chạm DB thật, không cần mở camera):
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v

# Tạo template & đánh giá thực nghiệm FAR/FRR + PAD (người thật, ảnh in, màn hình, video replay):
.\.venv\Scripts\python.exe -B -m evaluation.evaluate_identity_pad --trials outputs/eval_pad_trials.csv --init-template

# Tạo manifest & chạy Ablation tiền xử lý YuNet + SFace (original / gamma / clahe / adaptive):
.\.venv\Scripts\python.exe -B -m evaluation.ablate_face_preprocessing --init-template outputs/ablation_manifests
```
Chi tiết giao thức đo không rò rỉ dữ liệu xem tại [docs/face_pad_ablation_protocol.md](docs/face_pad_ablation_protocol.md).
