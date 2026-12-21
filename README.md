# SMART ROOM — gói mã nguồn và model chạy ứng dụng

## Chạy trên Windows

Yêu cầu Python 3.12, Windows 10/11 và webcam. Giải nén toàn bộ thư mục, mở PowerShell tại `SmartClassroom_App`, rồi chạy:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements_demo.txt
.\START_SMART_ROOM.cmd
```

Launcher mở backend, camera và dashboard tại `http://127.0.0.1:8080/dashboard`. Tài khoản là `teacher`; mật khẩu tạm được in trong cửa sổ lệnh khi khởi động. Giữ cửa sổ đó mở trong lúc dùng app.

Nếu cần chọn webcam/Camo khác, mở PowerShell và chạy `.\run_smart_room.ps1 -CameraIndex 1 -CameraBackend DSHOW` (đổi index/backend theo máy).

`demo_lop_hoc.py` là demo đếm Head/Person riêng, có thể chạy bằng `.\.venv\Scripts\python.exe demo_lop_hoc.py --source camera`.

## Dữ liệu

Ứng dụng tự tạo `outputs/smart_room.db` khi chạy lần đầu. Gói này không chứa database điểm danh, hồ sơ, ảnh khuôn mặt, video, credentials hay dataset. Các dữ liệu phát sinh ở `outputs/` chỉ nằm trên máy chạy app. Camera/điện thoại truy cập qua mạng ngoài cần cấu hình tunnel riêng; cấu hình Cloudflare cá nhân không nằm trong gói.

## Nội dung

- Source server, camera, dashboard/check-in, xử lý ảnh và SQLite.
- Dependencies trong `requirements_demo.txt`.
- Chỉ các model cần cho runtime mặc định, không kèm model thử nghiệm hoặc dataset.
- `MODEL_NOTICES.md` ghi nguồn và điều kiện của model.

Xem `MODEL_NOTICES.md` trước khi phân phối lại hoặc dùng ngoài mục đích học tập.

## Bản sửa lớp–buổi và CSV

- Một hồ sơ sinh viên/khuôn mặt có thể dùng chung cho nhiều lớp.
- Trong **Cài đặt → Lớp và thành viên**, tạo lớp và thêm MSSV đã có. Có thể đánh dấu bổ sung
  vào buổi đang mở của đúng lớp; thêm vào lớp bình thường chỉ áp dụng cho buổi mở sau đó.
- **Mở buổi mới** bằng đúng tên lớp, nhập phòng nếu cần. Danh sách thành viên được lưu riêng
  cho buổi, nên việc gỡ khỏi lớp sau đó không sửa lịch sử.
- Khi buổi đang mở, người chưa check-in là **Chưa điểm danh**. Đóng buổi chuyển hiển thị thành
  **Vắng**; giảng viên có thể đổi thành **Có phép** kèm lý do trong bảng điểm danh.
  Vắng/có phép không có giờ check-in giả.
- Chọn **Buổi xem báo cáo** để xem lịch sử và **CSV buổi đang xem** để xuất đủ thành viên.
  Nút CSV trên thanh đầu trang xuất buổi hiện tại.
- Camera mặc định chỉ quan sát; danh tính xung đột bị ẩn tên. Hướng đầu chỉ là quan sát hình ảnh.
  Tổng số đợt/thời lượng chỉ gồm các episode đã chốt; dữ liệu sự kiện cũ tại ngưỡng được ghi chú riêng.
- **Gỡ khỏi lớp** giữ hồ sơ ở lớp khác. **Xóa hồ sơ** xóa ảnh/embedding và thành viên hiện tại,
  vô hiệu hóa hồ sơ toàn hệ thống nhưng giữ lịch sử buổi học. Nếu ảnh đang bị khóa, dashboard
  báo chưa xóa xong và cho phép thử xóa lại.

Nếu `py -3.12` không nhận Python nhưng đã có Python 3.12 trong PATH, dùng `python -m venv .venv`.
Không cần kích hoạt venv; các lệnh trên gọi trực tiếp interpreter.

## Migration và kiểm tra an toàn

Trước lần chạy đầu bản mới, dừng ứng dụng/camera và giữ một bản sao toàn bộ thư mục dữ liệu.
Khi mở database cũ, ứng dụng tự kiểm tra schema và tạo snapshot SQLite
`<database>.before-roster-v2.bak` nếu chưa có, rồi migration bổ sung. Không ghi đè backup cũ.
Schema lạ/không rõ quan hệ sẽ báo lỗi để ánh xạ thủ công.

Buổi đã đóng từ phiên bản cũ chỉ khôi phục được những người đã có bản ghi, **không suy ra thêm
người vắng**. Buổi cũ đang mở được dựng danh sách từ thành viên tại thời điểm migration và
được gắn nhãn trên dashboard. Các buổi mới có snapshot đầy đủ.

Để kiểm tra một database trên **bản sao tạm**, không chạy server trên database nguồn:

```powershell
.\.venv\Scripts\python.exe -m database.check_migration outputs\smart_room.db
```

Lệnh yêu cầu file nguồn đã tồn tại; chạy migration hai lần trên bản sao rồi kiểm tra dữ liệu/khóa ngoại.
Xem chi tiết tương thích, khôi phục và checklist thiết bị trong `SMART_ROOM_FIX_REPORT.md`.

## Kiểm thử và thực nghiệm

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node tests/dashboard_smoke.cjs
```

Unit/API test dùng database và ảnh tổng hợp trong thư mục tạm, mock camera/model, không mở
webcam, không dùng `outputs/smoke.avi`, không tải model hoặc gọi mạng. Node chỉ cần cho smoke
dashboard. Nếu chỉ cài môi trường test, dùng `pip install -r requirements_test.txt` trước khi chạy.

Protocol người thật/ảnh in/màn hình/video replay và ablation YuNet/SFace nằm trong
`evaluation/PROTOCOL.md`. Chưa có số liệu lớp thật, FAR/FRR/PAD hoặc FPS lớp học được xác nhận.
