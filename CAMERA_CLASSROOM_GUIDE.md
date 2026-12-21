# SMART ROOM — check-in điện thoại và camera lớp

## Cách chạy

1. Mở Camo Studio trên Windows, ghép Camo Camera điện thoại và chờ preview trực tiếp.
2. Tại thư mục project, chạy một lệnh trong PowerShell:

```powershell
.\run_smart_room.ps1
```

Launcher khởi động backend và SMART ROOM cùng lúc, dùng camera index 1 với DirectShow trên máy này, tạo token mới mỗi lần chạy và in admin token một lần để đăng nhập dashboard. Backend mặc định chỉ nghe trên máy local; đóng cửa sổ SMART ROOM sẽ dừng backend. Không sao chép token vào ảnh chụp, tài liệu hoặc Git.

Đổi camera index/backend hoặc database khi cần:

```powershell
.\run_smart_room.ps1 -CameraIndex 0 -CameraBackend MSMF
.\run_smart_room.ps1 -Port 8081 -DatabasePath .codex-build\test\attendance.db
```

Mở dashboard tại `http://localhost:8080/dashboard`. Nếu cần sinh viên mở QR từ điện thoại ngoài máy tính, chạy Cloudflare Tunnel riêng tới cổng đang dùng, nhập URL HTTPS vào dashboard rồi quét QR. Chỉ bật tunnel cho phiên thử có kiểm soát; việc đó không cần thiết để Camo truyền camera qua Wi-Fi nội bộ.

Để ghép Camo: trong Studio chọn `Device` → `+ Pair Camo Camera` để hiện QR. Trong Camo Camera trên điện thoại, chạm biểu tượng kết nối không dây ở góc trên bên phải rồi quét QR. Android trên Windows nên ghép Wi-Fi; USB cũng dùng được nhưng Android có thể cần USB debugging. iPhone hỗ trợ Wi-Fi hoặc USB. SMART ROOM tự thử kết nối lại camera nếu preview ngắt; nhấn C/ĐỔI CAM để đổi index. Nếu Camo dùng index khác, truyền `-CameraIndex`; nếu DirectShow không đọc preview thì thử `-CameraBackend MSMF`.

```powershell
$env:SMART_ROOM_CAMERA_INDEX = "1"  # thay bằng index Camo trên máy này
$env:SMART_ROOM_CAMERA_BACKEND = "MSMF"
```

Mở dashboard tại `http://localhost:8080/dashboard`. Nếu backend dùng cổng khác, đặt `SMART_ROOM_SERVER_URL` trước khi chạy camera:

```powershell
$env:SMART_ROOM_SERVER_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe smart_room.py
```

Camera dùng database local cùng project để nạp hồ sơ. Đổi địa chỉ backend không tự đồng bộ gallery từ một máy khác; cấu hình này hiện phục vụ camera/backend cùng máy và cùng database.

## Hành vi sau thay đổi

- Camera lấy buổi học đang mở từ backend; không tự tạo buổi hoặc tự ghi điểm danh.
- Dashboard có thể đóng buổi; khi đóng, QR check-in và camera bị từ chối cho tới khi mở buổi mới.
- Buổi đã đóng vẫn đóng sau khi backend restart; buổi mới chỉ được tạo khi giảng viên bấm mở.
- Khi backend khởi động lại, mốc bắt đầu buổi được khôi phục từ SQLite nên trạng thái đi muộn không bị đặt lại.
- Trang điện thoại kiểm tra session và QR trước khi xin quyền camera; nếu buổi bị đóng/đổi, trang khóa thao tác và dừng camera.
- Nếu mạng tạm mất, nút xác minh bị khóa tới khi backend xác nhận lại session; tải lại trang sau khi buổi đổi để quét QR mới.
- Danh sách check-in điện thoại được cập nhật khoảng mỗi 2 giây khi kết nối tốt.
- Nhận diện tên dùng YuNet/SFace; xác nhận qua nhiều lần so khớp trước khi gắn tên. Nhãn `[OK]` nghĩa sinh viên đã có điểm danh trên backend.
- Hồ sơ đã duyệt được tải lại khoảng mỗi 5 giây; khi gallery đổi, liên kết track/danh tính cũ được reset.
- Camera gửi quan sát/sự kiện trong background; server từ chối payload thuộc buổi cũ, tránh gán vào buổi mới.
- Camera lớp dùng Camo Studio làm webcam ảo của điện thoại; khi preview Camo ngắt, SMART ROOM tự thử nối lại và reset tracker trước khi nhận diện tiếp.
- Sự kiện hướng đầu chỉ ghi qua server. Mỗi event có ID ổn định khi retry; server khử trùng lặp khi cùng event được gửi lại.
- Sự kiện hướng đầu ghi một lần khi quan sát liên tục chạm ngưỡng. Duration là thời gian đo tại lúc chạm ngưỡng, không phải tổng thời lượng đến khi hồi phục.
- Nhãn “HƯỚNG CAMERA” và “LỆCH HƯỚNG KÉO DÀI” mô tả quan sát hình học; không chứng minh mức độ hiểu bài/tập trung.
- Đóng camera không đóng buổi học trên backend. Phím R xuất CSV; Q/ESC đóng camera và xuất CSV.
- Dashboard xuất CSV điểm danh chi tiết và JSON tổng hợp session; JSON chỉ có thời điểm/ID phiên cùng số lượng, không có MSSV, tên hay embedding.

## Kiểm tra thủ công

1. Chạy server, mở dashboard, ghi lại mã phiên.
2. Chạy camera: camera phải dùng cùng phiên; dashboard nhận số quan sát và FPS.
3. Check-in bằng điện thoại: danh sách camera cập nhật tên, không tạo thêm session/điểm danh.
4. Đăng ký/duyệt hồ sơ mới trên dashboard: chờ đồng bộ rồi thử nhận diện.
5. Hai người đổi chỗ/giao cắt: kiểm tra tên không bám nhầm; thiếu bằng chứng phải unknown.
6. Quay đầu đủ thời gian: dashboard có một sự kiện cho lần vượt ngưỡng, không ghi hai đường.
7. Đóng buổi: QR/check-in và camera bị từ chối; dashboard báo buổi đã đóng.
8. Mở buổi mới: camera chuyển phiên, reset trạng thái; payload cũ bị từ chối.
9. Tắt server: cửa sổ camera báo mất đồng bộ, không tự tạo phiên thay thế; khôi phục server để nhận lại trạng thái.

## Giới hạn hiện tại

### Bổ sung khi thử ảnh khuôn mặt trên điện thoại

- Camera mặc định tắt tự điểm danh. Chưa xác minh thì hiển thị `CHUA XAC MINH NGUOI THAT`, không đưa tên lên danh sách quan sát server hoặc gửi sự kiện hành vi theo tên.
- Heuristic mắt cần chuỗi mở–nhắm–mở trên các quan sát mới, đúng danh tính; nghiêng đầu/di chuyển tấm ảnh không thay thế được chuỗi mắt. Thử nhìn thẳng, nhắm mắt khoảng nửa giây rồi mở; ngưỡng hiện cần hiệu chuẩn, người đeo kính/mặt nhỏ có thể không đạt.
- Bằng chứng mắt chỉ có hiệu lực ngắn (5 giây), bị hủy khi thay danh tính hoặc mất detection. Phát hiện khung chữ nhật quanh mặt chỉ là dấu hiệu nghi màn hình, có thể nhầm đồ vật trong nền.
- Các kiểm thử tổng hợp không chứng minh khả năng chống ảnh/video ngoài thực tế. Video phát lại/deepfake và nhiễu landmark vẫn là giới hạn; cần PAD đã được đánh giá trên ảnh in, màn hình và người thật trước khi cho tự động quyết định hiện diện.
- Kiểm thử thực: người thật, ảnh tĩnh trên điện thoại đứng yên/di chuyển, ảnh mắt nhắm, mặt nhỏ/đeo kính và hai người đổi chỗ. Ghi cả chấp nhận nhầm và từ chối nhầm. Không công bố đã chặn ảnh cho đến khi chạy lại tình huống người dùng báo.

- YOLO26n đếm Head và Person riêng; nhánh YuNet/SFace đối chiếu danh tính từ hồ sơ đã duyệt. Người bị che khuất, quay lưng hoặc ở xa có thể không được phát hiện/đếm.
- Chưa có phát hiện sử dụng điện thoại hay xác định ngủ/gục được kiểm định.
- Event/check-in được lưu vào SQLite outbox cục bộ trước khi gửi; retry dùng backoff giới hạn. Event giữ `event_id`, check-in dùng khóa session/student. Message còn chờ được nạp lại sau khi camera restart; queue giới hạn 64 cho mỗi loại và báo lỗi khi đầy. Khi server trả 4xx không hồi phục, message bị loại khỏi outbox và lỗi được hiển thị.
- Camera API yêu cầu Bearer token; dashboard API yêu cầu Basic Auth. QR check-in yêu cầu token gắn với phiên hiện tại.
- Dùng `SMART_ROOM_HEAD_MODEL` để trỏ camera sang checkpoint detector đã fine-tune cục bộ. Checkpoint SCUT không được đưa vào Git do điều khoản dữ liệu chỉ cho nghiên cứu học thuật.
- Nhận diện tên chỉ đối chiếu hồ sơ đã duyệt trong database cục bộ; cơ sở dữ liệu hiện không có sinh viên thật. Tự tạo hồ sơ qua web và duyệt trên dashboard trước khi thử.
- Runtime smoke đã chạy backend trên SQLite tạm, webcam 30 frame và Camo iPhone qua camera index 1 (1280×720; 171 observation được backend nhận tại mốc kiểm tra). Toàn bộ 120 unit tests qua. Chưa chạy check-in/duyệt hồ sơ thật bằng điện thoại hoặc phiên lớp có ground truth; xem `results/app_runtime_smoke.md`.

## Kiểm thử tự động

### Chế độ giảm tải CPU

Trong `config.py`, camera hiện giới hạn ảnh xử lý ở 960 px ngang, pose ở 640 px; YOLO đầu chạy tối đa khoảng một lần mỗi 0,30 giây và nhận diện unknown cách tối thiểu 4 frame. Số FPS Camo là FPS nguồn, không phải FPS suy luận.

Đổi lại, mặt nhỏ/xa có thể khó nhận diện hơn và cập nhật đầu chậm hơn. Cần đo lại trên lớp, đặc biệt kiểm tra chớp mắt vì tốc độ lấy mẫu pose ảnh hưởng heuristic. Không tắt kiểm tra người thật để tăng tốc.

Benchmark cục bộ bằng ảnh phẳng tổng hợp (5 lượt sau warm-up), chỉ tiền xử lý + YuNet: 1920×1080 khoảng 125,6 ms/lượt, 960×540 khoảng 24,7 ms/lượt. Đây không phải FPS camera đầu cuối và không chứng minh độ chính xác trên người thật. Bộ test hiện tại có 120 test. Camo đã chạy smoke trên một người, chưa có ground truth lớp học.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Test không mở camera, không khởi tạo model và không ghi database thật.
