# SMART ROOM — check-in điện thoại và camera lớp

## Cách chạy

Tại thư mục project, mở ba terminal PowerShell. Backend mặc định chỉ nghe trên máy local.

```powershell
# Terminal 1: backend và web (cổng mặc định hiện tại là 8080)
.\.venv\Scripts\python.exe server.py
```

Server in ra `SMART_ROOM_ADMIN_TOKEN` và `SMART_ROOM_CAMERA_TOKEN` nếu chưa cấu hình sẵn. Giữ hai mã này riêng tư. Dashboard đăng nhập Basic Auth với username `teacher` và admin token làm password. Không đặt token vào ảnh chụp hoặc commit vào Git.

```powershell
# Terminal 2: tạo link public tạm cho điện thoại
.\cloudflared.exe tunnel --url http://localhost:8080
```

Dán URL `https://...trycloudflare.com` lên dashboard và bấm Lưu; điện thoại quét QR. Dữ liệu điện thoại đi qua tunnel. Chỉ dùng tunnel trong buổi thử có kiểm soát, đóng tunnel sau khi xong.

```powershell
# Terminal 3: camera lớp; dùng token vừa in ở Terminal 1
$env:SMART_ROOM_CAMERA_TOKEN = "<camera-token>"
.\.venv\Scripts\python.exe smart_room.py
```

Mở dashboard tại `http://localhost:8080/dashboard`. Camo phải hiện hình trong Camo Studio; trong cửa sổ SMART ROOM nhấn C hoặc ĐỔI CAM để chọn camera điện thoại. Nếu backend dùng cổng khác, đặt `SMART_ROOM_SERVER_URL` trước khi chạy camera:

```powershell
$env:SMART_ROOM_SERVER_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe smart_room.py
```

Camera dùng database local cùng project để nạp hồ sơ. Đổi địa chỉ backend không tự đồng bộ gallery từ một máy khác; cấu hình này hiện phục vụ camera/backend cùng máy và cùng database.

## Hành vi sau thay đổi

- Camera lấy buổi học đang mở từ backend; không tự tạo buổi hoặc tự ghi điểm danh.
- Danh sách check-in điện thoại được cập nhật khoảng mỗi 2 giây khi kết nối tốt.
- Nhận diện tên dùng YuNet/SFace; xác nhận qua nhiều lần so khớp trước khi gắn tên. Nhãn `[OK]` nghĩa sinh viên đã có điểm danh trên backend.
- Hồ sơ đã duyệt được tải lại khoảng mỗi 5 giây; khi gallery đổi, liên kết track/danh tính cũ được reset.
- Camera gửi quan sát/sự kiện trong background; server từ chối payload thuộc buổi cũ, tránh gán vào buổi mới.
- Sự kiện hành vi chỉ ghi qua server, không ghi thêm lần nữa trực tiếp từ camera.
- Nhãn “HƯỚNG CAMERA” và “LỆCH HƯỚNG KÉO DÀI” mô tả quan sát; không chứng minh mức độ hiểu bài/tập trung.
- Đóng camera không đóng buổi học trên backend. Phím R xuất CSV; Q/ESC đóng camera và xuất CSV.

## Kiểm tra thủ công

1. Chạy server, mở dashboard, ghi lại mã phiên.
2. Chạy camera: camera phải dùng cùng phiên; dashboard nhận số quan sát và FPS.
3. Check-in bằng điện thoại: danh sách camera cập nhật tên, không tạo thêm session/điểm danh.
4. Đăng ký/duyệt hồ sơ mới trên dashboard: chờ đồng bộ rồi thử nhận diện.
5. Hai người đổi chỗ/giao cắt: kiểm tra tên không bám nhầm; thiếu bằng chứng phải unknown.
6. Quay đầu đủ thời gian: dashboard có một sự kiện cho lần vượt ngưỡng, không ghi hai đường.
7. Mở buổi mới: camera chuyển phiên, reset trạng thái; payload cũ bị từ chối.
8. Tắt server: cửa sổ camera báo mất đồng bộ, không tự tạo phiên thay thế; khôi phục server để nhận lại trạng thái.

## Giới hạn hiện tại

### Bổ sung khi thử ảnh khuôn mặt trên điện thoại

- Camera mặc định tắt tự điểm danh. Chưa xác minh thì hiển thị `CHUA XAC MINH NGUOI THAT`, không đưa tên lên danh sách quan sát server hoặc gửi sự kiện hành vi theo tên.
- Heuristic mắt cần chuỗi mở–nhắm–mở trên các quan sát mới, đúng danh tính; nghiêng đầu/di chuyển tấm ảnh không thay thế được chuỗi mắt. Thử nhìn thẳng, nhắm mắt khoảng nửa giây rồi mở; ngưỡng hiện cần hiệu chuẩn, người đeo kính/mặt nhỏ có thể không đạt.
- Bằng chứng mắt chỉ có hiệu lực ngắn (5 giây), bị hủy khi thay danh tính hoặc mất detection. Phát hiện khung chữ nhật quanh mặt chỉ là dấu hiệu nghi màn hình, có thể nhầm đồ vật trong nền.
- Các kiểm thử tổng hợp không chứng minh khả năng chống ảnh/video ngoài thực tế. Video phát lại/deepfake và nhiễu landmark vẫn là giới hạn; cần PAD đã được đánh giá trên ảnh in, màn hình và người thật trước khi cho tự động quyết định hiện diện.
- Kiểm thử thực: người thật, ảnh tĩnh trên điện thoại đứng yên/di chuyển, ảnh mắt nhắm, mặt nhỏ/đeo kính và hai người đổi chỗ. Ghi cả chấp nhận nhầm và từ chối nhầm. Không công bố đã chặn ảnh cho đến khi chạy lại tình huống người dùng báo.

- Pipeline chính vẫn đếm khuôn mặt; người quay lưng/bị che khuất có thể không được đếm. Chưa tích hợp YOLO đầu/thân vào cửa sổ này.
- Chưa có phát hiện sử dụng điện thoại hay xác định ngủ/gục được kiểm định.
- Duration sự kiện hiện là thời gian đạt ngưỡng cảnh báo, không phải tổng thời gian toàn bộ hành vi. Chưa có sự kiện start/end đầy đủ.
- Hàng đợi sự kiện giới hạn 64; chưa lưu bền hoặc retry event tự động khi lỗi vì chưa có khóa idempotency. Lỗi được in console và hiển thị trạng thái đồng bộ; mất mạng có thể mất sự kiện.
- Camera API yêu cầu Bearer token; dashboard API yêu cầu Basic Auth. QR check-in yêu cầu token gắn với phiên hiện tại.
- Dùng `SMART_ROOM_HEAD_MODEL` để trỏ camera sang checkpoint detector đã fine-tune cục bộ. Checkpoint SCUT không được đưa vào Git do điều khoản dữ liệu chỉ cho nghiên cứu học thuật.
- Nhận diện tên chỉ đối chiếu hồ sơ đã duyệt trong database cục bộ; cơ sở dữ liệu hiện không có sinh viên thật. Tự tạo hồ sơ qua web và duyệt trên dashboard trước khi thử.
- Chưa kiểm thử đầu cuối với camera Camo/điện thoại thực trong lượt này.
- Đã kiểm thử hợp đồng bằng mock và kiểm tra cú pháp; chưa mở camera hoặc chạy phiên check-in thực trong lượt sửa này.

## Kiểm thử tự động

### Chế độ giảm tải CPU

Trong `config.py`, camera hiện giới hạn ảnh xử lý ở 960 px ngang, pose ở 640 px; YOLO đầu chạy tối đa khoảng một lần mỗi 0,30 giây và nhận diện unknown cách tối thiểu 4 frame. Số FPS Camo là FPS nguồn, không phải FPS suy luận.

Đổi lại, mặt nhỏ/xa có thể khó nhận diện hơn và cập nhật đầu chậm hơn. Cần đo lại trên lớp, đặc biệt kiểm tra chớp mắt vì tốc độ lấy mẫu pose ảnh hưởng heuristic. Không tắt kiểm tra người thật để tăng tốc.

Benchmark cục bộ bằng ảnh phẳng tổng hợp (5 lượt sau warm-up), chỉ tiền xử lý + YuNet: 1920×1080 khoảng 125,6 ms/lượt, 960×540 khoảng 24,7 ms/lượt. Đây không phải FPS camera đầu cuối và không chứng minh độ chính xác trên người thật. Bộ 13 test đã đạt sau thay đổi.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Test không mở camera, không khởi tạo model và không ghi database thật.
