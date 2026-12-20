# SMART ROOM — Hướng dẫn Chạy Hệ Thống (Bản Chốt Bảo Vệ)

Khóa QR lấy từ biến môi trường `SMART_ROOM_QR_SECRET`; nếu không đặt, server tạo khóa ngẫu nhiên mỗi lần khởi động. Sau khi khởi động lại, hãy quét QR mới. Không đưa khóa thực tế vào Git.

Hệ thống gồm **3 cửa sổ Terminal** chạy song song tại thư mục `D:\tool\THIRD YEAR\XLAS\SmartClassrooom`:

---

## Bước 0 — Tải công cụ tạo link HTTPS cho điện thoại (Chỉ chạy 1 lần duy nhất)
Mở 1 cửa sổ PowerShell tại thư mục project và chạy:
```powershell
Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile "cloudflared.exe"
```
*(Sau lệnh này sẽ có sẵn file `cloudflared.exe` ngay trong thư mục project, những lần sau không cần tải lại.)*

---

## Bước 1 — Mở Terminal 1: Chạy Backend Server (Dashboard + Check-in 1:1)
```powershell
.\.venv\Scripts\python.exe server.py
```
- **Giữ nguyên cửa sổ này mở** (tuyệt đối không tắt).
- Mở trình duyệt trên laptop vào: **http://localhost:8080/dashboard** *(không bấm link `0.0.0.0:8080`)*.

---

## Bước 2 — Mở Terminal 2: Tạo link HTTPS cho điện thoại quét QR
```powershell
.\cloudflared.exe tunnel --url http://localhost:8080
```
1. Chờ 3–5 giây sẽ hiện ra 1 đường link dạng: `https://xxxx-xxxx.trycloudflare.com`
2. Bôi đen link đó rồi bấm **`Ctrl + Shift + C`** (hoặc **chuột phải**) để copy.
   > **Lưu ý cực quan trọng:** KHÔNG bấm `Ctrl + C` trong cửa sổ Terminal 2 vì `Ctrl + C` sẽ tắt mất tunnel!
3. Quay sang trình duyệt laptop (`http://localhost:8080/dashboard`), dán link `https://...trycloudflare.com` vào ô phía trên mã QR → bấm **Lưu**.
4. Khi khung cảnh báo màu đỏ tắt đi → lấy **điện thoại Android / iPhone** quét mã QR trên màn hình để:
   - **Đăng ký khuôn mặt mới** (xong lên Dashboard bấm nút **Duyệt**).
   - **Check-in Điểm danh 1:1** (nhìn thẳng vào khung tròn + **chớp mắt rõ 1 lần**).

---

## Bước 3 — Mở Terminal 3: Chạy Camera Toàn Lớp (Đếm sĩ số + Nhận diện + Tập trung)
*(Lưu ý: Đóng tab `/checkin` trên laptop nếu có mở trước đó để nhả webcam cho chương trình này; điện thoại vẫn dùng `/checkin` bình thường).*
```powershell
.\.venv\Scripts\python.exe smart_room.py
```

### Các phím điều khiển trên cửa sổ Camera lớp:
- **`E`** (hoặc nút `DANG KY SV`): Đăng ký nhanh khuôn mặt sinh viên mới ngay trên cam lớp.
- **`A`**: Bật / Tắt chế độ **Camera lớp tự động điểm danh** (`ON` / `OFF - Chỉ quan sát`).
- **`D`**: Bật / Tắt cửa sổ **Debug Pipeline Xử lý ảnh số Chương 5** (4 ô trực quan: Ảnh gốc → CIELAB Gamma+CLAHE → Sobel + Adaptive Threshold + Morphology → Aligned `112x112` + Laplacian/Cosine).
- **`S` / `Space`**: Chụp khung hình hiện tại & quét chi tiết toàn lớp.
- **`I`**: Nạp ảnh lớp học từ máy tính (hỗ trợ tên file tiếng Việt).
- **`C`**: Đổi camera (chuyển giữa webcam laptop và camera điện thoại Camo).
- **`F`**: Bật / Tắt toàn màn hình.
- **`R`**: Xuất ngay báo cáo điểm danh ra file CSV.
- **`Q` / `ESC`**: Đóng camera lớp và lưu báo cáo CSV vào thư mục `outputs/`.

---

## Cách khởi động lại từ đầu khi bị tắt nhầm
1. Vào từng Terminal đang treo bấm **`Ctrl + C`** để dừng hẳn.
2. Chạy lại lần lượt **Bước 1 → Bước 2 (copy link mới dán lại lên Dashboard) → Bước 3**.
