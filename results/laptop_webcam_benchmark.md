# Benchmark webcam laptop

Ngày kiểm tra 21/12/2026. Môi trường Windows 11, Intel Core i7-13620H, RAM 16 GB, Intel UHD.

## Phần cứng camera

Camera index 0 mở được qua DSHOW. Driver trả frame 1280×720 ở khoảng 30 FPS; yêu cầu 1920×1080 cũng trả 1280×720. Index 1–5 không mở được trong lần quét. SMART ROOM dùng width cap xử lý 960 px; demo detector có thể chạy 640/960.

## Smoke test

YOLO26n hai lớp mở camera 0 ở 1280×720 và chạy 90 frame ở imgsz 640, confidence 0,15. Log ghi không có head box và tracked count bằng 0; ảnh camera gần như đen/ít thông tin trong lượt trước đó. Không có nhãn về số người có mặt trong khung nên không thể kết luận đây là false negative hay cảnh không có người.

Benchmark PyTorch trên 100 ảnh tĩnh cho detector khoảng 18,9 ảnh/s khi tính cả run chưa warm-up, nhưng không phải camera end-to-end. Không có video webcam 4–5 người đã gán nhãn và chưa xác nhận Camo. Webcam 4–5 người: **NOT VERIFIED**; không dùng smoke test làm độ chính xác.

## Cần dữ liệu tiếp theo

Muốn xác nhận mục tiêu cần clip ngắn được phép dùng với 4–5 người, ground truth Head/Person trên cùng frame, cùng camera/ánh sáng/góc đặt; cần tách clip validation và test theo thời gian/người. Chưa yêu cầu iPhone/Camo ở phase laptop webcam.

## Smoke test bổ sung — 21/12/2026

Mở webcam index 0 bằng DirectShow, đặt yêu cầu 1280×720 và xử lý 60 frame với YOLO26n baseline, imgsz 640, confidence 0,15, original preprocessing. Camera trả 1280×720; detector latency trung bình 37,03 ms/frame. Lượt này có 0 Head box và 0 Person box ở cả 60 frame. Không lưu ảnh hoặc video. Vì không có ground truth và không xác nhận được người có mặt trong khung hình, không kết luận đây là bỏ sót và không tính accuracy. Kết quả chỉ xác nhận webcam mở và pipeline inference chạy liên tục.
