# Đối chứng đếm người trên cùng video

Đã chạy YOLO11n-head và EfficientDet Lite2 float32 qua 8 frame tổng hợp trống ở 640×360. Cả hai trả về 0 ở từng frame. Trên 10 ảnh đầu theo thứ tự val.txt của SCUT-HEAD Part A, số phát hiện lớp person của Lite2 tại ngưỡng 0,25 lần lượt là 10, 7, 1, 9, 0, 8, 8, 1, 9, 2. Đây là kiểm tra thực thi. SCUT chỉ có nhãn đầu nên chưa tính MAE người hoặc kết luận model nào tốt hơn.

## Quy trình với video đã được phép

Gán nhãn trước khi xem dự đoán. Mỗi người thật phân biệt được qua đầu hoặc thân tính một lần, kể cả khi một phần bị che. Bỏ hình trên poster, phản chiếu và màn hình. Dùng khoảng min-max khi không rõ. Giữ toàn khung hình để tránh khác biệt giữa vị trí tâm đầu và tâm thân. Tách các phiên validation và test. Không đổi nhãn đếm đầu có sẵn sang nhãn người.

```powershell
python -m pip install -r requirements_pose.txt
python -X utf8 evaluation/label_video.py data/test.mp4 outputs/people.csv --session 12 --split test --target visible_people
python -X utf8 -m evaluation.compare_detectors data/test.mp4 outputs/people.csv outputs/paired --head-threshold 0.10 --body-threshold 0.25
```

Hai ngưỡng trên là cấu hình thử. Chọn riêng trên validation trước khi đánh giá chính thức. Mỗi frame có nhãn được giải mã một lần, chuyển sang RGB rồi lần lượt chạy hai model trên cùng ảnh, không tracking. YOLO dùng imgsz 640, lọc ROI và tiling tự động. Lite2 dùng đầu vào nội bộ 448×448. FPS đo thời gian gọi từng detector, gồm lần gọi đầu và hậu xử lý, loại thời gian đọc file. Đọc hai log CSV và comparison.md trong thư mục mới. Mẫu mơ hồ bị loại khỏi metric cả hai bên.
