# Khả năng ghép mặt với đầu

Trên 400 ảnh validation SCUT-HEAD Part A, YOLO11n-head phát hiện 11.821 vùng đầu với ảnh gốc, confidence 0,10 và imgsz 640. MediaPipe chạy ở chế độ IMAGE, tối đa 8 mặt, ngưỡng phát hiện và hiện diện 0,70.

| Cách quét | Cạnh mặt tối thiểu (px) | Mặt đạt điều kiện | Ghép duy nhất | Ảnh có ghép | Trung vị ms/ảnh |
|---|---:|---:|---:|---:|---:|
| Toàn ảnh | 48 | 0 | 0 | 0 | 3,197 |
| Vùng đầu | 48 | 0 | 0 | 0 | 0,046 |
| Vùng đầu | 24 | 4 | 4 | 4 | 0,058 |

Mỗi ảnh chọn tối đa 8 vùng đầu có điểm cao nhất trong số các vùng có hai cạnh từ 48 px. Mở rộng mỗi phía thêm 1/3 cạnh dài trước khi quét. Thời gian tính cả bước chọn vùng và ghép, loại thời gian YOLO. Ảnh không có vùng đủ lớn bỏ qua MediaPipe nên trung vị thấp. Hạ ngưỡng mặt xuống 24 px chỉ ghép được 4/11.821 vùng (0,034%). Chưa có nhãn mặt hoặc hướng để biết bốn kết quả đó đúng hay sai. App giữ quét toàn ảnh ở 48 px, mặc định tắt. Chưa đủ cơ sở sử dụng để thống kê hướng cho lớp đông ở độ phân giải này.

```powershell
python -m evaluation.pose_coverage --full-frame
python -m evaluation.pose_coverage
python -m evaluation.pose_coverage --min-face-px 24
```

CSV tương ứng trong outputs là pose_coverage.csv, pose_crops.csv và pose_crops_24.csv.

## Hiệu chuẩn và đọc log

Lấy một mẫu mỗi 5 frame trong tối đa 600 frame đầu mỗi clip. Cần ít nhất 10 mẫu có đúng một mặt đạt điều kiện mỗi nhóm. Code bỏ uniform scale khỏi khối 3×3 rồi lấy cột thứ ba làm vector +Z của canonical face trong runtime space. Cơ sở hình học: MediaPipe nói ma trận ánh xạ canonical face sang runtime face; OBJ canonical đặt landmark đầu mũi ở Z≈7,48 cm và một số điểm má ở Z≈3–4 cm, nên +Z hướng ra phía trước mặt ([Face Transform](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/face_mesh.md), [canonical face model](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj)). Unit test xác nhận xử lý đúng scale đồng nhất và loại transform scale không đồng đều. Chuẩn hóa trung vị từng tọa độ của nhóm về bảng làm hướng chuẩn. Góc lệch tính bằng arccos tích vô hướng hai vector đơn vị, đổi sang độ. Hai biên là phân vị 90% của góc về bảng và 10% của góc hướng khác. Nếu khoảng cách hai biên dưới 5 độ thì từ chối cấu hình. Đây là quy tắc thử nghiệm, chưa kiểm chứng accuracy trên lớp. Google cũng mô tả matrix là canonical-to-observed pose transform ([Face Landmarker output](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python)). Việc diễn giải board/other vẫn phụ thuộc góc camera, clip hiệu chuẩn và nhãn độc lập.

Mỗi mặt cần ít nhất 70% diện tích khung mặt nằm trong đúng một khung đầu và đầu đó chỉ ghép một mặt. Góc dưới hoặc bằng biên thấp vào nhóm về bảng, từ biên cao trở lên vào nhóm khác. Khoảng giữa, ghép mơ hồ, thiếu hiệu chuẩn hoặc sai kích thước đều vào nhóm chưa rõ. Tổng board_count, other_count và unknown_count bằng detected_count trước làm mượt. unknown_rate để trống khi không phát hiện đầu. Tỷ lệ cả phiên bằng tổng unknown_count chia tổng detected_count nếu mẫu số dương. Mỗi đầu có thể xuất hiện trong nhiều frame.

Video tổng hợp 8 frame không có người chạy được với --pose, trạng thái uncalibrated. Chưa đo accuracy hoặc macro-F1 hướng trên video có nhãn.

## Per-head labels and evaluation

App có thể xuất box và nhãn pose từng head bằng `--pose-log`; mode off, uncalibrated, size mismatch, thiếu mặt hoặc góc trong dải unknown đều ghi `unknown`. [label_orientation.py](../evaluation/label_orientation.py) cho người gán vẽ mỗi head box và chọn board/other/unknown trên cùng frame; tool không hiển thị model detections. [evaluate_orientation.py](../evaluation/evaluate_orientation.py) ghép GT/pred box theo IoU 0.5, tính accuracy và macro-F1 cho GT board/other, và báo unknown GT, model unknown, detection miss cùng unmatched predictions riêng.

Smoke test mới chạy 8 frame synthetic với pose clean environment. Video không có đầu nên `pose_instances_smoke.csv` chỉ có header; đây chỉ xác nhận pose-log plumbing, không có metric hướng. Chưa có nhãn video lớp hoặc kiểm chứng GUI box-drawing trên clip lớp.
