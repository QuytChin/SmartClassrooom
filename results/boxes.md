# Đếm đúng tổng số đầu có đồng nghĩa với định vị đúng?

Trên 500 ảnh test SCUT-HEAD Part A với 17.218 nhãn đầu, YOLO11n-head đếm đúng tổng số trên 51 ảnh. Trong 35 ảnh thuộc nhóm này, số khung dư bằng số nhãn bị bỏ sót ở IoU 0,50. YOLOv8s-head gặp tình huống tương tự trên 40 trong 58 ảnh đếm đúng. Một khung lệch vị trí có thể đồng thời tạo một FP và một FN.

| Model | MAE | TP | FP | FN | Precision (%) | Recall (%) | AP50 (%) | mAP50–95 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11n | 7,346 | 10.881 | 3.224 | 6.337 | 77,14 | 63,20 | 59,12 | 23,80 |
| v8s | 8,950 | 10.837 | 2.186 | 6.381 | 83,21 | 62,94 | 59,49 | 24,95 |

11n cho MAE thấp hơn nhưng chỉ ghép đúng thêm 44 đầu và có thêm 1.038 khung dư. Vì cả hai thường đếm thiếu, khung dư có thể làm giảm sai số tổng. Nếu cần dùng khung đầu để ghép mặt, cần đánh giá riêng bước ghép.

## Cách đo và tái lập

Giữ ảnh gốc, kích thước 640, lọc ROI bật và tiling tự động. Trong mỗi ảnh, xét khung theo điểm giảm dần và ghép với nhãn còn trống có IoU lớn nhất đạt ngưỡng. Dùng trực tiếp tọa độ XML, diện tích bằng tích hai hiệu tọa độ. TP, FP, FN, precision và recall dùng IoU 0,50 trên toàn tập. AP nội suy tại 101 mức recall, lấy trung bình trên 10 ngưỡng IoU từ 0,50 đến 0,95 cách nhau 0,05 cho một lớp đầu. **AP chỉ xét dự đoán qua ngưỡng điểm 0,10** của ứng dụng. Không so trực tiếp với AP đo ở ngưỡng thấp hơn. Chưa loại trừ trùng dữ liệu huấn luyện.

```powershell
python evaluation/evaluate_scut_head.py --split test --model 11n-head.pt --confidence 0.10 --output outputs/boxes_11n.csv
python evaluation/evaluate_scut_head.py --split test --model v8s-head.pt --confidence 0.10 --output outputs/boxes_v8s.csv
```

Mỗi lệnh ghi JSON tổng hợp cạnh CSV. Lọc CSV theo `abs_error == 0` và `fp50 > 0` để đếm các ảnh có lỗi bù nhau. Thời gian chạy lần này trùng lúc cài môi trường nên không dùng để so tốc độ.
