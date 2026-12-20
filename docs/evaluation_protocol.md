# Quy trình đánh giá

## Dữ liệu và nhãn

Git chưa có ground truth cho video mục tiêu. Máy hiện tại có bản SCUT-HEAD Part A cục bộ, dùng annotation XML do tác giả cung cấp cho benchmark ảnh tĩnh. Trước khi đo video lớp, chỉ thu clip ngắn khi người tham gia đồng ý. Dùng camera cố định; ghi điều kiện sáng, khoảng cách thực tế và che khuất. Lấy frame theo lịch định trước, đếm thủ công số đầu/người nhìn thấy trên cùng frame. Chia train/validation/test theo phiên quay, không chia frame liền nhau giữa các tập. Manifest chỉ lưu mã clip cục bộ, timestamp, điều kiện và nhãn tổng hợp; không commit video/ảnh riêng tư.

Quy tắc count, hướng và nhãn unknown được ghi trong [`labeling_protocol.md`](labeling_protocol.md). Đây là quy trình tương lai; chưa có dữ liệu tự thu phù hợp để áp dụng.

Exact Count Rate là tỷ lệ frame có `count_pred == count_gt`. Counting Accuracy được tính riêng theo mỗi frame: `max(0, 1 - abs(count_pred - count_gt) / max(count_gt, 1)) * 100`, rồi lấy trung bình. `MAE = mean(abs(count_pred - count_gt))`. Báo số frame và MAE theo điều kiện. FPS đo trên cùng thiết bị, video, độ phân giải và cấu hình; nêu rõ thời gian có/không tính đọc và hiển thị. `ΔMAE = MAE(gốc) - MAE(phương án)`; `ΔFPS = FPS(phương án) - FPS(gốc)`. So model phải dùng cùng `target` (`heads` hoặc `visible_people`), frame, vùng quan sát và nhãn. Đầu và người là hai target khác nhau.

Công cụ gán nhãn lấy mẫu ở frame 1 rồi cách nhau một giây theo FPS khai báo trong container. Timestamp là `(frame - 1) / FPS`, không phải timestamp nhúng trong file. Ghi nhận VFR nếu có; không dùng lịch cố định này cho video variable frame rate. Nhấn Esc tạo marker incomplete và file không được đem tính metric. Một mẫu mơ hồ được lưu `min_count`/`max_count` nhưng bị bỏ khỏi MAE chính, đồng thời tổng số loại ra phải báo cùng kết quả.

## So sánh

Chạy từng cấu hình trên đúng cùng frame và nhãn: `original`, Gaussian 3×3, Gaussian 5×5, Gamma (γ=0.85), CLAHE (clip limit=1.5/grid 8×8), adaptive. Giữ model, confidence, NMS và `imgsz` cố định khi đo preprocessing. Chọn confidence trên validation (SCUT Part A `val.txt`) rồi giữ nguyên cho test (`test.txt`); grid đã thử chọn 0,10 cho v8s ở `imgsz=640`. Evaluator đặt confidence mặc định 0,10 và `imgsz=640` nhưng khuyến nghị truyền rõ `--confidence`/`--imgsz` để tái lập. Ghi version model và nguồn weights. Dùng `evaluation/evaluate_counts.py labels.csv run_original.csv run_clahe.csv` cho log của ứng dụng video. Chỉ so sánh EfficientDet Lite2 nếu pipeline TFLite tạo được box tương thích và chạy trên cùng tập; nếu không, ghi chưa so sánh.

## Hướng đầu

Có tool gán nhãn per-head (`evaluation/label_orientation.py`), per-head prediction log (`--pose-log`) và evaluator `evaluation/evaluate_orientation.py`. Evaluator ghép box thủ công với box dự đoán theo IoU, tính accuracy/macro-F1 cho `board`/`other` trên GT xác định; dự đoán unknown tính là lỗi; GT unknown, model unknown rate, missed heads và unmatched predictions báo riêng. Chưa có nhãn hướng thực tế, nên hiện chưa có accuracy/macro-F1 đo được. Calibration camera/bảng và ngưỡng phải chốt trên validation trước khi mở test. Không lưu danh tính hoặc liên kết track qua phiên.

## Kết quả hiện có

Mọi con số phải truy ngược được đến manifest, lệnh, config và log. Benchmark SCUT-HEAD Part A đã đo trên test split 500 ảnh với annotation có sẵn; số liệu và cách diễn giải nằm trong `results/README.md` và `results/scut_head_part_a_test.json`. Đây chưa phải tập video lớp được nhóm tự gán nhãn thủ công. Chưa có kết quả camera mục tiêu hoặc nhãn hướng; các bảng tương ứng tiếp tục để trống.
