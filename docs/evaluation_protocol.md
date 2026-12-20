# Quy trình đánh giá (chưa có kết quả)

## Dữ liệu và nhãn

Không có dữ liệu ground truth trong repo. Trước khi đo, thu các clip ngắn chỉ khi người tham gia đồng ý. Dùng camera cố định; ghi điều kiện sáng, khoảng cách thực tế và che khuất. Lấy frame theo lịch định trước, đếm thủ công số đầu/người nhìn thấy trên cùng frame. Chia train/validation/test theo phiên quay, không chia frame liền nhau giữa các tập. Manifest chỉ lưu mã clip cục bộ, timestamp, điều kiện và nhãn tổng hợp; không commit video/ảnh riêng tư.

Đếm đúng là `count_pred == count_gt` tại frame đã chọn. `MAE = mean(abs(count_pred - count_gt))`. Báo số frame và MAE theo điều kiện. FPS đo trên cùng thiết bị, video, độ phân giải và cấu hình; nêu rõ thời gian có/không tính đọc và hiển thị. `ΔMAE = MAE(gốc) - MAE(phương án)`; `ΔFPS = FPS(phương án) - FPS(gốc)`.

## So sánh

Chạy từng cấu hình trên đúng cùng frame và nhãn: ảnh gốc, Gaussian 3×3, Gaussian 5×5, Gamma (ghi gamma), CLAHE (ghi clip limit/grid), và tổ hợp chỉ khi từng nhánh đã có kết quả. Giữ model, confidence, NMS, input size cố định. Ghi version model và nguồn weights. Chỉ so sánh EfficientDet Lite2 nếu pipeline TFLite tạo được box tương thích và chạy trên cùng tập; nếu không, ghi chưa so sánh.

## Hướng đầu

Chưa có hiệu chuẩn camera/bảng và nhãn hướng. Không hiển thị phân loại hướng như kết quả đã đo. Khi có dữ liệu được đồng ý, định nghĩa nhãn quan sát được (về bảng / hướng khác / không xác định), gán nhãn độc lập theo frame, hiệu chỉnh ngưỡng trên validation, báo accuracy, macro-F1 và unknown rate trên test giữ riêng. Không lưu danh tính hoặc liên kết track qua phiên.

## Báo cáo số liệu

Mọi con số phải truy ngược được đến manifest, lệnh, config và log. Hiện chưa có metric nào được đo; bảng đề cương giữ trống cho tới khi có dataset hợp lệ.
