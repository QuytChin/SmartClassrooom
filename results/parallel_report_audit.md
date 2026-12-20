# Kiểm tra đồng bộ tài liệu và báo cáo

Cập nhật 20/12/2026. Phạm vi hiện hành là code và dữ liệu phân tích Markdown. Slide, DOCX/PDF và ZIP nộp được hoãn theo chỉ đạo mới nhất của người dùng.

## Trạng thái đã xác minh

- MOT17-09 có 18 frame gán nhãn chính thức. Kết quả so sánh YOLO11 COCO person với EfficientDet Lite2 nằm trong `mot17_09.md`. Đây là phố ngoài trời, không đại diện lớp học. Tốc độ là phép đo tuần tự không warm-up.
- SCUT Part A có 500 ảnh test cho head count/AP và 400 ảnh validation cho ablation. Đây là ảnh tĩnh ngoài camera mục tiêu.
- MediaPipe chạy được nhưng độ phủ mặt ghép với head detector thấp. Ở 24 px chỉ có 4/11.821 proposals và chưa có nhãn để xác minh độ đúng.
- App, evaluator, blind sampler, count/orientation labelers, pose instance log và pose evaluator có code. Suite gần nhất có 29 test đạt trên hai môi trường sạch; test matrix pose có thêm trường hợp uniform/non-uniform scale.
- SCUT và MOT17 có annotation do tác giả dataset cung cấp, đáp ứng điều kiện đánh giá trên mẫu gán nhãn thủ công với giới hạn ngoài miền. Chưa có nhãn do nhóm tạo từ video camera lớp mục tiêu.
- Clean install `requirements_demo.txt` và `requirements_pose.txt` đã chạy trong hai môi trường riêng; `pip check` đạt. GUI gán nhãn chưa được kiểm tra thao tác end-to-end.
- Chưa có video camera lớp được người tham gia đồng ý và ground truth do nhóm tạo. Accuracy thực tế đếm lớp và metric hướng vẫn chưa đo.

## Tài liệu chính

README mô tả chạy app, gán nhãn, vùng quan sát, smoothing, hướng thử nghiệm, giới hạn và link tới MOT17. `docs/project_status.md` ghi phases, kết quả và blocker. `results/final_acceptance_audit.md` đánh dấu tiêu chí chưa đạt. Các bảng đề cương tiếp tục để trống cho tới khi có kết quả đúng phạm vi.

## Còn thiếu

1. Video lớp đã được phép sử dụng, nhãn count theo frame và nhãn hướng độc lập.
2. Kiểm tra GUI annotation trên clip thật và đối chiếu timestamp/cấu hình nguồn.
3. Xác nhận cài đặt lưu trữ với clip lớp mục tiêu.
4. Theo dõi license của model và dependency khi đóng gói.

Không dùng kết quả MOT17 để tuyên bố hiệu năng trong lớp. Không trình bày pose như đã đạt accuracy.
