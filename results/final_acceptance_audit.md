# Kiểm toán tiêu chí chấp nhận

Ngày kiểm tra 20/12/2026. Nhãn **Đạt** chỉ dùng khi bằng chứng hiện có xác nhận phạm vi nêu trong huongdan.md.

| # | Trạng thái | Bằng chứng hiện có | Còn cần để đạt |
|---|---|---|---|
| 1. Khởi động theo README | **Đạt có giới hạn** | README có lệnh webcam/video. Clean env `.codex-build/core-clean` cài theo `requirements_demo.txt`, pip check đạt, CLI chạy video tổng hợp 8 frame ở imgsz 960. Clean env `.codex-build/pose-clean` cài `requirements_pose.txt`, pip check đạt và smoke chạy 8 frame với `--pose`. Webcam 0 đã mở 1280×720 và ghi frame/session CSV. | Chưa có video lớp thật để kiểm tra vận hành mục tiêu. |
| 2. Webcam hoặc video qua pipeline và hiển thị kết quả | **Đạt** | Webcam GUI đã chạy 16 frame rồi tự dừng. Có các lượt video synthetic chạy headless và log 8/8 frame. GUI vẽ box và thống kê count/FPS. | Chưa kiểm tra qua video lớp thật. |
| 3. Phát hiện/đếm, hướng/unknown, thống kê | **Một phần** | YOLO head detector, tracking, smoothing, ROI và CSV/session stats chạy được. Pose có per-head log và unknown. Có manual annotation tool cùng IoU evaluator cho accuracy/macro-F1. Cơ sở canonical +Z được đối chiếu với model gốc và uniform scale được loại trước khi lấy hướng. Trên SCUT chỉ 4/11.821 proposals ghép mặt ở ngưỡng 24 px và chưa xác minh đúng. | Chưa có accuracy/macro-F1 đo trên video lớp; chưa validation kết quả board/other bằng calibration profile và nhãn độc lập ở camera thực tế. |
| 4. Đánh giá trên mẫu gán nhãn thủ công, truy được metric về dữ liệu/log | **Đạt có giới hạn** | SCUT test có 500 ảnh với head boxes do tác giả dataset gán; MOT17-09 có 18 mốc annotated và so sánh YOLO11 COCO person với EfficientDet Lite2. Metrics gắn với nguồn dữ liệu, cấu hình và kết quả trong `results/`. | Chưa có nhãn video camera lớp mục tiêu. SCUT là ảnh tĩnh ngoài miền; MOT17 là phố ngoài trời, không đại diện lớp học. |
| 5. Báo cáo và slide nhất quán với source | **Tạm hoãn theo chỉ đạo hiện tại** | Có báo cáo dữ liệu/benchmark dạng Markdown và audit nhất quán với kết quả đã đo. | Chưa làm DOCX/PDF, slide hoặc ZIP; làm ở giai đoạn người dùng yêu cầu hồ sơ cuối kỳ. |
| 6. Không lưu/đưa lên mạng nhận dạng hoặc media riêng tư không cần thiết | **Đạt theo code và lượt thử hiện tại** | File dữ liệu nằm dưới data/ và outputs/ bị Git ignore. Webcam smoke run chỉ ghi CSV count/config, không ghi ảnh/video. Pose không ghi embedding hoặc nhận dạng. | Trước đánh giá lớp, kiểm tra cụ thể cài đặt ghi log và quyền dữ liệu của video được phép. |
| 7. Liệt kê lỗi, tính năng chưa xong, license và hướng dẫn | **Một phần** | README, docs/project_status.md, docs/model_sources.md và protocol liệt kê giới hạn. Có nguồn/license model và lệnh chạy chính. | License tổng thể repo chưa được chủ sở hữu xác nhận. Điều khoản phân phối SCUT/MOT cần kiểm tra trước khi đóng gói dữ liệu. |

## Bằng chứng cần giữ tách biệt

- SCUT-HEAD Part A là benchmark ảnh tĩnh có nhãn đầu. Nó hỗ trợ MAE/AP của head detector, không cho phép kết luận đếm người hoặc hiệu quả camera lớp.
- MOT17-09 là cảnh người đi bộ ngoài trời. Hai detector hiện cùng được chấm theo người nhìn thấy. Kết quả không đại diện cho camera lớp.
- Video synthetic 8 frame xác nhận plumbing và schema. Các frame không người với MAE=0 không phải accuracy thực nghiệm.
- Webcam cá nhân xác nhận mở camera và xử lý luồng. Không có GT nên count không phải bằng chứng chính xác.
- Bốn mặt ghép được ở ngưỡng 24 px chỉ là proposals đạt rule hình học, chưa có nhãn xác minh mặt hoặc hướng đúng.

## Kết luận

Tiêu chí 1, 2 và 6 có bằng chứng vận hành hiện tại; tiêu chí 4 đạt có giới hạn trên annotation công khai. Tiêu chí 3 và 7 còn một phần. Tiêu chí 5 đang được hoãn theo yêu cầu hiện tại: tiếp tục phát triển code và báo cáo dữ liệu Markdown trước. Chưa có nhãn hướng độc lập hoặc video lớp mục tiêu; kết quả công khai ngoài miền không chứng minh độ chính xác trong lớp. Bằng chứng hiện tại chưa đủ để gọi dự án hoàn thành.
