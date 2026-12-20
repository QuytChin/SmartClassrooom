# Kiểm toán tiêu chí chấp nhận

Ngày kiểm tra 20/12/2026. Nhãn **Đạt** chỉ dùng khi bằng chứng hiện có xác nhận phạm vi nêu trong huongdan.md.

| # | Trạng thái | Bằng chứng hiện có | Còn cần để đạt |
|---|---|---|---|
| 1. Khởi động theo README | **Đạt có giới hạn** | README có lệnh webcam/video. Clean env `.codex-build/core-clean` cài theo `requirements_demo.txt`, pip check đạt, CLI chạy video tổng hợp 8 frame ở imgsz 960. Clean env `.codex-build/pose-clean` cài `requirements_pose.txt`, pip check đạt và smoke chạy 8 frame với `--pose`. Webcam 0 đã mở 1280×720 và ghi frame/session CSV. | Chưa có video lớp thật để kiểm tra vận hành mục tiêu. |
| 2. Webcam hoặc video qua pipeline và hiển thị kết quả | **Đạt** | Webcam GUI đã chạy 16 frame rồi tự dừng. Có các lượt video synthetic chạy headless và log 8/8 frame. GUI vẽ box và thống kê count/FPS. | Chưa kiểm tra qua video lớp thật. |
| 3. Phát hiện/đếm, hướng/unknown, thống kê | **Một phần** | YOLO head detector, tracking, smoothing, ROI và CSV/session stats chạy được. Pose tích hợp tùy chọn, ghi board/other/unknown. Không có hiệu chuẩn thì trạng thái uncalibrated và toàn bộ detected head được báo unknown. | Pose không có accuracy/macro-F1 trên nhãn độc lập. SCUT validation chỉ tìm thấy 4/11.821 head-face matches ở ngưỡng mặt 24 px. Chưa hiệu chuẩn trên camera/bảng lớp hoặc xác nhận hiệu chuẩn không bị áp cho camera khác cùng độ phân giải. |
| 4. Đánh giá trên mẫu gán nhãn thủ công, truy được metric về dữ liệu/log | **Một phần** | SCUT có GT head boxes và count/AP. MOT17-09 có 18 mốc nhãn người và so sánh YOLO11n COCO person với EfficientDet Lite2. Kết quả cùng target và frame được ghi ở `results/mot17_09.md`. | Chưa có clip camera lớp mục tiêu được nhóm gán nhãn. MOT17 là cảnh phố và chỉ có 18 mốc. |
| 5. Báo cáo và slide nhất quán với source, nêu hạn chế | **Chưa đạt** | Có Markdown về benchmark, ablation, webcam, pose và model comparison. Chưa có báo cáo DOCX/PDF và slide trong source theo dõi. | Khi người dùng cho làm deliverable cuối, tạo báo cáo/slide dựa trên metric đã chốt. Hiện yêu cầu này còn mở trong mục tiêu cuối của huongdan.md. |
| 6. Không lưu/đưa lên mạng nhận dạng hoặc media riêng tư không cần thiết | **Đạt theo code và lượt thử hiện tại** | File dữ liệu nằm dưới data/ và outputs/ bị Git ignore. Webcam smoke run chỉ ghi CSV count/config, không ghi ảnh/video. Pose không ghi embedding hoặc nhận dạng. | Trước đánh giá lớp, kiểm tra cụ thể cài đặt ghi log và quyền dữ liệu của video được phép. |
| 7. Liệt kê lỗi, tính năng chưa xong, license và hướng dẫn | **Một phần** | README, docs/project_status.md, docs/model_sources.md và protocol liệt kê nhiều giới hạn. Có nguồn/license cho head weights, Lite2 và Face Landmarker. | Đồng bộ README/project_status về đối chứng MOT ngoài trời và sai khác head/person. Ghi rõ license project chưa có xác nhận của chủ sở hữu. |

## Bằng chứng cần giữ tách biệt

- SCUT-HEAD Part A là benchmark ảnh tĩnh có nhãn đầu. Nó hỗ trợ MAE/AP của head detector, không cho phép kết luận đếm người hoặc hiệu quả camera lớp.
- MOT17-09 là cảnh người đi bộ ngoài trời. Hai detector hiện cùng được chấm theo người nhìn thấy. Kết quả không đại diện cho camera lớp.
- Video synthetic 8 frame xác nhận plumbing và schema. Các frame không người với MAE=0 không phải accuracy thực nghiệm.
- Webcam cá nhân xác nhận mở camera và xử lý luồng. Không có GT nên count không phải bằng chứng chính xác.
- Bốn mặt ghép được ở ngưỡng 24 px chỉ là proposals đạt rule hình học, chưa có nhãn xác minh mặt hoặc hướng đúng.

## Kết luận

Tiêu chí 1, 2 và 6 có bằng chứng vận hành hiện tại. Tiêu chí 3, 4, 5 và 7 còn một phần. Chưa có nhãn hướng độc lập hoặc video lớp mục tiêu. Chưa có báo cáo DOCX/PDF hoặc slide theo yêu cầu hồ sơ cuối kỳ. Bằng chứng đang có chưa đủ để gọi dự án hoàn thành.
