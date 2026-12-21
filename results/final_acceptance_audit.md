# Kiểm toán tiêu chí chấp nhận

Ngày kiểm tra 21/12/2026. Nhãn **Đạt** chỉ dùng khi bằng chứng hiện có xác nhận phạm vi nêu trong huongdan.md.

| # | Trạng thái | Bằng chứng hiện có | Còn cần để đạt |
|---|---|---|---|
| 1. Khởi động theo README | **Đạt có giới hạn** | README có lệnh webcam/video. Clean env `.codex-build/core-clean` cài theo `requirements_demo.txt`, pip check đạt, CLI chạy video tổng hợp 8 frame ở imgsz 960. Clean env `.codex-build/pose-clean` cài `requirements_pose.txt`, pip check đạt và smoke chạy 8 frame với `--pose`. Webcam 0 mở ở 1280×720; YOLO26n chạy 90 frame và xuất CSV, không có box ở lượt này. | Chưa có video lớp thật để kiểm tra vận hành mục tiêu; không xác nhận có người trong khung ở webcam smoke YOLO26n. |
| 2. Webcam hoặc video qua pipeline và hiển thị kết quả | **Đạt có giới hạn** | Runtime smoke webcam 30 frame qua YOLO26n Head+Person ghi nhận mỗi lớp raw trung bình 1,0 detection/frame, confirmed track 27/30 frame, inference 36,2 ms và processing 9,7 FPS. Camo Studio nhận iPhone; SMART ROOM mở camera index 1 ở 1280×720 và backend nhận 171 observation HTTP 200 trên SQLite tạm. Không lưu frame/video. | Chưa kiểm tra video lớp có ground truth; smoke một người không đánh giá đếm lớp hoặc độ chính xác. |
| 3. Phát hiện/đếm, hướng/unknown, thống kê | **Một phần** | YOLO head detector, tracking, smoothing, ROI và CSV/session stats chạy được. Pose có per-head log và unknown. Có manual annotation tool cùng IoU evaluator cho accuracy/macro-F1. Cơ sở canonical +Z được đối chiếu với model gốc và uniform scale được loại trước khi lấy hướng. Trên SCUT chỉ 4/11.821 proposals ghép mặt ở ngưỡng 24 px và chưa xác minh đúng. | Chưa có accuracy/macro-F1 đo trên video lớp; chưa validation kết quả board/other bằng calibration profile và nhãn độc lập ở camera thực tế. |
| 4. Đánh giá trên mẫu gán nhãn thủ công, truy được metric về dữ liệu/log | **Đạt có giới hạn** | SCUT test có 500 ảnh với head boxes do tác giả dataset gán; MOT17-09 có 18 mốc annotated và so sánh YOLO11 COCO person với EfficientDet Lite2. Metrics gắn với nguồn dữ liệu, cấu hình và kết quả trong `results/`. | Chưa có mẫu camera lớp do nhóm gán nhãn độc lập. SCUT là ảnh tĩnh ngoài miền; MOT17 là phố ngoài trời, không đại diện lớp học. |
| 5. Báo cáo và slide nhất quán với source | **Chưa đạt** | Có DOCX/PDF trong `reports/`, nhưng nội dung còn theo phiên bản YOLO11 một lớp và mâu thuẫn với source hiện tại. Chưa có slide deck. Các báo cáo Markdown có số đo hiện hành hơn. | Cập nhật DOCX/PDF từ source và benchmark YOLO26n hai lớp; tạo slide tóm tắt khớp kết quả và giới hạn. |
| 6. Không lưu/đưa lên mạng nhận dạng hoặc media riêng tư không cần thiết | **Đạt theo code và lượt thử hiện tại** | Webcam smoke chỉ ghi CSV count/config dưới `.codex-build`, không lưu ảnh/video. Camera event queue truyền metadata qua backend; pose không ghi landmark/embedding. | Trước đánh giá lớp, kiểm tra cài đặt log và quyền dữ liệu video được phép; cần người vận hành giữ token riêng tư khi dùng tunnel. |
| 7. Liệt kê lỗi, tính năng chưa xong, license và hướng dẫn | **Một phần** | README, docs/project_status.md, docs/model_sources.md và protocol liệt kê giới hạn. Có nguồn/license model và lệnh chạy chính. | License tổng thể repo chưa được chủ sở hữu xác nhận. Điều khoản phân phối SCUT/MOT cần kiểm tra trước khi đóng gói dữ liệu. |

## Bằng chứng cần giữ tách biệt

- SCUT-HEAD Part A là benchmark ảnh tĩnh có nhãn đầu. Nó hỗ trợ MAE/AP của head detector, không cho phép kết luận đếm người hoặc hiệu quả camera lớp.
- MOT17-09 là cảnh người đi bộ ngoài trời. Hai detector hiện cùng được chấm theo người nhìn thấy. Kết quả không đại diện cho camera lớp.
- Video synthetic 8 frame xác nhận plumbing và schema. Các frame không người với MAE=0 không phải accuracy thực nghiệm.
- Webcam cá nhân xác nhận mở camera và xử lý luồng. Không có GT nên count không phải bằng chứng chính xác.
- Bốn mặt ghép được ở ngưỡng 24 px chỉ là proposals đạt rule hình học, chưa có nhãn xác minh mặt hoặc hướng đúng.

## Kết luận

Tiêu chí 1, 2 và 6 có bằng chứng vận hành hiện tại ở mức giới hạn; tiêu chí 4 đạt có giới hạn trên annotation công khai. Tiêu chí 3 và 7 còn một phần. Tiêu chí 5 chưa đạt vì DOCX/PDF cũ không khớp ứng dụng hiện hành và chưa có slide. Chưa có nhãn hướng độc lập hoặc video lớp mục tiêu; kết quả công khai ngoài miền không chứng minh độ chính xác trong lớp. Bằng chứng hiện tại chưa đủ để gọi dự án hoàn thành.
