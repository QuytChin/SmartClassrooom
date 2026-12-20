# Tiến độ SmartClassroom

Cập nhật: 2026-12-20. Nhánh: `smartclassroom-upgrade`.

## Checklist

| Phase | Trạng thái | Bằng chứng / việc còn lại |
|---|---|---|
| 1. Kiểm kê, baseline | Hoàn thành | Python 3.12.10, Windows 11, Intel UHD; baseline ban đầu dừng ở `ModuleNotFoundError: mediapipe`. Đã tạo `.venv` và cài dependencies. Đề cương có 2 bảng kết quả đều để trống. |
| 2. Dữ liệu và nhãn | Công cụ hoàn chỉnh; dữ liệu mục tiêu còn thiếu | Đã tải cục bộ SCUT-HEAD Part A theo academic-only terms. Test 500 và val 400 dùng box head do bộ dữ liệu cung cấp. Có labeler, blind sampler, protocol và evaluator agreement giữa hai lượt; chưa có video lớp do người dùng thu/consent để áp dụng. |
| 3. Detector và tiền xử lý | Benchmark ảnh và video ngoài miền | Đã đo head detector trên SCUT Part A test 500 và ablation trên validation. Đã chạy YOLO11 COCO person với EfficientDet Lite2 trên 18 mốc MOT17-09. Đây là cảnh người đi bộ ngoài trời, không phải lớp học. Xem [kết quả](../results/mot17_09.md). |
| 4. Hướng đầu | Có pipeline và tool annotation; chưa đo accuracy | Có calibration thử, per-head pose log, GUI labeler vẽ box/nhãn từng đầu, IoU evaluator accuracy/macro-F1. Đã đối chiếu trục +Z với canonical model và xử lý uniform scale; chưa có clip lớp hoặc test orientation độc lập để xác nhận nhãn theo góc camera/profile thực tế. SCUT chỉ ghép 4/11.821 proposals ở 24 px. [Đo độ phủ và giới hạn](../results/pose.md). |
| 5. Ứng dụng | Luồng đếm và pose log chạy; GUI đếm đã thử | CLI camera/video, headless video, chọn model/confidence/preprocessing/`imgsz`, giới hạn frame, session CSV, frame log và per-head pose log. GUI webcam đã chạy 16 frame rồi tự đóng; driver báo 1280×720, 30 FPS. Clean env riêng cho pose cài `requirements_pose.txt`, `pip check` đạt; smoke synthetic 8 frame có header pose log nhưng không có box vì fixture không có người. Chi tiết smoke và giới hạn ở `results/webcam_smoke.md`, `results/pose.md` và `results/parallel_install_audit.md`; đây không phải ground truth hay kết quả lớp học. |
| 6. Đánh giá | Một phần | Có SCUT và MOT17 ngoài miền. Có manual orientation annotator/evaluator nhưng chưa có clip camera lớp mục tiêu được gán nhãn; accuracy/macro-F1 hướng chưa đo. |
| 7. Markdown | Đang hoàn thiện | Đang đồng bộ phân tích, protocol và audit Markdown để người dùng xem. Slide, DOCX/PDF và ZIP được hoãn theo chỉ đạo mới nhất. |

## Baseline và quyết định

- Đã đo [precision, recall và AP trên 500 ảnh](../results/boxes.md). Kết quả cho thấy nhiều ảnh đếm đúng tổng vẫn có lỗi định vị.
- Cài mới Python 3.12 từ `requirements_demo.txt` dùng `opencv-python` 5.1.0.95. `pip check` đạt. `requirements_pose.txt` cài MediaPipe trong môi trường pose riêng. Suite gần nhất có 29 test đạt ở cả core-clean và pose-clean. Video tổng hợp xử lý 8/8 frame. Đã kiểm tra video thiếu và đường dẫn model ngoài thư mục.

- Repo ban đầu: `b2c6c6d` (`main` theo dõi `origin/main`). Tạo nhánh làm việc trước khi sửa; file `huongdan.md` là file untracked do người dùng cung cấp.
- Lệnh baseline: `python -c "import demo_lop_hoc"`; lỗi đầu tiên là thiếu `mediapipe`. Chưa chạy webcam hoặc inference.
- Code hiện kết hợp head detector, tiling, tiền xử lý thích nghi và tracking; CLI có nguồn/model/confidence/output. `v8s-head.pt` là model head detection class 0 theo model card, AGPL-3.0; thông tin nguồn nằm trong `docs/model_sources.md`.
- Không tải dữ liệu riêng tư lên dịch vụ ngoài và không thêm số liệu vào bảng đề cương nếu chưa đo. Các metric trong `results/` là kết quả evaluator chạy trên SCUT test split, không phải kết quả video lớp học.
- Dependencies cài trong `.venv` từ `requirements_demo.txt`; xác nhận import OpenCV 5.1.0, Ultralytics 8.4.250, PyTorch 2.16.0+cpu. Synthetic smoke video: 8/8 frame được xử lý và log ghi đúng schema; inference time quan sát khoảng 54–194 ms/frame trên video kiểm tra nhân tạo, không dùng làm kết quả benchmark lớp học.
- Evaluator được smoke test trên 8 frame synthetic với ground truth synthetic (0 người/frame): schema/ghép frame/metric/Δ được tính; số MAE=0 và exact=100% chỉ là kỳ vọng fixture kiểm thử, không phải kết quả đề tài.

## Rủi ro/blocker

1. Phần cứng hiện báo Intel UHD, không thấy GPU CUDA; RAM trống thấp tại lúc kiểm kê. Cần đo lại khi chạy.
2. Chưa có dữ liệu lớp học và đồng thuận; webcam laptop chỉ smoke test luồng vào, không chứng minh độ chính xác đếm lớp.
3. Chưa xác minh yêu cầu nộp mới nhất trên UTEx vì chưa có phiên đăng nhập; tên thư mục nộp phải dùng thông tin thành viên trong đề cương, nhưng mã SV/tên đại diện cần xác nhận cho mẫu `[G số nhóm]_[Mã số SV]_[Họ tên không dấu]`.
4. Đã kiểm tra camera vật lý/UI ở cảnh webcam cục bộ; chưa có video lớp học, nhãn thật hoặc đánh giá vị trí camera mục tiêu. Smoke test không dùng để đánh giá độ chính xác.
5. Chưa có LICENSE dự án được xác nhận bởi chủ sở hữu; kiểm tra AGPL-3.0 của Ultralytics/head weights trước khi phát hành ngoài lớp học.
6. SCUT-HEAD có annotation do tác giả bộ dữ liệu cung cấp; không đáp ứng yêu cầu ground truth video lớp do người dùng tự gán nhãn. Kết quả chỉ dùng so sánh offline.
