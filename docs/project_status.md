# Tiến độ SmartClassroom

Cập nhật: 2026-12-20. Nhánh: `smartclassroom-upgrade`.

## Checklist

| Phase | Trạng thái | Bằng chứng / việc còn lại |
|---|---|---|
| 1. Kiểm kê, baseline | Hoàn thành | Python 3.12.10, Windows 11, Intel UHD; baseline ban đầu dừng ở `ModuleNotFoundError: mediapipe`. Đã tạo `.venv` và cài dependencies. Đề cương có 3 bảng kết quả đều để trống. |
| 2. Dữ liệu và nhãn | Benchmark công khai hoàn tất; dữ liệu mục tiêu còn thiếu | Đã tải cục bộ SCUT-HEAD Part A theo academic-only terms. Test 500 và val 400 dùng box head do bộ dữ liệu cung cấp. Chưa có video lớp do người dùng thu/consent; dữ liệu không được commit. |
| 3. Detector và tiền xử lý | Benchmark offline hoàn tất | Đã đo v8s/11n và 6 nhánh tiền xử lý trên SCUT Part A test 500; aggregate ở `results/scut_head_part_a_test.json`. Đây là benchmark ảnh tĩnh. EfficientDet chưa xác minh. |
| 4. Hướng đầu/thân | Chưa triển khai | Đã loại PnP/cảnh báo cá nhân không hiệu chuẩn khỏi demo. Hướng hiển thị “chưa hiệu chuẩn”; cần camera calibration và nhãn độc lập trước khi thêm lại. |
| 5. Ứng dụng | Đang làm | Thêm CLI camera/video, headless video, chọn model/confidence, xuất session CSV và log count từng frame. Smoke test synthetic video 8 frame đã chạy hết; camera vật lý chưa smoke test. |
| 6. Đánh giá | Một phần | Có benchmark ảnh SCUT tĩnh với annotation có sẵn; chưa có mẫu video mục tiêu được gán nhãn thủ công, hướng/pose labels hoặc validation ở vị trí camera mục tiêu. |
| 7. Báo cáo, slide, đóng gói | Chưa làm | Theo yêu cầu hiện tại, chỉ giữ kết quả/phân tích dạng Markdown để người dùng xem; chưa tạo hồ sơ nộp hoặc slide. |

## Baseline và quyết định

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
4. Chưa kiểm tra camera vật lý/UI và video lớp học; synthetic smoke chỉ chứng minh luồng decode/inference/log cơ bản.
5. Chưa có LICENSE dự án được xác nhận bởi chủ sở hữu; kiểm tra AGPL-3.0 của Ultralytics/head weights trước khi phát hành ngoài lớp học.
6. SCUT-HEAD có annotation do tác giả bộ dữ liệu cung cấp; không đáp ứng yêu cầu ground truth video lớp do người dùng tự gán nhãn. Kết quả chỉ dùng so sánh offline.
