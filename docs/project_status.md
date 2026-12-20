# Tiến độ SmartClassroom

Cập nhật: 2026-12-20. Nhánh: `codex/smartclassroom-upgrade`.

## Checklist

| Phase | Trạng thái | Bằng chứng / việc còn lại |
|---|---|---|
| 1. Kiểm kê, baseline | Hoàn thành | Python 3.12.10, Windows 11, Intel UHD; baseline ban đầu dừng ở `ModuleNotFoundError: mediapipe`. Đã tạo `.venv` và cài dependencies. Đề cương có 3 bảng kết quả đều để trống. |
| 2. Dữ liệu và nhãn | Chưa làm | Workspace không có dataset/manifest/ground truth. Cần dữ liệu có đồng ý, chia theo phiên quay và nhãn thủ công. |
| 3. Detector và tiền xử lý | Đang làm | Head model chạy được trong video synthetic; còn thiếu dữ liệu có nhãn để so sánh model/tiền xử lý. Nguồn/license v8s được ghi trong `docs/model_sources.md`; EfficientDet chưa xác minh. |
| 4. Hướng đầu/thân | Chưa triển khai | Đã loại PnP/cảnh báo cá nhân không hiệu chuẩn khỏi demo. Hướng hiển thị “chưa hiệu chuẩn”; cần camera calibration và nhãn độc lập trước khi thêm lại. |
| 5. Ứng dụng | Đang làm | Thêm CLI camera/video, headless video, chọn model/confidence, xuất session CSV và log count từng frame. Smoke test synthetic video 8 frame đã chạy hết; camera vật lý chưa smoke test. |
| 6. Đánh giá | Bị chặn bởi dữ liệu | Có evaluator MAE/count-exact/FPS inference. Chưa có mẫu đối chứng lớp học gán nhãn; tuyệt đối không ghi metric giả. |
| 7. Báo cáo, slide, đóng gói | Chưa làm | Có đề cương trong Downloads; cần đối chiếu và tạo artefact cuối sau khi có kết quả thật. |

## Baseline và quyết định

- Repo ban đầu: `b2c6c6d` (`main` theo dõi `origin/main`). Tạo nhánh làm việc trước khi sửa; file `huongdan.md` là file untracked do người dùng cung cấp.
- Lệnh baseline: `python -c "import demo_lop_hoc"`; lỗi đầu tiên là thiếu `mediapipe`. Chưa chạy webcam hoặc inference.
- Code hiện kết hợp head detector, tiling, tiền xử lý thích nghi và tracking; CLI có nguồn/model/confidence/output. `v8s-head.pt` là model head detection class 0 theo model card, AGPL-3.0; thông tin nguồn nằm trong `docs/model_sources.md`.
- Không tải dữ liệu riêng tư lên dịch vụ ngoài và không thêm số liệu vào bảng đề cương nếu chưa đo.
- Dependencies cài trong `.venv` từ `requirements_demo.txt`; xác nhận import OpenCV 5.1.0, Ultralytics 8.4.250, PyTorch 2.16.0+cpu. Synthetic smoke video: 8/8 frame được xử lý và log ghi đúng schema; inference time quan sát khoảng 54–194 ms/frame trên video kiểm tra nhân tạo, không dùng làm kết quả benchmark lớp học.

## Rủi ro/blocker

1. Phần cứng hiện báo Intel UHD, không thấy GPU CUDA; RAM trống thấp tại lúc kiểm kê. Cần đo lại khi chạy.
2. Chưa có dữ liệu lớp học và đồng thuận; webcam laptop chỉ smoke test luồng vào, không chứng minh độ chính xác đếm lớp.
3. Chưa xác minh yêu cầu nộp mới nhất trên UTEx vì chưa có phiên đăng nhập; tên thư mục nộp phải dùng thông tin thành viên trong đề cương, nhưng mã SV/tên đại diện cần xác nhận cho mẫu `[G số nhóm]_[Mã số SV]_[Họ tên không dấu]`.
4. Chưa kiểm tra camera vật lý/UI và video lớp học; synthetic smoke chỉ chứng minh luồng decode/inference/log cơ bản.
5. Chưa có LICENSE dự án được xác nhận bởi chủ sở hữu; kiểm tra AGPL-3.0 của Ultralytics/head weights trước khi phát hành ngoài lớp học.
