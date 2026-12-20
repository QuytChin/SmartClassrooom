# Phase 1 — YOLO26n Head + Person audit

Ngày kiểm tra: 2026-12-21 (giờ Việt Nam). Branch: `smart`; `HEAD` và `origin/smart` cùng ở `fce66e4`. Không có thay đổi source trong lúc audit. `docs/references/`, `huongdan.md` và `reports/` là dữ liệu local chưa track; không đưa vào commit.

## Bằng chứng hiện trạng

| Hạng mục | Quan sát trực tiếp | Trạng thái |
|---|---|---|
| Model mặc định | `models/yolo26n-head-person.pt`, 5,596,667 bytes, SHA-256 `89d38ea81f025d2260799a6cdc943a2501b232db700af41c80a5d66b1ad4a0ed`. Ultralytics 8.4.250 load thành công; `task=detect`, `{0: head, 1: person}`, YAML `nc=2`, `yaml_file=yolo26n-p2.yaml`, scale `n`. | PASS |
| Runtime | PyTorch 2.16.0 CPU, CUDA false, OpenCV 5.1.0, 16 logical CPUs, RAM hệ thống 15.74 GiB. Windows laptop i7-13620H theo cấu hình máy đã ghi. | PASS |
| Git | `git fetch origin smart` thành công; local `smart` bằng `origin/smart`, HEAD `fce66e4`. Không sửa `main`. | PASS |
| Tiến trình cũ | Không có `python.exe` training/inference đang chạy khi kiểm tra. | PASS |
| Dataset hai lớp | `.codex-build/openimages_head_person_v1`: train 1,858 ảnh/5,533 head/4,743 person boxes; val 815 ảnh/1,942 head/1,553 person boxes. YAML mapping đúng. Dataset không được Git track. | PASS, nhưng chưa có test split độc lập cho Person |
| Checkpoint train | `.codex-build/training_runs/yolo26n_head_person_openimages_v1/weights/best.pt` và `last.pt` đều tồn tại, 26,118,100 bytes; log hiện chỉ có epoch 1. Đây là checkpoint candidate, không phải model được chọn. | Một phần |
| Runtime hai class | `demo_lop_hoc.py` giải mã head/person từ cùng một predict; có tracker/filter tách. `smart_room.py` đã được nối với hai tracker/count riêng. Test hiện có 67/67 pass. | PASS theo code/unit test; chưa benchmark đếm 4–5 người |
| Baseline có nhãn | SCUT Part A val: 400 ảnh/14,431 head annotations. Cấu hình 960/conf 0.05 cho P .808, R .689, mAP50 .649, mAP50–95 .272, MAE 7.0675, exact count 13.75%, detector 17.04 FPS. SCUT không có Person label. | PASS cho Head validation; không chứng minh Person hoặc lớp thật |
| Fine-tune | Epoch 1 mất 1,102.12 giây CPU. Checkpoint epoch 1 kém baseline Head trên SCUT val; trước đây dừng giữa epoch 2. Pasted task yêu cầu không dừng chỉ vì metric epoch 1 thấp; cần tiếp tục/resume để hoàn tất training và đánh giá đầy đủ, không thay baseline trước khi so sánh. | Chưa hoàn tất |
| Dashboard/resource | Hiện có head/person count và camera FPS, nhưng chưa có head/person confidence, detection FPS riêng, processing FPS, CPU, RAM, model name và input resolution. | Chưa đạt |
| Hướng đầu | Có orientation code nhưng `AttentionMonitor` và SMART ROOM vẫn phát sinh “mất tập trung/lệch hướng kéo dài”, dashboard có cột sự kiện tương ứng. Đây trái với phạm vi chỉ báo hình học trong đề cương; phải đổi thành nhãn hướng trung tính trước khi PASS tích hợp. | Chưa đạt |
| Kiểm thử thực tế | Webcam smoke cũ đã mở camera và chạy YOLO26n 90 frame nhưng không có GT và không xác nhận số người trong khung. Không có video project 4–5 người được phép dùng. | Một phần |

## Lệnh kiểm tra baseline

```powershell
git fetch origin smart
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe demo_lop_hoc.py --help
```

Kết quả lần audit: 67 tests passed; CLI help và import thành công. Nguồn/training hyperparameters hiện tại được ghi ở `docs/model_sources.md`, `training/train_head_detector.py` và `results/yolo26n_validation.md`.

## Quyết định sang Phase 2

Không tải lại model hoặc subset Open Images đã có. Trước khi training lại, kiểm tra mọi label/image/split và thêm manifest có nguồn, ngày, license, checksum phù hợp. Giữ model gốc làm baseline. Tạo hoặc xác định holdout có nhãn Person độc lập; tuyệt đối không gọi SCUT Head-only là kết quả Person. Chỉ sau đó tiếp tục fine-tune, đánh giá riêng từng class và tính counting metrics theo đúng definition.
