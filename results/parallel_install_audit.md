# Kiểm tra môi trường cài đặt

Kiểm tra trên Python 3.12.10 ngày 20/12/2026.

| Môi trường | OpenCV | Ultralytics | PyTorch | pip check |
|---|---:|---:|---:|---|
| .venv | 5.1.0 | 8.4.250 | 2.16.0+cpu | pass |
| .codex-build/core-clean | 5.1.0 | 8.4.250 | 2.16.0+cpu | pass |
| .codex-build/pose-clean | 5.1.0 | 8.4.250 | 2.16.0 | pass |

`python -m unittest discover -q` passes all 29 tests in both `core-clean` and `pose-clean`, including canonical-transform scale normalization and per-head orientation labels/evaluation. Pose smoke processes eight synthetic frames; fixture has no visible head, so the per-head log contains only its schema header and does not provide an orientation metric.

Môi trường core-clean được tạo mới và cài theo `requirements_demo.txt`. Video tổng hợp 8 frame chạy qua `--headless --imgsz 960`, CSV có 8 hàng, timestamp đầu bằng 0. Kết quả trên dữ liệu synthetic này chỉ xác nhận luồng phần mềm.

## Pose optional

Đã cài mới `requirements_pose.txt` trong `.codex-build/pose-clean` bằng Python 3.12. `pip check` đạt; import thành công OpenCV 5.1.0, MediaPipe 1.5.0 và Ultralytics 8.4.250. Video tổng hợp chạy qua `demo_lop_hoc.py --pose --headless --max-frames 8`, ghi session CSV. Đây là smoke test plumbing, không đánh giá pose accuracy.

`mediapipe==1.5.0` yêu cầu thêm `opencv-contrib-python` cùng lúc Ultralytics kéo `opencv-python`. Hai distribution cùng cài namespace `cv2`; clean venv vừa kiểm tra chạy được và `pip check` không báo xung đột, nhưng cài đặt vẫn phụ thuộc việc hai gói cùng giữ phiên bản tương thích. Nên giữ môi trường pose riêng.

Để giảm rủi ro, cài pose trong môi trường riêng bằng Python 3.12. Đừng chạy tuần tự `pip uninstall opencv-python` / cài contrib trong cùng môi trường vì thao tác đó có thể gỡ file `cv2` mà Ultralytics đang dùng.

## Lệnh tái lập

```powershell
python -m venv .venv-core
.\.venv-core\Scripts\python.exe -m pip install -r requirements_demo.txt
.\.venv-core\Scripts\python.exe -m pip check
.\.venv-core\Scripts\python.exe -m unittest discover -v
```

`requirements_demo.txt` cho phép cập nhật phiên bản trong các khoảng rộng. Vì vậy chạy lệnh cài ở thời điểm khác có thể chọn phiên bản mới. Ghi phiên bản thực tế và giữ kết quả thử cài trước khi phát hành.
