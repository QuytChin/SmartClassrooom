# Kiểm tra môi trường cài đặt

Kiểm tra trên Python 3.12.10 ngày 20/12/2026.

| Môi trường | OpenCV | Ultralytics | PyTorch | pip check |
|---|---:|---:|---:|---|
| .venv | 5.1.0 | 8.4.250 | 2.16.0+cpu | pass |
| .codex-build/core-clean | 5.1.0 | 8.4.250 | 2.16.0+cpu | pass |

Môi trường core-clean được tạo mới và cài theo `requirements_demo.txt`. Video tổng hợp 8 frame chạy qua `--headless --imgsz 960`, CSV có 8 hàng, timestamp đầu bằng 0. Kết quả trên dữ liệu synthetic này chỉ xác nhận luồng phần mềm.

## Pose optional

`pip install --dry-run -r requirements_pose.txt` hoàn tất. `mediapipe==1.5.0` yêu cầu thêm `opencv-contrib-python` cùng lúc Ultralytics kéo `opencv-python`. Hai distribution cùng cài namespace `cv2`. Cả hai cùng ở bản 5.1.0.95 trên máy hiện tại, nên `pip check` không báo xung đột. Tuy nhiên hai gói có thể ghi đè file của nhau khi chọn phiên bản khác hoặc cài trên môi trường khác. `requirements_pose.txt` chưa được xác nhận trong clean venv tách biệt. Đã chạy MediaPipe inference qua `.venv` hiện tại, không phải fresh install optional.

Để giảm rủi ro, cài pose trong môi trường riêng bằng Python 3.12. Đừng chạy tuần tự `pip uninstall opencv-python` / cài contrib trong cùng môi trường vì thao tác đó có thể gỡ file `cv2` mà Ultralytics đang dùng.

## Lệnh tái lập

```powershell
python -m venv .venv-core
.\.venv-core\Scripts\python.exe -m pip install -r requirements_demo.txt
.\.venv-core\Scripts\python.exe -m pip check
.\.venv-core\Scripts\python.exe -m unittest discover -v
```

`requirements_demo.txt` cho phép cập nhật phiên bản trong các khoảng rộng. Vì vậy chạy lệnh cài ở thời điểm khác có thể chọn phiên bản mới. Ghi phiên bản thực tế và giữ kết quả thử cài trước khi phát hành.
