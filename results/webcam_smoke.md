# Smoke test webcam

Ngày chạy: 20/12/2026. Chỉ kiểm tra luồng camera và giao diện; không lưu ảnh/video và không có ground truth.

```powershell
python demo_lop_hoc.py --source camera --max-frames 16 --model 11n-head.pt --confidence 0.10 --output outputs/webcam_smoke_session.csv --frame-log outputs/webcam_smoke_frames.csv
```

## Lượt camera có hình

Camera 0 mở ở 1280×720; driver báo 30 FPS. Với 11n-head, confidence 0,10, `imgsz=640` và preprocessing gốc, 16 frame cho kết quả:

| Chỉ số | Giá trị |
|---|---:|
| Frame xử lý | 16 |
| Box phát hiện thô, min–max | 0–2 |
| Count đã làm mượt, trung bình / max | 0,62 / 2 |
| Inference, trung vị | 26,61 ms/frame |
| FPS vòng xử lý, trung bình frame sau frame đầu | 10,63 |

## Giới hạn

Lượt 8 frame với `--imgsz 640` trong `outputs/smoke_current_frames.csv` cho 0 box, trung vị 29,52 ms và trung bình 10,39 FPS từ frame thứ hai. Không thể suy ra trong cảnh có bao nhiêu người từ kết quả này.

Một lượt smoke ngắn sau đó vẫn mở được camera ở cùng kích thước nhưng toàn bộ frame có count bằng 0. Trạng thái/cảnh camera có thể đã thay đổi; không có nhãn thủ công để xác định lượt nào đúng. Vì vậy các số phía trên chỉ chứng minh app đọc camera, chạy detector, hiển thị và tự đóng; không dùng làm độ chính xác hoặc số người thật.

CSV frame/session chỉ ở `outputs/` cục bộ và bị Git ignore; các lần chạy tiếp theo có thể ghi đè. Aggregate trong Markdown không chứa ảnh, tên hoặc ID.
