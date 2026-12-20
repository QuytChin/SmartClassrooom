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

## Lượt kiểm tra tiếp theo — 21/12/2026

YOLO11n-head, camera 0, 1280×720, confidence 0,10, imgsz 640, ảnh gốc, cửa sổ fullscreen. Khi một người đứng trước webcam, lượt mới nhất ghi 259 frame trong 25,86 giây; có phát hiện thô ở 196 frame (75,7%), tracked count bằng 1 ở 190 frame (73,4%), trung bình đếm đã làm mượt 0,73 và cao nhất 1. Hình cho thấy một người gần camera. Đây chỉ là smoke test cá nhân, không phải đánh giá lớp đông và không có nhãn frame thủ công.

Hai lượt riêng trước đó cho thấy độ nhạy với chất lượng camera: một preview gần như đen có 0 phát hiện; một khung sáng gắt ghi 0 phát hiện trên 106 frame. Lượt CLAHE ở phòng tối khác thời điểm có box ở 320/492 frame, nên không dùng làm so sánh A/B với lượt ảnh gốc. Cửa sổ fullscreen được ghi vào cột `window_fullscreen`; trong lượt mới nhất giá trị là `true` ở cả 259 frame, nên fullscreen tự nó không chặn inference.

Log thô tương ứng nằm cục bộ tại `outputs/yolo11_lit_room_retry_frames.csv` và `outputs/yolo11_lit_room_retry_smoke.csv`; không có ảnh/video được ghi ra đĩa.

## YOLO26n Head/Person smoke — 21/12/2026

Checkpoint `wesjos/YOLO26n-Crowdhuman-Head-FullBody-Detection` (class 0=head, class 1=person), camera 0, 1280×720, confidence 0,15, imgsz 640, 90 frame. Model mở thành công và pipeline kết thúc bình thường; CSV ghi 0 head detections và tracked count cao nhất 0. Lượt này không ghi nhận ground truth về việc có người trong khung, nên chỉ xác nhận đường camera và inference chạy được, chưa xác nhận độ nhạy/độ chính xác. Không lưu hình webcam.
