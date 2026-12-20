# Độ trễ và dao động của số đếm

Mô phỏng 100 frame ở 10 FPS, dùng trực tiếp tracker và bộ lọc của app. Chuỗi số đầu thật là 0, 1, 2, 1, 0, mỗi mức kéo dài 20 frame. Các box đứng yên, tách biệt, điểm 0,9. Xóa phát hiện ở frame 32 và 71–73 (đánh số từ 1). Không chạy YOLO trong thí nghiệm này.

| Bộ lọc | 0→1 | 1→2 | 2→1 | 1→0 | Lỗi khi mất 1 frame | Lỗi khi mất 3 frame | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| median 1 | 0 | 0 | 0 | 0 | 1 | 3 | 0,04 |
| median 5 | 2 | 2 | 2 | 2 | 0 | 3 | 0,11 |
| median 7 | 3 | 3 | 3 | 3 | 0 | 0 | 0,12 |
| tracked 5 | 3 | 5 | 2 | 0 | 1 | 3 | 0,14 |
| tracked 7 | 3 | 6 | 3 | 0 | 1 | 3 | 0,16 |

Bốn cột chuyển mức là số frame đến lần đầu ra đúng số mới. Mỗi frame tương ứng 100 ms ở tốc độ giả lập. Hai cột mất phát hiện cộng sai số tuyệt đối từ lúc mất đến trước lần đổi mức kế tiếp. MAE tính trên toàn bộ 100 frame.

Trong kịch bản này, số đếm trực tiếp (median 1) có MAE thấp nhất vì chỉ có bốn frame bị mất phát hiện. Median 7 che được cả hai lần mất nhưng trễ 300 ms ở mỗi bước. Tracked yêu cầu 4 lần khớp và xóa lịch sử trung vị khi không còn đầu được xác nhận. Vì vậy tracked 7 mất 600 ms để lên từ 1 đến 2 và lập tức về 0 khi mất đầu cuối cùng. Không thể dựa vào một chuỗi giả lập để chọn cấu hình tối ưu cho lớp học.

## Tái lập

```powershell
python -X utf8 -m evaluation.temporal_response
python demo_lop_hoc.py --source sample.mp4 --headless --smoothing median --median-window 5 --frame-log outputs/m5.csv
python demo_lop_hoc.py --source sample.mp4 --headless --smoothing tracked --median-window 7 --frame-log outputs/t7.csv
python evaluation/evaluate_counts.py outputs/labels.csv outputs/m5.csv outputs/t7.csv --smoothed --markdown outputs/smoothing.md
```

Lấy nhãn từng frame quanh thời điểm chuyển mức nếu cần đo độ trễ thực. Lịch một mẫu mỗi giây chỉ phù hợp để so sai số trên các mốc thưa.
