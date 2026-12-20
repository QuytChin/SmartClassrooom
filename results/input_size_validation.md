# Ablation input size YOLO trên validation

## Thiết lập

SCUT-HEAD Part A `val.txt` (400 ảnh); YOLO v8s, confidence 0,10, preprocessing `original`, ROI filter bật, tiling tự động, class mapping/NMS không đổi. Chỉ thay `imgsz`. Đo detector process, không tính decode hoặc preview. Dùng validation để chọn cấu hình; test chính vẫn giữ riêng ở `imgsz=640`.

| `imgsz` | MAE | Exact-count (%) | Ảnh đếm thiếu (%) | Tổng dự đoán | Inference FPS | ΔMAE so với 640 | ΔFPS so với 640 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 9,7675 | 13,25 | 73,25 | 10.710 | 15,20 | 0,00 | 0,00 |
| 960 | 11,9775 | 12,25 | 76,75 | 9.824 | 7,81 | -2,21 | -7,39 |
| 1280 | 15,8425 | 7,00 | 88,50 | 8.160 | 4,16 | -6,08 | -11,04 |

Nhóm 50+ đầu có MAE lần lượt 18,52 / 23,05 / 30,86 ở 640 / 960 / 1280. Tăng kích thước inference không cứu được ảnh đông trong thí nghiệm này; số phát hiện giảm, sai số tăng và tốc độ giảm. Giữ `imgsz=640` làm mặc định. Kết quả không thay đổi benchmark test đã báo.

## Lệnh tái lập

```powershell
python evaluation/evaluate_scut_head.py --split val --model v8s-head.pt --confidence 0.10 --preprocess original --imgsz 640 --output outputs/ablation_imgsz_640.csv
python evaluation/evaluate_scut_head.py --split val --model v8s-head.pt --confidence 0.10 --preprocess original --imgsz 960 --output outputs/ablation_imgsz_960.csv
python evaluation/evaluate_scut_head.py --split val --model v8s-head.pt --confidence 0.10 --preprocess original --imgsz 1280 --output outputs/ablation_imgsz_1280.csv
```

Per-image logs stay in ignored `outputs/`; aggregate values above are preserved for analysis.
