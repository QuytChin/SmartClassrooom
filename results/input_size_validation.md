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

## YOLO26n dual-class baseline on the 4–5-person Open Images holdout

To check whether larger inference input helps the current dual-class model detect small heads, the existing 59-image target validation and 100-image independent test were swept at 1280 px. Head threshold `0.50` and Person threshold `0.30` were selected on validation by maximizing the minimum of Precision, Recall and Counting Accuracy over the tested confidence grid. The same thresholds were then applied to the test split.

| Split | Class / confidence | Precision | Recall | mAP50 | mAP50–95 | Count MAE | Counting Accuracy | Exact Count Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation (59) | Head / 0.50 | 83.4% | 75.8% | 69.7% | 36.1% | 0.78 | 75.93% | 52.5% |
| Validation (59) | Person / 0.30 | 54.2% | 53.7% | 33.9% | 15.7% | 1.32 | 70.42% | 35.6% |
| Independent test (100) | Head / 0.50 | 79.8% | 61.5% | 57.6% | 33.8% | 1.25 | 66.29% | 37.0% |
| Independent test (100) | Person / 0.30 | 51.2% | 45.6% | 31.1% | 14.0% | 1.58 | 65.65% | 26.0% |

Detector-loop timing was 146.4 ms/image (6.83 FPS) on validation and 129.5 ms/image (7.72 FPS) on test. At the previously selected 960 px baseline settings, the test Head result was 81.5% Precision, 68.4% Recall and 73.79% Counting Accuracy; Person was 56.1%, 44.0% and 65.85%. Thus 1280 px does not improve the holdout and is slower. Keep the default input size unchanged. No threshold at 1280 px met all three 80% targets on the independent test.

Reproduction outputs are local and ignored:

```powershell
python evaluation/sweep_head_person_thresholds.py --data .codex-build/datasets/openimages_target_val_v1 --split val --model models/yolo26n-head-person.pt --imgsz 1280 --output .codex-build/results/baseline_target_val_1280_sweep.csv
python evaluation/sweep_head_person_thresholds.py --data .codex-build/datasets/openimages_head_person_test_v1 --split test --model models/yolo26n-head-person.pt --imgsz 1280 --output .codex-build/results/baseline_test_1280_sweep.csv
```
