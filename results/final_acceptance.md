# Final acceptance — YOLO26n Head + Person pilot

Ngày cập nhật: 22/12/2026. Code và benchmark trước đó đã push trên nhánh `smart` (commit `c4f5209`); không sửa `main`.

## Quyết định model

Giữ `models/yolo26n-head-person.pt` làm baseline: YOLO26n P2, class 0 Head, class 1 Person, một lần inference sinh hai loại box; Head/Person tracker và count filter độc lập. Fine-tune mở rộng tăng Person detection nhưng giảm Head detection; Person count tăng nhẹ theo threshold validation đã chọn, còn Head count giảm. Không thay model mặc định. OpenVINO FP32 là backend runtime thử nghiệm, không đổi weights; throughput steady-state nhanh hơn trong phép đo CPU nhưng cần RAM peak nhiều hơn.

## Acceptance matrix

| Yêu cầu | Trạng thái | Bằng chứng |
|---|---|---|
| Head Precision ≥80% | **MET ALONE AT ONE THRESHOLD** | Baseline holdout imgsz 960/conf 0,44: 81,5%; Recall tại ngưỡng đó chỉ 68,4%, nên Head không đạt Precision và Recall đồng thời. |
| Head Recall ≥80% | **NOT MET** | Cao nhất trong các ngưỡng đã thử là 76,8% ở candidate conf 0,05; baseline đạt 76,3%. |
| Person Precision ≥80% | **NOT MET** | Cao nhất trong các ngưỡng đã thử là 69,7% ở candidate conf 0,46. |
| Person Recall ≥80% | **NOT MET** | Cao nhất trong các ngưỡng đã thử là 73,6% ở candidate conf 0,05. |
| Head Counting Accuracy ≥80% | **NOT MET** | Baseline imgsz 960/conf 0,44: 73,79% trên holdout; conf 0,46/imgsz 640: 70,32%. |
| Person Counting Accuracy ≥80% | **NOT MET** | Candidate conf 0,30 được chọn trên validation: 64,90% trên holdout; baseline conf 0,46 đạt 62,25%. |
| Đếm Head/Person độc lập | **PASS (code-level)** | Tracker/filter riêng trong demo và SMART ROOM; unit/contract tests pass. |
| CPU/RAM measurement | **PASS (still-image benchmark only)** | Intel i7-13620H: PyTorch 26,6 images/s, peak RSS 676 MB; OpenVINO 49,1 images/s, peak RSS 955 MB sau warm-up. |
| Webcam 4–5 người thật | **NOT VERIFIED** | Webcam smoke chạy nhưng không có GT/khung người được xác nhận. |
| Camo/iPhone | **NOT RUN** | Laptop webcam pilot chưa có ground truth. |
| Tracking ID metrics | **NOT VERIFIED** | Chưa có video lớp nối frame có track IDs ground truth. |
| Test suite | **PASS** | `.venv\Scripts\python.exe -m unittest discover -s tests -q`: 77/77 passed; `git diff --check` passed. |
| License/attribution | **Documented, review still needed** | Model card CrowdHuman: AGPL-3.0 AND CC-BY-NC-4.0; Open Images per-image CC BY 2.0 and boxes CC BY 4.0. See [model sources](../docs/model_sources.md). |

## Dữ liệu và training

Fine-tune trước đó từ candidate được mô tả ở [extended fine-tune benchmark](extended_finetune_benchmark.md). Thử nghiệm mới khởi tạo từ weights baseline, 8 epoch trên cùng 1.570 ảnh. Trên independent test tại 640, Person detection tăng nhưng counting accuracy giảm; Head precision/recall/mAP50 giảm dù counting accuracy tăng 1,7 điểm. Ở 960, Head precision/recall/mAP50 và counting accuracy đều kém hơn baseline; Person detection/counting accuracy nhích lên. Không đổi model mặc định. Checkpoint/dataset/ảnh giữ trong `.codex-build/`, không commit. Chi tiết A/B và validation-selected thresholds: [baseline initialized fine-tune](baseline_initialized_finetune.md).

Thêm stress test Head trên SCUT-HEAD Part A: ở subset test 4–5 heads (27 ảnh), ngưỡng chọn từ 25 ảnh validation cho Precision 72,5%, Recall 54,5% và Counting Accuracy 62,8%. Toàn bộ test 500 ảnh cho Precision 81,1%, Recall 70,7% và Counting Accuracy 69,3%. Đây là Head-only dataset, không cho phép kết luận Person; xem [SCUT low-density benchmark](scut_head_low_density_benchmark.md).

Thử baseline tại `imgsz=1280` trên cùng tập 4–5 người cũng không đạt: ngưỡng từ validation cho Head P/R/Counting Accuracy 79,8/61,5/66,3% trên independent test; Person 51,2/45,6/65,7%. Detector loop đạt 7,72 FPS, chậm hơn cấu hình 960 px. Giữ mặc định hiện tại; xem [input-size validation](input_size_validation.md).

Fine-tune trực tiếp từ baseline ở 960 px dừng sau hai epoch vì target validation không cho thấy cải thiện đồng thời. Independent holdout: Head candidate P/R/Counting Accuracy 69,9/64,2/67,35% so với baseline 82,0/66,4/72,23%; Person 57,7/57,3/66,85% so với 53,7/45,3/67,65%. Candidate tăng Person detection nhưng giảm Person counting và regress Head. Không đổi model mặc định; weights chỉ nằm local. Xem [epoch-2 A/B report](highres_finetune_epoch2.md).

## Lệnh chạy

```powershell
.\.venv\Scripts\python.exe server.py
# Dashboard: http://localhost:8080/dashboard
.\.venv\Scripts\python.exe smart_room.py
.\.venv\Scripts\python.exe demo_lop_hoc.py --source camera --max-frames 90
```

Dashboard hiển thị Head/Person count, confidence thresholds, detection/processing FPS, CPU/RAM, model, resolution và camera status. Cúi đầu/hướng đầu lệch được trình bày như quan sát, không suy luận mức độ tập trung. Xem [benchmark phase 2](phase2_benchmark.md) và [extended fine-tune benchmark](extended_finetune_benchmark.md) cho protocol và metrics đầy đủ.

## Kết luận

Pilot code/data/testing đã hoàn tất ở phạm vi public still images và CPU, nhưng mục tiêu nghiệm thu chưa đạt đầy đủ. Head Precision vượt 80% riêng lẻ ở một ngưỡng; Head Recall và Counting Accuracy vẫn dưới 80%, Person metrics cũng dưới ngưỡng. Webcam 4–5 người, video lớp thật, Camo và tracking accuracy còn thiếu bằng chứng. Không coi kết quả này là xác nhận vận hành lớp học.
