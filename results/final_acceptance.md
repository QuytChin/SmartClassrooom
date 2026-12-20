# Final acceptance — YOLO26n Head + Person pilot

Ngày cập nhật: 21/12/2026. Code benchmark gần nhất đã push trên nhánh `smart` (commit `bffaf93`); không sửa `main`.

## Quyết định model

Giữ `models/yolo26n-head-person.pt` làm baseline: YOLO26n P2, class 0 Head, class 1 Person, một lần inference sinh hai loại box; Head/Person tracker và count filter độc lập. Không thay bằng fine-tune mới vì Head/count regression trên independent test. OpenVINO FP32 là backend runtime thử nghiệm, không đổi weights; throughput steady-state nhanh hơn trong phép đo CPU nhưng cần RAM peak nhiều hơn.

## Acceptance matrix

| Yêu cầu | Trạng thái | Bằng chứng |
|---|---|---|
| Head Precision ≥80% | **NOT MET** | Holdout baseline conf 0,05: 54,9%; tuned conf 0,40: 78,4%. |
| Head Recall ≥80% | **NOT MET** | Holdout 76,3% ở conf 0,05; 68,9% ở tuned conf 0,40. |
| Person Precision ≥80% | **NOT MET** | 37,0% ở conf 0,05; 56,0% ở tuned conf 0,40. |
| Person Recall ≥80% | **NOT MET** | 52,7% ở conf 0,05; 43,8% ở tuned conf 0,40. |
| Head Counting Accuracy ≥80% | **NOT MET** | 54,3% ở conf 0,05; 72,1% trên holdout ở tuned conf 0,40. |
| Person Counting Accuracy ≥80% | **NOT MET** | 54,4% ở conf 0,05; 67,3% trên holdout ở tuned conf 0,40. |
| Đếm Head/Person độc lập | **PASS (code-level)** | Tracker/filter riêng trong demo và SMART ROOM; unit/contract tests pass. |
| CPU/RAM measurement | **PASS (still-image benchmark only)** | Intel i7-13620H: PyTorch 26,6 images/s, peak RSS 676 MB; OpenVINO 49,1 images/s, peak RSS 955 MB sau warm-up. |
| Webcam 4–5 người thật | **NOT VERIFIED** | Webcam smoke chạy nhưng không có GT/khung người được xác nhận. |
| Camo/iPhone | **NOT RUN** | Laptop webcam pilot chưa có ground truth. |
| Tracking ID metrics | **NOT VERIFIED** | Chưa có video lớp nối frame có track IDs ground truth. |
| Test suite | **PASS** | 73/73 tests sau mở rộng camera telemetry/OpenVINO path; `py_compile` và `git diff --check` pass. |
| License/attribution | **Documented, review still needed** | Model card CrowdHuman: AGPL-3.0 AND CC-BY-NC-4.0; Open Images per-image CC BY 2.0 and boxes CC BY 4.0. See [model sources](../docs/model_sources.md). |

## Dữ liệu và training

Train fine-tune local 3 epochs từ checkpoint trước đó (không từ đầu), 1.570 train images density-filtered. Test độc lập: 100 ảnh public 4–5 người, 405 Head/450 Person boxes. Candidate tăng Person mAP50 từ 31,8% lên 46,3% ở conf 0,05 nhưng giảm Head mAP50 từ 68,7% xuống 64,2% và làm Counting Accuracy của cả hai class kém hơn. Tất cả dataset/checkpoint/ảnh giữ trong `.codex-build/` và không commit.

## Lệnh chạy

```powershell
.\.venv\Scripts\python.exe server.py
# Dashboard: http://localhost:8080/dashboard
.\.venv\Scripts\python.exe smart_room.py
.\.venv\Scripts\python.exe demo_lop_hoc.py --source camera --max-frames 90
```

Dashboard hiển thị Head/Person count, confidence thresholds, detection/processing FPS, CPU/RAM, model, resolution và camera status. Cúi đầu/hướng đầu lệch được trình bày như quan sát, không suy luận mức độ tập trung. Xem [benchmark phase 2](phase2_benchmark.md) cho protocol và metrics đầy đủ.

## Kết luận

Pilot code/data/testing hoàn tất ở phạm vi public still images và CPU. Mục tiêu 80% chưa đạt; webcam 4–5 người, video lớp thật, Camo và tracking accuracy còn thiếu bằng chứng. Không được coi kết quả này là xác nhận vận hành lớp học.
