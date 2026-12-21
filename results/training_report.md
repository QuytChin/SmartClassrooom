# Báo cáo fine-tune YOLO26n Head + Person

Cập nhật 22/12/2026.

## Run đã thực hiện

- Khởi tạo từ checkpoint fine-tuned cục bộ trước đó (`best.pt`), không train từ đầu và không ghi đè model mặc định.
- Dataset `.codex-build/datasets/openimages_head_person_v3`: 1.570 train ảnh, 585 validation ảnh; input 640, batch 4, CPU, seed 2026, 3 epochs.
- Laptop: Intel Core i7-13620H, 16 logical CPUs, RAM 15,74 GiB, CUDA unavailable. Run hoàn thành trong khoảng 0,409 giờ (log Ultralytics); tổng `time` ở `results.csv` là 1.472 giây.
- Checkpoint và log ở `.codex-build/training_runs/yolo26n_head_person_highdensity_clean_v1/`; không đưa vào Git.

## Validation tổng hợp theo epoch

| Epoch | Precision | Recall | mAP50 | mAP50–95 |
|---:|---:|---:|---:|---:|
| 1 | 60,13% | 59,98% | 52,57% | 28,81% |
| 2 | 61,70% | 59,34% | 54,25% | 30,45% |
| 3 | 61,10% | 59,90% | 53,59% | 30,38% |

Checkpoint `best.pt` per-class validation: Head P/R/mAP50/mAP50–95 = 71,7/68,7/68,0/38,7%; Person = 51,5/49,8/40,4/22,2%. Chưa lớp nào đạt 80% P/R. Training không làm tăng Head performance so với baseline trong phép đo độc lập.

## So sánh test và quyết định

Ở cùng conf 0,05 trên 100 ảnh test, candidate có Head P/R/mAP50 49,8/75,8/64,2%, Count MAE 2,24 và Counting Accuracy 50,8%; Person 39,9/70,2/46,3%, MAE 3,67 và Counting Accuracy 43,4%. Baseline tương ứng Head 54,9/76,3/68,7%, MAE 2,16, Accuracy 54,3%; Person 37,0/52,7/31,8%, MAE 2,47, Accuracy 54,4%.

Fine-tune cải thiện Person mAP50/Recall nhưng làm giảm Head P/mAP50 và count accuracy của cả hai lớp. **Không đổi default**. Xem [head/person evaluation](head_person_evaluation.md) và [counting evaluation](counting_evaluation.md).

## Fine-tune bổ sung 8 epoch

Candidate được fine-tune thêm 8 epoch từ checkpoint stage 1 (không resume optimizer state), cùng dataset v3, CPU, imgsz 640, batch 4, seed 2026. Logged training time là 3.885 giây. General validation per-class Head P/R/mAP50/mAP50–95 = 74,4/69,6/69,3/41,9%, Person = 51,8/57,7/43,7/25,0%.

Trên independent test ở ngưỡng 0,05, Person P/R/mAP50 tăng lên 42,6/73,6/48,9%, trong khi Head mAP50 giảm còn 63,9%. Ở ngưỡng chọn trên validation riêng cho từng class, Person detection/counted accuracy tăng nhẹ nhưng Head detection/counting suy giảm. Không thay model mặc định. Bảng đầy đủ tại [extended fine-tune benchmark](extended_finetune_benchmark.md).

## Fine-tune ở imgsz 960, dừng sau hai epoch

Thử nghiệm khởi tạo trực tiếp từ baseline, dùng lại 1.570 ảnh train/585 ảnh general validation, batch 2, CPU, seed 2026. Hai epoch đầy đủ mất 2.216 giây; process được dừng trong epoch 3 sau khi kết quả target validation không cho thấy cải thiện đồng thời cho Head và Person. Checkpoint epoch 2 lưu local trong `.codex-build/`, SHA-256 `512b38ef1ba7a77c0ec11bcaada6d6af38e2f87d97d12ec21e07a1aaf866d2c4`.

Tại 960 px, ngưỡng được chọn trên 59 ảnh validation bằng cách tối đa hóa minimum của Precision, Recall và Counting Accuracy từng class. Trên independent test 100 ảnh, candidate Head P/R/Counting Accuracy là 69,9/64,2/67,35% so với baseline 82,0/66,4/72,23%. Person candidate là 57,7/57,3/66,85% so với baseline 53,7/45,3/67,65%. **Không thay baseline**. Bảng đầy đủ và phương pháp tại [960 px epoch-2 A/B](highres_finetune_epoch2.md).

## Fine-tune 3 epoch với oversampling ảnh mật độ cao

Khởi tạo từ baseline YOLO26n, 640 px, CPU, batch 4, seed 2026. Không tải thêm dữ liệu: tạo train list local từ 1.570 ảnh hiện có và lặp thêm một lần 618 ảnh có 4–8 person (2.188 lượt train); validation tổng quát giữ 585 ảnh. Run mất 2.018 giây. Checkpoint best lưu local, SHA-256 `e0c7e2f44b5b1e8841cd5e084c945ed3a5de004a0d23b2aaee9f71db89a84ae0`.

Trên general validation, mAP50 gộp tăng nhẹ từ 52,3% epoch 1 lên 54,5% epoch 3. Trên 59 ảnh target validation 4–5 người, baseline Head P/R/Counting Accuracy là 79,91/79,91/79,69% tại conf 0,42; candidate là 77,06/76,71/78,50% tại conf 0,33. Person candidate tăng từ baseline 53,94/50,98/69,66% tại conf 0,35 lên 62,06/61,57/73,05% tại conf 0,21. Kết quả cho thấy trade-off rõ: Person tốt hơn nhưng Head suy giảm; không mở independent test cho candidate và không thay baseline. Tập test chính vẫn là holdout cho baseline, không dùng để chọn phương án này.
