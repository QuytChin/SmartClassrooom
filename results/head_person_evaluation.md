# Đánh giá riêng Head và Person

Ngày 21/12/2026. Test độc lập gồm 100 ảnh Open Images official test (50 ảnh có 4 người, 50 ảnh có 5), 405 Head và 450 Person boxes. Matching one-to-one ở IoU 0,50. Threshold 0,05 là so baseline/model đồng mức; threshold tuned được chọn trên target validation 59 ảnh trước khi mở test.

## Cùng confidence 0,05

| Model | Class | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|
| YOLO26n baseline | Head | 54,9% | 76,3% | 68,7% | 38,1% |
| YOLO26n baseline | Person | 37,0% | 52,7% | 31,8% | 15,0% |
| Fine-tuned 3 epochs | Head | 49,8% | 75,8% | 64,2% | 37,9% |
| Fine-tuned 3 epochs | Person | 39,9% | 70,2% | 46,3% | 24,3% |

## Threshold chọn trên validation

Validation chọn conf 0,40 cho baseline và 0,30 cho candidate (ngưỡng chung hai lớp trong mỗi run). Kết quả holdout:

| Model/threshold | Class | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|
| Baseline / 0,40 | Head | 78,4% | 68,9% | 63,1% | 36,1% |
| Candidate / 0,30 | Head | 71,7% | 67,4% | 59,1% | 35,8% |
| Baseline / 0,40 | Person | 56,0% | 43,8% | 27,4% | 13,5% |
| Candidate / 0,30 | Person | 66,9% | 48,9% | 34,1% | 19,6% |

Không model/class nào đạt đồng thời Precision và Recall 80% trên test. Head đạt gần 80% P trên target validation ở ngưỡng cao nhưng test Recall thấp hơn; không dùng validation làm tuyên bố kết quả cuối. Không có video lớp được gán nhãn nên webcam lớp học **NOT VERIFIED**. Person không đạt 80%; không tuyên bố ngược lại.

## Candidate fine-tune bổ sung (8 epoch)

Candidate mới được chọn theo general validation; threshold counting được chọn trên target validation 59 ảnh. Independent test:

| Model / threshold | Class | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|
| Baseline / 0,46 | Head | 81,0% | 67,2% | 62,3% | 35,7% |
| Candidate / 0,40 | Head | 74,4% | 65,2% | 56,6% | 35,0% |
| Baseline / 0,46 | Person | 57,6% | 41,1% | 26,3% | 13,1% |
| Candidate / 0,30 | Person | 66,9% | 54,9% | 38,1% | 22,3% |

Candidate cải thiện Person nhưng giảm Head. Head Precision của baseline vượt 80% riêng lẻ ở ngưỡng 0,46, trong khi Recall chỉ 67,2%; không class nào đạt đồng thời Precision và Recall 80% trên holdout. Xem [extended fine-tune benchmark](extended_finetune_benchmark.md).

Với baseline ở imgsz 960/conf 0,44 (ngưỡng được chọn từ validation vì P/R cùng vượt 80%), independent test đạt Head P/R 81,5/68,4%, mAP50 62,8%. Vì Recall giảm dưới 80% ngoài validation, không kết luận Head P/R cùng đạt mục tiêu.
