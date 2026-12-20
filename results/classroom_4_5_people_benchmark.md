# Benchmark pilot 4–5 người

## Thiết kế

- Target validation: 59 ảnh Open Images validation (40 ảnh có 4 Person, 19 ảnh có 5), 219 Head và 255 Person boxes.
- Independent test: 100 ảnh Open Images test (50 ảnh có 4 Person, 50 ảnh có 5), 405 Head và 450 Person boxes.
- Public still images, CC BY 2.0 image metadata và CC BY 4.0 annotations. Không phải video/lớp học thật, không có camera perspective/temporal tracking.

## Kết quả test ở ngưỡng validation-selected

| Model / conf | Head P/R | Head Count Acc. | Person P/R | Person Count Acc. |
|---|---:|---:|---:|---:|
| Baseline / 0,40 | 78,4/68,9% | 72,1% | 56,0/43,8% | 67,3% |
| Fine-tuned 3 epoch / 0,30 | 71,7/67,4% | 69,3% | 66,9/48,9% | 61,2% |

Baseline mAP50 Head/Person tại conf 0,40: 63,1/27,4%. Candidate tại conf 0,30: 59,1/34,1%. Kết quả ở conf 0,05, MAE và exact count xem [head/person evaluation](head_person_evaluation.md) và [counting evaluation](counting_evaluation.md).

## Kết luận

Trên public still-image test, Head Precision gần nhưng Head Recall thấp hơn 80%; Person P/R và Counting Accuracy thấp xa 80%. Fine-tune mới cải thiện Person detection AP/recall ở conf 0,05 nhưng không cải thiện count và làm Head yếu hơn. Không đạt mục tiêu chung 80%. Webcam 4–5 người thật chưa được kiểm chứng.
