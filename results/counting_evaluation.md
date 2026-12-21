# Đánh giá Counting Accuracy

Counting Accuracy được tính theo từng ảnh: `max(0, 1 - abs(predicted_count - ground_truth_count) / max(ground_truth_count, 1)) * 100`, rồi lấy trung bình. Exact Count Rate là phần trăm ảnh có count khớp tuyệt đối và được báo riêng. MAE là số box lệch tuyệt đối trung bình/ảnh. Đếm Head và Person độc lập, không cộng hai lớp.

## Open Images test (100 ảnh)

| Model / conf | Class | MAE | Counting Accuracy | Exact Count Rate |
|---|---|---:|---:|---:|
| Baseline / 0,05 | Head | 2,16 | 54,3% | 30% |
| Baseline / 0,05 | Person | 2,47 | 54,4% | 16% |
| Fine-tuned / 0,05 | Head | 2,24 | 50,8% | 23% |
| Fine-tuned / 0,05 | Person | 3,67 | 43,4% | 10% |
| Baseline / 0,40 (validation-selected) | Head | 1,05 | 72,1% | 42% |
| Baseline / 0,40 (validation-selected) | Person | 1,50 | 67,3% | 27% |
| Fine-tuned / 0,30 (validation-selected) | Head | 1,06 | 69,3% | 37% |
| Fine-tuned / 0,30 (validation-selected) | Person | 1,79 | 61,2% | 26% |

Ở target validation 59 ảnh 4–5 người, baseline Head đạt Counting Accuracy tối đa 80,1% ở conf 0,46 nhưng Recall 78,5%; candidate đạt 80,1% ở conf 0,30 nhưng P/R 75,3/76,7%. Đây là tuning trên validation nhỏ, không phải kết quả test. Trên holdout, chưa Head/Person nào đạt 80% Counting Accuracy.

## Diễn giải

Con số 30% ban đầu là **Exact Count Rate** của baseline Head ở conf 0,05, không phải Counting Accuracy. Theo công thức mục tiêu, Head ở cùng cấu hình đạt 54,3%. Mục tiêu vẫn chưa đạt. Tăng confidence giảm false positives và MAE ở một số điểm nhưng làm giảm Recall; threshold riêng theo dataset validation chưa sửa được lỗi model/annotation tổng quát.

## Extended fine-tune candidate

Thresholds were selected on target validation (59 images), separately per class. On the independent 100-image test, baseline Head conf 0,46 achieved MAE 1,11, Counting Accuracy 70,32%, Exact Count Rate 41%; candidate Head conf 0,40 achieved 1,16, 67,94%, 37%. Baseline Person conf 0,46 achieved 1,73, 62,25%, 19%; candidate Person conf 0,30 achieved 1,63, 64,90%, 24%. Candidate slightly improves Person counting at selected thresholds but reduces Head counting. No class reaches 80% Counting Accuracy on test. See [extended fine-tune benchmark](extended_finetune_benchmark.md).

The baseline was also checked at imgsz 960/conf 0,44, selected on validation for jointly exceeding 80% Head P/R. On test it reached Head Counting Accuracy 73,79% (MAE 1,01; Exact Count Rate 49%), still below 80%.
