# Nghiên cứu model Head + Person

Cập nhật 21/12/2026. Mục tiêu là đạt ít nhất 80% riêng cho Precision, Recall và Counting Accuracy của cả Head và Person trên test độc lập.

## Các phương án đã kiểm tra

| Phương án | Bằng chứng của dự án | Quyết định |
|---|---|---|
| YOLO26n P2 hai lớp (baseline) | Open Images test 100 ảnh: Head mAP50 68,7%; Person 31,8%; Counting Accuracy lần lượt 54,3% và 54,4% ở confidence 0,05. | Giữ làm default vì ổn định hơn về Head và count so với fine-tune mới. Chưa đạt 80%. |
| Fine-tune cũ, 1 epoch | Person mAP50 tăng từ 31,8% lên 44,6%, nhưng Head mAP50 giảm 7,5 điểm và count MAE/accuracy của cả hai lớp xấu đi. | Không chọn. Checkpoint local có optimizer state và resume metadata, sau đó dùng làm khởi tạo cho thử nghiệm 3 epoch. |
| Fine-tune mật độ cao, 3 epoch | Person mAP50 46,3% và Recall 70,2% ở confidence 0,05; Head mAP50 64,2%. Counting Accuracy trên holdout thấp hơn baseline cho cả hai lớp. | Không chọn làm default. |
| YOLO26s COCO Person | Trên validation Open Images chung, P/R cao nhất trong threshold sweep lần lượt khoảng 58,3%/67,2% tại conf 0,50. Trên target val 4–5 người, P/R tốt nhất khoảng 73,7%/73,7% tại conf 0,40. | Person-only comparator; không phát hiện Head, không thay model hai lớp. |
| YOLOv8s head-only | Quick screen 100 ảnh validation: Head P 37,0%, R 40,2%, mAP50 33,4%, Count Accuracy 41,0%, 11,8 ảnh/s. | Kém baseline trong phép screen nhỏ; không tiếp tục. |
| YOLO26n Person specialist E5 | Một epoch bổ sung từ E4 trên 2.570 ảnh Person-labeled; ngưỡng 0,23 chọn từ validation 59 ảnh. Holdout Person P/R/Counting Accuracy = 64,6/56,9/72,7%; Head baseline không đổi. | Vẫn xa 80%; chỉ nhích nhỏ so E4 nên không thay E4 optional specialist hay default. Chi tiết: [E5 report](person_specialist_e5.md). |
| OpenVINO FP32 export của baseline | Cùng trọng số/model classes. Sau 10 ảnh warm-up và đo 100 ảnh: 49,1 ảnh/s median latency 19,2 ms; peak RSS khoảng 955 MB. | Backend CPU khả thi và nhanh hơn trong đo steady-state; không đổi model/weights. Export còn local, chưa đo GUI/Camo end-to-end. |

## Nguồn và license

- Checkpoint baseline: [model card YOLO26n CrowdHuman](https://huggingface.co/wesjos/YOLO26n-Crowdhuman-Head-FullBody-Detection), ghi class 0 Head, class 1 full body và license `AGPL-3.0 AND CC-BY-NC-4.0`. Các số CrowdHuman trên model card do tác giả báo cáo; validation có chung video IDs giữa train và val nên không dùng làm bằng chứng tổng quát.
- Ultralytics: [license terms](https://www.ultralytics.com/license). Chủ dự án cần tuân thủ AGPL-3.0 cho toàn bộ tác phẩm tương ứng hoặc có license Enterprise nếu phân phối theo điều kiện khác. Việc nghiên cứu phi thương mại tự nó không bỏ nghĩa vụ license.
- Open Images: [official V6 data page](https://storage.googleapis.com/openimages/web/download_v6.html). Ảnh được lọc metadata CC BY 2.0; annotation bounding box CC BY 4.0 theo [Open Images dataset repository](https://github.com/openimages/dataset/blob/main/READMEV2.md).
- OpenVINO: [Ultralytics OpenVINO integration](https://docs.ultralytics.com/integrations/openvino).

Chi tiết A/B và cấu hình trong [benchmark phase 2](phase2_benchmark.md). Không chọn model theo metric trung bình của hai lớp; mọi kết luận tách Head và Person.

## Dataset audit follow-up

The official [StudentAct dataset page](https://sigm-seee.github.io/datasets/StudentAct.html) describes 31,046 classroom images and categories for `head`, sitting, standing, raising-hand, using-phone and sleeping. Its published category list does not include a full-person box class. Access requires signing a commitment and emailing the database administrator; the terms also prohibit redistribution and modification of the dataset. It is therefore not an immediately downloadable, license-cleared dual-class Head + Person source, and was not acquired or used. The official page says the recorded classroom collection and associated data are copyrighted by HUST.

CrowdHuman does provide paired head, visible-body and full-body boxes, according to its [official annotation documentation](https://www.crowdhuman.org/download). The repository has the CrowdHuman-pretrained dual-class checkpoint, but no CrowdHuman raw archive or annotation files. Its terms restrict data to non-commercial research/education and prohibit image redistribution. The project did not download another copy during this benchmark continuation; further use would need a measured reason because the baseline checkpoint already comes from this source.
