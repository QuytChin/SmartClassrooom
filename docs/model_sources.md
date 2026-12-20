# Nguồn model và license

Kiểm tra ngày 2026-12-20.

| Artifact | Nguồn/ghi nhận | License/ghi chú |
|---|---|---|
| `models/v8s-head.pt` | [wesjos/YOLO-head-detection](https://huggingface.co/wesjos/YOLO-head-detection), file `v8s-head.pt` | Model card ghi AGPL-3.0 kế thừa từ Ultralytics; class 0 là head. |
| `models/11n-head.pt` | Cùng model card; khuyến nghị `11n-head.pt` | Model card ghi AGPL-3.0; code hiện mặc định vẫn là v8s để giữ hành vi baseline. |
| Ultralytics Python | [Ultralytics License](https://www.ultralytics.com/license) | AGPL-3.0 hoặc Enterprise. Coursework/open-source có thể phù hợp AGPL khi tuân thủ đầy đủ; không coi đây là tư vấn pháp lý. |
| `models/efficientdet_lite2.tflite` | Có trong repo gốc; nguồn chính xác chưa xác minh | Chưa dùng trong app/đối chứng cho đến khi xác nhận nguồn, license, nhãn và preprocessing. |
| `models/face_landmarker.task` | Có trong repo gốc; nguồn chính xác chưa xác minh | Hiện không được dùng. |

Không thêm weights mới hoặc dùng làm đối chứng nếu chưa ghi được nguồn/license và quy trình sinh ra artifact. Xem model card để biết giới hạn của dữ liệu train và cách ánh xạ class; không xem mô tả tốc độ/độ chính xác do tác giả model card nêu như kết quả đo của project.
