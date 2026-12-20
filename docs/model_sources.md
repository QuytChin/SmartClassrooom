# Nguồn model và license

Kiểm tra ngày 2026-12-20.

| Artifact | Nguồn/ghi nhận | License/ghi chú |
|---|---|---|
| `models/11n-head.pt` | [wesjos/YOLO-head-detection](https://huggingface.co/wesjos/YOLO-head-detection), file `11n-head.pt` | Model card khuyến nghị bản này; class 0 là head, license ghi AGPL-3.0 kế thừa từ Ultralytics. Đây là weights mặc định hiện tại của CLI. |
| `models/v8s-head.pt` | Cùng model card; file `v8s-head.pt` | Cùng class mapping/license; được giữ làm model so sánh trong benchmark. |
| Ultralytics Python | [Ultralytics License](https://www.ultralytics.com/license) | AGPL-3.0 hoặc Enterprise. Coursework/open-source có thể phù hợp AGPL khi tuân thủ đầy đủ; không coi đây là tư vấn pháp lý. |
| `models/efficientdet_lite2.tflite` | Có trong repo gốc; nguồn chính xác chưa xác minh | Chưa dùng trong app/đối chứng cho đến khi xác nhận nguồn, license, nhãn và preprocessing. |
| `models/face_landmarker.task` | Có trong repo gốc; nguồn chính xác chưa xác minh | Hiện không được dùng. |

Không thêm weights mới hoặc dùng làm đối chứng nếu chưa ghi được nguồn/license và quy trình sinh ra artifact. Xem model card để biết giới hạn của dữ liệu train và cách ánh xạ class; không xem mô tả tốc độ/độ chính xác do tác giả model card nêu như kết quả đo của project.

Model card không nêu rõ tập dữ liệu huấn luyện. Vì vậy chưa thể loại trừ trùng lặp với SCUT-HEAD và benchmark trên SCUT có nguy cơ lạc quan.

Google [Face Landmarker Python documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python) describes 3D face landmarks and optional facial transformation matrices. File `models/face_landmarker.task` có sẵn trong repo gốc nhưng chưa xác minh nguồn/version/license của chính file này; hơn nữa chưa có camera/bảng calibration hay nhãn hướng. Vì vậy code hiện không dùng task, không bật blendshape/emotion output và trả trạng thái hướng là chưa hiệu chuẩn.
