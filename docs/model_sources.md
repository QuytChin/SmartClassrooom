# Nguồn model và license

Kiểm tra ngày 2026-12-20.

| Artifact | Nguồn/ghi nhận | License/ghi chú |
|---|---|---|
| `models/11n-head.pt` | [wesjos/YOLO-head-detection](https://huggingface.co/wesjos/YOLO-head-detection), file `11n-head.pt` | Model card khuyến nghị bản này; class 0 là head, license ghi AGPL-3.0 kế thừa từ Ultralytics. Đây là weights mặc định hiện tại của CLI. |
| `models/v8s-head.pt` | Cùng model card; file `v8s-head.pt` | Cùng class mapping/license; được giữ làm model so sánh trong benchmark. |
| Ultralytics Python | [Ultralytics License](https://www.ultralytics.com/license) | AGPL-3.0 hoặc Enterprise. Coursework/open-source có thể phù hợp AGPL khi tuân thủ đầy đủ; không coi đây là tư vấn pháp lý. |
| `models/efficientdet_lite2.tflite` | Có trong repo gốc; nguồn chính xác chưa xác minh (SHA-256 `AD2ABBF2B4E10585E15176FD7B5EF03C28DDA959AE26FC142549FDD1814DB91D`) | Không tìm thấy model card/license trong repo; TensorFlow/LiteRT runtime không có trong `.venv`. Dataset SCUT hiện có head boxes, không có person boxes để so sánh công bằng với person detector. Chưa dùng làm đối chứng. |
| `models/face_landmarker.task` | [Google Face Landmarker bundle](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker), task artifact `face_landmarker.task` | SHA-256 trên máy trùng model-card entry `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`; model card ghi Apache-2.0. Runner CPU VIDEO được tạo thành công với MediaPipe 1.5.0; chưa chạy đánh giá hướng. |

Không thêm weights mới hoặc dùng làm đối chứng nếu chưa ghi được nguồn/license và quy trình sinh ra artifact. Xem model card để biết giới hạn của dữ liệu train và cách ánh xạ class; không xem mô tả tốc độ/độ chính xác do tác giả model card nêu như kết quả đo của project.

Model card không nêu rõ tập dữ liệu huấn luyện. Vì vậy chưa thể loại trừ trùng lặp với SCUT-HEAD và benchmark trên SCUT có nguy cơ lạc quan.

Google [Face Landmarker Python documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python) describes 478 3D face landmarks and optional 4×4 facial transformation matrices. Tạo `FaceLandmarker` ở VIDEO mode trên CPU với `num_faces=8`, transformation matrix bật và blendshape tắt đã thành công; bước này chỉ xác minh API/model bundle, chưa đo inference trên video. Chưa có camera/bảng calibration hay nhãn hướng nên code không dùng task và UI tiếp tục trả trạng thái “chưa hiệu chuẩn”.
