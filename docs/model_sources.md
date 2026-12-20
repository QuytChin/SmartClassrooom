# Nguồn model và license

Kiểm tra ngày 2026-12-20.

| Artifact | Nguồn/ghi nhận | License/ghi chú |
|---|---|---|
| `models/11n-head.pt` | [wesjos/YOLO-head-detection](https://huggingface.co/wesjos/YOLO-head-detection), file `11n-head.pt` | Model card khuyến nghị bản này; class 0 là head, license ghi AGPL-3.0 kế thừa từ Ultralytics. Đây là weights mặc định hiện tại của CLI. |
| `models/v8s-head.pt` | Cùng model card; file `v8s-head.pt` | Cùng class mapping/license; được giữ làm model so sánh trong benchmark. |
| Ultralytics Python | [Ultralytics License](https://www.ultralytics.com/license) | AGPL-3.0 hoặc Enterprise. Coursework/open-source có thể phù hợp AGPL khi tuân thủ đầy đủ; không coi đây là tư vấn pháp lý. |
| `models/efficientdet_lite2.tflite` | [Google float32 v1](https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite) và file local cùng SHA-256 `AD2ABBF2B4E10585E15176FD7B5EF03C28DDA959AE26FC142549FDD1814DB91D` | [Model card Apache-2.0](https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite2). Chạy qua MediaPipe ObjectDetector với lớp person. |
| `models/face_landmarker.task` | [Google Face Landmarker bundle](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker), task artifact `face_landmarker.task` | SHA-256 trên máy trùng model-card entry `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`; model card ghi Apache-2.0. MediaPipe 1.5.0 IMAGE mode đã chạy trên video tổng hợp và tập validation SCUT. Kết quả độ phủ pose ở [results/pose.md](../results/pose.md); chưa có metric độ đúng hướng. |

Không thêm weights mới hoặc dùng làm đối chứng nếu chưa ghi được nguồn/license và quy trình sinh ra artifact. Xem model card để biết giới hạn của dữ liệu train và cách ánh xạ class; không xem mô tả tốc độ/độ chính xác do tác giả model card nêu như kết quả đo của project.

Model card không nêu rõ tập dữ liệu huấn luyện. Vì vậy chưa thể loại trừ trùng lặp với SCUT-HEAD và benchmark trên SCUT có nguy cơ lạc quan.

Google [Face Landmarker Python documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python) describes 478 3D face landmarks and optional 4×4 canonical-to-observed transformation matrices. Ứng dụng dùng chế độ IMAGE độc lập từng frame, tối đa 8 mặt. Đã chạy trên video tổng hợp và ảnh validation. Code đang dùng cột thứ ba của rotation matrix làm trục hướng; Google docs không xác nhận trục này là hướng nhìn về bảng. Cần validation với góc biết trước. Xem [kết quả và giới hạn](../results/pose.md).
