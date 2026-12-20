# Rà soát license và điều khoản dữ liệu

Ngày kiểm tra: 20/12/2026. So sánh các tuyên bố được theo dõi trong `docs/model_sources.md`, `data/README.md` và `requirements_*.txt` với các trang nguồn hiện hành.

## Kết quả đối chiếu

| Thành phần | Tài liệu hiện tại | Bằng chứng nguồn | Nhận xét |
|---|---|---|---|
| YOLO head weights | Model card `wesjos/YOLO-head-detection`, AGPL-3.0, class 0 là head, `11n-head.pt` được khuyến nghị | Trang model card ghi AGPL-3.0, `11n-head.pt` recommended, class index 0=head; cũng nói model train trên 15.000 ảnh và tập train cụ thể chưa nêu. | Khớp. Tránh hiểu thông tin 15.000 ảnh là tên dataset hoặc kết quả kiểm chứng độc lập. Cần giữ điều kiện AGPL/Ultralytics khi phát hành source. [Model card](https://huggingface.co/wesjos/YOLO-head-detection) |
| EfficientDet Lite2 | Local artifact hash match, Apache-2.0, person class qua MediaPipe | Model card LiteRT ghi Apache-2.0, COCO, 448×448 RGB, metadata labels tích hợp. | Khớp license, model/task. Hash được xác minh riêng ở lượt trước. Dữ liệu COCO labels không đồng nghĩa hiệu năng đã xác minh trên video lớp. [Model card](https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite2) |
| Face Landmarker | Apache-2.0, 478 landmarks | Model card ghi Apache-2.0 và bundle 478 landmark 3D. | Khớp. Không suy ra độ đúng hướng; đây là landmarker và matrix cần quy ước hệ trục/hiệu chuẩn riêng. [Model card](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) |
| Ultralytics dependency | `docs/model_sources.md` ghi AGPL-3.0 hoặc Enterprise | Model page cho biết weights được phát hành theo AGPL-3.0 kế thừa từ framework; thư viện phân phối hiện tại nằm trong requirements. | Ghi rõ repo/weights dưới AGPL-3.0 theo model card và dependency; không cần nêu enterprise như thể đã được cấp. Chủ dự án chưa có LICENSE gốc. Cần chủ repo quyết định license tổng thể nếu phân phối. [Ultralytics license](https://www.ultralytics.com/license) |
| SCUT-HEAD | `data/README.md` nói Part A 2.000 ảnh, 67.321 head boxes, academic research only | Repository tác giả xác nhận Part A 2.000 ảnh/67.321 heads, Part B 2.405 ảnh/43.930 heads. Landing page hiện hành không nêu điều khoản academic-only trong đoạn mô tả đã đọc. | Số lượng khớp. Câu academic-only cần trỏ trực tiếp tới terms/README hoặc archive license đi kèm, không chỉ landing page. Trước khi redistribute cần đọc văn bản download/terms chính xác. [Repository](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release) |
| MOT17 | MOT17-09 ngoài trời, GT pedestrian/static person | Kho MOTChallenge có video và archive labels. Paper/GT schema phân loại pedestrian, static person, distractor, reflection và occluder. | Dùng kết quả ngoài miền, không thay evaluation lớp học. License/redistribution terms phải được kiểm tra ở trang archive trước khi đóng gói media. [MOT17 archive](https://motchallenge.net/data/MOT17/), [MOT paper](https://arxiv.org/abs/1603.00831) |
| Optional requirements | `requirements_pose.txt` ghép core với MediaPipe 1.5.0 | Clean install core và pose đã được chạy. MediaPipe cài được và chạy Face Landmarker trên fixture cùng SCUT validation. | Pose đã chạy ở môi trường dự án. MediaPipe có thể kéo `opencv-contrib-python` cùng với `opencv-python` do Ultralytics, nên cô lập environment pose hoặc kiểm tra lại clean install tùy platform. Đây là điều kiện tương thích dependency, không phải license. |

## Chỉnh sửa đề xuất cho docs/model_sources.md

- Ghi model card head, không nói license model là phán quyết pháp lý cho toàn bộ ứng dụng. Ghi Ultralytics runtime hiện chọn AGPL dependency và để lựa chọn license của repo cho chủ sở hữu.
- Bổ sung số lượng train của model card nhưng không gán tên dataset khi model card không nêu tên.
- Giữ các hash đã kiểm tra cho EfficientDet và Face Landmarker, cùng URL cụ thể của từng artifact.
- Thêm ngày xác minh và ghi rằng nguồn/điều khoản dataset phải được kiểm tra lại trước khi đóng gói hoặc tái phân phối.

## Trạng thái hiện tại

Nguồn head, EfficientDet và Face Landmarker có model card với license/metadata đủ để ghi nhận hiện tại. Điều khoản dataset SCUT-HEAD vẫn cần locator chính xác tới nội dung download/terms; nhãn academic-only đang được ghi trong data README nhưng cần đính kèm bằng chứng nguồn cụ thể trước tái phân phối. Chưa xác nhận license tổng thể của repository. MOTChallenge archive có thể tải benchmark nhưng điều khoản redistribute video/label cần xem lại trước khi đóng gói. Không đưa raw classroom media hoặc archive dataset vào Git.
