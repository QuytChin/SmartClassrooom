# Tiến độ SmartClassroom

Cập nhật: 2026-12-21 (giờ Việt Nam). Nhánh làm việc: `smart`, theo dõi `origin/smart`; không phát triển trên `main`.

## Trạng thái theo phần việc

| Phần | Trạng thái | Bằng chứng và việc còn thiếu |
|---|---|---|
| Source và tích hợp SMART ROOM | Đã tích hợp | Điện thoại là luồng điểm danh chính; camera lớp đếm/quan sát, tên chỉ ghép với hồ sơ đã duyệt trong DB cục bộ. Camera không tự ghi điểm danh. Hướng dẫn chạy: [CAMERA_CLASSROOM_GUIDE.md](../CAMERA_CLASSROOM_GUIDE.md). Chưa thử đầu-cuối với Camo và điện thoại trong lượt hiện tại. |
| API và bảo vệ luồng | Đã kiểm tra | API smoke trên DB dùng tạm: dashboard ẩn danh 401, giáo viên hợp lệ 200, quan sát camera thiếu Bearer 401, QR thiếu xác thực 401. Bộ test repo hiện có: 63/63 qua `python -m unittest discover -q`, gồm parser UCO và sample stride. |
| Detector đầu/người | Chuyển sang YOLO26n hai lớp | `models/yolo26n-head-person.pt`, class 0=head, class 1=person, một lần predict trên mỗi frame. Model đã mở và inference smoke trên ảnh tổng hợp thành công. Webcam 90 frame ở 1280×720 chạy xong nhưng không có box nào tại confidence 0,15; chưa biết có người trong khung để làm ground truth. Các file YOLO11 đã gỡ khỏi working tree; số liệu YOLO11 còn lại trong `results/` là benchmark lịch sử. |
| Dữ liệu head và đánh giá detector | Đã chuẩn bị v4 | Kết hợp A/B, Hollywood Heads, Open Images V6 và UCO-LAEO. V4 có 14.777 train/107.849 boxes và 4.328 validation/30.754 boxes. Open Images: 10.000 train/41.171 boxes, 2.500 val/5.894 boxes, CC BY 2.0 metadata filter. UCO-LAEO: 1.457 train/3.270 boxes và 794 val/1.904 boxes sau stride 5; test vẫn tách. |
| Nhận dạng danh tính | Chỉ từ DB cục bộ | Code chỉ ghép tên với hồ sơ đã đăng ký/duyệt trong DB. Test dùng SQLite tạm và vector tổng hợp; không có dữ liệu sinh viên thật được thêm vào DB. Vì vậy chưa có bằng chứng nhận diện danh tính thật. |
| Hướng đầu | Pipeline có, độ đúng chưa xác nhận | Có log theo đầu và công cụ gán nhãn/đánh giá; chưa có tập video lớp độc lập để báo accuracy/macro-F1. Các thống kê pose hiện có nêu trong [pose results](../results/pose.md). |
| Tài liệu | Markdown đang cập nhật | Ghi nhận dữ liệu và kết quả đo trong repo dưới dạng Markdown để người dùng xem. Slide, Word/PDF và ZIP đang hoãn; chỉ làm khi người dùng nói ok. |

## Các kết quả đang dùng làm mốc

- SCUT Part A test 500 ảnh: 11n-head pretrained MAE 7,35 đầu/ảnh, exact count 10,2%, inference 34,28 FPS ở confidence 0,10; đây là ảnh tĩnh ngoài miền camera lớp.
- Video MOT17-09: đối chứng pedestrian ngoài trời, 18 mốc có nhãn; kết quả ở [mot17_09.md](../results/mot17_09.md). Đây không phải head detector hay cảnh lớp học.
- Video smoke 30 frame xác nhận pipeline xử lý video và ghi CSV, chưa có ground truth tương ứng nên không phải kết quả accuracy.
- Webcam smoke trước đó dùng YOLO11n-head và chỉ có một người gần webcam: box ở 196/259 frame, tracked count 1 ở 190/259 frame. Đây là bằng chứng đường camera cũ, không phải kiểm thử YOLO26n và không đại diện lớp 50 người.
- YOLO26n webcam smoke mới: camera 0 mở 1280×720, 90 frame, confidence 0,15, imgsz 640, cửa sổ fullscreen; model chạy và ghi CSV nhưng không thấy box nào. Không có quan sát/nhãn xác nhận có người trong khung nên chưa kết luận model bỏ sót.
- CrowdHuman model card công bố validation mAP50–95 0,4876 overall; đó là kết quả tự báo cáo của tác giả model trên split có chung video ID giữa train/val, chưa phải benchmark độc lập của dự án. Model weights được giữ cục bộ, không đưa vào Git.

## Hạn chế còn mở

1. Chưa có video lớp của dự án được phép sử dụng và gán nhãn độc lập; kết quả ngoài miền không chứng minh độ chính xác tại lớp.
2. Chưa đánh giá YOLO26n hai lớp độc lập trên tập test phù hợp với lớp học, ở nhiều độ phân giải/điều kiện sáng.
3. Chưa đo accuracy/macro-F1 của hướng đầu trong camera mục tiêu.
4. Chưa kiểm tra end-to-end Camo, điện thoại và camera lớp trong cùng buổi.
5. Không thêm ảnh, video, embedding hoặc danh tính sinh viên thật vào Git. Nguồn dataset có hạn chế sử dụng cần được ghi trong [data/README.md](../data/README.md) và [model_sources.md](model_sources.md).
6. Checkpoint CrowdHuman bị giới hạn nghiên cứu/giáo dục phi thương mại theo model card; chưa đưa weights vào Git. Cần giữ attribution và điều kiện AGPL khi phân phối source/app.

## Nhánh và đồng bộ

Các thay đổi tích hợp và công cụ chuẩn bị SCUT đã được push lên nhánh `smart`; `main` không bị thay đổi. Checkpoint train, dataset và log chi tiết nằm ở thư mục bị Git ignore, không push lên remote.
