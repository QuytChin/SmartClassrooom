# Tiến độ SmartClassroom

Cập nhật: 2026-12-21 (giờ Việt Nam). Nhánh làm việc: `smart`, theo dõi `origin/smart`; không phát triển trên `main`.

## Trạng thái theo phần việc

| Phần | Trạng thái | Bằng chứng và việc còn thiếu |
|---|---|---|
| Source và tích hợp SMART ROOM | Đã tích hợp | Điện thoại là luồng điểm danh chính; camera lớp đếm/quan sát, tên chỉ ghép với hồ sơ đã duyệt trong DB cục bộ. Camera không tự ghi điểm danh. Hướng dẫn chạy: [CAMERA_CLASSROOM_GUIDE.md](../CAMERA_CLASSROOM_GUIDE.md). Chưa thử đầu-cuối với Camo và điện thoại trong lượt hiện tại. |
| API và bảo vệ luồng | Đã kiểm tra | API smoke trên DB dùng tạm: dashboard ẩn danh 401, giáo viên hợp lệ 200, quan sát camera thiếu Bearer 401, QR thiếu xác thực 401. Bộ test repo hiện có: 63/63 qua `python -m unittest discover -q`, gồm parser UCO và sample stride. |
| Detector đầu | YOLO11n-head mặc định | CLI dùng detector đầu người `models/11n-head.pt`. YOLO26s được thử làm COCO person preview; fine-tune dừng ở epoch 1, batch 117/3695, trước validation và không có checkpoint. Chưa có bằng chứng YOLO26s tốt hơn cho lớp học đông. Webcam mới nhất ở fullscreen, 1280×720, ánh sáng dịu hơn: có box ở 196/259 frame, count ổn định là 1 ở 190/259 frame khi một người hiện diện. Đây chỉ là smoke test một người gần camera, không phải đánh giá lớp 50 người. |
| Dữ liệu head và đánh giá detector | Đã chuẩn bị v4 | Kết hợp A/B, Hollywood Heads, Open Images V6 và UCO-LAEO. V4 có 14.777 train/107.849 boxes và 4.328 validation/30.754 boxes. Open Images: 10.000 train/41.171 boxes, 2.500 val/5.894 boxes, CC BY 2.0 metadata filter. UCO-LAEO: 1.457 train/3.270 boxes và 794 val/1.904 boxes sau stride 5; test vẫn tách. |
| Nhận dạng danh tính | Chỉ từ DB cục bộ | Code chỉ ghép tên với hồ sơ đã đăng ký/duyệt trong DB. Test dùng SQLite tạm và vector tổng hợp; không có dữ liệu sinh viên thật được thêm vào DB. Vì vậy chưa có bằng chứng nhận diện danh tính thật. |
| Hướng đầu | Pipeline có, độ đúng chưa xác nhận | Có log theo đầu và công cụ gán nhãn/đánh giá; chưa có tập video lớp độc lập để báo accuracy/macro-F1. Các thống kê pose hiện có nêu trong [pose results](../results/pose.md). |
| Tài liệu | Markdown đang cập nhật | Ghi nhận dữ liệu và kết quả đo trong repo dưới dạng Markdown để người dùng xem. Slide, Word/PDF và ZIP đang hoãn; chỉ làm khi người dùng nói ok. |

## Các kết quả đang dùng làm mốc

- SCUT Part A test 500 ảnh: 11n-head pretrained MAE 7,35 đầu/ảnh, exact count 10,2%, inference 34,28 FPS ở confidence 0,10; đây là ảnh tĩnh ngoài miền camera lớp.
- Video MOT17-09: đối chứng pedestrian ngoài trời, 18 mốc có nhãn; kết quả ở [mot17_09.md](../results/mot17_09.md). Đây không phải head detector hay cảnh lớp học.
- Video smoke 30 frame xác nhận pipeline xử lý video và ghi CSV, chưa có ground truth tương ứng nên không phải kết quả accuracy.
- Webcam laptop 1280×720, YOLO11n-head, imgsz 640, conf 0,10: preview app mở được; ảnh gốc và CLAHE đều chạy. Trong lượt sáng dịu hơn mới nhất, fullscreen vẫn nhận một người trên 190/259 frame; điều này cho thấy fullscreen không tự chặn inference. Các lượt có thời gian khác nhau, không dùng làm A/B benchmark. Log chỉ giữ box/count và timing, không lưu hình webcam.
- YOLO26s fine-tune hiện đã dừng; máy thử nghiệm dùng Intel Core i7-13620H / Intel UHD, không dùng GPU CUDA. Candidate weights và dữ liệu có điều khoản hạn chế vẫn nằm cục bộ, không thêm vào Git.

## Hạn chế còn mở

1. Chưa có video lớp của dự án được phép sử dụng và gán nhãn độc lập; kết quả ngoài miền không chứng minh độ chính xác tại lớp.
2. Chưa có checkpoint YOLO26s fine-tuned để so sánh với 11n-head trên cùng validation/test và cùng cấu hình.
3. Chưa đo accuracy/macro-F1 của hướng đầu trong camera mục tiêu.
4. Chưa kiểm tra end-to-end Camo, điện thoại và camera lớp trong cùng buổi.
5. Không thêm ảnh, video, embedding hoặc danh tính sinh viên thật vào Git. Nguồn dataset có hạn chế sử dụng cần được ghi trong [data/README.md](../data/README.md) và [model_sources.md](model_sources.md).
6. Chưa xác nhận LICENSE tổng thể repo hoặc quyền phân phối checkpoint phát sinh từ dữ liệu academic-only.

## Nhánh và đồng bộ

Các thay đổi tích hợp và công cụ chuẩn bị SCUT đã được push lên nhánh `smart`; `main` không bị thay đổi. Checkpoint train, dataset và log chi tiết nằm ở thư mục bị Git ignore, không push lên remote.
