# Tiến độ SmartClassroom

Cập nhật: 2026-12-21 (giờ Việt Nam). Nhánh làm việc: `smart`, theo dõi `origin/smart`; không phát triển trên `main`.

## Trạng thái theo phần việc

| Phần | Trạng thái | Bằng chứng và việc còn thiếu |
|---|---|---|
| Source và tích hợp SMART ROOM | Đã tích hợp | Điện thoại là luồng điểm danh chính; camera lớp đếm/quan sát, tên chỉ ghép với hồ sơ đã duyệt trong DB cục bộ. Camera không tự ghi điểm danh. Hướng dẫn chạy: [CAMERA_CLASSROOM_GUIDE.md](../CAMERA_CLASSROOM_GUIDE.md). Chưa thử đầu-cuối với Camo và điện thoại trong lượt hiện tại. |
| API và bảo vệ luồng | Đã kiểm tra | API smoke trên DB dùng tạm: dashboard ẩn danh 401, giáo viên hợp lệ 200, quan sát camera thiếu Bearer 401, QR thiếu xác thực 401. Bộ test repo: 52/52 qua `python -m unittest discover -v`. |
| Detector đầu | Đang so sánh và train | Baseline 11n-head có trong [analysis](../results/analysis.md). YOLO11n fine-tune trên SCUT Part A đang chạy CPU, 960 px, batch 2, tối đa 80 epoch; CSV lưu 4 epoch, validation mAP50 là 0,883 / 0,899 / 0,909 / 0,916. Chưa có kết quả cuối. YOLO26s COCO-pretrained đã được tải, checksum xác nhận và khởi tạo được với Ultralytics 8.4.250; chưa được huấn luyện/đánh giá cho lớp head. |
| Dữ liệu head và đánh giá detector | Đang mở rộng | SCUT Part A/B train/val/test cùng VGG Hollywood Heads đã chuẩn bị cục bộ. Hollywood Heads gồm 1.122 frame video có annotation, chia theo 33 nhóm phim thành train 777, val 172, test 173; frame cùng phim không rò giữa split. Gói train hiện có 3.320 train và 1.034 val; test được giữ riêng. Đang tải Open Images V6 head boxes + license metadata và UCO-LAEO clips/annotations; hai nguồn này chưa được đưa vào train. Chưa có benchmark trên video lớp mục tiêu. |
| Nhận dạng danh tính | Chỉ từ DB cục bộ | Code chỉ ghép tên với hồ sơ đã đăng ký/duyệt trong DB. Test dùng SQLite tạm và vector tổng hợp; không có dữ liệu sinh viên thật được thêm vào DB. Vì vậy chưa có bằng chứng nhận diện danh tính thật. |
| Hướng đầu | Pipeline có, độ đúng chưa xác nhận | Có log theo đầu và công cụ gán nhãn/đánh giá; chưa có tập video lớp độc lập để báo accuracy/macro-F1. Các thống kê pose hiện có nêu trong [pose results](../results/pose.md). |
| Tài liệu | Markdown đang cập nhật | Ghi nhận dữ liệu và kết quả đo trong repo dưới dạng Markdown để người dùng xem. Slide, Word/PDF và ZIP đang hoãn; chỉ làm khi người dùng nói ok. |

## Các kết quả đang dùng làm mốc

- SCUT Part A test 500 ảnh: 11n-head pretrained MAE 7,35 đầu/ảnh, exact count 10,2%, inference 34,28 FPS ở confidence 0,10; đây là ảnh tĩnh ngoài miền camera lớp.
- Video MOT17-09: đối chứng pedestrian ngoài trời, 18 mốc có nhãn; kết quả ở [mot17_09.md](../results/mot17_09.md). Đây không phải head detector hay cảnh lớp học.
- Video smoke 30 frame xác nhận pipeline xử lý video và ghi CSV, chưa có ground truth tương ứng nên không phải kết quả accuracy.
- Training hiện tại chạy bằng CPU trên máy Windows 11 / Intel UHD, không dùng GPU CUDA. Thời gian hoàn tất chưa thể ước lượng chính xác từ hai epoch đầu.

## Hạn chế còn mở

1. Chưa có video lớp của dự án được phép sử dụng và gán nhãn độc lập; kết quả ngoài miền không chứng minh độ chính xác tại lớp.
2. Chưa so sánh YOLO26s đã fine-tune với 11n-head trên cùng validation/test và cùng cấu hình.
3. Chưa đo accuracy/macro-F1 của hướng đầu trong camera mục tiêu.
4. Chưa kiểm tra end-to-end Camo, điện thoại và camera lớp trong cùng buổi.
5. Không thêm ảnh, video, embedding hoặc danh tính sinh viên thật vào Git. Nguồn dataset có hạn chế sử dụng cần được ghi trong [data/README.md](../data/README.md) và [model_sources.md](model_sources.md).
6. Chưa xác nhận LICENSE tổng thể repo hoặc quyền phân phối checkpoint phát sinh từ dữ liệu academic-only.

## Nhánh và đồng bộ

Các thay đổi tích hợp và công cụ chuẩn bị SCUT đã được push lên nhánh `smart`; `main` không bị thay đổi. Checkpoint train, dataset và log chi tiết nằm ở thư mục bị Git ignore, không push lên remote.
