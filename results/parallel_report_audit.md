# Audit nhất quán tài liệu hiện tại

Rà soát ngày 20/12/2026. Đây là danh sách điểm cần tích hợp vào các tài liệu chính sau khi kiểm tra chéo source, log và phần tài liệu hiện có.

## Những điểm cần sửa

1. **So sánh EfficientDet còn thiếu kết quả MOT17.** `results/person_comparison.md` hiện chỉ báo 8 frame video tổng hợp rỗng và 10 ảnh SCUT chạy thử Lite2. Tuy nhiên `outputs/mot09/paired/comparison.md` đã ghi phép so trên 18 mốc MOT17-09, với nhãn GT chính thức. Tạm thời 11n-head MAE 1,056, chính xác 27,778%, 21,167 FPS; Lite2 MAE 3,111, chính xác 5,556%, 7,217 FPS. Cần chép vào tài liệu có theo dõi Git cùng nguồn dữ liệu, quy tắc lớp và giới hạn cảnh đường phố.
2. **Không diễn giải MOT17 là video lớp học.** MOT17-09-DPM là cảnh người đi bộ ngoài trời, lấy một frame mỗi giây từ video 525 frame. GT tính class 1 (pedestrian) và class 7 (static person) có visibility lớn hơn 0. Có 18/18 frame lấy mẫu. Chỉ dùng làm đối chứng người ngoài miền, không để điền kết quả lớp học hoặc camera trên bảng.
3. **Mục tiêu metric cần gọi đúng.** Kết quả SCUT đo `heads/image`, còn MOT17 đo `visible_people/frame`. Kết quả SCUT không phải đối chứng person detection. Hai model được so trong MOT17 ở cùng frame và số đếm, nhưng tốc độ gồm gọi đầu tiên và thứ tự chạy có thể thiên lệch do warm-up. Ghi FPS là phép đo không warm-up, và không khẳng định chênh lệch tốc độ ổn định.
4. **`docs/project_status.md` đã cũ ở số test.** Baseline ghi 7 test, trạng thái sau phần hướng đầu chạy 10, công cụ nhãn/video và vùng ROI có 12 test. Cập nhật số cuối sau khi chạy suite hiện tại.
5. **`docs/model_sources.md` còn nhầm mode.** Cột Face Landmarker ghi runner VIDEO/CPU tạo được nhưng diễn giải sau đó nói app dùng IMAGE mỗi frame. Phân biệt lần kiểm tra API ban đầu với pipeline hiện hành.
6. **Độ phủ MediaPipe chưa chứng minh hướng.** Bốn ghép ở ngưỡng mặt 24 px trên SCUT chưa được xác nhận bằng nhãn landmark/hướng. Không gọi chúng là đúng. Chỉ báo số proposal đạt điều kiện và giữ hướng là chưa đánh giá.
7. **Ground truth video mục tiêu vẫn thiếu.** Hiện có công cụ gán nhãn và GT MOT17, nhưng chưa có clip camera lớp được người tham gia đồng ý hoặc gán nhãn do nhóm tạo. Tiêu chí đánh giá thủ công trên mẫu mục tiêu và accuracy/macro-F1 hướng chưa đạt.
8. **Hồ sơ nộp chưa đủ.** Theo `huongdan.md`, báo cáo DOCX/PDF, slide và ZIP có trong đích cuối, nhưng yêu cầu mới của người dùng là tiếp tục code và báo cáo dữ liệu Markdown, chưa làm slide. Chưa có thông tin xác nhận mã SV và tên đại diện theo mẫu thư mục đóng gói, nên chưa tạo ZIP nộp.

## Bằng chứng MOT17 đang có cục bộ

- Video `data/MOT17-09-DPM-raw.mp4`, SHA-256 `44472FAA5643B173FA9B0D4837D3018CD1F5C4A3F13AB4BC9F865CF552022F9D`.
- Nhãn archive `data/MOT17Labels.zip`, SHA-256 `0AA79322E91583369F42F17C4D79A0B145380D8732487BBA59272048DC82B2B9`.
- CSV frame, nhãn, log hai model ở `outputs/mot09/`, đang bị Git ignore.
- Tham số và số liệu tổng hợp hiện ở `outputs/mot09/paired/comparison.md`.

## Ưu tiên tiếp theo

1. Đưa phép thử MOT17 vào một file Markdown được theo dõi Git.
2. Đồng bộ trạng thái, nguồn model, README và số lượng test từ kết quả hiện tại.
3. Chạy suite, đánh giá clean install nếu có thay requirements, kiểm tra lệnh gán nhãn video bằng GUI thực tế.
4. Chờ video lớp được cho phép để đánh giá mẫu mục tiêu; tiếp tục để trống kết quả hướng nếu chưa có nhãn hướng.
