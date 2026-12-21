# iPhone/Camo camera smoke

**Trạng thái: kết nối và pipeline đã smoke test; benchmark lớp học chưa chạy.**

Camo Studio 2.10.2 nhận iPhone và hiển thị preview. OpenCV DirectShow mở camera ảo index 1 ở 1280×720. SMART ROOM chạy với `SMART_ROOM_CAMERA_INDEX=1` cùng backend tạm trên SQLite; server nhận 171 observation HTTP 200 tại mốc ghi nhận. Không lưu frame hoặc video.

Lượt này xác nhận đường truyền iPhone → Camo Studio → SMART ROOM và API telemetry. Cảnh thử có một người, không có ground truth; chưa đo P/R/count accuracy, detector FPS, processing FPS, độ rớt frame hoặc hiệu năng trong lớp. Không dùng số liệu này như benchmark lớp học.

Để đánh giá lớp, cần clip 4–5 người được phép sử dụng, nhãn Head/Person độc lập và split theo phiên quay. Ghi rõ camera index, resolution, latency, FPS detector/processing và dropped frames; không lưu/commit media riêng tư nếu chưa được phép.
