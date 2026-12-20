# Rà soát bảng theo dõi agent

## Findings đã xử lý

- Trước đây mọi worker đọc/sửa/ghi chung một JSON và một tệp tạm. Hai cập nhật đồng thời có thể ghi đè nhau hoặc thay cùng file tạm. Giờ mỗi worker có JSON, log và tệp tạm riêng, thay thế nguyên tử.
- Dashboard đọc toàn bộ shared JSON, có thể hiển thị các trường không hợp lệ hoặc tiến độ ngoài thang. Giờ kiểm tra tên, trạng thái, tiến độ và kiểu dữ liệu, đồng thời giới hạn độ dài lúc hiển thị.
- Nhãn trước đây không cho biết dữ liệu đã cũ. Mỗi worker hiện có timestamp và dòng UI hiển thị số giây từ lần báo cáo cuối.

## Giới hạn còn lại

App không đọc trạng thái nội bộ từ hệ thống điều phối agent. Worker phải gọi lệnh update để báo tiến độ. Trạng thái running cũ vẫn hiện running kèm tuổi timestamp, không tự xác minh process còn sống. Dashboard chỉ là bảng trạng thái do worker báo cáo, không phải process monitor. Log mỗi worker không có khóa liên tiến trình, nhưng chỉ worker tương ứng được ghi vào log đó.
