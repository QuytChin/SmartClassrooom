# Rà soát code song song

Đọc code hiện tại. Không sửa source.

## Phát hiện

### Cao: so sánh head count như person count

`evaluation/compare_detectors.py:31-67` nhận nhãn `target=visible_people`, nhưng nhánh YOLO dùng `PersonDetector("11n-head.pt")`, model chỉ trả box đầu. Với người nhìn thấy nhưng đầu ngoài khung hoặc bị che, YOLO sẽ bỏ trong khi EfficientDet được chấm theo thân/người. Bảng kết quả vì vậy không phải so sánh hai mô hình cùng một đối tượng. Sửa bằng cách yêu cầu nhãn count đầu để so riêng head detector, hoặc bổ sung YOLO person detector có cùng metric người. Đổi tên cột kết quả theo đúng target trước khi dùng kết quả MOT17.

### Trung bình: timestamp trùng do làm tròn

`evaluation/compare_detectors.py:47-61` tạo timestamp đến 0,001 giây. `evaluation/evaluate_counts.py:49-51` coi chênh trên 0,002 giây là lỗi. Ở trên 500 FPS, hai frame kề nhau có thể có timestamp sau làm tròn trong cùng bucket 0,001 giây. Giữ timestamp độ chính xác đầy đủ trong CSV, hoặc ghép/kiểm tra timestamp theo frame và FPS đã xác thực.

### Trung bình: nhãn mơ hồ phải có khoảng hợp lệ

`evaluation/label_video.py:67-75` chấp nhận khoảng đảo như `14-12` khi nhập tay nhưng ghi cờ mơ hồ. Evaluator bỏ qua hàng này, vì vậy không hỏng metric chính, nhưng artifact ground truth không hợp lệ và gây hiểu nhầm. Chuẩn hóa min/max trước khi ghi hoặc từ chối khoảng đảo.

### Trung bình: profile hiệu chuẩn không ràng buộc tới camera

`orientation.py:72-95,124-156` xác thực kích thước ảnh và góc, nhưng không có mã camera, ROI, trạng thái lật, focal/crop hay hash clip hiệu chuẩn. Hai camera khác nhau cùng độ phân giải có thể nạp cùng profile và đưa ra nhãn sai mà không báo. Ghi fingerprint cấu hình nguồn và từ chối khi không khớp; hiện chỉ nên dùng profile cho camera cố định đã hiệu chuẩn.

### Thấp: dừng gán nhãn không ghi rõ trạng thái hoàn tất

`evaluation/label_video.py:67-69` nhấn Esc tạo CSV có tiền tố hợp lệ nhưng không đánh dấu session incomplete. Người dùng có thể nhầm clip đã gán hết. Ghi manifest riêng với trạng thái complete/incomplete hoặc thêm cột trạng thái phiên.

## Đã xem qua

Đã kiểm tra cách lọc nhãn mơ hồ, khớp frame, đối chiếu ROI, kiểm tra vùng unique trong orientation, và cơ chế CSV không ghi đè. Các luồng này nhìn chung nhất quán với schema hiện tại.
