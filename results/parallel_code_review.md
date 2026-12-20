# Rà soát code song song

Đối chiếu source hiện tại sau khi sửa evaluator và tích hợp ROI, pose, đối chứng người.

## Đã sửa

- MOT dùng YOLO11n COCO class person cùng EfficientDet Lite2 person trên cùng video/nhãn. YOLO11n-head vẫn nằm ở benchmark đầu riêng, không tham gia so người.
- Evaluator loại hàng chưa có số frame, loại nhãn ambiguous, từ chối frame trùng, target khác, region khác và timestamp lệch quá 0,00051 giây.
- Công cụ gán nhãn ghi frame 1 tại timestamp 0 giây, khoảng bất định hợp lệ, điều kiện, target, ROI và session. Esc tạo tập nhãn ngắn hơn video, metric sẽ báo rõ số nhãn thiếu dự đoán. Nếu CSV có `annotation_status=incomplete`, evaluator từ chối.
- App, labeler và evaluator chia sẻ cùng region. Profile pose không áp dụng khi độ phân giải không khớp.
- Pose log lưu box và board/other/unknown cho từng head; manual orientation labeler xuất box/nhãn per-head; evaluator ghép từng frame theo IoU để tính class metrics.

## Giới hạn còn lại

### Hiệu chuẩn hướng không nhận diện lại camera hoặc vị trí

`orientation.load_profile` chỉ kiểm tra vector, biên góc và kích thước ảnh. Profile chưa có camera ID, vị trí/góc camera, vùng quan sát, lật ảnh hoặc fingerprint phiên hiệu chuẩn. Hai camera khác nhau ở cùng độ phân giải vẫn có thể nạp cùng profile. Cột thứ ba của ma trận xoay hiện được giả định là trục hướng nhìn nhưng chưa có validation với góc đã biết. Hướng vẫn chưa được đánh giá trên clip lớp có nhãn.

### Độ phủ mặt thấp trên ảnh đông

Trên 400 ảnh SCUT validation, với tối đa tám crop đầu lớn nhất mỗi ảnh, ghép được 0/11.821 đầu ở ngưỡng mặt 48 px và 4/11.821 ở 24 px. Xem `results/pose.md`. Không diễn giải nhóm hướng trong lớp học từ phép đo này.

### Đối chứng person chỉ đại diện một clip

`results/mot17_09.md` dùng 18 mốc của một clip ngoài trời. Nó kiểm tra được nhánh person chạy cùng nhãn, nhưng không đại diện camera lớp học. Ngưỡng 0,25 chưa được tune trên validation MOT riêng. Không dùng số đó làm benchmark cuối cho lớp.

### Gán nhãn có thể dừng trước cuối clip

Labeler ghi từng hàng ngay khi nhập. Esc giữ lại các hàng đã gán và thêm `annotation_status=incomplete`; evaluator từ chối toàn bộ phiên đó. Khi đọc hết clip, labeler ghi marker `complete` không có frame; evaluator bỏ qua marker này. Các test tương ứng nằm trong `tests/test_labels.py`.

## Bằng chứng

Suite gần nhất: `python -m unittest discover -q`, 29 test đạt ở core-clean và pose-clean. Test bao gồm ghép/loại frame, vùng ROI, frame mơ hồ, marker phiên complete/incomplete, blind sample, subset gán lại, ngưỡng 20%/24 giờ, orientation label schema, IoU matching, metrics, unknown behavior và loại uniform scale khỏi ma trận transform. Kết quả smoke test và giới hạn thực nghiệm vẫn phải được đọc riêng; test không xác nhận độ chính xác trong lớp.
