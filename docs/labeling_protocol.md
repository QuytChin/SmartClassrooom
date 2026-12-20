# Quy tắc gán nhãn video lớp

Tài liệu này mô tả cách tạo ground truth cho video mục tiêu nếu có người tham gia đồng ý. Chưa có video lớp phù hợp trong project; các quy tắc dưới đây không tạo ra số liệu cho tới khi thực sự thu và gán nhãn.

## Thu thập và chọn frame

- Dùng camera cố định và chỉ quay vùng cần cho bài toán. Thông báo mục đích, xin đồng thuận theo quy định môn/trường; tránh ghi âm và tránh lưu thông tin định danh.
- Ghi phiên, thời gian, kích thước ảnh, hướng camera/bảng, điều kiện sáng (`sang`, `binh_thuong`, `toi`, `nguoc_sang`), che khuất (`it`, `vua`, `nhieu`) và khoảng cách quan sát tương đối (`gan`, `giua`, `xa`). Không ghi tên hay mã sinh viên.
- Lấy frame theo lịch cố định 1 frame/giây. Giữ cả frame không có người để đo false positive. Tách train/validation/test theo toàn bộ phiên quay, không chia các frame lân cận của cùng phiên qua nhiều tập.
- Nếu consent không bao phủ lưu video, không lưu clip; chỉ ghi nhãn frame đã duyệt và thống kê cần thiết. Không đẩy ảnh/video lên Git hoặc dịch vụ ngoài.

## Đếm đầu

Ground truth là số vùng đầu người nhìn thấy trong ROI của camera, vì model chính là head detector. Không dùng số ghế, số thân người hoặc detector dự đoán để tạo nhãn.

Với `--region`, lấy tâm hình chữ nhật bao phần đầu nhìn thấy để quyết định. Tính tâm trên biên trái hoặc trên, loại tâm trên biên phải hoặc dưới. Ghi cùng vùng trong mọi lần gán và chạy detector. Log cũ thiếu cột region được hiểu là toàn ảnh.

1. Một đầu được tính khi có vùng đầu của người phân biệt được trong frame; đầu bị che một phần vẫn tính nếu người gán nhãn nhận ra một đầu riêng.
2. Bỏ qua ảnh người trên màn hình/poster, hình phản chiếu và vật thể không phải người.
3. Không đếm một đầu hai lần khi có vật che hoặc box chồng lấn. Đầu hoàn toàn ngoài ROI không tính.
4. Nếu không thể quyết định có bao nhiêu đầu vì che khuất nặng hoặc chất lượng ảnh quá thấp, đánh dấu `ambiguous=true`, ghi khoảng `[min_count,max_count]` và loại frame khỏi metric chính cho tới khi người gán nhãn phân xử. Báo riêng số frame bị loại.
5. Vì project do một người thực hiện, chọn ngẫu nhiên ít nhất 20% frame sau tối thiểu 24 giờ, khi không xem nhãn cũ. Dùng [sample_reannotation.py](../evaluation/sample_reannotation.py) tạo file chỉ có số frame, rồi chạy labeler với `--frame-list` trên cùng video, source, session, target và ROI. So hai lượt bằng [compare_labels.py](../evaluation/compare_labels.py): báo exact agreement và MAE chỉ trên cặp count rõ, đồng thời báo riêng mức tương thích khoảng nhãn. Nếu có reviewer thứ hai được phép xem dữ liệu, dùng họ gán độc lập cùng tập con. Bất đồng được phân xử bằng cách xem lại frame/clip đã được phép; lưu count cuối và số frame bất đồng, không lưu liên kết cá nhân.

Ví dụ so lượt gán lại. Thời điểm phải ghi ISO 8601 kèm timezone; frame của lượt hai phải là subset của lượt đầu và đạt ít nhất 20% số frame lượt đầu.

```powershell
python -m evaluation.sample_reannotation outputs/labels_first.csv outputs/repeat_frames.csv --fraction 0.20 --seed 2026
python evaluation/label_video.py .\sample.mp4 outputs/labels_repeat.csv --session 1 --split test --frame-list outputs/repeat_frames.csv --target heads
python -m evaluation.compare_labels outputs/labels_first.csv outputs/labels_repeat.csv --first-time "2026-12-20T10:00:00+07:00" --second-time "2026-12-21T10:00:00+07:00" --markdown outputs/label_agreement.md
```

Lượt gán lại cần lặp lại mọi tùy chọn metadata như `--region`, `--lighting`, `--distance`, `--occlusion` và `--posture` của lượt đầu. Sampling manifest chỉ chứa frame ID; không sao chép count hoặc nhãn mơ hồ cũ.

Ví dụ schema frame-level:

```csv
session_id,timestamp_seconds,frame,count_gt,ambiguous,lighting,occlusion,distance
1,12.0,361,18,false,binh_thuong,it,4
```

`session_id` là mã số ngẫu nhiên cho phiên. Ví dụ dùng 30 FPS, frame 361 ở mốc 12 giây. Công cụ [label_video.py](../evaluation/label_video.py) ghi khoảng cách thực tế theo mét nếu có, kèm split, target, tư thế và hai biên số đếm. Dùng cùng mã và split cho các clip thuộc cùng phiên, mỗi clip một file nhãn riêng.

Khi hết video, CSV có một dòng cuối với frame rỗng và `annotation_status=complete`. Nếu nhấn Esc hoặc đóng cửa sổ, dòng cuối ghi `incomplete`. Evaluator bỏ qua marker `complete` và từ chối cả clip có marker `incomplete`, kể cả khi đã gán được nhiều frame. Marker không phải frame label.

## Hướng đầu/thân

Gán hướng độc lập với count, không suy luận sự tập trung hoặc ý định:

- `ve_bang`: hướng mặt/thân quan sát được phù hợp với hướng bảng đã xác định.
- `huong_khac`: có bằng chứng hình học rõ ràng là đầu/thân quay khỏi hướng bảng.
- `khong_xac_dinh`: thiếu mặt/keypoint, bị che, góc nghiêng khó phân biệt hoặc đầu và thân cho tín hiệu mâu thuẫn.

Không dùng “không thấy mặt” làm bằng chứng cho `huong_khac`. Hướng mắt không nằm trong nhãn. Dùng [label_orientation.py](../evaluation/label_orientation.py) để vẽ box riêng quanh từng đầu, rồi chọn `board` (`ve_bang`), `other` (`huong_khac`) hoặc `unknown` (`khong_xac_dinh`). Công cụ không hiển thị dự đoán. Kéo chuột để vẽ box, nhấn `1/2/3` gán nhãn cho box mới nhất, `U` xóa box mới nhất, Enter lưu frame, Esc đánh dấu phiên incomplete. Box dùng tọa độ ảnh gốc; mỗi frame đã xem sẽ được ghi, kể cả frame không có đầu.

Ví dụ:

```powershell
python evaluation/label_orientation.py .\sample.mp4 outputs/orientation_gt.csv --session 1 --split val --frame-list outputs/repeat_frames.csv --region "0.1,0,0.9,1"
python -m evaluation.evaluate_orientation outputs/orientation_gt.csv outputs/pose_instances.csv --iou 0.50 --markdown outputs/orientation_metrics.md
```

Không giữ ID qua frame. Evaluator ghép box thủ công với box model theo IoU, báo accuracy/macro-F1 cho lớp xác định, unknown và detection miss riêng. Nhãn `unknown` trong ground truth được báo riêng. Calibration camera/bảng và ngưỡng hướng phải chốt trên validation trước khi mở test. Chưa có lớp video được gán nhãn để tạo metric thực nghiệm.

## Manifest tối thiểu

Manifest chỉ lưu mã phiên, thời gian frame, nhãn tổng hợp và điều kiện. Không lưu tên, mã SV, face embedding, liên kết track qua phiên hoặc ảnh trong Git. Để so kết quả đếm, mọi model phải nhận đúng cùng frame, target và ROI; để so model hướng, các hàng `unknown` vẫn được báo riêng thay vì xóa khỏi thống kê.
