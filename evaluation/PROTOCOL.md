# Thực nghiệm SMART ROOM — CHƯA ĐO

Chưa có dữ liệu thực nghiệm lớp học, FAR/FRR hoặc PAD đủ tin cậy trong gói này.
Unit test dùng số liệu tổng hợp để kiểm tra phần mềm, không phải kết quả thực nghiệm.
Không đọc ảnh/database thật để thử nghiệm nếu chưa có sự đồng ý rõ ràng.

## Thiết kế và phép thử

- Dùng mã người ẩn danh, có đồng ý thu thập; xác định thời hạn lưu và quyền xóa.
- Một trial là một lần người thực hiện trọn quy trình check-in; không coi từng frame liên tiếp là trial độc lập.
- Lập kế hoạch trước: ví dụ ít nhất 20 người, 3 phiên khác ngày, 5 lần/điều kiện/người.
  Đây là kế hoạch đề xuất, không phải mẫu đã thu hoặc bảo đảm độ tin cậy thống kê.
- Điều kiện: người thật đã đăng ký (`genuine`), người thật chưa đăng ký (`impostor`), ảnh in
  (`print`), ảnh trên màn hình (`screen`), video phát lại (`replay`). Dùng dữ liệu do người
  tham gia cho phép; ghi thiết bị, vật liệu, độ sáng, khoảng cách và kính.
- Với mỗi nhóm, thử sáng bình thường/thiếu sáng/ngược sáng; khoảng cách 0.5/1/2m;
  có/không kính nếu phù hợp. Camera lớp có protocol riêng ở 2/4/6m với sĩ số ground truth.
- Ghi thất bại phát hiện mặt, nhận sai người, unknown, PAD từ chối và quyết định cuối riêng;
  không loại các lần thất bại ra khỏi mẫu để làm đẹp tỷ lệ. Thiếu phép đo để trống, không điền 0.
- Lưu phiên bản code/model, ngưỡng cosine, cấu hình PAD, CPU/GPU, độ phân giải và đường xử lý.
- Chọn ngưỡng chỉ trên validation, khóa cấu hình trước test. Giữ toàn bộ frame cùng video/phiên
  trong một split. Để đánh giá khả năng tổng quát, tách người validation/test; với nhận diện,
  mỗi nhóm có gallery của chính nhóm đó nhưng ảnh gallery phải ở phiên khác ảnh kiểm tra.
- Báo mẫu số và khoảng tin cậy nhị thức cho các tỷ lệ; mẫu nhỏ hoặc 0 lỗi không chứng minh an toàn tuyệt đối.

## Template và CLI

Chạy tại thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe -m evaluation.experiments init --directory experiments
.\.venv\Scripts\python.exe -m evaluation.experiments summarize --csv experiments/trials.csv
```

Lệnh init chỉ tạo header CSV, manifest rỗng và cấu hình `CHƯA ĐO`; không tạo trial giả.
Không ghi đè template đã tồn tại. Điền `trials.csv` bằng Excel hoặc dùng
`record --csv <file> --json '<JSON object>'` với các cột của template. Quyết định dùng `0/1`.
`capture_session` phải là mã toàn cục duy nhất cho một lần quay, không tái sử dụng giữa split.

Định nghĩa báo cáo:

| Chỉ số | Mẫu số và ý nghĩa |
|---|---|
| FAR cuối | Số trial `impostor` được hệ thống chấp nhận / trial impostor có quyết định |
| FRR cuối | Số trial `genuine` bị từ chối / trial genuine có quyết định |
| Lỗi nhận dạng genuine | `identity_correct=0` / genuine có đánh giá danh tính, độc lập PAD |
| PAD BPCER | Người thật genuine bị PAD từ chối / genuine có quyết định PAD |
| PAD APCER | Tấn công được PAD chấp nhận / trial tấn công có quyết định PAD; tách print/screen/replay |
| Detection recall | GT face được ghép IoU ≥ 0.5 / tổng GT face, mỗi GT chỉ được ghép một lần |
| Unknown | Số mặt GT đã phát hiện nhưng không gán được tên / số mặt GT đã phát hiện |
| Lỗi tên | Số mặt GT đã phát hiện được gán sai tên / số mặt GT đã phát hiện |
| Latency | Đầu nhận request đến trả kết quả, ms/trial, median và p95; ghi rõ có/không network |
| Processing FPS | Tổng frame xử lý / tổng thời gian xử lý; không dùng FPS camera khai báo |

FAR cuối không đồng nhất với tỷ lệ chấp nhận sai của riêng SFace. Hãy báo cả kết quả nhận
dạng độc lập và PAD. Tổng hợp hiện tính tỷ lệ từ những ô có quyết định, kèm mẫu số `n`;
người thực nghiệm phải báo thêm số ô thiếu/không hoàn thành và lý do, tránh selection bias.
Không gộp các cấu hình ngưỡng khác nhau thành một con số.

## Ablation ghép cặp YuNet/SFace

Dùng cùng ảnh, GT box/danh tính, gallery và ngưỡng đã chọn trên validation cho bốn nhánh:
`raw`, `gamma` riêng, `clahe` riêng, `adaptive` (pipeline hiện tại).
Không lấy ảnh từ `outputs/faces` hoặc embeddings thật tự động.

Mỗi dòng `images.jsonl` là một JSON object:

```json
{"image_id":"P001-test-001","path":"consented/image.jpg","capture_session":"P001-day2","split":"test","faces":[{"box":[10,20,120,150],"student_id":"P001"}]}
```

Đây chỉ là ví dụ định dạng, không phải dữ liệu đã tồn tại. `split` có thể là `gallery`,
`validation`, `test`; ảnh gallery phải có đúng một mặt. Người lạ dùng `student_id="unknown"`
và không có trong gallery. Không dùng ảnh test để chọn ngưỡng hoặc tạo gallery.
Trong `thresholds.json`, chỉ đặt `status="validated"`, `selected_on="validation"` và
`cosine_threshold=<ngưỡng>` sau khi đã chọn bằng validation thật, lưu protocol chọn ngưỡng.

```powershell
.\.venv\Scripts\python.exe -m evaluation.ablation --manifest experiments/images.jsonl --thresholds experiments/thresholds.json --output experiments/ablation.csv
```

CLI chỉ dùng model local, không tải thêm/train. Kết quả gồm TP/FP detection, wrong identity,
unknown, latency mỗi ảnh/nhánh. `images_per_second` là throughput ảnh tĩnh, không gọi là FPS
lớp học. Tổng hợp paired differences trên cùng ảnh và bootstrap theo người/phiên, không theo
frame độc lập. Nhãn hướng đầu cần người gán nhãn và hiệu chuẩn camera; không có nhãn
"mất tập trung" hoặc "ngủ" suy ra từ cúi đầu.
