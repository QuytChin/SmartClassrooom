# SMART ROOM — Phân tích Giải pháp, Kết quả, Hạn chế & Tính đặc thù

Tài liệu này phục vụ trực tiếp cho phần thuyết minh **báo cáo đồ án Xử lý ảnh số**, tập trung làm rõ: (1) kịch bản nghiệp vụ điểm danh hoàn chỉnh, (2) các giải pháp kỹ thuật đã triển khai, (3) kết quả thực nghiệm **đã kiểm chứng vs chưa đo**, và (4) **tính đặc thù của giải pháp**.

---

## 1. Kịch bản Điểm danh & Giám sát lớp học hoàn chỉnh

Hệ thống giải quyết trọn vòng đời của một lớp học phần thực tế thay vì chỉ là bản demo nhận diện khuôn mặt rời rạc:

1. **Chuẩn bị lớp học (Import CSV):** Giảng viên import danh sách sinh viên từ file CSV/TSV (`MSSV, Họ tên`). Sinh viên mới được khởi tạo ở trạng thái **`Chưa đăng ký mặt`** (`unregistered`), sinh viên đã có hồ sơ từ lớp khác được **dùng chung vector khuôn mặt** thông qua bảng trung gian `class_members`.
2. **Đăng ký & Phê duyệt hồ sơ:** Sinh viên quét mã QR động (xoay 5 phút) để thu 5 tư thế khuôn mặt dưới hướng dẫn `YuNet` (`vision/enrollment.py`). Hệ thống kiểm tra chống trùng MSSV, họ tên, vector khuôn mặt và chỉ cho phép đăng ký đúng MSSV trong danh sách lớp. Giảng viên kiểm tra ảnh mẫu và duyệt (`pending` → `active`) trên Dashboard.
3. **Điểm danh chính thức đầu giờ (Check-in 1:1):** Sinh viên nhập MSSV → kiểm tra `preflight` (đúng lớp, đã duyệt, chưa check-in) → thu chuỗi 12 khung hình kiểm tra nhất quán danh tính (`SFace 128D`) kết hợp heuristic chớp mắt (`EAR trajectory`) và viền màn hình (`Canny/Hough`). Nếu lỗi 3 lần, sinh viên gửi yêu cầu **duyệt thủ công** lên Dashboard.
4. **Theo dõi hiện diện & hành vi giữa giờ (Camera tổng thể):**
   - Camera tổng thể (webcam laptop hoặc Camo điện thoại) chạy `YOLO26n` 2 lớp `head`/`person` độc lập để đếm sĩ số thực tế.
   - Đồng thời xác nhận danh tính từng track (`arbitrate_track_identities`), tích lũy **thời gian có mặt thực tế (`presence_seconds`)**, **thời gian hướng bảng (`facing_seconds`)**, **thời gian cúi đầu ghi bài (`head_down_seconds`)**, và **thời gian làm việc riêng (`off_task_seconds`)** theo 3 **kịch bản tiết học**:
     - `Nghe giảng (lecture)`: `QUAY NGANG` / `NHAM MAT KEO DAI` / `NGANG CAO` kéo dài tính là `off_task`; `CUI DAU` ghi chép vẫn là hợp lệ.
     - `Làm bài / Ghi chép (seatwork)`: ưu tiên ghi nhận cúi đầu ghi bài hợp lệ, tách riêng quay ngang kéo dài.
     - `Thảo luận nhóm (discussion)`: quay ngang trao đổi giữa các sinh viên **không** bị tính là làm việc riêng.
   - **Đối chiếu chống gian lận kịch bản:** tự động gắn cờ **`CHECKIN_KHONG_HIEN_DIEN_CAM`** (đã check-in nhưng camera lớp không ghi nhận hiện diện) và **`CO_TREN_CAM_CHUA_CHECKIN`** (có mặt trên camera nhưng chưa check-in).
5. **Chốt buổi & Báo cáo cấp lớp:**
   - Khi bấm **Đóng buổi & Chốt vắng**, hệ thống khóa `session_members` (tránh thay đổi danh sách lớp hôm sau làm sai lịch sử buổi cũ), tự phân loại `Vắng` không tạo `checked_in_at` giả, hỗ trợ chấm **`Có phép`** kèm lý do.
   - Xuất 2 loại báo cáo CSV (`UTF-8-SIG` mở chuẩn Excel): **báo cáo từng buổi** (đủ 100% thành viên + thời gian có mặt/làm riêng/% tập trung/cảnh báo) và **báo cáo tổng hợp theo lớp xuyên suốt nhiều buổi** (`bao_cao_lop_<class_id>.csv`).

---

## 2. Tính đặc thù của giải pháp (Khác biệt so với việc "chỉ gọi AI có sẵn")

1. **Kiến trúc lai 2 tầng tách bạch trách nhiệm (Check-in 1:1 + Camera tổng thể):**
   - Không ép camera lớp đặt xa (mặt nhỏ, đeo kính, ngược sáng) phải gánh luôn nhiệm vụ điểm danh và bắt cả lớp chớp mắt.
   - Kết hợp **tầng xác thực cận mặt 1:1** làm nguồn điểm danh chính thức và **tầng quan sát toàn lớp** để đếm Head/Person độc lập, đo thời gian có mặt thực tế và phát hiện lệch sĩ số chống check-in hộ.
2. **Tầng Xử lý ảnh số Chương 5 tự triển khai rõ ràng (`vision/preprocess.py`, `vision/liveness.py`):**
   - **Tiền xử lý thích ứng không lệch màu:** Chuyển `BGR → CIELAB`, chỉ xử lý kênh độ sáng `L` bằng Adaptive Gamma (khi ảnh tối) và `CLAHE` (khi tương phản thấp).
   - **Kiểm định chất lượng & phân đoạn ROI Chương 5:** Phương sai toán tử bậc 2 `Laplacian Variance` lọc ảnh mờ; đạo hàm `Sobel` + ngưỡng cục bộ `Adaptive Gaussian` + `Morphology Open/Close` + `Connected Components` kiểm định ROI khuôn mặt và hiển thị trực quan trực tiếp qua phím `D`.
   - **Heuristic chống ảnh chụp màn hình:** `GaussianBlur → Canny → Morphology Close → Contour tứ giác` + `HoughLinesP` dò khung viền điện thoại quanh khuôn mặt.
3. **Cơ chế ổn định bài toán lớp học thực tế:**
   - **Phân giải danh tính toàn cục (`arbitrate_track_identities`):** Không xử lý từng track độc lập; mỗi `MSSV` chỉ được sở hữu tối đa 1 track tại cùng thời điểm dựa trên điểm bằng chứng tích lũy, độ mới, độ nét và lịch sử track. Khi 2 sinh viên giao cắt khó phân biệt, hệ thống chuyển tạm sang `conflicted` và dừng gắn hành vi theo tên.
   - **Gom hành vi theo episode có ngữ cảnh tiết học:** Dùng hysteresis (mất pose ngắn không làm reset timer, không cộng thời gian `unknown`), cooldown chống spam, `event_id` idempotent qua `camera_outbox` SQLite WAL và thích ứng theo chế độ *Nghe giảng / Làm bài / Thảo luận nhóm*.
4. **Tính trung thực khoa học về giới hạn:** Không coi tỷ lệ hướng đầu là thước đo tuyệt đối mức độ hiểu bài hay điểm số sinh viên; không tuyên bố chống giả mạo hoàn chỉnh đối với video phát lại khi chưa có mô hình PAD chuyên dụng và số liệu đo thực tế.

---

## 3. Kết quả đã kiểm chứng vs Hạng mục `CHƯA ĐO`

### 3.1. Đã kiểm chứng tự động (chạy trên SQLite tạm & fixture tổng hợp)
- Toàn bộ chức năng lõi (Import CSV đa lớp, vòng đời buổi học & chốt vắng/có phép, thời gian có mặt/làm riêng/cảnh báo kịch bản, chế độ thảo luận/nghe giảng, báo cáo tổng hợp lớp nhiều buổi, phân giải xung đột 2 track, episode hành vi idempotent, xóa hồ sơ an toàn chống path traversal, migration DB cũ) đều được kiểm thử tự động và chạy lặp lại ổn định.
- Đánh giá detector `YOLO26n` công khai được ghi nhận trung thực tại [results/final_acceptance.md](results/final_acceptance.md) (baseline `yolo26n-head-person.pt` được giữ vì các bản fine-tune Open Images làm giảm chỉ số Head trên holdout).

### 3.2. Các chỉ số còn cần đo thực tế (`CHƯA ĐO` — không tự bịa số liệu)
- `FAR / FRR` nhận diện khuôn mặt `YuNet + SFace` trên người thật tại lớp (có kính, thiếu sáng, khoảng cách xa).
- `APCER / BPCER` kiểm tra chống giả mạo (ảnh in, ảnh màn hình điện thoại, video replay phát lại).
- Bảng **Ablation tiền xử lý XLAS** (`original` → `gamma_only` → `clahe_only` → `adaptive_pipeline`) trên tập ảnh lớp học thật tách rời phiên quay (`evaluation/ablate_face_preprocessing.py`).
- Độ chính xác đếm `Head / Person` và thời gian có mặt thực tế so với gán nhãn thủ công trên video lớp học thật.

Công cụ và giao thức đo chuẩn hóa đã sẵn sàng tại [docs/face_pad_ablation_protocol.md](docs/face_pad_ablation_protocol.md).
