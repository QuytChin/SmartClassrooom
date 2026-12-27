# Protocol Thực nghiệm Nhận diện Khuôn mặt, PAD & Ablation Tiền xử lý (YuNet + SFace)

Tài liệu này quy định giao thức đo thực nghiệm bổ sung cho SMART ROOM trước khi bảo vệ đồ án. **Tuyệt đối không dùng ảnh khuôn mặt trong database thật (`outputs/faces/`) khi chưa có sự đồng ý rõ ràng cho mục đích kiểm thử, và không điền số liệu ước đoán khi chưa đo.**

## 1. Quy tắc tách dữ liệu & chống rò rỉ (Data Leakage Prevention)

1. **Tách theo phiên quay (`session_group`):** Ảnh đăng ký (`gallery`) và ảnh kiểm thử (`probes`) của cùng một người **phải được thu ở hai phiên/thời điểm độc lập** (khác ánh sáng/góc đứng hoặc khác buổi). Công cụ `evaluation/ablate_face_preprocessing.py` tự động kiểm tra và chặn bằng `ValueError` nếu trùng file hoặc trùng `(subject_id, session_group)`.
2. **Tách người chưa đăng ký (`impostor`):** Phải có ít nhất `>= 3` người tình nguyện **không có mặt trong gallery** để đo `FAR` thực tế.
3. **Cố định ngưỡng từ Validation:** Mọi ngưỡng (`SFACE_COSINE_THRESHOLD = 0.363`, ngưỡng chớp mắt `EAR`, ngưỡng Canny/Hough) phải chốt trên `split=val` trước khi chạy `split=test` đúng một lần.

## 2. Định nghĩa đơn vị phép thử & các chỉ số báo cáo

### 2.1. Thực nghiệm Check-in & Chống giả mạo (`evaluation/evaluate_identity_pad.py`)
- **Đơn vị phép thử (1 trial):** 1 lượt bấm xác minh chuỗi 12 frame trên web check-in (hoặc 1 lượt đưa vật thể trước camera).
- **Ma trận thử tối thiểu khuyến nghị:**
  - `genuine` (người thật đã đăng ký): 5 người × 3 điều kiện sáng (`sang_thuong`, `thieu_sang`, `nguoc_sang`) × 2 trạng thái kính (`none`, `clear`/`thick_frame`) = 30 lượt.
  - `impostor` (người thật chưa đăng ký): 3 người × 3 lượt = 9 lượt.
  - `print_attack` (ảnh in giấy A4/A5 phẳng và uốn cong nhẹ): 10 lượt.
  - `screen_attack` (ảnh tĩnh mở trên màn hình điện thoại ở khoảng cách lộ viền và sát ống kính): 10 lượt.
  - `replay_attack` (video quay sẵn người thật đang chớp mắt phát trên điện thoại/tablet): 10 lượt.
- **Định nghĩa chỉ số:**
  - `Detection Recall`: Tỷ lệ lượt `genuine` phát hiện được đúng 1 khuôn mặt hợp lệ.
  - `Biometric FRR`: Tỷ lệ lượt `genuine` không vượt qua bước phát hiện + khớp danh tính SFace (tính trước PAD).
  - `Biometric FAR`: Tỷ lệ lượt `impostor` bị khớp nhầm `>= ngưỡng` với một hồ sơ trong lớp.
  - `BPCER`: Tỷ lệ lượt `genuine` đã khớp mặt nhưng bị bước kiểm tra chớp mắt/viền màn hình từ chối nhầm.
  - `APCER` (tổng và theo từng loại tấn công): Tỷ lệ lượt tấn công giả mạo vượt qua được bước kiểm tra PAD.
  - `End-to-End FRR / FAR` và `Latency (mean / median / p95 ms)`.

### 2.2. Thực nghiệm Ablation Tiền xử lý XLAS (`evaluation/ablate_face_preprocessing.py`)
- **4 cấu hình so sánh trên cùng ảnh & cùng ngưỡng:**
  1. `original`: Ảnh BGR gốc.
  2. `gamma_only`: Chỉ chỉnh Adaptive Gamma trên kênh `L` (`CIELAB`).
  3. `clahe_only`: Chỉ cân bằng tương phản cục bộ `CLAHE` trên kênh `L` (`CIELAB`).
  4. `adaptive_pipeline`: Pipeline thích ứng đầy đủ đang chạy trong `vision/preprocess.py`.
- **Khoảng cách thử trên camera tổng thể:** `1.0m` (hàng đầu), `2.5m` (giữa lớp), `4.0m` (cuối lớp nhỏ).

## 3. Lệnh CLI thực thi

```powershell
# 1. Tạo file CSV mẫu rỗng cho thực nghiệm Check-in & PAD
.\.venv\Scripts\python.exe -B -m evaluation.evaluate_identity_pad --trials outputs/eval_pad_trials.csv --init-template

# Sau khi điền kết quả đo thực tế vào outputs/eval_pad_trials.csv:
.\.venv\Scripts\python.exe -B -m evaluation.evaluate_identity_pad --trials outputs/eval_pad_trials.csv --json-out outputs/eval_pad_summary.json --markdown-out results/identity_pad_evaluation.md

# 2. Tạo manifest mẫu cho Ablation Tiền xử lý YuNet + SFace
.\.venv\Scripts\python.exe -B -m evaluation.ablate_face_preprocessing --init-template outputs/ablation_manifests

# Sau khi chuẩn bị ảnh đã được đồng ý và điền manifest:
.\.venv\Scripts\python.exe -B -m evaluation.ablate_face_preprocessing --gallery outputs/ablation_manifests/gallery_manifest.csv --probes outputs/ablation_manifests/probes_manifest.csv --split test --markdown-out results/face_preprocessing_ablation.md
```

## 4. Bảng trạng thái hiện tại (trước khi thu thập dữ liệu người thật)

| Hạng mục đo | Công cụ CLI | Trạng thái số liệu |
|---|---|---|
| Biometric FAR / FRR trên người thật & người lạ | `evaluation/evaluate_identity_pad.py` | **CHƯA ĐO** |
| PAD APCER / BPCER (ảnh in, màn hình ĐT, video replay) | `evaluation/evaluate_identity_pad.py` | **CHƯA ĐO** |
| Ablation YuNet + SFace (`original` vs `gamma` vs `clahe` vs `adaptive`) | `evaluation/ablate_face_preprocessing.py` | **CHƯA ĐO** |
