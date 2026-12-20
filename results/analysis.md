# Phân tích kết quả benchmark SCUT-HEAD Part A

Cập nhật: 20/12/2026. Đây là ghi chú kết quả để tiếp tục phân tích, không phải kết luận độ chính xác của hệ thống trong lớp học thật.

## Phạm vi đo

- 500 ảnh thuộc `test.txt`, dùng bounding box đầu do SCUT-HEAD Part A cung cấp; tổng ground truth 17.218 đầu.
- Chọn confidence 0,10 từ 400 ảnh `val.txt` bằng MAE v8s, sau đó giữ nguyên ngưỡng khi chạy test.
- Cùng input, class mapping, NMS và preprocessing `original` trong so sánh hai model.
- YOLO `imgsz=640` cho các bảng chính; tile tự động chỉ dùng nếu chiều rộng từ 1.600 px.
- FPS chỉ tính thời gian inference của detector; không gồm giải mã ảnh, hiển thị hoặc I/O.
- Môi trường hiện tại: Windows 11, Python 3.12.10, Intel i7-13620H, PyTorch CPU; không có CUDA.

## So sánh model ở confidence 0,10

| Model | MAE (đầu/ảnh) | Đếm đúng (%) | Inference FPS | Ảnh đếm thiếu (%) | Tổng dự đoán |
|---|---:|---:|---:|---:|---:|
| v8s-head | 8,95 | 11,6 | 16,33 | 74,8 | 13.023 |
| 11n-head | 7,35 | 10,2 | 34,28 | 71,8 | 14.105 |

11n giảm MAE 1,60 đầu/ảnh và đạt throughput khoảng 2,10 lần v8s. Exact-count thấp hơn 1,4 điểm phần trăm. Cả hai model đều đếm thiếu trên phần lớn ảnh; chưa nên dùng count như số người thực tế trong lớp.

## Chọn confidence trên validation

| Confidence | MAE val | Exact-count val |
|---:|---:|---:|
| 0,10 | 9,77 | 13,25% |
| 0,15 | 12,32 | 12,50% |
| 0,20 | 14,24 | 9,75% |
| 0,25 | 15,97 | 10,75% |
| 0,35 | 18,84 | 7,50% |
| 0,45 | 21,39 | 5,75% |

Confidence 0,10 có MAE thấp nhất trên validation trong lưới đã thử. Đây là cách chọn ngưỡng cho thí nghiệm này, không chứng minh ngưỡng tối ưu cho camera hoặc model khác.

## Tiền xử lý v8s trên test ở confidence 0,10

| Phương pháp | MAE | Exact-count (%) | FPS | ΔMAE so với ảnh gốc |
|---|---:|---:|---:|---:|
| Original | 8,95 | 11,6 | 16,33 | 0,00 |
| Gaussian 3×3 | 12,86 | 11,4 | 15,98 | -3,91 |
| Gaussian 5×5 | 16,89 | 9,4 | 15,31 | -7,94 |
| Gamma 0,85 | 9,02 | 14,2 | 13,69 | -0,07 |
| CLAHE (clip 1,5; grid 8×8) | 8,55 | 11,4 | 13,58 | +0,40 |
| Adaptive | 9,01 | 12,6 | 13,94 | -0,06 |

ΔMAE được tính là MAE ảnh gốc trừ MAE phương án, nên giá trị dương là giảm lỗi. CLAHE giảm MAE 0,40 nhưng tốn thêm thời gian và exact-count giảm nhẹ; ảnh gốc giữ throughput cao hơn. Gaussian làm MAE tăng rõ, phù hợp giả thuyết smoothing có thể xóa chi tiết đầu nhỏ.

## Lỗi theo mật độ

| Số đầu theo nhãn | Số ảnh | v8s MAE | 11n MAE | v8s đếm thiếu (%) |
|---|---:|---:|---:|---:|
| 0–19 | 272 | 2,21 | 2,61 | 63,6 |
| 20–49 | 31 | 12,39 | 10,84 | 96,8 |
| 50+ | 197 | 17,72 | 13,34 | 86,8 |

Sai số tăng mạnh ở các ảnh đông, là điều kiện liên quan trực tiếp tới ứng dụng lớp học. Phân tích tiếp theo nên xem ví dụ miss/double-count theo mật độ, kích thước box, che khuất và độ phân giải trước khi cân nhắc tiling hoặc fine-tuning.

## Giới hạn và nguy cơ diễn giải

1. Đây là bộ ảnh tĩnh công khai, không phải video từ camera dự kiến lắp trên lớp.
2. Ground truth là annotation của dataset, không phải video do nhóm thu và gán nhãn thủ công. Tiêu chí đánh giá video mục tiêu vẫn chưa đạt.
3. Model card không nêu tập train; không loại trừ khả năng weights đã thấy ảnh SCUT-HEAD, nên test có nguy cơ rò rỉ pretraining và metric có thể lạc quan.
4. Chưa đánh giá camera thật, hướng đầu/thân, điều kiện ánh sáng/vị trí lắp hoặc độ trễ end-to-end.
5. SCUT-HEAD chỉ cho nghiên cứu học thuật theo điều khoản tác giả; không commit ảnh/XML và không phân phối lại.

## Tệp nguồn và tái lập

- Aggregate metrics: [`scut_head_part_a_test.json`](scut_head_part_a_test.json)
- [Độ chính xác khung bao và lỗi bị che khuất khi chỉ xét số đếm](boxes.md)
- Lệnh tải/chuẩn bị và chạy evaluator: [`README.md`](README.md)
- Protocol: [`../docs/evaluation_protocol.md`](../docs/evaluation_protocol.md)
- Nguồn dữ liệu: [HCIILAB SCUT-HEAD Dataset Release](https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release)
