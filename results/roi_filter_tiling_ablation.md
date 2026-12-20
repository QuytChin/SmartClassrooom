# Ablation lọc ROI và tiling

## Thiết lập

SCUT-HEAD Part A `val.txt`, 400 ảnh. Giữ cố định YOLO v8s, confidence 0,10, `imgsz=640`, preprocessing `original`, class mapping và NMS. Chỉ thay hai yếu tố trong code: lọc ROI bằng ngưỡng Otsu + opening/closing + tỷ lệ thành phần liên thông; và crop chồng lấp tự động khi ảnh rộng từ 1600 px. Đây là validation, không dùng test để chọn.

| ROI filter | Tiling | MAE | Exact-count (%) | Inference FPS | Tổng dự đoán |
|---|---|---:|---:|---:|---:|
| Bật | auto | 9,7675 | 13,25 | 15,465 | 10.710 |
| Tắt | auto | 9,7625 | 13,25 | 16,041 | 10.712 |
| Bật | tắt | 9,7675 | 13,25 | 15,593 | 10.710 |
| Tắt | tắt | 9,7625 | 13,25 | 15,647 | 10.712 |

## Diễn giải và quyết định

- Tắt ROI filter đổi MAE chỉ −0,005 đầu/ảnh, exact-count giữ nguyên, dự đoán thêm 2 box trên 400 ảnh. Lượt đo tắt nhanh hơn 0,58 FPS so với baseline, khoảng 3,7%; chênh lệch timing có thể dao động theo tải CPU.
- Tắt tiling không đổi số đếm. Kiểm tra kích thước 400 ảnh val cho thấy rộng 738–1284 px, không ảnh nào đạt ngưỡng 1600 px; nhánh tiling thực tế không được kích hoạt trong benchmark này. Kết quả không kết luận được lợi ích tiling trên camera độ phân giải cao.
- Chưa có bằng chứng morphology giúp giảm lỗi trên tập này. ROI filter được giữ dưới dạng tùy chọn để tái lập/ablation; mặc định hiện tại chưa đổi trong bộ kết quả chính để giữ cấu hình so sánh model/tiền xử lý nhất quán. Có thể cân nhắc tắt mặc định nếu ưu tiên throughput sau khi xác nhận trên validation của camera mục tiêu.

Per-image CSV/JSON của bốn lượt nằm trong `outputs/` cục bộ và bị Git ignore. Aggregate này được tạo từ metric in ra bởi `evaluation/evaluate_scut_head.py`.

## Lệnh tái lập

```powershell
python evaluation/evaluate_scut_head.py --split val --model v8s-head.pt --confidence 0.10 --preprocess original --output outputs/ablation_baseline.csv
python evaluation/evaluate_scut_head.py --split val --model v8s-head.pt --confidence 0.10 --preprocess original --no-roi-filter --output outputs/ablation_no_roi.csv
python evaluation/evaluate_scut_head.py --split val --model v8s-head.pt --confidence 0.10 --preprocess original --no-tiling --output outputs/ablation_no_tile.csv
python evaluation/evaluate_scut_head.py --split val --model v8s-head.pt --confidence 0.10 --preprocess original --no-roi-filter --no-tiling --output outputs/ablation_no_roi_no_tile.csv
```
