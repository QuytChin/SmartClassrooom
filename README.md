# SmartClassroom

Demo cục bộ để đếm vùng đầu trong luồng webcam/video bằng YOLO và xuất thống kê tổng hợp. Có benchmark offline trên SCUT-HEAD Part A; chưa có kết quả đánh giá trên video lớp học mục tiêu.

## Môi trường

- Windows 11, Python 3.12 (môi trường hiện tại).
- Cài dependency trong môi trường ảo: `python -m venv .venv`, sau đó kích hoạt môi trường và chạy `python -m pip install -r requirements_demo.txt`.
- Script mặc định dùng `models/11n-head.pt`; nếu weights bị thiếu, script tải từ Hugging Face `wesjos/YOLO-head-detection`. Kiểm tra license và điều khoản weights trước khi phân phối.

## Chạy

```powershell
python demo_lop_hoc.py                         # tự tìm webcam
python demo_lop_hoc.py --source 1              # chọn camera index 1
python demo_lop_hoc.py --source .\sample.mp4   # chạy video file
python demo_lop_hoc.py --source .\sample.mp4 --headless --model 11n-head.pt --confidence 0.10
python demo_lop_hoc.py --source .\sample.mp4 --headless --preprocess original --frame-log outputs/original.csv
python demo_lop_hoc.py --source .\sample.mp4 --headless --preprocess clahe --frame-log outputs/clahe.csv
```

Chọn camera trong cửa sổ; `C` thử camera kế tiếp, `I`/nút NAP ANH chọn ảnh tĩnh, `Q` hoặc `Esc` kết thúc. `--confidence`, `--model`, `--output` và `--frame-log` cho phép đặt ngưỡng, weights và nơi xuất CSV. Mặc định ghi thống kê phiên và log từng frame vào `outputs/`. Chế độ `--headless` chỉ kết thúc tự động khi hết video.

Để đối chiếu với nhãn thủ công CSV (`frame,count_gt`):

```powershell
python evaluation/evaluate_counts.py labels.csv outputs/original.csv outputs/clahe.csv --output outputs/metrics.json
```

Chấp nhận các biến thể tiền xử lý `original`, `gaussian3`, `gaussian5`, `gamma`, `clahe`, `adaptive`. Đánh giá nhiều CSV cùng lúc để nhận ΔMAE/ΔFPS so với log `original`. Metric chỉ có ý nghĩa với nhãn thật trên frame tương ứng. `inference_fps` là tốc độ detector xử lý, không bao gồm decode/hiển thị.

## Giới hạn hiện tại

- Nhánh pose/hướng chưa tích hợp vào app; giao diện ghi “chưa hiệu chuẩn”.
- Có benchmark trên SCUT-HEAD Part A test split 500 ảnh. Chưa có video lớp học của project để kiểm tra generalization ngoài bộ dữ liệu.
- Bảng kết quả và ghi chú phân tích: [results/analysis.md](results/analysis.md); metrics máy đọc được: [results/scut_head_part_a_test.json](results/scut_head_part_a_test.json).
- Hướng đầu chưa được hiệu chuẩn theo camera/bảng và chưa đánh giá; coi là không xác định.
- `efficientdet_lite2.tflite` và các weights khác chưa được xác nhận tương thích với cùng pipeline/nhãn để so sánh công bằng.
- Không suy luận sự tập trung, cảm xúc, ý định hoặc danh tính.

Tiến độ và blocker được ghi trong [docs/project_status.md](docs/project_status.md). Quy tắc đánh giá xem [docs/evaluation_protocol.md](docs/evaluation_protocol.md).
