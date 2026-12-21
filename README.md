# SmartClassroom

Demo cục bộ để phát hiện và đếm Head/Person riêng trong webcam/video bằng YOLO26n, đồng thời xuất thống kê tổng hợp. Baseline đã được so với fine-tune trên public Open Images test; chưa có video lớp học mục tiêu được gán nhãn để xác nhận accuracy webcam.

## Môi trường

- Windows 11, Python 3.12 (môi trường hiện tại).
- Cài dependency đầy đủ cho detector, SMART ROOM server/camera và head pose trong môi trường ảo: `python -m venv .venv`, sau đó kích hoạt môi trường và chạy `python -m pip install -r requirements_demo.txt`. Gói OpenCV contrib cung cấp FaceRecognizerSF; MediaPipe được server dùng cho xác minh blink và ước lượng pose. Trên Windows Python 3.12, nếu cài mới cần thời gian tải các wheel MediaPipe/OpenCV.
- CLI mặc định dùng `models/yolo26n-head-person.pt`, checkpoint YOLO26n hai lớp Head/Person huấn luyện trên CrowdHuman. Mỗi frame gọi model một lần; Head và Person có tracker/count filter độc lập và không cộng hai count với nhau.

## Chạy

```powershell
python demo_lop_hoc.py                         # tự tìm webcam
python demo_lop_hoc.py --source 1              # chọn camera index 1
python demo_lop_hoc.py --source .\sample.mp4   # chạy video file
python demo_lop_hoc.py --source .\sample.mp4 --headless --model yolo26n-head-person.pt --confidence 0.05 --imgsz 960
python demo_lop_hoc.py --source camera --max-frames 90       # webcam smoke/short preview
python demo_lop_hoc.py --source .\sample.mp4 --headless --preprocess original --frame-log outputs/original.csv
python demo_lop_hoc.py --source .\sample.mp4 --headless --preprocess clahe --frame-log outputs/clahe.csv
```

Weights khởi tạo hai lớp lấy từ model card CrowdHuman; checkpoint fine-tune của nhóm (nếu giữ lại) cũng kế thừa điều kiện phi thương mại. Benchmark trên model card là tự báo cáo, chưa đại diện lớp học của nhóm. Ảnh CrowdHuman không được phân phối lại.

```powershell
python training/prepare_openimages_head_person.py --source .codex-build/openimages_head_v2 --output .codex-build/openimages_head_person_v1
python training/train_head_detector.py --model models/yolo26n-head-person.pt --data .codex-build/openimages_head_person_v1/dataset.yaml --imgsz 640 --batch 4 --workers 4 --epochs 10 --name yolo26n_head_person_openimages_v1
```

The high-density public-data preparation used in the latest experiment can be reproduced from local Open Images annotation/metadata CSVs:

```powershell
python training/prepare_openimages_high_density.py --annotations .codex-build/openimages_v6/oidv6-train-annotations-bbox.csv --metadata .codex-build/openimages_v6/oidv6-train-images-with-labels-with-rotation.csv --existing .codex-build/datasets/openimages_head_person_v2 --output .codex-build/datasets/openimages_head_person_v3
python training/train_head_detector.py --model models/yolo26n-head-person.pt --data .codex-build/datasets/openimages_head_person_v3/dataset.yaml --imgsz 640 --batch 4 --workers 4 --epochs 3 --name yolo26n_head_person_highdensity_repro
```

Keep candidate weights under `.codex-build`; they are not the default. Open Images validation is for training diagnostics and threshold selection; report independent test once. Use `results/phase2_benchmark.md` for this project's current A/B evidence.

SCUT Part B's official held-out test split can be prepared separately and evaluated with:

```powershell
python training/prepare_scut_part_b_test.py
python evaluation/evaluate_yolo_head_dataset.py --data .codex-build/scut_part_b_test_v1 --split test --model .codex-build/training_runs/yolo26n_head_person_openimages_v1/weights/best.pt --confidence 0.05 --imgsz 960 --output outputs/scut_b_yolo26n_test.csv
```

Chọn camera trong cửa sổ; `C` thử camera kế tiếp, `I`/nút NAP ANH chọn ảnh tĩnh, `Q` hoặc `Esc` kết thúc. `--confidence`, `--imgsz`, `--model`, `--output` và `--frame-log` cho phép đặt ngưỡng, kích thước inference, weights và nơi xuất CSV. Mặc định ghi thống kê phiên và log từng frame vào `outputs/`. `--max-frames N` tự dừng sau N frame nguồn, hữu ích cho smoke test webcam có giới hạn; `--headless` không mở cửa sổ và phù hợp với video file.

YOLO26n chạy một lần trên toàn frame, không tiled crop và không áp dụng morphology hậu kỳ lên box. Cả hai lớp được giải mã từ cùng output; Head và Person count được tính riêng.

Để đối chiếu với nhãn thủ công CSV (`frame,count_gt`):

```powershell
python evaluation/label_video.py .\sample.mp4 outputs/labels.csv --session 1 --split test --lighting binh_thuong --distance 4 --occlusion it --posture ngoi
python evaluation/evaluate_counts.py outputs/labels.csv outputs/original.csv outputs/clahe.csv --output outputs/metrics.json --markdown outputs/metrics.md
```

Chấp nhận các biến thể tiền xử lý `original`, `gaussian3`, `gaussian5`, `gamma`, `clahe`, `adaptive`. Frame log có số đếm, thời gian inference, FPS vòng xử lý, kích thước frame, nguồn và cấu hình model. Evaluator nhận nhiều CSV để nhận ΔMAE/ΔFPS so với log `original`; chỉ ghép frame có nhãn tương ứng. `inference_fps` chỉ tính detector; `mean_processing_fps` là trung bình FPS vòng đọc/xử lý/hiển thị, gồm thêm thời gian I/O và UI.

Mỗi clip có FPS cố định dùng một CSV mới. Gán nhãn trước khi xem dự đoán. Các điều kiện ví dụ trên áp dụng cho cả clip, hãy điền theo thực tế hoặc bỏ tùy chọn nếu chưa biết. Nhập số đầu, nhấn Enter để lưu, Backspace để sửa, Esc để kết thúc. Nhập khoảng như `12-14` nếu chưa chắc. Công cụ lấy một frame mỗi giây từ frame 1 tại 0 giây. Mỗi mẫu đã nhập được ghi ngay xuống đĩa. Không lưu ảnh.

Báo cáo loại mẫu mơ hồ, tách nhóm điều kiện và dùng thứ tự log trên dòng lệnh để đánh số lượt. Chạy thêm với `--smoothed --markdown outputs/smoothed.md` để so số ước lượng. Giữ cùng clip, model và cấu hình khi so tiền xử lý. Các log cần cùng frame và timestamp. Dùng đúng một log original để có chênh lệch tổng. Kiểm tra tên clip trước khi chạy vì hai video có thể có cùng lịch frame.

Để đo tính nhất quán, lấy mẫu mù ít nhất 20% frame, gán lại sau tối thiểu 24 giờ mà không xem count cũ, rồi so hai lượt:

```powershell
python -m evaluation.sample_reannotation outputs/labels_first.csv outputs/repeat_frames.csv --fraction 0.20 --seed 2026
python evaluation/label_video.py .\sample.mp4 outputs/labels_repeat.csv --session 1 --split test --frame-list outputs/repeat_frames.csv --target heads
python -m evaluation.compare_labels outputs/labels_first.csv outputs/labels_repeat.csv --first-time "2026-12-20T10:00:00+07:00" --second-time "2026-12-21T10:00:00+07:00" --markdown outputs/label_agreement.md
```

Sampling manifest chỉ chứa frame ID, không chứa nhãn cũ. Công cụ báo MAE/exact agreement trên cặp count rõ và tách các khoảng mơ hồ.

## Vùng quan sát

Thêm `--region "0.1,0,0.9,1"` vào cả lệnh chạy camera/video và lệnh gán nhãn để bỏ 10% chiều rộng ở mỗi bên. Bốn số lần lượt là trái, trên, phải, dưới theo tỷ lệ từ góc trên trái ảnh gốc. Mặc định dùng toàn ảnh. Chọn vùng hẹp sẽ tắt lật webcam và vẽ viền vàng. Mô hình vẫn xử lý toàn ảnh. Chỉ đầu có tâm trong vùng mới được đưa vào số đếm, tracking và phân nhóm hướng.

## Ổn định số đếm

Mặc định `--smoothing tracked --median-window 7` lấy trung vị số đầu đã xác nhận và đặt lại khi số đó về 0. Dùng `--smoothing median` để lọc trực tiếp số phát hiện, kể cả các frame bằng 0. Cửa sổ nhận 1, 3, 5 hoặc 7 frame. Khi chạy video, tracker dùng thời gian theo FPS nguồn. Xem [độ trễ mô phỏng và cách đối chiếu](results/temporal_response.md).

## Hướng đầu thử nghiệm

SMART ROOM backend dùng MediaPipe cho hướng đầu và kiểm tra chuỗi chớp mắt; detector `demo_lop_hoc.py` có thể chạy mà không bật `--pose`. `opencv-contrib-python` cung cấp FaceRecognizerSF; Ultralytics cũng khai báo `opencv-python`, nên cài sạch có thể đặt cả hai wheel cùng phiên bản. Môi trường Python 3.12 sạch đã xác nhận `cv2.FaceRecognizerSF_create`, import app và khởi động API. `requirements_pose.txt` vẫn được giữ làm alias tương thích cho môi trường chỉ chạy luồng pose.

```powershell
py -3.12 -m venv .venv-pose
.\.venv-pose\Scripts\python.exe -m pip install -r requirements_pose.txt
.\.venv-pose\Scripts\python.exe demo_lop_hoc.py --source camera --pose --max-frames 90
.\.venv-pose\Scripts\python.exe orientation.py data/ve_bang.mp4 data/huong_khac.mp4 --output outputs/board.json
.\.venv-pose\Scripts\python.exe demo_lop_hoc.py --source data/test.mp4 --board-profile outputs/board.json --headless --pose-log outputs/pose_instances.csv
.\.venv-pose\Scripts\python.exe evaluation/label_orientation.py data/test.mp4 outputs/orientation_gt.csv --session 1 --split test
.\.venv-pose\Scripts\python.exe -m evaluation.evaluate_orientation outputs/orientation_gt.csv outputs/pose_instances.csv --markdown outputs/orientation_metrics.md
```

Hai clip hiệu chuẩn do người dùng chuẩn bị, mỗi clip một người đã đồng ý, chỉ có một hướng đã gán nhãn trong suốt clip. Dùng cùng camera cố định, vị trí quan sát, độ phân giải và chiều ảnh gốc với phiên đánh giá độc lập. App tự tắt lật webcam khi nạp cấu hình. Khi đổi góc đặt hoặc khu vực ngồi cần hiệu chuẩn lại vì cùng kích thước ảnh không đảm bảo cùng góc nhìn. Xem [cách đo và giới hạn](results/pose.md).

`--pose-log` xuất từng box đầu cùng nhãn board/other/unknown, không lưu ảnh, landmark hay ID. Khi thiếu profile hợp lệ hoặc không ghép được mặt duy nhất, nhãn được ghi là unknown. `label_orientation.py` mở clip cục bộ để người gán box đầu và nhãn độc lập; evaluator ghép theo IoU. Các công cụ này mới có smoke/unit test, chưa có clip lớp được gán nhãn để báo accuracy/macro-F1 thực nghiệm.

## Giới hạn hiện tại

- Khi tắt nhánh hướng hoặc thiếu hiệu chuẩn, mọi đầu phát hiện đều thuộc nhóm chưa xác định.
- Có benchmark trên SCUT-HEAD Part A test split 500 ảnh. Chưa có video lớp học của project để kiểm tra generalization ngoài bộ dữ liệu.
- Bảng kết quả và ghi chú phân tích: [results/analysis.md](results/analysis.md); metrics máy đọc được: [results/scut_head_part_a_test.json](results/scut_head_part_a_test.json).
- Ablation ROI segmentation/morphology và tiling trong `results/roi_filter_tiling_ablation.md` chỉ áp dụng cho detector một lớp lịch sử; YOLO26n hiện chạy một lượt toàn ảnh và không dùng hai bộ lọc đó.
- Ablation kích thước inference YOLO trên validation: [results/input_size_validation.md](results/input_size_validation.md).
- Kết quả smoke webcam, không phải ground truth lớp học: [results/webcam_smoke.md](results/webcam_smoke.md).
- Kết quả đối chứng người trên video MOT17-09: [results/mot17_09.md](results/mot17_09.md). Đây là cảnh ngoài trời.
- Audit trạng thái tiêu chí: [results/final_acceptance_audit.md](results/final_acceptance_audit.md).
- Bảng theo dõi agents: [tools/README.md](tools/README.md); trạng thái được worker cập nhật thủ công.
- Hướng đầu chưa có accuracy/macro-F1 trên nhãn hướng. Độ phủ ghép mặt thấp trên SCUT, xem `results/pose.md`.
- Kết quả YOLO11 trong `results/` là benchmark lịch sử; runtime đã chuyển sang checkpoint YOLO26n Head/Person. MOT17-09 là phố ngoài trời, không thay thế video lớp.
- Báo cáo DOCX/PDF hiện còn nội dung phiên bản YOLO11 cũ và cần cập nhật; slide chưa có. Các kết quả Markdown dưới `results/` phản ánh benchmark YOLO26n mới hơn. Chưa đóng gói ZIP.
- Không suy luận sự tập trung, cảm xúc, ý định hoặc danh tính.

Tiến độ và blocker được ghi trong [docs/project_status.md](docs/project_status.md). Quy trình đánh giá xem [docs/evaluation_protocol.md](docs/evaluation_protocol.md) và [docs/labeling_protocol.md](docs/labeling_protocol.md).

## SMART ROOM: check-in điện thoại và camera lớp

SMART ROOM có hai luồng: sinh viên đăng ký khuôn mặt/check-in trên điện thoại; camera lớp đếm đầu, nhận diện tên từ hồ sơ đã duyệt trong database local và quan sát hướng đầu. Điện thoại có thể làm camera lớp qua Camo.

Ghép Camo Studio với điện thoại rồi nhấp đúp `START_SMART_ROOM.cmd` trên Windows. Dashboard tự mở tại `http://127.0.0.1:8080/dashboard`. Đăng nhập bằng `teacher` và mật khẩu tạm trong cửa sổ lệnh. Giữ cửa sổ lệnh mở khi dùng app. Nhấn Q trong cửa sổ camera để thoát. Dữ liệu được lưu tại `outputs/smart_room.db`.

Xem [hướng dẫn SMART ROOM](CAMERA_CLASSROOM_GUIDE.md) để đổi camera hoặc cấu hình HTTPS cho điện thoại quét QR. Camera mặc định chỉ quan sát và không kết luận mức tập trung từ hướng đầu.

Mặc định SMART ROOM nạp PyTorch baseline. Có thể thử OpenVINO export local bằng PowerShell trước khi chạy app:

```powershell
$env:SMART_ROOM_HEAD_MODEL = ".codex-build\exports\yolo26n-head-person_openvino_model"
python smart_room.py
```

Đây là runtime tùy chọn, weights mặc định không đổi. Export OpenVINO không được commit; xem throughput/RAM steady-state trong [laptop benchmark](results/laptop_benchmark.md).

Có thể bật detector YOLO26n Person chuyên biệt đã train cục bộ; Head vẫn chạy bằng model hai lớp hiện tại. Cấu hình này chạy thêm một lượt suy luận Person và mặc định dùng ngưỡng 0.23 ở 640 px. Checkpoint thử nghiệm nằm trong thư mục bị Git ignore:

```powershell
$env:SMART_ROOM_PERSON_MODEL = ".\runs\detect\.codex-build\training_runs\yolo26n_person_only_coco_oi_e4_640_lr5e6_v1\weights\best.pt"
$env:SMART_ROOM_PERSON_CONF = "0.23"
$env:SMART_ROOM_PERSON_IMAGE_SIZE = "640"
.\.venv\Scripts\python.exe smart_room.py
```

Bỏ `SMART_ROOM_PERSON_MODEL` để trở về luồng một model mặc định. Không đưa checkpoint này vào Git.

Server in admin token và camera token khi khởi động nếu chưa đặt biến môi trường. Không chia sẻ hoặc commit token. Nhận diện danh tính chỉ dùng hồ sơ đã đăng ký/được duyệt trong database; không dùng mặt tải từ Internet. Có thể đặt `SMART_ROOM_HEAD_MODEL` để dùng checkpoint detector đã train trên máy.

Chi tiết tích hợp, kiểm thử và trạng thái fine-tune detector: [results/smart_room_integration.md](results/smart_room_integration.md).

Dashboard camera lớp hiển thị Head Count, Person Count, ngưỡng confidence, Detection FPS, Processing FPS, CPU/RAM, model, input resolution và trạng thái camera. Hướng đầu là quan sát hình ảnh; cúi đầu có thể là ghi bài và không tự kết luận mức độ tập trung.

## Kết quả và giới hạn

- [Nghiên cứu model](results/model_research.md)
- [Chất lượng dữ liệu](results/dataset_quality_report.md)
- [Training](results/training_report.md)
- [Fine-tune mở rộng và A/B holdout mới](results/extended_finetune_benchmark.md)
- [Head/Person metrics](results/head_person_evaluation.md)
- [Counting metrics](results/counting_evaluation.md)
- [Tracking evaluation](results/tracking_evaluation.md)
- [Laptop CPU/RAM](results/laptop_benchmark.md)
- [Webcam laptop](results/laptop_webcam_benchmark.md)
- [Public test 4–5 người](results/classroom_4_5_people_benchmark.md)
- [Camo/iPhone](results/iphone_camo_benchmark.md)
- [Final acceptance](results/final_acceptance.md)

Trên holdout public test, baseline Head Precision vượt 80% riêng lẻ ở imgsz 960/conf 0.44; Recall tại đó là 68.4%. Chưa class nào đạt đồng thời Precision, Recall và Counting Accuracy 80%. Webcam 4–5 người và video lớp thật chưa được xác nhận; Camo mới qua smoke kết nối với một người, chưa có ground truth. Xem [phase 2 benchmark](results/phase2_benchmark.md) và [fine-tune mở rộng](results/extended_finetune_benchmark.md) để biết cấu hình, protocol và so sánh threshold.
