# Tiến độ SmartClassroom

Cập nhật: 2026-12-22 (giờ Việt Nam). Nhánh làm việc: `smart`, theo dõi `origin/smart`; không phát triển trên `main`.

## Trạng thái theo phần việc

| Phần | Trạng thái | Bằng chứng và việc còn thiếu |
|---|---|---|
| Source và tích hợp SMART ROOM | Đã tích hợp | Điện thoại là luồng điểm danh chính; camera lớp đếm độc lập Head/Person và tên chỉ ghép với hồ sơ đã duyệt. Dashboard hiện nhận count, ngưỡng confidence, detection/processing FPS, CPU/RAM, model và input resolution. Quan sát hướng đầu hiển thị trung tính; camera không tự kết luận mất tập trung. Hướng dẫn chạy: [CAMERA_CLASSROOM_GUIDE.md](../CAMERA_CLASSROOM_GUIDE.md). Chưa thử đầu-cuối với Camo và điện thoại trong lượt hiện tại. |
| API và bảo vệ luồng | Đã kiểm tra | API smoke trước đó trên DB dùng tạm: dashboard ẩn danh 401, giáo viên hợp lệ 200, quan sát camera thiếu Bearer 401, QR thiếu xác thực 401. Bộ test repo hiện có: 77/77 qua `.venv\Scripts\python.exe -m unittest discover -s tests -q`, gồm hợp đồng telemetry camera, OpenVINO model path, không tăng chỉ số điểm danh từ hướng đầu, độc lập tracker/count filter và phục hồi track sau khoảng che ngắn. |
| Detector đầu/người | YOLO26n hai lớp; baseline được giữ | `models/yolo26n-head-person.pt`, class 0=head, class 1=person, một lần predict mỗi frame. Hai tracker và count filter độc lập trong video demo và SMART ROOM. 1280 px tăng thời gian inference và không cải thiện test. Fine-tune từ baseline ở 960 px dừng sau hai epoch: Head detection/counting giảm; Person detection tăng nhưng count giảm nhẹ. Sweep NMS IoU 0,5–0,8 trên 59 ảnh validation cho thấy IoU 0,7 nhích Person recall/count; trên holdout 100 ảnh, Person P/R/Counting Accuracy chỉ 53,0/45,1/69,1% so với 54,6/44,4/68,2% ở IoU 0,5, còn Head 78,8/68,6/71,2% so với 79,2/68,6/71,1%. Crop tiling cũng giảm cả lớp trên validation và làm tốc độ giảm xuống khoảng 5,1 FPS. Chênh lệch NMS nhỏ, tất cả vẫn dưới 80%; giữ IoU 0,5, không bật tiling. Chi tiết: [Phase 2 benchmark](../results/phase2_benchmark.md), [input size](../results/input_size_validation.md), [fine-tune A/B](../results/highres_finetune_epoch2.md). |
| Dữ liệu head và đánh giá detector | Có public holdout độc lập; target 80% chưa đạt | Holdout chính là 100 ảnh Open Images official test (50 ảnh có 4 person, 50 ảnh có 5), 405 Head và 450 Person boxes. Holdout Head boxes nhỏ hơn train: 69,1% có diện tích dưới 1% ảnh so với 49,0% train; median 0,49% so với 1,03%. Bổ sung SCUT-HEAD Part A official test: trong 27 ảnh có 4–5 đầu, ngưỡng chọn từ 25 ảnh val cho Head P/R/mAP50 72,5/54,5/49,5%, MAE 1,63 và Counting Accuracy 62,8%; tập này chỉ có Head labels. Full SCUT test 500 ảnh: Head P/R/mAP50 81,1/70,7/67,0%, Counting Accuracy 69,3%. Chi tiết: [dataset QC](../results/dataset_quality_report.md), [SCUT low-density benchmark](../results/scut_head_low_density_benchmark.md). |
| Checkpoint fine-tuned | Multiple candidate runs evaluated; baseline remains default | Added a 3-epoch CPU fine-tune from baseline with one extra sampling pass over 618 existing 4–8-person images (2.188 train-list entries; no new download). On 59 target-validation images, Head fell to P/R/Counting Accuracy 77,06/76,71/78,50%; Person improved to 62,06/61,57/73,05%. Since Head regressed, the candidate was not tested on the independent holdout and was not made default. Checkpoint SHA256 and details: [training report](../results/training_report.md). Prior 960px A/B: [epoch-2 report](../results/highres_finetune_epoch2.md). |
| Nhận dạng danh tính | Chỉ từ DB cục bộ | Code chỉ ghép tên với hồ sơ đã đăng ký/duyệt trong DB. Test dùng SQLite tạm và vector tổng hợp; không có dữ liệu sinh viên thật được thêm vào DB. Vì vậy chưa có bằng chứng nhận diện danh tính thật. |
| Hướng đầu | Pipeline có, độ đúng chưa xác nhận | Có log theo đầu và công cụ gán nhãn/đánh giá; chưa có tập video lớp độc lập để báo accuracy/macro-F1. Các thống kê pose hiện có nêu trong [pose results](../results/pose.md). |
| Tài liệu | Markdown đang cập nhật | Ghi nhận dữ liệu và kết quả đo trong repo dưới dạng Markdown để người dùng xem. Slide, Word/PDF và ZIP đang hoãn; chỉ làm khi người dùng nói ok. |

## Các kết quả đang dùng làm mốc

- SCUT Part A test 500 ảnh: 11n-head pretrained MAE 7,35 đầu/ảnh, exact count 10,2%, inference 34,28 FPS ở confidence 0,10; đây là ảnh tĩnh ngoài miền camera lớp.
- Video MOT17-09: đối chứng pedestrian ngoài trời, 18 mốc có nhãn; kết quả ở [mot17_09.md](../results/mot17_09.md). Đây không phải head detector hay cảnh lớp học.
- Video smoke 30 frame xác nhận pipeline xử lý video và ghi CSV, chưa có ground truth tương ứng nên không phải kết quả accuracy.
- Webcam smoke trước đó dùng YOLO11n-head và chỉ có một người gần webcam: box ở 196/259 frame, tracked count 1 ở 190/259 frame. Đây là bằng chứng đường camera cũ, không phải kiểm thử YOLO26n và không đại diện lớp 50 người.
- YOLO26n webcam smoke mới: camera 0 mở 1280×720, 90 frame, confidence 0,15, imgsz 640, cửa sổ fullscreen; model chạy và ghi CSV nhưng không thấy box nào. Không có quan sát/nhãn xác nhận có người trong khung nên chưa kết luận model bỏ sót.
- Grid validation YOLO26n ban đầu trên SCUT Part A 400 ảnh: conf 0,10/imgsz 640 cho MAE 12,38; conf 0,05/imgsz 960 cho MAE 7,07 và recall@0,5 68,9%. Bảng và hạn chế xem [yolo26n_validation.md](../results/yolo26n_validation.md). Đây không phải hiệu năng camera lớp.
- CrowdHuman model card công bố validation mAP50–95 0,4876 overall; đó là kết quả tự báo cáo của tác giả model trên split có chung video ID giữa train/val, chưa phải benchmark độc lập của dự án. Model weights được giữ cục bộ, không đưa vào Git.
- Fine-tune low-LR vừa hoàn tất trên dữ liệu v3 có sẵn (hai epoch, CPU, AdamW `lr0=0.0002`). Trên target validation 59 ảnh, candidate Head tốt nhất chỉ P/R/Counting Accuracy 74,1/74,4/72,7%; baseline cùng sweep cao hơn ở các tiêu chí cần đồng thời. Candidate không đạt mục tiêu 80%, không chạy holdout, và không được chọn làm default. Chi tiết tại [training report](../results/training_report.md) và [phase 2 benchmark](../results/phase2_benchmark.md).
- SCUT transfer experiment đạt Head 83,7/89,3/84,4% P/R/Counting Accuracy trên 27 ảnh SCUT Part A test có 4–5 đầu. Weight interpolation trong cùng YOLO26n nâng SCUT test lên 86,3/83,5/86,3%, nhưng chỉ đạt Head 70,4/65,9/70,4% và Person 48,1/53,6/63,7% trên Open Images test độc lập. Baseline vẫn là default. Đây là bằng chứng Head trên public classroom-derived still images, không phải benchmark camera thật và không phải nghiệm thu toàn hệ thống. Xem [SCUT transfer experiment](../results/scut_head_transfer_experiment.md).
- Thử ghép kênh Person từ checkpoint fine-tuned mật độ cao với Head từ baseline: trên validation 4–5 người, Person tăng P/R/Counting Accuracy 53,9/51,0/69,7% lên 58,6/58,8/69,9%, Head gần baseline. Trên Open Images test, Person đạt 61,2/53,6/69,4%; Head 78,1/67,7/71,5%. Tốt hơn về cân bằng nhưng vẫn không đạt 80%; weights chỉ local, default tracked vẫn là baseline. Chi tiết: [Person channel transfer](../results/person_channel_transfer.md).

## Hạn chế còn mở

1. Chưa có video lớp của dự án được phép sử dụng và gán nhãn độc lập; kết quả Open Images không chứng minh độ chính xác camera trong lớp.
2. Holdout nhỏ, ảnh tĩnh và được chọn cân bằng theo số person 4/5; cần benchmark bổ sung trên cảnh/ánh sáng lớp học được phép dùng.
3. Chưa đo accuracy/macro-F1 của hướng đầu trong camera mục tiêu.
4. Chưa kiểm tra end-to-end Camo, điện thoại và camera lớp trong cùng buổi.
5. Không thêm ảnh, video, embedding hoặc danh tính sinh viên thật vào Git. Nguồn dataset có hạn chế sử dụng cần được ghi trong [data/README.md](../data/README.md) và [model_sources.md](model_sources.md).
6. Checkpoint/model CrowdHuman bị giới hạn nghiên cứu/giáo dục phi thương mại theo model card; chưa đưa weights vào Git. Cần giữ attribution và điều kiện AGPL khi phân phối source/app.

## Nhánh và đồng bộ

Các thay đổi tích hợp và công cụ chuẩn bị SCUT đã được push lên nhánh `smart`; `main` không bị thay đổi. Checkpoint train, dataset và log chi tiết nằm ở thư mục bị Git ignore, không push lên remote.
