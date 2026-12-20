# BÁO CÁO AUDIT SMART ROOM

Ngày rà soát: 18/12/2026. Phạm vi: toàn bộ mã nguồn và tài nguyên nằm trong thư mục project hiện tại; đánh giá theo yêu cầu đồ án SMART ROOM và hành vi thực tế của mã nguồn.

## 1. Tổng quan hiện trạng

**Kết luận chính:** repository hiện là một demo desktop Python/OpenCV đếm đầu người, chụp khung camera để đếm lại và ước lượng hướng đầu bằng MediaPipe. Chưa có nhận diện danh tính, đăng ký khuôn mặt, điểm danh theo sinh viên/buổi học, quản lý lớp hay cơ sở dữ liệu. Không thể trình bày số đầu phát hiện được như kết quả điểm danh.

`demo_lop_hoc.py:10` tự mô tả rõ “không nhận diện danh tính”. Đây là mô tả trung thực, nhưng khác đáng kể phạm vi đề tài người dùng cung cấp. Không có tài liệu thiết kế/README riêng để đối chiếu; docstring đầu file là tài liệu sử dụng duy nhất tìm thấy. Docstring nói quét toàn thân trong ảnh (`:1,12`), trong khi luồng ảnh thực tế chỉ gọi bộ phát hiện đầu (`:671-783,1033-1040`).

Đã đọc toàn bộ 1.143 dòng Python, requirements, cấu hình môi trường Python, danh mục file theo filesystem và Git. Không thấy frontend web, backend HTTP, schema/migration/database, dữ liệu sinh viên, dữ liệu đánh giá, script huấn luyện hay bộ test. Không có `AGENTS.md` trong danh mục tìm kiếm của project. Không suy rộng kết luận này sang các repository hoặc dịch vụ ngoài phạm vi được cung cấp.

Trạng thái ban đầu có thay đổi chưa commit trong `demo_lop_hoc.py` và thư mục `.venv/`, cache Python chưa được theo dõi. Audit dùng **nội dung working tree hiện tại**, không dùng riêng bản HEAD. Không sửa các thay đổi sẵn có. Chỉ bổ sung báo cáo này, không chạy `main()`, không thay đổi cấu hình/database, không tải model và không ghi CSV phiên.

### 1.1 Phân biệt mức bằng chứng

- **Đã triển khai và kiểm thử thành công:** cú pháp; một số hàm tracker và hiển thị ảnh trên dữ liệu tổng hợp; nạp Face Landmarker và suy luận ảnh đen. Chỉ xác nhận trong phạm vi ca thử được ghi ở mục 7.
- **Đã triển khai nhưng còn lỗi:** tính hướng về bảng, gán mặt vào khung đầu, lọc đếm khi mất detection; bằng chứng tái hiện ở mục 7.
- **Có mã nguồn nhưng chưa kiểm thử được toàn trình:** camera thật, YOLO trên ảnh thật, chụp/quét và thao tác cửa sổ, CSV trên đĩa.
- **Có lời nhắc giao diện nhưng chưa có logic nối sự kiện:** “NAP ANH” khi không có camera. Có hàm chọn/đọc ảnh nhưng không có đường gọi từ `main()`.
- **Chưa triển khai:** nhận diện danh tính, điểm danh theo lớp/buổi, chống điểm danh trùng theo sinh viên, chống giả mạo, quản lý học vụ và đánh giá độ chính xác.

## 2. Kiến trúc project và luồng dữ liệu

### 2.1 Thành phần

| Thành phần | Vị trí | Nhiệm vụ và mức tích hợp |
|---|---|---|
| Cấu hình hằng | `demo_lop_hoc.py:31-59` | Ngưỡng detection, CLAHE, tracking, camera, cảnh báo |
| `PersonDetector` | `:62-227` | YOLO đầu người; tăng sáng, chia ô, lọc ROI, loại trùng giữa ô |
| `BodyDetector` | `:230-266` | YOLO COCO person; **không được gọi** |
| `HeadPoseDetector` | `:269-348` | MediaPipe landmark, solvePnP, yaw/pitch; không tạo embedding định danh |
| `AttentionMonitor` | `:351-431` | Ghép mặt với track, tích lũy thời gian và trả thông báo |
| `PersonTracker` | `:434-582` | Ghép tham lam theo IoU/khoảng cách, vận tốc, làm mượt bbox; ID tạm thời |
| `TemporalCountFilter` | `:585-596` | Trung vị cửa sổ 7 mẫu |
| Camera/cửa sổ | `:599-657,801-834` | OpenCV VideoCapture/HighGUI; Tkinter chọn file chưa được nối |
| Ảnh tĩnh | `:660-798` | Đếm đầu, gán hướng và vẽ thống kê; loader file không được gọi |
| Lưu phiên | `:837-856` | Append CSV tổng hợp, đường dẫn cố định ngoài repository |
| Điều phối | `:859-1143` | Vòng lặp UI và suy luận đồng bộ, phím/nút, chuyển chế độ, giải phóng tài nguyên |

Ứng dụng không phân tầng frontend/backend/database. Giao diện, nghiệp vụ, xử lý ảnh và lưu trữ cùng nằm trong một tiến trình, một file. Không có API để kiểm tra liên kết FE–BE–DB; liên kết thực có là UI OpenCV → detector/tracker → bộ đếm/cảnh báo → overlay/CSV.

### 2.2 Luồng camera

1. Nạp `models/v8s-head.pt`, dò camera 0–5; khi có camera mới khởi tạo Face Landmarker (`:861-864`).
2. Đọc BGR → lật gương → giữ bản sạch `scan_frame` → đổi RGB (`:909-918`).
3. Head detector: RGB→Lab → gamma/CLAHE → RGB→BGR → YOLO → ánh xạ bbox về ảnh gốc → ROI HSV/Otsu/hình thái học/connected components → loại trùng giữa ô.
4. Tracker ghép detection và cấp ID. Chỉ lấy track **được phát hiện trong khung hiện tại**, đủ 4 hits, tâm nằm trong ảnh (`:925-935`).
5. Bộ lọc trung vị cập nhật số người; nếu không có confirmed detection thì reset về 0. Cộng thống kê theo khung hình (`:936-943`).
6. Mỗi 3 khung chạy landmark và solvePnP; các khung còn lại dùng lại mặt cũ. Monitor tạo cảnh báo; UI suy ra “hướng về bảng” từ số người trừ số cảnh báo (`:944-952`).
7. Vẽ overlay → `imshow` → xử lý sự kiện. Chụp/quét gọi model `11s-head.pt`, chuyển chế độ ảnh. Thoát bình thường → đóng thiết bị → ghi CSV (`:1022-1139`).

### 2.3 Luồng ảnh và lưu trữ

- Chụp từ camera: lấy bản BGR chưa vẽ overlay, gọi `count_people_in_image()` với model đầu riêng và landmarker dùng chung. Kết quả lưu trong RAM; không có lệnh lưu ảnh/video trong mã nguồn.
- Ảnh từ đĩa: `choose_image_file()` và `load_image_for_count()` tồn tại nhưng không được gọi. Loader cũng không truyền landmarker nên nếu nối trực tiếp sẽ luôn thiếu hướng mặt.
- CSV chỉ gồm thời điểm bắt đầu, thời lượng phút, số người trung bình theo frame, số người cao nhất. Không có sinh viên, lớp, buổi, danh sách hiện diện hay dữ liệu nhận diện.

### 2.4 Mô hình và dependencies

| Tài nguyên | Dung lượng byte | Sử dụng thực tế |
|---|---:|---|
| `models/v8s-head.pt` | 22.513.507 | Detector camera mặc định |
| `models/11s-head.pt` | 19.172.243 | Chụp/quét và loader ảnh |
| `models/11n-head.pt` | 5.467.482 | Không có tham chiếu trong mã nguồn |
| `models/face_landmarker.task` | 3.758.596 | Landmark/hướng đầu; đã nạp và chạy ảnh đen |
| `yolo11n.pt` | 5.613.764 | Chỉ nằm trong `BodyDetector` chưa được gọi |
| `models/efficientdet_lite0.tflite` | 13.836.895 | Không có tham chiếu |
| `models/efficientdet_lite2.tflite` | 23.096.891 | Không có tham chiếu |
| Hai XML Haar mặt/mắt | 963.441 / 624.280 | Không có tham chiếu |

Dung lượng và đuôi file không chứng minh chất lượng hoặc tính hợp lệ của model. Không giải tuần tự các checkpoint `.pt` trong audit này; chưa xác minh kiến trúc, nhãn thực tế và độ chính xác của chúng. Mã chỉ kiểm tra model đầu có đúng một lớp (`:80`), không xác minh lớp đó thực sự là đầu.

`requirements_demo.txt:2-5` chỉ có cận dưới: MediaPipe, opencv-contrib-python, ultralytics, huggingface-hub. `.venv/pyvenv.cfg` là Python 3.12.10. Metadata cài đặt quan sát được: NumPy 2.5.5; opencv-contrib-python 5.1.0.95; opencv-python 5.1.0.95; MediaPipe 1.4.0; ultralytics 8.4.247; huggingface-hub 2.8.0; torch 2.16.0. Đây là **metadata cục bộ**, không phải xác nhận phiên bản chính thức hoặc khuyến nghị cài đặt. Import OpenCV/NumPy/MediaPipe đã thành công; chưa import toàn ứng dụng/Ultralytics để tránh khả năng tạo cấu hình tự động ngoài phạm vi chỉ ghi báo cáo.

## 3. Bảng đánh giá tiến độ

### 3.1 Quy tắc chấm

Đây là chỉ số mức hoàn thiện theo bằng chứng, **không phải phần trăm số dòng code và không phải xác suất hệ thống chạy thành công**. Mỗi chức năng có 5 cổng, mỗi cổng 20 điểm: (A) có triển khai cốt lõi; (B) được nối với đường thao tác thực; (C) kiểm thử chức năng đại diện đã đạt; (D) có xử lý lỗi/bất định phù hợp; (E) có bằng chứng kiểm định theo yêu cầu nghiệm thu. Điểm tổng là tổng các cổng đạt; chưa đủ bằng chứng thì không cho điểm. Một unit test với stub/ảnh đen không đủ đạt cổng C cho chức năng AI đầu cuối. Cổng D chỉ ghi nhận khi có cơ chế phù hợp phạm vi chức năng, không đòi hoàn hảo ở mọi tình huống.

| STT | Chức năng | Hiện trạng | Tiến độ (%) | Vấn đề tồn tại | Giải pháp đề xuất | Mức ưu tiên |
|---:|---|---|---:|---|---|---|
| 1 | Camera/chuyển camera | Có mã, chưa thử thiết bị; đạt A,B,D | 60 | Thiếu recovery, giới hạn 0–5 | Kiểm thử nguồn thật và phục hồi | P1 |
| 2 | Đếm đầu realtime | Có mã tích hợp, chưa thử YOLO; A,B | 40 | Lọc ROI, mất count khi miss | Benchmark và sửa xác nhận track | P1 |
| 3 | Tracking/lọc thời gian | Đạt unit case ổn định nhưng sai khi miss; A,B | 40 | ID tạm, median bị reset | Tách trạng thái track/count | P1 |
| 4 | Chụp và quét ảnh | Có mã tích hợp và catch lỗi; A,B,D | 60 | Chưa thử model/UI thật | Thử đối chiếu ảnh chụp | P1 |
| 5 | Nạp ảnh từ file | Có hàm, không có đường UI; A | 20 | Lời nhắc không thao tác được | Nối picker/loader và nút | P1 |
| 6 | Ước lượng hướng đầu | Có tích hợp, smoke test ảnh đen; A,B | 40 | Chưa hiệu chuẩn/đo sai số | Đo yaw/pitch với mẫu chuẩn | P1 |
| 7 | Nhắc nhở/hướng bảng | Có mã nhưng lỗi suy diễn; A,B | 40 | Unknown thành facing, mặt bị dùng lại | Trạng thái unknown + ghép 1–1 | P1 |
| 8 | Lưu thống kê CSV | Có mã tích hợp, chưa ghi thử; A,B | 40 | Đường dẫn tuyệt đối, sai nghĩa thời gian | Đường dẫn cấu hình và định nghĩa metric | P0/P1 |
| 9 | Điều khiển cửa sổ/phím | Có đường xử lý, chưa thử GUI; A,B | 40 | Đóng bằng X, nút ngoài ảnh nhỏ | Kiểm thử UI nhiều kích thước | P2 |
| 10 | Phát hiện toàn thân | Có class, chưa nối; A | 20 | Docstring lệch luồng thực | Chọn rõ bỏ mô tả hay tích hợp | P2 |
| 11 | Đăng ký/nhận diện danh tính | Chưa triển khai | 0 | Không embedding/gallery/unknown | Xây luồng đăng ký và nhận dạng | P1 |
| 12 | Điểm danh và chống trùng theo buổi | Chưa triển khai | 0 | Không khóa sinh viên–buổi | Thêm nghiệp vụ và lưu trữ tối thiểu | P1 |
| 13 | Lớp/sinh viên/buổi và tra cứu | Chưa triển khai | 0 | Không dữ liệu nghiệp vụ/UI | Chốt phạm vi quản lý tối thiểu | P1 |
| 14 | Chống giả mạo | Chưa triển khai | 0 | Không PAD/liveness | Giới hạn demo + kiểm thử attack | P1 |
| 15 | Bộ dữ liệu/đánh giá tái lập | Chưa triển khai | 0 | Không ground truth/metrics | Tạo tập kiểm thử độc lập | P1 |

Tổng các hàng = 400 điểm / 1.500 điểm tối đa → **26,7% cho phạm vi SMART ROOM đánh giá ở bảng** (trọng số bằng nhau). Chỉ riêng demo hiện có, hàng 1–10 đạt 400/1.000 = **40%**. Các con số này không đồng nghĩa “đã kiểm thử đạt 26,7%/40%”. Sẵn sàng vận hành toàn trình vẫn chưa được chứng minh. Khi chốt rubric của giảng viên phải điều chỉnh trọng số và công bố lại, không tăng điểm chỉ vì model có sẵn.

## 4. Danh sách chi tiết lỗi và thiếu sót

Các đường dẫn `:dòng` dưới đây thuộc `demo_lop_hoc.py`, trừ khi ghi khác. **Xác nhận tĩnh** nghĩa là thấy trực tiếp đường điều khiển/mã thiếu; **tái hiện** nghĩa là đã chạy ca thử; **rủi ro** cần thử thực tế để kết luận mức độ.

### SR-01 — Không có nghiệp vụ nhận diện và điểm danh (P1, thiếu chức năng cốt lõi)

- **File/hàm/dòng:** docstring `:10`; `PersonTracker.update():522-578`; `save_session():837-855`.
- **Hiện trạng/bằng chứng:** chỉ track hình học và CSV tổng hợp; không có mã đăng ký, embedding, so khớp danh tính, gallery hoặc bảng điểm danh.
- **Nguyên nhân:** triển khai hiện tập trung demo đếm người, chưa phát triển tầng danh tính/nghiệp vụ theo đề tài.
- **Ảnh hưởng:** không trả lời ai có mặt; một người đổi ID không phải sinh viên mới, cùng số đếm có thể là những người khác nhau.
- **Sửa cụ thể:** giữ detector/UI; thêm module đăng ký có kiểm soát chất lượng ảnh, embedding và nhận dạng unknown; lớp nghiệp vụ buổi học; lưu trữ tối thiểu với khóa duy nhất `(session_id, student_id)` và xác nhận nhiều khung. Không dùng track ID làm student ID.
- **Kiểm thử sau sửa:** đúng người đã đăng ký, người lạ, hai người cùng khung, ra/vào lại, restart và hai lần ghi đồng thời; mỗi sinh viên chỉ một bản ghi/buổi; buổi khác được ghi mới.

### SR-02 — Hết camera thì không nạp được ảnh theo lời nhắc (P1, xác nhận tĩnh)

- **File/hàm/dòng:** `choose_image_file():643`, `load_image_for_count():786`; `main():864,1002-1005,1018-1021,1025-1051`.
- **Hiện trạng:** giao diện nói “Nhan nut NAP ANH” nhưng chỉ vẽ nút CAMERA trong chế độ ảnh; không xử lý action nạp ảnh. Phân tích AST không thấy tham chiếu gọi hai hàm trên.
- **Nguyên nhân:** có helper nhưng thiếu tích hợp vào state machine/sự kiện.
- **Ảnh hưởng:** khi không có camera chỉ có nền trống và thử camera lại; không có đường dùng ảnh đĩa làm demo dự phòng.
- **Sửa cụ thể:** nối nút và phím nạp ảnh với picker/loader, xử lý hủy chọn và file lỗi; giữ kết quả ảnh cũ nếu lỗi.
- **Kiểm thử:** không có camera vẫn nạp JPEG/PNG; hủy hộp thoại; file hỏng; chọn lại ảnh; đường dẫn tiếng Việt; chuyển về camera khi có thiết bị.

### SR-03 — CSV ghi đường dẫn máy khác và lỗi lưu chưa được xử lý (P0, chặn luồng kết thúc trên máy không phù hợp)

- **File/hàm/dòng:** `save_session():838-855`; `main():1137-1139`.
- **Hiện trạng:** cố định `D:\Xulyanhso\CuoiKy\classroom_count_stats.csv`, tự tạo thư mục và append; không bắt lỗi I/O. Chưa ghi thử để tuân thủ yêu cầu audit.
- **Nguyên nhân:** gắn output với môi trường cá nhân thay vì vị trí project/cấu hình.
- **Ảnh hưởng:** không có ổ D/quyền ghi hoặc file bị khóa thì thao tác thoát kết thúc bằng exception và mất thống kê. Không khẳng định máy hiện tại đã lỗi lưu.
- **Sửa cụ thể:** dùng thư mục output xác định theo project hoặc người dùng; kiểm tra quyền, xử lý PermissionError/OSError; báo nơi lưu và giữ bản thống kê có thể thử lại. Khi có nghiệp vụ cần lưu nguyên tử/idempotent.
- **Kiểm thử:** thư mục chưa có, không có ổ đích, bị từ chối quyền, file khóa, file tồn tại rỗng, phiên không có camera; không báo thành công giả.

### SR-04 — Unknown được tính là hướng bảng (P1, đã tái hiện)

- **File/hàm/dòng:** `AttentionMonitor.update():394-426`; `main():949-952,985-986`.
- **Hiện trạng:** `board_facing_count = len(confirmed_people) - len(attention_alerts)`; không có cảnh báo không đồng nghĩa hướng bảng. Người mất mặt dưới 120 px thậm chí không có nhánh cảnh báo no-face.
- **Nguyên nhân:** gộp kết quả đo hướng với chính sách trì hoãn cảnh báo.
- **Ảnh hưởng:** dashboard hiển thị hướng bảng khi chưa quan sát được mặt; người quay ngang trong thời gian chờ cũng có thể bị tính sai.
- **Sửa cụ thể:** phân loại riêng facing/turned/down/unknown từ quan sát hợp lệ; cảnh báo là lớp thời gian phía sau; hiển thị unknown và tuổi dữ liệu.
- **Kiểm thử:** người không mặt ngay từ đầu phải unknown; quay 0,5 giây đã đổi nhóm hướng nhưng chưa cảnh báo; tổng các nhóm bằng số người được phân loại.

### SR-05 — Một khuôn mặt có thể gán cho nhiều track (P1, đã tái hiện)

- **File/hàm/dòng:** `AttentionMonitor._face_for_person():361-378`, `update():391`; `count_people_in_image():685-690`.
- **Hiện trạng:** tìm mặt gần nhất riêng cho từng bbox, không đánh dấu mặt đã dùng; hai bbox giao nhau cùng nhận một face.
- **Nguyên nhân:** thiếu ràng buộc ghép một–một; `expected_y=20%` còn mang giả định person box dù đầu vào camera là head box.
- **Ảnh hưởng:** gán hướng/cảnh báo nhầm người ở lớp đông hoặc bbox trùng/che khuất.
- **Sửa cụ thể:** tạo ma trận chi phí và ghép một–một có gating theo hình học head box; không tìm lại độc lập; unmatched → unknown.
- **Kiểm thử:** hai head box chồng lấn với một face chỉ có một match; hai face/two heads đúng cặp; mặt ngoài bbox; giao cắt chuyển động.

### SR-06 — Track còn sống nhưng số đếm có thể về 0 ngay (P1, đã tái hiện)

- **File/hàm/dòng:** `PersonTracker.update():560-578`; `main():926-940`.
- **Hiện trạng:** tracker giữ miss tối đa 1,5 giây nhưng main bỏ tất cả track `detected=False`; khi không có confirmed detection, xóa lịch sử median và trả 0.
- **Nguyên nhân:** chiến lược chống rung ở tracker không được dùng nhất quán trong bộ đếm.
- **Ảnh hưởng:** bỏ sót một frame làm count giảm tức thời, ảnh hưởng trung bình/thống kê; chú thích giữ ổn định chưa đạt ở mức count.
- **Sửa cụ thể:** định nghĩa grace riêng cho count bằng confirmed track còn hợp lệ, giữ cờ estimated; không reset median chỉ vì một miss. Giới hạn grace để tránh giữ người đã rời phòng.
- **Kiểm thử:** chuỗi 1,1,1,1,miss,1 không về 0; rời thật phải về 0 trong SLA đã chọn; đo cả độ trễ thêm/bớt người.

### SR-07 — Bộ lọc bão hòa loại ROI xám không xét cấu trúc sáng (P1, hành vi đã tái hiện; ảnh hưởng ảnh thật chưa đo)

- **File/hàm/dòng:** `PersonDetector._validate_head_roi():121-141`, `process():181-184`.
- **Hiện trạng:** mask chỉ từ saturation HSV. ROI RGB có saturation bằng 0 bị loại, kể cả có thể chứa biên sáng/tối; ca thử ROI xám đồng nhất 0/80/160/255 đều False.
- **Nguyên nhân:** dùng diện tích thành phần saturation như điều kiện bắt buộc để xác nhận đầu, chưa có ablation hoặc dữ liệu chứng minh ngưỡng 2%–90%.
- **Ảnh hưởng:** có nguy cơ giảm recall trên ảnh grayscale/camera ít màu và vùng tóc/ánh sáng yếu; **chưa đo tỷ lệ bỏ sót người thật**, không suy từ ảnh phẳng thành kết luận accuracy.
- **Sửa cụ thể:** đánh giá trước/sau ROI gate; bổ sung thông tin luminance/gradient hoặc biến gate thành soft score; chọn ngưỡng theo tập validation, không ép màu sắc làm bằng chứng mặt.
- **Kiểm thử:** cùng tập ảnh màu và grayscale có ground truth; báo precision/recall, số head đúng bị loại, thay đổi theo ánh sáng và kích thước đầu.

### SR-08 — Hướng đầu chưa hiệu chuẩn và không đồng nhất với tập trung (P1, rủi ro thuật toán/học thuật)

- **File/hàm/dòng:** `HeadPoseDetector.MODEL_POINTS:272-283`, `process():307-344`; ngưỡng `:54-59`; `main():949`; `AttentionMonitor.update():422`.
- **Hiện trạng:** camera matrix ước lượng từ kích thước ảnh, distortion bằng 0, mô hình 3D chung; nhãn “MAT TAP TRUNG” suy từ hướng đầu/mất mặt.
- **Nguyên nhân:** chưa có hiệu chuẩn camera, neutral pose, kiểm định dấu pitch sau lật gương hoặc vị trí camera so với bảng.
- **Ảnh hưởng:** góc có thể lệch theo camera/người; đọc bài/ghi chép bị gắn nhãn tiêu cực; nhìn camera chưa chắc nhìn bảng. Không khẳng định dấu pitch hiện sai khi chưa có dữ liệu chuẩn.
- **Sửa cụ thể:** hiệu chuẩn nội tại hoặc đo sai số của xấp xỉ; kiểm tra quy ước yaw/pitch bằng tư thế chuẩn; offset trung tính; đổi nhãn thành hành vi quan sát; công bố giả định vị trí camera.
- **Kiểm thử:** tư thế chính diện, trái/phải, cúi/ngẩng có góc tham chiếu; nhiều vị trí; đo MAE góc, confusion matrix hướng; riêng hoạt động ghi chép không kết luận mất tập trung.

### SR-09 — Dùng lại mặt cũ cho vị trí đầu mới (P1, xác nhận tĩnh; sai ghép thực tế chưa đo)

- **File/hàm/dòng:** `main():944-947`; `AttentionMonitor._face_for_person():361-378`.
- **Hiện trạng:** chỉ chạy landmark mỗi 3 frame, nhưng monitor chạy mọi frame với `latest_faces` không có timestamp/track ID.
- **Nguyên nhân:** tối ưu suy luận bằng cache không kiểm soát độ mới hay chuyển động.
- **Ảnh hưởng:** mặt cũ không nằm trong head box mới hoặc ghép sang người khác; cảnh báo bị tích lũy/reset sai. Khoảng thời gian cache phụ thuộc tốc độ xử lý thực.
- **Sửa cụ thể:** lưu thời điểm, ghép landmark với ID ở frame đo; hết TTL thành unknown; chỉ cập nhật thời lượng từ bằng chứng hợp lệ hoặc dự đoán có kiểm soát.
- **Kiểm thử:** chuyển đầu nhanh, hai người đổi chỗ, máy chạy chậm; mặt cũ không được dùng vượt TTL và không chuyển nhãn giữa ID.

### SR-10 — Thiếu bảo vệ tài nguyên lúc khởi tạo (P1, xác nhận tĩnh)

- **File/hàm/dòng:** `main():862-863` nằm trước `try:900`; `HeadPoseDetector.__init__():285-294`.
- **Hiện trạng:** mở camera rồi tạo landmarker trước khối finally. Nếu khởi tạo model lỗi, không đi qua cleanup tường minh của main.
- **Nguyên nhân:** khối quản lý vòng đời bắt đầu sau khi đã cấp phát tài nguyên.
- **Ảnh hưởng:** camera có thể chưa được release kịp trong tiến trình còn sống; khởi động dừng bằng traceback. Không khẳng định OS sẽ giữ khóa sau khi tiến trình kết thúc.
- **Sửa cụ thể:** bao toàn bộ phần cấp phát bằng try/finally hoặc ExitStack; bắt lỗi model để báo và cho chế độ đếm không pose nếu phù hợp.
- **Kiểm thử:** mô phỏng landmarker init ném lỗi sau khi mở camera; assert release đúng một lần; mở camera lại được.

### SR-11 — Lỗi vòng lặp làm bỏ qua lưu phiên (P1, xác nhận tĩnh)

- **File/hàm/dòng:** `main():900-1138`, đặc biệt `:924,945,1130-1138`.
- **Hiện trạng:** finally dọn tài nguyên, nhưng lưu nằm sau finally; exception không được bắt từ suy luận/GUI sẽ được ném lại, không chạy `save_session()`.
- **Nguyên nhân:** chưa tách đường thoát lỗi và chính sách bảo toàn thống kê.
- **Ảnh hưởng:** đang demo có thể đóng chương trình và không lưu số đã thu được.
- **Sửa cụ thể:** xử lý lỗi có ngữ cảnh; giữ snapshot thống kê; thực hiện lưu có kiểm soát cho phiên đủ điều kiện, đồng thời không che lỗi gốc bằng lỗi lưu.
- **Kiểm thử:** detector/landmarker/GUI ném lỗi giữa phiên; camera đóng, thống kê được xử lý theo chính sách; thông báo có nguyên nhân gốc.

### SR-12 — Camera mất tín hiệu thì kết thúc; đóng cửa sổ X chưa có nhánh riêng (P2, xác nhận tĩnh/rủi ro UI)

- **File/hàm/dòng:** `open_camera():606-622`; `find_next_camera():625-633`; `main():909-912,1022-1024,1128`.
- **Hiện trạng:** read lỗi một lần là break; camera chỉ quét index 0–5; không kiểm tra `WND_PROP_VISIBLE` trong vòng lặp. `camera.set()` không kiểm tra giá trị thực được chấp nhận.
- **Nguyên nhân:** điều khiển thiết bị và UI giả định đường đi thuận lợi.
- **Ảnh hưởng:** gián đoạn ngắn có thể dừng demo; hành vi X phụ thuộc backend; không thể khẳng định đang nhận 1280×720@30 chỉ vì set thông số.
- **Sửa cụ thể:** retry có giới hạn, chuyển chế độ an toàn, cho cấu hình nguồn; đọc lại thông số; xử lý X như thoát bình thường.
- **Kiểm thử:** rút/cắm camera, camera bận, thiết bị index ngoài 5, backend không hỗ trợ buffer size/FPS, đóng X; không vòng lặp lỗi vô hạn.

### SR-13 — Ý nghĩa trung bình/thời lượng phiên không thống nhất (P1, xác nhận tĩnh)

- **File/hàm/dòng:** `main():875-876,941-943,973-974,1137`; `save_session():845-849`.
- **Hiện trạng:** trung bình = tổng count / số frame camera; duration là toàn bộ thời gian gồm xem ảnh. FPS thay đổi làm các khoảng thời gian được cân khác nhau; phiên không camera vẫn có thể ghi trung bình 0.
- **Nguyên nhân:** chưa định nghĩa metric quan sát và thời gian hoạt động.
- **Ảnh hưởng:** báo cáo dễ bị hiểu là trung bình theo thời gian hoặc điểm danh; xem ảnh lâu làm thời lượng dài dù không đo người.
- **Sửa cụ thể:** tách thời gian camera hoạt động và thời lượng phiên; nếu cần trung bình thời gian dùng tích phân `count * dt`; đánh dấu không có dữ liệu thay cho số 0 chắc chắn.
- **Kiểm thử:** cùng timeline ở hai FPS cho cùng trung bình thời gian; pause ảnh không làm tăng thời gian quan sát; phiên rỗng có trạng thái no-data.

### SR-14 — Chưa có bằng chứng tốc độ realtime (P1, giới hạn kiểm chứng)

- **File/hàm/dòng:** `PersonDetector.process():145-169`; `main():924-945,1022-1024`; `HeadPoseDetector.__init__():292`.
- **Hiện trạng:** capture, CLAHE, YOLO, pose, vẽ và UI chạy đồng bộ. Ảnh rộng ≥1600 có 5 lượt YOLO; FaceLandmarker cho tối đa 100 mặt. `CAMERA_FPS=30` là yêu cầu thiết bị, không phải FPS suy luận.
- **Nguyên nhân:** chưa có instrumentation hoặc benchmark tải theo số người/độ phân giải.
- **Ảnh hưởng:** có nguy cơ trễ UI và khung camera; chưa biết CPU/GPU đủ cho demo. Không công bố FPS hoặc độ trễ đo được trong audit này.
- **Sửa cụ thể:** đo từng stage, warm-up, p50/p95 end-to-end và tuổi frame; sau đo mới giảm độ phân giải/tần suất, batch tiles hoặc dùng capture worker với hàng đợi latest-frame có giới hạn.
- **Kiểm thử:** 1/10/30 người và ảnh 720p/1080p; ghi phần cứng/backend, frame drop, RAM và p95 latency trong phiên ≥10 phút; chọn SLA trước khi nghiệm thu.

### SR-15 — Đếm ảnh khác camera; kiểm soát lớp model chưa đủ (P1, xác nhận tĩnh/rủi ro chất lượng)

- **File/hàm/dòng:** hằng `:31-32`; `PersonDetector.__init__():65,79-83`; `load_image_for_count():794`; `main():1034`.
- **Hiện trạng:** camera dùng v8s-head với conf 0,45 và >=4 hits; ảnh dùng 11s-head với conf 0,15, không tracking. Chỉ kiểm tra số lớp bằng 1.
- **Nguyên nhân:** các pipeline chọn model/ngưỡng khác nhau nhưng chưa có calibration/so sánh và chưa kiểm tra nghĩa nhãn.
- **Ảnh hưởng:** cùng một khung có thể ra số khác nhau; một model một lớp sai đối tượng vẫn qua kiểm tra. Không mặc định sự khác biệt là bug nếu có mục tiêu rõ và đánh giá chứng minh.
- **Sửa cụ thể:** lập bảng model/hash/nhãn/input/ngưỡng; đối chiếu cùng ảnh raw; calibrate theo mục đích và giải thích sự khác nhau trên UI/tài liệu.
- **Kiểm thử:** cùng bộ ảnh cho hai pipeline; đo MAE count và precision/recall; model sai nhãn bị từ chối với thông báo rõ.

### SR-16 — Thiếu phát hiện giả mạo ảnh/video (P1 theo phạm vi điểm danh)

- **File/hàm/dòng:** `PersonDetector.process():143-190`; `HeadPoseDetector.process():303-348`; toàn file không có lớp PAD/liveness.
- **Hiện trạng:** chỉ detection/landmark/hướng, không kiểm tra nguồn mặt sống. Chưa thử tấn công thật.
- **Nguyên nhân:** pipeline chưa có mô hình đe dọa/chống giả mạo; hướng đầu không phải bằng chứng liveness đầy đủ.
- **Ảnh hưởng:** không có cơ sở tuyên bố chống điểm danh hộ bằng ảnh hoặc màn hình khi bổ sung nhận dạng.
- **Sửa cụ thể:** trước hết công bố giới hạn; nếu yêu cầu chống gian lận thì tích hợp PAD/challenge có đánh giá riêng, không coi chớp mắt đơn lẻ là đủ chống video replay.
- **Kiểm thử:** ảnh in, ảnh màn hình, replay video và người thật; đo tỷ lệ nhận nhầm attack/từ chối người thật theo điều kiện demo.

### SR-17 — Thiếu bộ đánh giá và khả năng tái lập (P1, xác nhận phạm vi repository)

- **File/hàm/dòng:** `requirements_demo.txt:2-5`; `PersonDetector`/`HeadPoseDetector`; không tìm thấy dataset, annotation, test/evaluation script hay kết quả benchmark.
- **Hiện trạng:** ngưỡng cố định, không có quy trình tuning/test độc lập; không có lock dependency, model card/manifest/hash nguồn cho các model đi kèm.
- **Nguyên nhân:** chưa xây dựng phần thực nghiệm và quản lý phiên bản mô hình/môi trường.
- **Ảnh hưởng:** không thể bảo vệ tuyên bố accuracy hoặc so sánh thuật toán; cài lại có thể thay đổi hành vi.
- **Sửa cụ thể:** ghi môi trường chạy đã xác minh, phiên bản/hashes và nguồn/license model; tách validation/test theo người hoặc phiên; tạo script benchmark không phụ thuộc UI. Thư viện NumPy dùng trực tiếp nên nên khai báo trực tiếp; Tkinter phải có trong Python hệ thống.
- **Kiểm thử:** môi trường sạch chạy offline với model local; cùng dataset/config cho kết quả trong dung sai; không tune trên test set.

### SR-18 — Mã/tài nguyên dư thừa và mô tả không khớp (P2, xác nhận tĩnh)

- **File/hàm/dòng:** docstring `:1,12`; `BodyDetector:230`; `_head_is_inside_person():660`; `main():867`; các model không tham chiếu ở mục 2.4.
- **Hiện trạng:** `BodyDetector`, helper ghép head/body, holder thân không dùng; EfficientDet/Haar/11n không được chọn; Git đang theo dõi `__pycache__/demo_lop_hoc.cpython-313.pyc`.
- **Nguyên nhân:** tài nguyên từ các hướng thử nghiệm còn lưu, chưa đồng bộ tài liệu và gói bàn giao.
- **Ảnh hưởng:** hiểu nhầm đồ án đã có quét toàn thân, tăng dung lượng và khó xác định pipeline chuẩn.
- **Sửa cụ thể:** sau audit, xác định tài nguyên runtime và thử nghiệm; cập nhật docstring; chỉ loại bỏ tài nguyên khi đã xác minh không cần, ngừng theo dõi cache và thêm ignore phù hợp.
- **Kiểm thử:** bản bàn giao sạch vẫn chạy đủ các use case đã chốt; tài liệu chỉ đúng model/luồng được chọn. Audit hiện không xóa file nào.

### SR-19 — Riêng tư và nguồn checkpoint chưa được quản trị (P1 khi dùng dữ liệu thật)

- **File/hàm/dòng:** docstring `:10-11`; `PersonDetector.__init__():74-79`; `main():1031-1043`; `save_session():837-855`.
- **Hiện trạng:** mã hiện không lưu ảnh/video/embedding, xử lý tại máy; ảnh chụp còn trong RAM để hiển thị, CSV lưu thời gian/count. Có đường tải model Hugging Face khi thiếu model mặc định; chưa có hash/revision cố định, chính sách lưu giữ/consent hay phân quyền dữ liệu tương lai.
- **Nguyên nhân:** chưa thiết kế vòng đời dữ liệu và chuỗi nguồn model cho triển khai thực.
- **Ảnh hưởng:** dùng ảnh lớp thật hoặc bổ sung định danh có thể vượt kỳ vọng người tham gia; checkpoint không được xác minh là rủi ro chuỗi cung ứng. Không có bằng chứng mã gửi ảnh khuôn mặt ra mạng.
- **Sửa cụ thể:** ghi rõ dữ liệu xử lý/lưu giữ, thông báo và có cơ chế đồng ý phù hợp; giảm lưu ảnh, hạn chế quyền và xóa theo yêu cầu; dùng model từ nguồn tin cậy, hash/revision cố định, chuẩn bị offline. Không mở checkpoint không tin cậy để kiểm tra tùy tiện.
- **Kiểm thử:** theo dõi file/network ở phiên thử được phép; không ghi ảnh ngoài chủ đích; xóa dữ liệu định danh đủ vòng đời; model bị thay đổi phải bị phát hiện.

### SR-20 — Layout ảnh nhỏ và trạng thái hướng trong loader chưa đầy đủ (P2, xác nhận tĩnh)

- **File/hàm/dòng:** `count_people_in_image():712-716,775-782`; `load_image_for_count():795-798`; `draw_mode_button():813-818`; `main():1019-1021`.
- **Hiện trạng:** panel cố định rộng 430 px; nút rộng 170, nút CAMERA có x1=width−376. Ảnh hẹp có thể cắt panel/nút ra ngoài; loader không truyền pose detector; unknown không được tổng kết riêng.
- **Nguyên nhân:** layout dùng tọa độ cố định và API trả kết quả chỉ `(ảnh, count)`.
- **Ảnh hưởng:** khó thao tác/hiểu thống kê trên ảnh nhỏ; “hướng bảng + lệch/cúi” có thể không bằng tổng đầu mà không có giải thích.
- **Sửa cụ thể:** chuẩn hóa canvas hoặc layout theo kích thước; tách kết quả cấu trúc khỏi vẽ; luôn có unknown; truyền pose detector riêng phù hợp chế độ ảnh khi nối loader.
- **Kiểm thử:** ảnh 200×150, dọc, 720p và 4K; nút nhìn thấy/bấm được; tổng nhóm hướng đúng; không phóng cửa sổ quá màn hình.

### SR-21 — Timestamp dùng chung camera/ảnh chưa được cập nhật nhất quán (P2, rủi ro biên)

- **File/hàm/dòng:** `HeadPoseDetector.process():306`; `main():919-923,1039`; `count_people_in_image():671,678`.
- **Hiện trạng:** ảnh chụp dùng `previous_timestamp_ms+1` trên cùng VIDEO landmarker nhưng không gán lại bộ đếm timestamp toàn cục. API mặc định của hàm ảnh là 1; không thích hợp nếu dùng nhiều ảnh với một VIDEO detector.
- **Nguyên nhân:** dùng một stateful VIDEO instance cho hai loại nguồn và cấp timestamp ở nhiều nơi.
- **Ảnh hưởng:** có nguy cơ lặp/giảm timestamp nếu gọi liên tiếp hoặc quay lại rất nhanh; VIDEO tracking cũng kế thừa trạng thái qua chuyển camera/ảnh không liên tục. Luồng tương tác bình thường có thể đã trôi đủ thời gian nên chưa khẳng định lỗi này xảy ra trong UI thật.
- **Sửa cụ thể:** một hàm cấp timestamp tăng nghiêm ngặt cho mọi lời gọi VIDEO; ảnh độc lập dùng instance IMAGE riêng; reset/recreate state khi đổi nguồn nếu cần.
- **Kiểm thử:** gọi timestamp 100,101,101 đã xác nhận lần cuối ném `ValueError`; sau sửa mọi chuỗi chụp/quay lại/đổi nguồn không lặp timestamp, ảnh tĩnh độc lập không phụ thuộc lịch sử video.

## 5. Đánh giá chuyên môn Xử lý ảnh số

### 5.1 Những kỹ thuật đã triển khai

| Khâu | Kỹ thuật và bằng chứng | Nhận xét |
|---|---|---|
| Thu nhận | VideoCapture, DSHOW trên Windows, set độ phân giải/FPS/buffer (`:606-622`) | Có kiểm tra mở và frame đầu; chưa đo thông số thực/độ trễ |
| Biến đổi ảnh | Lật gương (`:914`), BGR↔RGB (`:918,162`), RGB↔Lab (`:93,111`), RGB→HSV (`:121`) | Chuỗi RGB vào MediaPipe và BGR vào YOLO nhất quán theo mã; chưa thấy lỗi đảo kênh trực tiếp |
| Chiếu sáng | Gamma 0,85 khi L thấp; CLAHE khi độ lệch chuẩn L thấp (`:97-108`) | Ngưỡng trên kênh L mã hóa 8 bit, không phải lux; cần ablation |
| Nhiễu/phân đoạn | Gaussian 5×5 trên saturation, Otsu, opening/closing ellipse 3×3 (`:122-131`) | Làm mượt mask; không phải khử nhiễu toàn ảnh cho mọi nhánh |
| Thành phần liên thông | Lấy diện tích component lớn nhất / diện tích ROI (`:133-141`) | Thể hiện kiến thức XLA nhưng gate chưa được kiểm chứng |
| Phát hiện | YOLO head; full frame + 4 crop chồng lấn khi ảnh rộng ≥1600 (`:145-155`) | Camera mặc định 1280 px không kích hoạt tiling nếu thiết bị thực sự trả kích thước đó |
| Khử trùng detection | NMS YOLO và kiểm tra IoU/tâm giữa tile khác nhau (`:166,193-227`) | Không phải chống trùng điểm danh; cần thử lớp đông/đầu sát nhau |
| Đặc trưng hình học | Landmark MediaPipe; chọn 6 điểm 2D/3D; solvePnP, Rodrigues, Euler (`:272-347`) | Đây là đặc trưng tư thế, không phải đặc trưng danh tính |
| Theo dõi/thời gian | IoU+khoảng cách, dự đoán vận tốc, smoothing bbox, median, hits, timer | Có phần xử lý tự triển khai; còn sai tích hợp SR-04/05/06/09 |

### 5.2 Những phần thiếu hoặc cần cải tiến

- **Nhận diện:** không có alignment/embedding/matching/threshold unknown hoặc gallery. MediaPipe landmark và YOLO không thay thế nhận dạng sinh viên.
- **Nhiều khuôn mặt:** mã hỗ trợ nhiều bbox và tối đa 100 mặt, nhưng chưa kiểm chứng số lượng hữu dụng/đầu xa; chưa ghép một–một. `max_det=300` chỉ là giới hạn API, không phải năng lực đếm chính xác 300 người.
- **Góc/che khuất/mờ:** không có chất lượng ảnh, độ mờ hay occlusion score; no-face chỉ là heuristic theo kích thước head box và thời gian. Không có khôi phục ảnh mờ hoặc bằng chứng chịu che khuất.
- **Gian lận:** chưa có PAD; không thể dùng pose như liveness hoàn chỉnh.
- **Đánh giá:** chưa có ground truth hay thử nghiệm đối chứng, nên chưa thể nêu accuracy/FPS/recall thật.
- **Chống trùng:** loại bbox trùng và giữ ID trong 1,5 giây không đáp ứng chống điểm danh trùng xuyên phiên hoặc sau khi người quay lại.

### 5.3 Độ sâu học thuật và phần phụ thuộc mô hình có sẵn

Project có nội dung Xử lý ảnh số thực: không gian màu, gamma, CLAHE, Gaussian, Otsu, hình thái học, thành phần liên thông, IoU, làm mượt thời gian và hình học chiếu phối cảnh. Không nên kết luận chỉ “gọi thư viện AI”. Tuy nhiên detection và landmark là pretrained; chưa có bằng chứng nhóm tự huấn luyện, fine-tune hoặc thiết kế kiến trúc. Phần tự triển khai hiện chưa chứng minh tăng chất lượng bằng thực nghiệm, đặc biệt bộ lọc saturation có thể gây hại.

Để bảo vệ thuyết phục, cần trình bày đầu vào/đầu ra, công thức và lý do chọn mỗi bước, kèm ảnh trung gian và ablation: YOLO gốc; +gamma; +CLAHE; +ROI gate; +tiling; +tracking/median. Ghi cả chi phí tính toán và trường hợp thất bại, không chỉ ảnh đẹp. Confidence trung bình (`:755-756,781`) **không phải accuracy** và không được dùng như phần trăm điểm danh đúng.

## 6. Giải pháp phù hợp kiến trúc hiện tại

Không cần xây lại toàn hệ thống hoặc thêm web chỉ để đáp ứng hình thức. Giữ ứng dụng desktop, tách dần bằng interface nhỏ sau khi được phép sửa:

1. `Capture/Source`: camera/ảnh, timestamp, vòng đời và khung BGR sạch.
2. `Vision`: detector, pose, chất lượng ảnh, kết quả cấu trúc; không vẽ hoặc ghi database bên trong.
3. `Tracking/Observation`: matching, trạng thái confirmed/estimated/unknown, thời gian quan sát.
4. `Attendance` nếu giữ đề tài ban đầu: nhận dạng danh tính, quy tắc xác nhận, khóa chống trùng theo buổi; lưu SQLite cục bộ là một lựa chọn tối thiểu, không phải database đang tồn tại.
5. `UI/Report`: render và thao tác; CSV tổng hợp và dữ liệu điểm danh phải phân biệt rõ.

Trước khi đổi detector hoặc ngưỡng, lưu tập ảnh kiểm thử và kết quả nền. Sửa nghiệp vụ count/unknown/matching trước tối ưu hiệu năng; không đồng thời thay nhiều model khiến mất khả năng tìm nguyên nhân sai lệch.

## 7. Kết quả kiểm thử thực hiện

### 7.1 Phương pháp và giới hạn

Dùng `.venv\Scripts\python.exe -B -` với script truyền qua stdin. Cú pháp kiểm tra bằng `ast.parse` và `compile` trong RAM, không `py_compile` để tránh tạo bytecode. Logic lấy nguyên class/function/hằng từ AST vào namespace kiểm thử; không import/chạy `main()`. OpenCV/NumPy thực được dùng cho ca ảnh; detector giả chỉ dùng kiểm tra đường hàm, không giả kết quả AI. FaceLandmarker dùng đúng `models/face_landmarker.task` trong project, CPU và ảnh đen tổng hợp.

Không mở camera, không chạy GUI, không giải tuần tự YOLO checkpoint, không benchmark người thật, không ghi CSV, không cài/cập nhật dependency, không truy cập mạng. Không có dữ liệu ground truth được cung cấp. Những giới hạn này giữ nguyên hiện trạng và không tạo file ứng dụng ngoài báo cáo; không phải kết luận các chức năng chưa chạy là hỏng.

### 7.2 Bảng ca thử

| ID | Ca thử và đầu vào | Kết quả quan sát | Kết luận được phép |
|---|---|---|---|
| T01 | AST parse/compile toàn bộ file với Python 3.12.10 | `SYNTAX_OK` | Không lỗi cú pháp trong phiên bản này; chưa xác nhận import toàn ứng dụng |
| T02 | Metadata package và import cv2/NumPy/MediaPipe | Các phiên bản ở mục 2.4; import thành công; MP có `tasks` và `Image` | Có môi trường chạy các ca thử đã nêu; chưa kiểm chứng toàn dependency |
| T03 | AST tìm tham chiếu tên helper | Không tham chiếu `BodyDetector`, `choose_image_file`, `_head_is_inside_person`, `load_image_for_count` | Xác nhận mã không nối vào đường gọi hiện tại |
| T04 | ROI RGB 40×40 xám đồng nhất mức 0,80,160,255 | `_validate_head_roi` đều `False` | Gate loại ROI không saturation; không phải phép đo recall người thật |
| T05 | Một bbox 100×150, không face, update ở t=0,1,2,3,7 giây | Alert `{}` ở 0/1/2; t=3 nhắc; t=7 “MAT TAP TRUNG”; công thức UI cho board=1 tại 0/1/2 | Tái hiện unknown bị tính hướng bảng; timer no-face chạy theo mã |
| T06 | Hai bbox `(0,0,100,150)` và `(10,0,110,150)`; một face tâm `(50,50)` | Cả hai `_face_for_person` trả cùng object face | Tái hiện thiếu ràng buộc một–một |
| T07 | Cùng bbox score 0,9 tại t=0;0,1;0,2;0,3 | ID=1, hits=4 | Đạt ca tracking đứng yên đơn giản; không suy rộng sang giao cắt |
| T08 | Sau T07, không detection tại t=0,4 | Tracker còn ID=1, detected=False, hits=4; đường lọc main không còn visible person | Tái hiện miss đơn lẻ có thể làm count=0/reset median |
| T09 | Sau T08, bbox trở lại tại t=2,0 | ID=2, hits=1 | Xác nhận ID không bền sau timeout, không phải định danh |
| T10 | Ảnh đen 240×500 BGR, stub detector trả 1 bbox | `count_people_in_image` trả ảnh shape `(240,500,3)` và count=1 | Đường vẽ/đếm cơ bản hoạt động với stub; **không chứng minh YOLO đúng** |
| T11 | Hai instance median mới với input lần lượt 0 và 1 | Output 0 và 1 | Chỉ smoke test 1 mẫu; chưa kiểm thử cửa sổ/độ trễ đầy đủ |
| T12 | Khởi tạo FaceLandmarker thật, ảnh đen 240×320, timestamp 100 rồi 101 | Mỗi lần trả `[]`, đóng instance thành công | Model/API nạp được và xử lý không-face; chưa xác nhận pose người thật |
| T13 | Cùng instance T12, gọi lại timestamp 101 | `ValueError: Input timestamp must be monotonically increasing.` | Xác nhận ràng buộc API; chưa tái hiện lỗi SR-21 qua GUI thật |
| T14 | `git status --short`, `git diff --stat` đối chiếu trước khi tạo báo cáo | File Python đã sửa sẵn: 70 dòng thêm/59 dòng bỏ; venv/cache đã có từ đầu | Không coi các thay đổi sẵn có là do audit |

Không đưa số “test pass tổng” vì có ca chủ động tái hiện lỗi và ca smoke test; cộng chung dễ tạo cảm giác chất lượng đã được xác nhận đầu cuối.

### 7.3 Kiểm thử cần thực hiện khi được phép chạy phiên thực

| Nhóm | Ca cần chạy | Điều kiện đạt |
|---|---|---|
| Camera/UI | Có/không camera, đổi nguồn, rút dây, X/q/esc, phóng cửa sổ, click sau resize | Không treo, giải phóng tài nguyên, trạng thái rõ |
| Detection | Ảnh lớp có nhãn, đầu nhỏ/xa/sát nhau/che khuất; grayscale/thiếu sáng | Báo metric và lỗi theo nhóm, đạt ngưỡng đã thống nhất |
| Chụp/quét | So sánh bbox/count từ raw frame trước/sau chụp | Sai khác được giải thích và đo; không quét overlay |
| Pose | Góc có tham chiếu, cúi ghi bài, kính/khẩu trang, camera lệch | MAE/confusion matrix; unknown được tách |
| Thời gian | Miss 1–n frame, người vào/ra, giao cắt, pause ảnh | Count ổn định, độ trễ có giới hạn, không nhầm ID thành danh tính |
| CSV | Quyền ghi, file khóa/rỗng, phiên rỗng, lỗi suy luận | Lưu/báo lỗi đúng; không làm mất lỗi gốc |
| Điểm danh tương lai | Unknown, đăng ký trùng, ra/vào, restart, hai phiên | Bất biến sinh viên–buổi đúng, truy xuất được lịch sử |
| Hiệu năng | Warm-up, 10 phút tải thực, số người tăng | Có p50/p95 FPS/latency/RAM và cấu hình phần cứng |

## 8. Checklist công việc cần hoàn thành

### P0 — Chặn demo/kết thúc phiên

- [ ] SR-03: bỏ phụ thuộc đường dẫn máy cá nhân; xử lý lỗi lưu và thông báo nơi lưu thật.
- [ ] Chạy một phiên sạch trên chính máy bảo vệ, offline, đầy đủ model; hiện chưa có bằng chứng end-to-end. Nếu xuất hiện lỗi startup thì đưa lỗi cụ thể vào P0, không mặc định mọi rủi ro đều critical.

### P1 — Cốt lõi và học thuật trước bảo vệ

- [ ] Chốt trung thực phạm vi: nếu bảo vệ tên đề tài điểm danh thì hoàn thiện SR-01; nếu thu hẹp sang đếm người/ước lượng hướng đầu cần cập nhật mục tiêu và được giảng viên thống nhất.
- [ ] SR-02: nối nạp ảnh làm đường demo dự phòng.
- [ ] SR-04/05/06/09: tách unknown, ghép một–một, xử lý miss và tuổi dữ liệu.
- [ ] SR-07/08/15: ablation ROI gate, kiểm định pose, calibrate model/ngưỡng.
- [ ] SR-10/11/13: vòng đời tài nguyên, lỗi runtime và định nghĩa thống kê.
- [ ] SR-14/17: dataset, ground truth, metric, benchmark và môi trường tái lập.
- [ ] SR-16/19: công bố giới hạn chống giả mạo, quản trị dữ liệu thật và nguồn model; nếu vẫn cam kết chống gian lận thì phải có triển khai/đánh giá.

### P2 — Chất lượng sử dụng/bàn giao

- [ ] SR-12: recovery camera, đóng cửa sổ và hiển thị thông số thực.
- [ ] SR-18: đồng bộ tài liệu, dọn gói bàn giao sau khi được phép.
- [ ] SR-20/21: layout thích ứng, nhóm unknown và tách chế độ IMAGE/VIDEO.
- [ ] Hiển thị FPS/latency đo thật, thông báo lỗi trong UI thay vì chỉ console.

### P3 — Mở rộng sau nghiệm thu lõi

- [ ] Thử tracker mạnh hơn/re-identification khi dữ liệu giao cắt chứng minh cần thiết.
- [ ] Tối ưu GPU/batch/đa luồng sau khi đã có baseline và kiểm tra tính đúng.
- [ ] Dashboard web, nhiều phòng/camera hoặc cảnh báo nâng cao chỉ khi có yêu cầu bổ sung; không coi đây là chức năng vốn đã có trong project.

## 9. Lộ trình sửa chữa và nghiệm thu

| Thứ tự | Công việc | Phụ thuộc | Cổng nghiệm thu |
|---:|---|---|---|
| 1 | Lưu snapshot working tree, mô tả phạm vi, ghi model/hash và môi trường | Không | Có baseline truy vết và tiêu chí đề tài rõ |
| 2 | Đường dẫn lưu, quản lý tài nguyên/lỗi, camera và nạp ảnh dự phòng | 1 | Mở/thoát và lỗi mô phỏng không mất kiểm soát; chưa đổi model |
| 3 | Kết quả quan sát có cấu trúc: ID, detected, confirmed, face match, unknown, timestamp | 2 | Unit cases SR-04/05/06/09 đạt; UI nhận cùng nguồn dữ liệu |
| 4 | Dataset/benchmark nền, ablation và hiệu chuẩn pose/ngưỡng | 3 | Có số liệu trước/sau, giữ tập test độc lập |
| 5 | Đăng ký/nhận dạng/điểm danh nếu vẫn giữ phạm vi gốc | 1 và kết quả vision ổn định ở 4 | Unknown + unique sinh viên/buổi + nhiều người/restart đạt |
| 6 | PAD/quyền riêng tư trong phạm vi cam kết; metric và thống kê đúng nghĩa | 4–5 | Có giới hạn rõ, không nhãn sai hoặc accuracy giả |
| 7 | Layout/tài liệu/gói offline, tối ưu có benchmark | Các bước trước | Clean install và phiên demo dài trên máy bảo vệ |

Không áp đặt số ngày khi chưa biết deadline, máy demo và số người phát triển. Nếu thời gian không đủ, giảm cam kết với sự thống nhất của giảng viên; không thay tên ID tracker thành mã sinh viên để tạo cảm giác đã có điểm danh. Không nên bắt đầu bằng thay toàn bộ frontend/backend khi hệ thống hiện chưa có hai tầng đó.

## 10. Đánh giá dưới góc nhìn giảng viên phản biện

### 10.1 Điểm mạnh

- Luồng demo gọn, xử lý tại máy và không có mã ghi ảnh/video trong luồng hiện tại.
- Có nhiều kỹ thuật XLA cổ điển kết hợp pretrained model; tracking, smoothing và timer có phần tự viết để giải thích.
- Có bộ model local, nhánh chụp raw frame để tránh nhận diện trên overlay, kiểm tra camera đầu vào và cleanup trong phần vòng lặp.
- Timestamp camera được ép tăng, tạo nền tảng phù hợp VIDEO API; model Face Landmarker đã nạp thành công trong ca thử.

### 10.2 Điểm yếu và nội dung dễ bị bắt lỗi

- Chênh lệch lớn nhất là **đếm người khác nhận diện danh tính/điểm danh**; hiện chưa đáp ứng mục tiêu chính của đề tài ban đầu.
- Confidence hiển thị không phải độ chính xác; không có dữ liệu thực nghiệm để chứng minh CLAHE/Otsu/tiling cải thiện.
- Quy tắc “hướng camera = hướng bảng” và “quay đầu = mất tập trung” thiếu căn cứ triển khai/bằng chứng; unknown bị tính sai.
- Có mã nhưng không nối UI, mô tả toàn thân không khớp và tài nguyên thử nghiệm còn nhiều.
- Chưa có minh chứng thực tế về realtime, đa người, góc mặt, che khuất, chống giả mạo hay tính tái lập.

### 10.3 Câu hỏi có thể gặp khi bảo vệ

1. Đầu ra nào cho biết đây là sinh viên A? Track ID đổi khi ra khỏi camera thì xử lý thế nào?
2. Vì sao chọn gamma 0,85, ngưỡng L=95/std=45, component ratio 0,02–0,90? Chọn trên tập nào?
3. CLAHE khác cân bằng histogram toàn cục ra sao? Vì sao xử lý trên Lab L thay vì từng kênh RGB?
4. Otsu tối ưu tiêu chí gì? Saturation bằng 0 thì mask thế nào? Vì sao một vùng có component lại được xem là đầu?
5. Opening/closing làm gì và có xóa đầu nhỏ không? Kernel 3×3 có ổn ở nhiều độ phân giải?
6. Tiling có tăng recall đầu xa không và tăng latency bao nhiêu? Khi nào hai bbox là một người?
7. solvePnP cần dữ liệu nào? Nội tại, distortion, mô hình 3D, hệ trục và dấu pitch/yaw được kiểm tra thế nào?
8. Không thấy mặt có thể do camera/khẩu trang, sao lại kết luận mất tập trung? Camera không cạnh bảng thì sao?
9. Vì sao chụp cùng khung lại ra số khác realtime? Hai model/ngưỡng đã được đánh giá thế nào?
10. Precision/recall, MAE count, FPS và p95 latency là bao nhiêu, trên máy và tập dữ liệu nào?
11. Ảnh in hoặc replay video có qua được không? Dữ liệu người học được lưu ở đâu và ai có quyền truy cập?
12. Có test nào chứng minh không điểm danh trùng khi restart hoặc ra/vào lại?

### 10.4 Minh chứng và thuật toán bắt buộc chuẩn bị

Chuẩn bị ảnh có nhãn và sự đồng ý phù hợp; split độc lập; bảng detection precision/recall, MAE/RMSE count và exact-count rate; sai số pose/confusion matrix, tỷ lệ unknown; benchmark latency/FPS; ablation các bước tự triển khai. Nếu thêm danh tính: đánh giá open-set, FAR/FRR, confusion theo người, chống trùng và chống giả mạo riêng. Đây là các phép đo cần làm, **không phải kết quả hiện có**.

Khi thuyết trình cần giải thích gamma/CLAHE, Otsu, morphology, connected components, IoU/NMS, biến đổi tọa độ tile, ghép track, median/hysteresis, phép chiếu camera/solvePnP/Rodrigues và cách chuyển Euler. Phân biệt trọng số pretrained của YOLO/MediaPipe với phần nhóm tự xây dựng; không nhận công huấn luyện nếu chưa có bằng chứng.

### 10.5 Kết luận sẵn sàng bảo vệ

**Chưa sẵn sàng để bảo vệ như một hệ thống SMART ROOM tích hợp điểm danh nhận diện khuôn mặt hoàn chỉnh.** Thiếu tầng danh tính/nghiệp vụ và đánh giá thực nghiệm là khoảng trống chính; không phải chỉ thiếu làm đẹp giao diện.

Với phạm vi demo đếm đầu và ước lượng hướng đầu, đã có nền tảng triển khai đáng kể nhưng chưa có kiểm thử camera/YOLO/GUI đầu cuối. Các lỗi logic đã tái hiện cần sửa trước khi tin số liệu hiển thị; đường lưu cố định và nhánh nạp ảnh cần hoàn thiện để giảm nguy cơ gián đoạn. Chỉ xác nhận sẵn sàng demo sau khi chạy đạt trên máy bảo vệ, có ảnh dự phòng, model offline, dữ liệu kiểm định và mô tả trung thực giới hạn hệ thống.
