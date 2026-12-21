# SMART ROOM — Kiểm tra code hiện tại và lộ trình tiếp theo

Tài liệu dựa trên working tree được đọc trong lượt kiểm tra này. Không sửa mã ứng dụng, cấu hình hoặc database. Những thay đổi có sẵn của người dùng được giữ nguyên.

## 1. Kết luận

Project hiện đã vượt phiên bản audit đầu tiên: có ứng dụng camera, YuNet/SFace, SQLite, FastAPI, web check-in và dashboard. Tuy nhiên, có mã không đồng nghĩa đã chạy đạt toàn trình. Việc cần làm trước là thống nhất buổi học và quyền ghi dữ liệu, sau đó hoàn thiện kiểm soát check-in/đăng ký, liên kết danh tính và đánh giá thực nghiệm. Chưa nên bắt đầu bằng train YOLO.

## 2. Thành phần hiện có

| Thành phần | Bằng chứng | Hiện trạng xác minh |
|---|---|---|
| Camera nhận diện và điểm danh tự động | `smart_room.py:271,459-483` | Đã đọc mã; chưa mở camera kiểm thử |
| YuNet phát hiện, SFace nhận dạng 1:N và xác minh 1:1 | `vision/face_recognizer.py`, các hàm `detect_faces`, `match_embedding`, `verify_1to1` | Có triển khai; chưa đánh giá người thật |
| Đăng ký mặt tại máy camera | `smart_room.py:397-424` | Thu mẫu và ghi embedding; chưa chạy đăng ký |
| Web camera trước, thu 5 frame | `web/checkin.html:239,265,318` | Có giao diện và gọi API; chưa thử điện thoại |
| API đăng ký/check-in | `server.py:303,345` | Có chất lượng ảnh, so khớp và heuristic EAR/yaw; chưa kiểm thử đầu cuối |
| Dashboard/QR/duyệt thủ công/CSV | `server.py:183-264,446-464`; `web/dashboard.html` | Có đường gọi; chưa xác nhận quyền và vận hành |
| SQLite chống trùng điểm danh | `database/attendance_db.py:72,201` | Có UNIQUE và INSERT OR IGNORE; chưa kiểm thử đồng thời |
| Camera đẩy quan sát và sự kiện | `smart_room.py:503-584`; `server.py:468-502` | Có tích hợp HTTP, còn lệch quyền quản lý phiên/ghi dữ liệu |
| Ghép pose 1–1 và trạng thái unknown | `vision/head_pose.py:150-247` | Đã đạt ca thử tổng hợp nhỏ |
| Giữ count khi miss ngắn | `vision/tracker.py:92-161` | Đã đạt ca thử tổng hợp nhỏ |
| Phát hiện điện thoại/ngữ cảnh tiết học | Pipeline camera và module vision đã đọc | Chưa thấy tích hợp detector điện thoại hoặc chế độ nghe giảng/thảo luận/làm bài |

Model ở đường chạy `smart_room.py` và `server.py`: YuNet + SFace + MediaPipe FaceLandmarker. YOLO đầu người còn ở `demo_lop_hoc.py`; khai báo `YOLO_HEAD_IMAGE_MODEL_PATH` trong config chưa tạo đường suy luận YOLO trong ứng dụng mới.

## 3. Những vấn đề cần xử lý trước

| ID | Ưu tiên | Bằng chứng từ code | Hệ quả và việc cần làm |
|---|---|---|---|
| N01 | P0 tích hợp | `smart_room.py:275` luôn tạo session; `server.py:58-74` tự tìm/tạo active session | Tùy thứ tự chạy, camera và web có thể dùng hai buổi khác nhau. Backend quản lý một session chính thức; camera lấy ID từ backend. |
| N02 | P0 tích hợp | Camera vừa `log_behavior_event` trực tiếp (`smart_room.py:508`) vừa POST event (`:516`); server lại ghi (`server.py:491`) | Khi cùng session có thể ghi lặp, khi khác session bị chia dữ liệu. Chọn một đường ghi; event có ID và xử lý idempotent. |
| N03 | P1 | `smart_room.py:483` vẫn tự điểm danh bằng camera | Khác phương án điện thoại là nguồn check-in chính. Chốt camera chỉ quan sát hay là nguồn điểm danh được cho phép; không để hai luồng tự quyết định. |
| N04 | P1 | `gallery` nạp ở `smart_room.py:274`, chỉ refresh sau enroll tại máy (`:418`); web enroll ghi DB riêng | Đăng ký trên điện thoại không tự cập nhật gallery camera. Cần phiên bản gallery hoặc cơ chế tải lại sau duyệt. |
| N05 | P0 trước mở truy cập | Các endpoint mở buổi, enroll, duyệt thủ công và push camera không có kiểm tra danh tính/quyền trong mã đã đọc | Chưa phân biệt giảng viên/sinh viên/camera. Bổ sung xác thực và phân quyền trước khi công khai qua tunnel. Đây là kiểm tra kiểm soát truy cập, không phải đánh giá thuật toán mật mã. |
| N06 | P1 | `server.py:303-332` nhận MSSV/tên và thêm embedding trực tiếp | Chưa có duyệt hồ sơ lần đầu; có thể thêm mẫu vào MSSV tồn tại. Dùng danh sách được quản lý, pending/approved và quy trình đổi hồ sơ. |
| N07 | P1 | `server.py:275,351` chỉ kiểm tra QR khi có token; trang web chỉ đọc token, không gửi session trong request (`web/checkin.html:199,327`) | Check-in chưa ràng buộc tường minh buổi người dùng đã mở; kiosk ngoại lệ chưa có quyền riêng. Bắt buộc session, trạng thái buổi và quyền nguồn ở backend. |
| N08 | P1 | Khi khôi phục phiên server gán `started_ts=time.time()` (`server.py:73`); chỉ có mở buổi mới, không endpoint đóng buổi độc lập | Restart làm mốc tính đi muộn thay đổi; không có vòng đời mở/đóng đầy đủ. Khôi phục mốc lưu DB và bổ sung state machine. |
| N09 | P1 | `best_sharp`, `best_sim` và EAR/yaw được tổng hợp độc lập (`server.py:371-415`) | Chưa bắt buộc cùng chuỗi quan sát hợp lệ vừa đạt chất lượng, đúng danh tính và có bằng chứng sống. Cần tính hợp lệ theo frame và theo chuỗi; heuristic hiện không chứng minh chống replay. |
| N10 | P1 | `smart_room.py:470-474` gán tên ngay khi match; đủ streak mới ghi điểm danh | Danh tính/cảnh báo có thể gắn sau một match dù chưa được xác nhận nhiều lần. Tách candidate và confirmed identity; kiểm thử giao cắt. |
| N11 | P1 | `smart_room.py:384-393` dùng lại pose giữa frame; `vision/head_pose.py:191-198,263-270` suy mất tập trung từ hướng đầu | Chưa có TTL pose/ngữ cảnh lớp. Giữ unknown khi dữ liệu cũ; đổi nhãn sang hành vi quan sát, giảng viên xem xét. |
| N12 | P1 | Camera gửi `duration_sec=4.0` cố định (`smart_room.py:511,521`); server cộng 4 giây khi nhận; camera còn cộng delta riêng | Không có định nghĩa duration thống nhất hoặc đồng bộ phần kết thúc sự kiện. Ghi start/end, thời gian hợp lệ và chốt một nơi tính tổng. |
| N13 | P2 | `get_session_attendance` không SELECT `source` (`database/attendance_db.py:353`), dashboard fallback mobile (`web/dashboard.html:124`) | Bản ghi camera/manual có thể hiển thị sai nguồn. API trả đúng source/note, UI không suy đoán. |
| N14 | P1 | `load_gallery` và `list_students` không lọc thành viên lớp; `server.py:230` đếm mọi sinh viên | Tên lớp trong session chưa đủ cô lập lớp. Thêm quan hệ lớp–sinh viên và lọc truy vấn. |
| N15 | P1 bàn giao | `requirements_demo.txt` chưa khai báo fastapi/uvicorn/qrcode dù server import | Môi trường hiện có package nhưng cài sạch chưa được bảo đảm. Ghi đủ dependency và phiên bản đã kiểm chứng. |
| N16 | P2 | `_post_json_async` tạo daemon thread mỗi lần và bỏ qua lỗi (`smart_room.py:69-83`); payload camera không mang session/source timestamp/event ID | Mất kết nối có thể mất event, request chậm có thể gán vào phiên mới. Dùng queue có giới hạn, retry có ID, session và thời điểm thu nhận. |
| N17 | P1 trước dùng dữ liệu thật | Dashboard dựng `innerHTML` từ tên/lý do/sự kiện (`web/dashboard.html:118-154`) | Nội dung do người dùng nhập chưa được render an toàn theo ngữ cảnh HTML. Dùng textContent/DOM và kiểm tra đầu vào. |

Đây là phát hiện tĩnh, chưa tuyên bố các tình huống trên đều đã xảy ra trong phiên chạy thực. N01/N02 là P0 theo mục tiêu tích hợp đúng buổi, không có nghĩa cú pháp hiện không chạy.

Docstring server nói “Single-Writer” nhưng code camera và server đều gọi AttendanceDB để ghi. WAL không tự biến kiến trúc thành một chủ thể ghi duy nhất.

## 4. Luồng mục tiêu sau khi thống nhất

```mermaid
flowchart TD
    A[Giảng viên đăng nhập và duyệt hồ sơ] --> B[Backend mở buổi học và cấp session ID]
    B --> C[Điện thoại tham gia đúng buổi]
    C --> D[Thu mặt và kiểm tra chất lượng]
    D --> E[Xác minh 1:1 và kiểm tra giả mạo theo phạm vi đã đánh giá]
    E --> F[Backend ghi check-in duy nhất]
    B --> G[Camera lấy session và gallery đã duyệt]
    G --> H[Phát hiện mặt và xác nhận danh tính qua nhiều quan sát]
    H --> I[Tracking và hành vi theo ngữ cảnh]
    I --> J[Gửi quan sát và sự kiện có ID]
    F --> K[Dashboard điểm danh và quan sát tách biệt]
    J --> K
    K --> L[Giảng viên xem xét ngoại lệ]
    L --> M[Backend đóng buổi và xuất báo cáo]
```

Đề xuất mặc định: điện thoại ghi check-in chính thức; camera nhận diện tên, quan sát và báo ngoại lệ. Nếu cần camera điểm danh dự phòng, bật bằng quyền giảng viên và ghi rõ nguồn; không tự kích hoạt ở mọi phiên.

## 5. Lộ trình triển khai

```mermaid
flowchart TD
    S0[0. Giữ baseline và test hiện trạng] --> S1[1. Một session và một đường ghi dữ liệu]
    S1 --> S2[2. Quyền truy cập và đăng ký có duyệt]
    S2 --> S3[3. Check-in đúng buổi và retry an toàn]
    S3 --> S4[4. Danh tính camera ổn định và hành vi có ngữ cảnh]
    S4 --> S5[5. Đo thực nghiệm trên lớp]
    S5 --> Q{Kết quả cho thấy cần train?}
    Q -- Chưa cần --> S7[7. Demo tích hợp và nghiệm thu]
    Q -- Cần --> S6[6. Thu nhãn và fine-tune đúng bài toán]
    S6 --> S7
```

| Bước | Công việc cụ thể | Điều kiện hoàn thành |
|---|---|---|
| 0 | Snapshot code/model, dữ liệu thử tách biệt; tạo test hợp đồng session/event/attendance | Có baseline và test không chạm database thật |
| 1 | Backend giữ vòng đời session; camera dùng API; bỏ ghi event hai đường; thêm session/source timestamp/event ID | Chạy server/camera theo cả hai thứ tự vẫn cùng buổi; một event chỉ một bản ghi; đổi buổi không lẫn |
| 2 | Tài khoản/quyền giảng viên/sinh viên/camera; danh sách lớp; duyệt đăng ký; render dữ liệu an toàn | Người chưa có quyền không mở buổi/duyệt/đổi hồ sơ; gallery camera cập nhật mẫu đã duyệt |
| 3 | Gắn request với buổi cụ thể; đóng/mở/hết giờ; khôi phục mốc thời gian; chất lượng và danh tính theo chuỗi; giới hạn request | Retry/concurrent không trùng; restart không đổi mốc; không báo thành công trước lưu; ca giả mạo có kết quả ghi nhận |
| 4 | Candidate/confirmed identity; unknown và xác minh lại; TTL pose; trạng thái nghe giảng/làm bài/thảo luận; event start/end | Giao cắt không gán nhầm kéo dài; không thấy mặt không bị tính thiếu tập trung; duration không cộng hai lần |
| 5 | Ảnh/video có sự đồng ý; thử cận/xa, hàng cuối, ánh sáng, kính, che khuất, người lạ; benchmark phần cứng | Có FAR/FRR, nhầm tên/unknown, lỗi count, cảnh báo sai và p95 latency; mục tiêu nghiệm thu được thống nhất |
| 6 | Chỉ fine-tune detector khi có lỗi định lượng; bài toán điện thoại cần bbox phone/person và ghép người–vật thể | Có split độc lập theo buổi/video, baseline và kết quả test cải thiện; không gọi thấy điện thoại là đang vi phạm |
| 7 | Điện thoại thật qua HTTPS, nhiều client, mất mạng, camera offline, duyệt thủ công, CSV, cài sạch | Một phiên demo đầy đủ; dữ liệu nguồn đúng; có phương án dự phòng và công bố giới hạn |

## 6. Quyết định về training

- Thêm sinh viên hiện là enrollment embedding SFace, không train lại trọng số.
- Trước hết đo khả năng nhận dạng từ điện thoại sang camera lớp; cải thiện dữ liệu mẫu/đặt camera/chất lượng ảnh trước khi cân nhắc fine-tune nhận dạng.
- Chưa có đường phát hiện điện thoại trong ứng dụng mới. Nếu thêm, đánh giá pretrained baseline trước; fine-tune chỉ khi ảnh lớp thực cho thấy thiếu chất lượng.
- Nếu camera chỉ thấy đầu và không thấy tay/bàn/điện thoại, đổi góc quan sát hoặc giảm phạm vi trước khi thu nhãn/train.
- Không dùng nhãn tổng quát “tập trung/mất tập trung” làm ground truth chỉ từ suy đoán người gán nhãn; ưu tiên hành vi quan sát được và ngữ cảnh.

## 7. Kiểm tra đã chạy trong lượt này

- Parse AST toàn bộ 11 file Python ở gốc, vision và database: thành công. Đây là kiểm tra cú pháp, không phải chạy toàn ứng dụng.
- Metadata môi trường có FastAPI, Uvicorn, qrcode, NumPy, OpenCV và MediaPipe; không đồng nghĩa requirements đã đầy đủ.
- Tracker: sau hai detection cùng vị trí đạt confirmed; miss ngắn vẫn confirmed; miss vượt count grace không confirmed.
- Pose matching: hai bbox chồng lấn và một face chỉ tạo một match.
- Monitor: hai track không có pose trả facing=0, distracted=0, unknown=2, alerts=0.
- Preprocess: ảnh đen 100×100 xử lý trả đúng shape; ROI phẳng bị loại.

Các ca chạy bằng `python -B` và dữ liệu tổng hợp; không import server vì module khởi tạo DB/session ngay khi import. Không mở camera, gọi endpoint ghi, thay đổi database, tải model hoặc train. Chưa kiểm thử browser/điện thoại, model nhận dạng người thật, tải đồng thời hay chống giả mạo.

## 8. Điểm bắt đầu cụ thể

**Bắt đầu từ N01–N04: đồng nhất session, chọn đường ghi duy nhất, chốt vai trò điểm danh của camera và cập nhật gallery.** Nếu bỏ qua bước này, thêm model hoặc train tốt hơn vẫn có thể ghi đúng người vào sai buổi hoặc nhân đôi sự kiện. Sau đó xử lý quyền truy cập và hoàn thiện check-in trước khi tối ưu/huấn luyện.

## 9. Cập nhật sau audit

- **N01/N02 — đã xác nhận:** backend là chủ session; camera lấy state qua `/api/camera/state` và không ghi session/attendance/event trực tiếp vào database. Session cũ bị từ chối, còn telemetry dashboard được reset khi mở buổi mới.
- **N13 — đã sửa:** attendance query trả `source` và `note`; CSV xuất đúng nguồn.
- **N14 — đã sửa:** roster, face gallery, attendance, manual requests, behavior events và mobile/camera check-in đều giới hạn theo `class_name` của session hiện tại.
- **N16 — đã xử lý local outbox:** event/check-in được ghi vào SQLite outbox trước khi gửi; event dùng `event_id`, check-in dùng `(session_id, student_id)`, retry có capped exponential backoff. Item chờ được khôi phục khi khởi động lại camera; limit 64 mỗi loại và overflow báo lỗi. Unit test mô phỏng tạo client mới đọc và gửi lại item. Chưa kiểm thử mất điện/hỏng ổ đĩa hoặc retry qua một phiên server thật bị gián đoạn.
- **Runtime evidence:** backend API + session/class isolation trên SQLite tạm, webcam YOLO26n 30 frame, Camo iPhone vào SMART ROOM qua camera index 1 (1280×720, 171 observation HTTP 200 tại mốc kiểm tra), và 120 tests qua trong venv dev và clean app env. Browser check-in network recovery được thử với media/network giả lập; check-in/duyệt thật và accuracy trên video lớp có ground truth vẫn chưa kiểm tra. Xem [app runtime smoke](results/app_runtime_smoke.md).
- **N12 — ý nghĩa duration được làm rõ:** event được ghi một lần khi hướng đầu chạm ngưỡng; `duration_sec` là thời gian hướng đầu quan sát liên tục tại đúng thời điểm kích hoạt, không phải tổng thời lượng đến lúc hồi phục. Dashboard ghi nhãn rõ như vậy và camera gửi số đo monitor. Event chưa có thời điểm kết thúc/tổng episode; không dùng số này để khẳng định tổng thời gian.
