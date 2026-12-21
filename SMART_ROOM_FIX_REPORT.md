# Báo cáo sửa SMART ROOM

## Phạm vi và baseline

- Thư mục làm việc không có `.git`; các lệnh status/branch/log đều báo không phải git repository.
  Không đổi nhánh, commit, push, reset, clean hoặc checkout. Không tìm thấy AGENTS.md áp dụng.
- Trước sửa không có `tests/`, `vision/classroom_ui.py` hoặc `tests/test_classroom_ui.py` trong gói.
  Không thể tái hiện con số 131 test/4 errors từ phiên bản khác. Đã tạo test hành vi thay thế,
  không giả định những test bị thiếu đã pass.
- Giữ bản sao source trước sửa trong `.fix-backup/`; không xóa model/dataset/artifact người dùng.
- Unit/API test chạy trên database/thư mục tạm. API test mock inference; video dùng mock
  VideoCapture, không phụ thuộc codec, webcam, network hoặc `outputs/smoke.avi`.
- Đã kiểm tra migration trên bản sao tạm của database hiện có: 1 hồ sơ, 5 embeddings,
  0 bản ghi điểm danh được giữ nguyên; kiểm tra khóa ngoại đạt. Không migrate nguồn bằng tool kiểm tra.

## Đối chiếu vấn đề và thay đổi

| Vấn đề đầu vào | Trước sửa | Kết quả |
|---|---|---|
| Sinh viên nhiều lớp | Còn thiếu | Thêm classes/class_members; hồ sơ và embeddings dùng chung |
| Thành viên buổi và lịch sử | Còn thiếu | session_members lưu snapshot tên/thành viên; đổi lớp không sửa lịch sử |
| Vắng/có phép | Còn thiếu | Khi mở: Chưa điểm danh; khi đóng: Vắng; giảng viên sửa Có phép có lý do |
| Check-in giả cho người vắng | Rủi ro khi bổ sung | Không tạo attendance_records cho vắng/có phép; checked_in_at để trống |
| CSV chỉ có check-in | Còn lỗi | Xuất toàn bộ session_members, gồm chưa điểm danh/vắng/có phép |
| Kiểm tra đúng lớp | Dùng chuỗi class_name | API và DB kiểm tra session_members; gallery camera/điện thoại theo snapshot buổi |
| Restart/đi muộn/request cũ | Đã có một phần | Giữ mốc persisted; thống nhất chính xác giây; test request cũ, buổi đóng và đi muộn |
| Điểm danh concurrent/retry | Đã có UNIQUE | Giữ UNIQUE, thêm giao dịch BEGIN IMMEDIATE và xác minh buổi/hồ sơ ngay trong giao dịch |
| Hành vi và CSV lệch nhau | Còn lỗi | Một nguồn tổng hợp: behavior_events đã chốt; bỏ hàm record_inattentive không được dùng |
| Cúi đầu bị suy diễn | Nhãn đã sửa một phần | Nhãn quan sát CÚI ĐẦU/QUAY NGANG/NGẨNG CAO/KHÔNG ĐỦ DỮ LIỆU; không thêm kết luận ngủ |
| Episode spam/reset khi mất pose | Còn lỗi | Hysteresis góc, neutral 0.75s, cooldown 2s; mất pose ngắn tạm dừng, không cộng unknown |
| Thời lượng sự kiện | Chỉ thời điểm chạm ngưỡng | Chốt đợt khi quay lại, mất pose/track, đổi camera/buổi, đóng camera; cộng thời gian thực quan sát được |
| Retry sự kiện | Đã có ID/outbox | Giữ UUID khi retry/restart, UNIQUE event_id; test timeout và khôi phục outbox |
| Một tên trên nhiều track | Còn lỗi | Phân giải toàn cục trước render/episode/dashboard; bằng chứng nhiều lần, độ mới, chất lượng, liveness ban đầu |
| Track giao cắt/tranh tên | Còn lỗi | Tạm ẩn tên cả hai khi không phân biệt được; có khoảng ổn định trước khi hiện lại |
| Tự điểm danh camera mặc định | Đã tắt | Giữ nguyên mặc định tắt |
| Test fixture lỗi thời | Không có bộ test gốc | Bộ unittest mới tự chứa, không tìm chuỗi action trong source; fixture video mock |
| Xóa hồ sơ | Xóa ảnh một phần, nuốt lỗi | Kiểm tra resolve/containment, từ chối link/file lạ; lưu deletion_jobs, báo lỗi và cho retry |
| Gỡ lớp khác xóa toàn hệ thống | Chưa tách | Gỡ lớp giữ hồ sơ/lịch sử; xóa toàn hệ thống xóa biometrics và memberships, giữ tombstone lịch sử |
| Đổi MSSV ghi đè ảnh | Có rủi ro | Không ghi đè target đã tồn tại; bù lại thao tác file nếu cập nhật DB lỗi |
| Protocol/FAR/FRR/PAD/ablation | Chưa có | Thêm protocol, template/CLI ghi nhận và paired ablation; dữ liệu thiếu luôn CHƯA ĐO |

## File chính

- `database/roster.py`: preflight, backup SQLite, migration version 2, lớp/thành viên/snapshot,
  vắng/có phép, báo cáo đầy đủ và hàng đợi xóa.
- `database/attendance_db.py`: tích hợp migration, membership gallery, giao dịch check-in,
  bảo toàn liên kết khi đổi MSSV, xóa biometrics giữ lịch sử, CSV và tổng hợp episode.
- `database/check_migration.py`: đọc nguồn read-only, tạo bản sao tạm, migrate hai lần,
  so sánh các giá trị gốc và foreign_key_check.
- `server.py`: API lớp/thành viên, buổi/lịch sử/CSV/có phép; quyền staff/camera, snapshot
  membership, episode có thời điểm bắt đầu/kết thúc, xóa retry và đổi MSSV không ghi đè ảnh.
- `smart_room.py`, `vision/tracker.py`: nhận diện tất cả track rồi mới phân giải toàn cục,
  sau đó mới vẽ/gửi dashboard/ghi episode. Reset quyền sở hữu tại các ranh giới camera/buổi/hồ sơ.
- `vision/episodes.py`, `vision/head_pose.py`: state machine thuần và adapter pose; import
  MediaPipe trễ để unit test không cần khởi tạo model.
- `vision/classroom_sync.py`: giữ outbox và best-effort flush trước khi đóng.
- `vision/profile_files.py`: thao tác ảnh có giới hạn đường dẫn, retry/compensation.
- `web/dashboard.html`: quản lý lớp/thành viên, phòng, lịch sử, đầy đủ trạng thái và có phép,
  tổng số đợt/giây thống nhất CSV; thông báo deletion_jobs.
- `tests/`, `requirements_test.txt`: kiểm thử độc lập với thiết bị/dữ liệu cá nhân.
- `evaluation/PROTOCOL.md`, `experiments.py`, `ablation.py`: protocol, template, thống kê
  nhận dạng/PAD riêng và bốn nhánh raw/gamma/clahe/adaptive với ngưỡng validation cố định.
- `README.md`, `MODEL_NOTICES.md`: hướng dẫn sử dụng/migration/test và vai trò model.

## Migration, tương thích và khôi phục

1. Trước migrate, mở SQLite read-only kiểm tra schema. Database cũ có backup
   `<database>.before-roster-v2.bak` bằng SQLite backup API, không copy file WAL dang dở.
2. Tái sử dụng classes có `id` và `name` hoặc `class_name`; bảng enrollments có
   class_id/student_id được đổi tên thành class_members, không tạo quan hệ tương đương trùng.
   Nếu có cả enrollments/class_members hoặc schema không tương thích, dừng để đối chiếu thủ công.
   Không tự hợp nhất dữ liệu mâu thuẫn hoặc đoán các cột/quan hệ lạ.
3. Giữ students.class_name cho tương thích dữ liệu cũ, nhưng không dùng nó làm phân quyền.
   Ánh xạ legacy vào membership một lần bằng marker migration, không thêm lại người đã gỡ khi restart.
4. Buổi cũ đã đóng chỉ có snapshot người thực sự có attendance_records; nhãn
   `legacy_records_only` giải thích không đủ dữ liệu suy ra người vắng. Buổi cũ còn mở dùng
   roster hiện tại khi migrate, nhãn `legacy_open_reconstructed`. Buổi mới dùng `snapshot`.
5. Vắng/có phép là trạng thái báo cáo/override trên session_members; không đổi NOT NULL
   checked_in_at của bảng legacy, không tạo check-in giả. Đóng lại không cập nhật mốc đóng lần đầu.
6. Counter hành vi legacy vẫn được giữ trên đĩa nhưng không cộng vào episode mới.
   Sự kiện legacy thiếu ended_at vẫn được giữ/xem với nhãn "dữ liệu cũ tại ngưỡng" và không
   cộng như tổng thời gian đợt thật. Các tên cột CSV máy đọc `*_mat_tap_trung` giữ tương thích;
   header hiển thị mới là "quan sát hướng đầu", không suy diễn trạng thái tinh thần.
7. Khi xóa toàn hệ thống, lịch sử điểm danh và tên snapshot được giữ; profile_status=deleted,
   xóa embeddings/memberships và ảnh. Đây không phải xóa ẩn danh toàn bộ lịch sử.
   Xóa ảnh thất bại giữ deletion_jobs và báo chưa hoàn tất; thử lại DELETE từ dashboard.
8. Khôi phục: dừng server/camera; lưu một bản riêng của DB hiện tại và các file -wal/-shm nếu
   còn; giữ toàn bộ outputs/faces/CSV. Chọn backup phù hợp và phục hồi sang **đường dẫn mới**,
   chạy kiểm tra bản sao trước. Backup trước migrate không chứa thay đổi phát sinh sau đó;
   không chép đè DB hiện tại khi chưa đối chiếu. Source cũ ở `.fix-backup/` để tham khảo/khôi phục
   có chọn lọc, không ghi đè thay đổi mới của người dùng. Chưa thực hiện rollback trên dữ liệu thật.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node tests/dashboard_smoke.cjs
.\.venv\Scripts\python.exe -m database.check_migration outputs\smart_room.db
```

- Kết quả cuối: **57 tests đạt, 0 failure, 0 error, 0 skip**.
- Node DOM smoke đạt: đủ danh sách, nhãn vắng/có phép, số đợt/giây, lịch sử, tạo lớp.
- Đã kiểm tra cú pháp Python và JavaScript của ba trang web.
- CLI copy-only trên DB hiện có: migrate hai lần, giữ 1 student/5 embedding/0 attendance,
  foreign_key_check không có lỗi. Unit test cũng kiểm tra byte nguồn không đổi khi dùng tool bản sao.
- Không dùng pytest/httpx; ASGI chạy trực tiếp in-process. Thử cài httpx không thành công do
  không phân giải được PyPI; không cần gói đó để chạy bộ test cuối.
- Log chi tiết: `.fix-checks/unit-tests.log`. Con số 57 là bộ test mới của gói hiện tại,
  không phải khẳng định đã chạy đủ bộ 131 test vắng mặt.

## Checklist thử thật điện thoại và Camo

- [ ] Khởi động lại server/camera để nạp code cuối; kiểm tra dashboard và chọn đúng camera Camo.
- [ ] Tạo lớp A/B, cùng MSSV ở hai lớp, dùng cùng hồ sơ; mở từng buổi và kiểm tra QR/điểm danh riêng.
- [ ] Điện thoại dùng URL HTTPS truy cập được, cấp camera; thử đủ sáng/thiếu sáng/kính/người lạ.
- [ ] Đóng buổi: QR cũ bị từ chối; vắng/có phép có lý do, giờ trống; CSV có đủ danh sách.
- [ ] Thêm/gỡ thành viên rồi xem buổi cũ, xác nhận roster lịch sử không đổi.
- [ ] Restart giữa buổi, thử mốc đi muộn; check-in gửi lại không nhân đôi.
- [ ] Hai người đứng gần/giao cắt và cùng tranh hồ sơ: tên xung đột bị ẩn; không có sự kiện theo tên mơ hồ.
- [ ] Quay/cúi đầu liên tục: một episode; mất pose ngắn không cộng unknown; đóng camera chốt đợt.
- [ ] Mất mạng rồi nối lại: episode retry không tăng đúp; kiểm tra dashboard/CSV cùng số liệu.
- [ ] Xóa trên hồ sơ thử được phép: ảnh đại diện/thư mục mẫu được xử lý; lỗi khóa ảnh hiển thị và retry được.
- [ ] Thu thập phép thử theo evaluation/PROTOCOL.md, báo cả false accept/reject và mẫu số.

## Giới hạn còn cần thiết bị/dữ liệu

- Chưa chạy kiểm thử đầu-cuối với webcam/Camo, điện thoại, HTTPS hoặc lớp thật trong lượt này.
- Chưa đo accuracy, FAR/FRR/PAD, latency/FPS thực tế; không tuyên bố chống giả mạo hoàn chỉnh.
- Phân giải danh tính ưu tiên không gán nhầm nên có thể tăng unknown; cần dữ liệu giao cắt thật
  để hiệu chỉnh ngưỡng chất lượng, độ mới bằng chứng và khoảng ổn định.
- Hành vi chỉ mô tả hướng đầu; không thêm nhận định ngủ/nhắm mắt kéo dài khi chưa có cơ sở.
- Buổi legacy không có lịch sử roster không thể phục dựng người vắng đáng tin cậy.
- Schema nhánh khác có ràng buộc/cột không được hỗ trợ cần ánh xạ riêng trên bản sao.
- Chưa thêm lịch học định kỳ vì UI hiện tập trung vào lớp và mở/đóng từng buổi.
