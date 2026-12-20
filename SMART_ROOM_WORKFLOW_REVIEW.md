# SMART ROOM — Đề xuất luồng hoạt động để phản biện trước triển khai

**Đối tượng đánh giá:** Antigravity, Gemini, Neon 4, Carbon 4 hoặc người phản biện kỹ thuật.

**Trạng thái:** bản đề xuất để đánh giá và thống nhất; chưa phải đặc tả đã nghiệm thu.

**Mục đích:** chọn luồng khả thi cho đồ án Xử lý ảnh số, chỉ ra mâu thuẫn/rủi ro và chốt phạm vi trước khi xây dựng. Không sửa mã nguồn chỉ dựa trên tài liệu này.

## 1. Yêu cầu thực sự của chủ project

Chủ project muốn kết hợp hai thành phần:

1. **Điện thoại cá nhân:** sinh viên quét khuôn mặt để check-in, với giao diện khung mặt và hướng dẫn nhìn thẳng vào camera tương tự hình minh họa đã trao đổi.
2. **Thiết bị chung tại lớp:** camera kết nối máy xử lý; ngoài nhận diện và hiển thị tên, còn hỗ trợ quan sát sinh viên có dấu hiệu làm việc riêng hoặc thiếu tập trung trong giờ học.

Thiết bị chung ở đây là thiết bị quan sát lớp, không chỉ là máy check-in đặt ở cửa. Camera không chỉ đếm tổng số người.

Mong muốn “đánh giá tập trung” phải được người phản biện phân tích kỹ về khả năng đo lường. Không được mặc định hướng đầu phản ánh chính xác sự tập trung hoặc hiểu bài.

## 2. Bằng chứng hiện có và giới hạn tài liệu

- Project đặt tại `D:\tool\THIRD YEAR\XLAS\SmartClassrooom`.
- Có báo cáo trước đó: `SMART_ROOM_AUDIT_REPORT.md`. Báo cáo phản ánh phiên bản tại thời điểm audit, không mặc định đúng với toàn bộ thay đổi sau đó.
- Ảnh giao diện người dùng cung cấp có tên/mã sinh viên, danh sách điểm danh và nhãn trạng thái trên khung camera. Ảnh không chứng minh độ chính xác, chống giả mạo hoặc tính đúng của nghiệp vụ.
- Khi tạo tài liệu này, thư mục hiện có thêm `smart_room.py`, `config.py`, `vision/`, `database/`, `outputs/` và các model YuNet/SFace so với danh mục lần audit trước. Đây chỉ là ghi nhận tên file/thư mục; chưa đọc lại hay kiểm thử để xác nhận chức năng.
- Không lấy kết luận “chưa có database/nhận diện” của audit cũ làm kết luận về phiên bản mới nếu chưa kiểm tra mã hiện tại.
- Những luồng bên dưới là **đề xuất**, không phải khẳng định đã triển khai.

## 3. Nguyên tắc thiết kế đề xuất

1. Backend/database là nguồn dữ liệu chính thức cho buổi học và điểm danh.
2. Tách biệt: **đã check-in**, **đang được camera quan sát**, **hành vi quan sát được**.
3. Track ID tạm thời không phải mã sinh viên.
4. Điện thoại check-in thành công không tự tạo liên kết giữa tài khoản và một người cụ thể trên camera lớp.
5. Nhận diện không chắc chắn phải được phép trả về unknown; không ép gán tên.
6. Không thấy sinh viên trên camera không đồng nghĩa sinh viên vắng mặt.
7. Nhãn hành vi phải mô tả bằng chứng quan sát được; kết luận vi phạm cần giảng viên xem xét.
8. Không tự trừ điểm hoặc xử phạt chỉ từ hướng đầu hay cảnh báo của mô hình.
9. Mọi ngưỡng/độ trễ đề xuất phải được kiểm định trên điều kiện demo thực tế.

## 4. Vai trò và trách nhiệm

| Thành phần | Trách nhiệm | Không tự kết luận |
|---|---|---|
| Sinh viên | Đăng nhập, đăng ký mặt, check-in đúng buổi | Không tự chọn trạng thái đã xác minh |
| Điện thoại | Thu hình, hướng dẫn chất lượng, gửi yêu cầu | Không tự ghi thành công trước phản hồi backend |
| Backend | Kiểm tra tài khoản/lớp/buổi, xác minh, chống ghi trùng, lưu dữ liệu | Không tin cờ “nhận diện thành công” do client gửi |
| Camera và máy xử lý lớp | Phát hiện, nhận dạng, tracking, phân tích hành vi, gửi quan sát | Không mặc định unknown là vắng hoặc mất tập trung |
| Giảng viên | Mở/đóng buổi, duyệt đăng ký và ngoại lệ, xem cảnh báo | Không cần chấp nhận mọi suy luận AI |

## 5. Luồng hoạt động đầu cuối đề xuất

### 5.1 Đăng ký ban đầu

1. Giảng viên tạo/nhập danh sách sinh viên và quan hệ sinh viên–lớp.
2. Sinh viên đăng nhập bằng tài khoản được cấp.
3. Hệ thống thông báo dữ liệu khuôn mặt được dùng cho mục đích gì và lưu giữ thế nào.
4. Thu ảnh/chuỗi hình đạt yêu cầu về số mặt, kích thước, độ nét, ánh sáng và góc mặt.
5. Giảng viên xác nhận hồ sơ thuộc đúng sinh viên trước khi kích hoạt.
6. Thay đổi hồ sơ khuôn mặt cần được kiểm soát và lưu lịch sử.

**Điểm cần đánh giá:** cách xác minh danh tính ban đầu; số mẫu cần thiết; ảnh điện thoại khác camera lớp; một hồ sơ có cần mẫu từ cả hai nguồn không; cơ chế thay thế cho người không sử dụng nhận diện khuôn mặt.

### 5.2 Giảng viên mở buổi học

1. Chọn lớp, phòng và thời gian; tạo `session_id`.
2. Mở cửa sổ check-in và hiển thị QR gắn với buổi học, có thời hạn.
3. Khởi động camera; hiển thị trạng thái kết nối và vùng quan sát.
4. Chọn ngữ cảnh hoạt động: nghe giảng, làm bài, thảo luận hoặc thực hành.

QR hỗ trợ tham gia đúng buổi; QR có thể bị chuyển tiếp nên không tự chứng minh vị trí trong lớp.

### 5.3 Check-in bằng điện thoại

1. Sinh viên đăng nhập và quét QR.
2. Backend kiểm tra thành viên lớp, buổi đang mở và điều kiện check-in.
3. Mở camera trước; hướng dẫn đưa đúng một khuôn mặt vào khung.
4. Kiểm tra chất lượng, thu chuỗi hình ngắn và thực hiện cơ chế kiểm tra giả mạo trong phạm vi được chọn.
5. Backend xác minh **1:1** với hồ sơ tài khoản, trả thành công/thất bại/cần thử lại.
6. Lưu điểm danh duy nhất theo `(session_id, student_id)`; chỉ báo thành công sau khi đã ghi nhận.
7. Cập nhật dashboard giảng viên.

**Ngoại lệ:** mất mạng, hết thời gian khi đang thu hình, gửi lại, nhiều mặt, sai người, không có hồ sơ, camera bị từ chối quyền, thiết bị không tương thích và sinh viên không có điện thoại. Có đường xác nhận thủ công hoặc thiết bị dự phòng, ghi rõ người duyệt và lý do.

### 5.4 Camera nhận diện và hiển thị tên

1. Phát hiện người/khuôn mặt trong vùng lớp đã cấu hình.
2. Kiểm tra chất lượng; nhận dạng với hồ sơ thuộc lớp, cho phép unknown.
3. Xác nhận tên qua nhiều quan sát nhất quán trước khi gắn vào track.
4. Tracker giữ liên kết tạm thời; định kỳ xác minh lại và xử lý xung đột.
5. Khi che khuất/giao cắt/đứt track, giảm độ tin cậy hoặc bỏ tên và xác minh lại.
6. Camera có thể nhận diện sinh viên thuộc lớp nhưng chưa check-in để báo “đã quan sát, chưa check-in”. Không giới hạn gallery chỉ ở người đã check-in nếu muốn chức năng này.

**Không tự động điểm danh chính thức từ camera trong bản đề xuất đầu tiên.** Nếu muốn camera là nguồn điểm danh thứ hai, cần quy tắc riêng về quyền ưu tiên, điều kiện xác nhận và chống trùng.

### 5.5 Phân tích hành vi theo thời gian

Các trạng thái quan sát đề xuất:

| Trạng thái | Ý nghĩa | Giới hạn |
|---|---|---|
| Hướng về khu vực bảng | Hướng đầu phù hợp vùng tham chiếu | Không chứng minh đang hiểu hoặc chú ý |
| Quay sang bên kéo dài | Hướng đầu lệch trong khoảng đo | Có thể phù hợp giờ thảo luận |
| Cúi đầu kéo dài | Góc đầu thay đổi theo tiêu chí đã kiểm định | Có thể đang đọc/ghi chép |
| Có dấu hiệu sử dụng điện thoại | Phát hiện vật thể và liên hệ với đúng người | Điện thoại trên bàn chưa chứng minh đang sử dụng |
| Nghi gục/ngủ | Chỉ bổ sung nếu có tiêu chí và dữ liệu phù hợp | Không suy từ một frame cúi đầu |
| Không đủ dữ liệu | Mặt nhỏ/mờ/che khuất, mất track hoặc chưa rõ danh tính | Không gán thành trạng thái xấu |

Quy trình: quan sát → phân loại hành vi → tích lũy thời gian hợp lệ → áp dụng ngữ cảnh lớp → tạo sự kiện cần xem xét. Tách trạng thái hiện tại khỏi cảnh báo kéo dài; tránh cảnh báo liên tục cùng một sự kiện.

Chỉ gắn sự kiện vào tên sinh viên khi liên kết danh tính đủ tin cậy. Nếu không, hiển thị sự kiện chưa xác định danh tính hoặc không ghi theo người.

### 5.6 Đối chiếu và kết thúc buổi

- Dashboard hiển thị số đã check-in, số người đang quan sát, số unknown và tình trạng camera.
- Chênh lệch sĩ số kéo dài tạo thông báo kiểm tra; phải xét giảng viên, khách và vùng bị che khuất.
- Không suy ra sinh viên cụ thể đã rời lớp chỉ từ tổng số người giảm.
- Giảng viên xem ngoại lệ, xác nhận điều chỉnh có lý do, đóng buổi và xuất kết quả.
- Giữ lịch sử thay đổi; không ghi đè âm thầm kết quả cũ.

## 6. Kiến trúc logic để đánh giá

```mermaid
flowchart LR
    P[Web điện thoại: đăng ký và check-in] --> B[Backend chung]
    C[Camera lớp và tiến trình Python] --> B
    T[Dashboard giảng viên] --> B
    B --> D[(Database chung)]
    B --> V[Xác minh mặt check-in]
    C --> O[Nhận dạng và hành vi tại lớp]
    O --> C
```

Đề xuất ban đầu là web dùng được trên điện thoại/laptop để giảm công xây app riêng. Chưa chốt framework, giao thức hay nơi chạy model. Người phản biện cần xem mã hiện tại để đề xuất tích hợp nhỏ nhất, tránh viết lại toàn bộ.

Cần đánh giá cách cấp quyền camera và cấu hình HTTPS trên điện thoại, kết nối mạng thực tế, thời gian chờ, giới hạn đồng thời, cập nhật dashboard và vận hành offline. Không mặc định mở được địa chỉ LAN là camera trình duyệt sẽ hoạt động trên mọi máy.

## 7. Dữ liệu và bất biến nghiệp vụ

Các nhóm dữ liệu logic cần cân nhắc, không phải schema đã chốt:

- Sinh viên, tài khoản, lớp và danh sách thành viên.
- Hồ sơ khuôn mặt đã duyệt, phiên bản model và mẫu đặc trưng.
- Buổi học, phòng, cửa sổ check-in và trạng thái mở/đóng.
- Bản ghi điểm danh, thời điểm server, nguồn và lịch sử điều chỉnh.
- Lượt xác minh thành công/thất bại với dữ liệu tối thiểu cần thiết.
- Quan sát camera: nguồn, thời điểm thu nhận, độ tin cậy, track ID tạm, danh tính nếu đủ điều kiện.
- Sự kiện hành vi: loại, khoảng thời gian, độ tin cậy, ngữ cảnh và trạng thái giảng viên xem xét.

**Bất biến cần giữ:**

1. Không có hai bản ghi điểm danh chính thức cho cùng sinh viên/buổi.
2. Gửi lại yêu cầu không làm ghi trùng hoặc đổi thời điểm check-in đầu tiên ngoài ý muốn.
3. Quan sát camera không tự xóa hoặc đổi trạng thái điểm danh.
4. Mất nhận diện không được kế thừa tên của track khác.
5. Dữ liệu đến chậm không thay thế trạng thái mới hơn mà không kiểm tra thời điểm nguồn.
6. Client không được chọn danh tính người khác để ghi điểm danh bằng cờ thành công tự khai.
7. Trạng thái không đủ dữ liệu không được cộng như hành vi thiếu tập trung.

## 8. Phạm vi MVP đề xuất và phần mở rộng

| MVP cần đánh giá tính khả thi | Phần mở rộng sau khi lõi đạt |
|---|---|
| Danh sách lớp, tài khoản, đăng ký mặt có duyệt | App Android/iOS riêng |
| Mở/đóng buổi, QR và xác minh mặt 1:1 | Nhiều phòng và nhiều camera |
| Chống ghi trùng, thử lại an toàn và ngoại lệ thủ công | Liên kết danh tính xuyên camera |
| Camera nhận dạng tên với unknown và tracking an toàn | Phát hiện sử dụng điện thoại có đánh giá riêng |
| Hướng đầu và khoảng thời gian quan sát | Phát hiện nghi ngủ/gục có dữ liệu kiểm định |
| Dashboard tách điểm danh/quan sát/hành vi | Thống kê dài hạn sau khi giải quyết riêng tư |
| Đánh giá chất lượng, giả mạo và hiệu năng trong phạm vi cam kết | Tự động hóa nâng cao khi có bằng chứng đủ mạnh |

Không cam kết khả năng chống gian lận chỉ vì có QR hoặc động tác chớp mắt/quay đầu. Phạm vi kiểm tra giả mạo phải được mô tả và kiểm thử cụ thể; nếu chưa đạt phải công bố giới hạn, không báo đã an toàn.

## 9. Các rủi ro bắt buộc phản biện

1. Chênh lệch chất lượng khuôn mặt giữa điện thoại cận cảnh và camera toàn lớp; số pixel mặt thực tế ở hàng cuối.
2. Camera chỉ nhìn đầu có đủ điều kiện phát hiện điện thoại/tay và ghép đúng người không?
3. Gán nhầm tên khi giao cắt/che khuất; cảnh báo hành vi có thể gây ảnh hưởng cho người bị gán nhầm.
4. Đăng ký hồ sơ sai người; thay mặt; ảnh in/video/màn hình; check-in từ ngoài lớp.
5. “Hướng bảng” phụ thuộc vị trí camera/bảng; “cúi đầu” phụ thuộc hoạt động học.
6. Mất mạng, sai đồng hồ, nhiều request đồng thời và khởi động lại tiến trình.
7. Mô hình hiện tại có đủ tài nguyên cho nhận diện, pose, vật thể và UI đồng thời không?
8. Thu thập/lưu ảnh, embedding, video và sự kiện hành vi: mục đích, quyền xem, thời hạn xóa, phương án không dùng sinh trắc học.
9. Đánh giá sai lệch giữa người/điều kiện; cơ chế thử lại và xác nhận thủ công.
10. Giới hạn deadline, thiết bị demo, số người và công sức phát triển chưa được cung cấp; không tự bịa số liệu này.

## 10. Tiêu chí kiểm thử và nghiệm thu cần đề xuất

Không gán sẵn các con số accuracy/FPS/threshold khi chưa đo. Người đánh giá phải đề xuất cách chọn mục tiêu và phân biệt mục tiêu với kết quả hiện có.

| Nhóm | Ca thử tối thiểu | Bằng chứng cần có |
|---|---|---|
| Đăng ký | Đúng người, đổi hồ sơ, ảnh chất lượng kém | Quy trình duyệt và truy vết |
| Check-in | Đúng/sai người, người lạ, hết giờ, retry, đồng thời | Tỷ lệ chấp nhận/từ chối sai; không ghi trùng |
| Giả mạo/vị trí | Ảnh in, màn hình, video và QR chuyển tiếp | Phạm vi phát hiện và trường hợp còn vượt qua |
| Nhận dạng camera | Nhiều khoảng cách, góc mặt, che khuất, unknown | Nhầm tên, tỷ lệ unknown và độ bao phủ quan sát |
| Tracking | Giao cắt, mất track, ra/vào lại | Số lần đổi/gán nhầm ID và thời gian xác nhận lại |
| Hành vi | Nghe giảng, ghi chép, thảo luận, điện thoại | Nhãn tham chiếu, confusion matrix, cảnh báo sai theo giờ |
| Hiệu năng | Check-in đồng thời và camera chạy lâu | p50/p95 độ trễ, FPS xử lý, tuổi frame, RAM và phần cứng |
| UI/lỗi | Từ chối camera, mất mạng, backend restart | Không báo thành công giả; phục hồi có kiểm soát |
| Dữ liệu | Xóa hồ sơ, quyền xem, sửa điểm danh | Xóa đúng phạm vi, phân quyền và lịch sử thay đổi |

Chia dữ liệu validation/test hợp lý, tránh các frame gần nhau cùng video xuất hiện ở cả hai tập làm kết quả lạc quan. Đánh giá riêng từng khâu và toàn trình; không dùng confidence làm accuracy.

## 11. Yêu cầu dành cho từng AI/người đánh giá

Hãy phản biện tài liệu này với vai trò kỹ sư hệ thống, chuyên gia Computer Vision và giảng viên Xử lý ảnh số. **Không chỉ đồng ý hoặc viết lại đề xuất.**

Nếu có quyền đọc repository, hãy đọc mã hiện tại trước khi kết luận module nào tồn tại hoặc cần xây mới. Nếu không có mã, ghi rõ nhận xét chỉ dựa trên đặc tả và liệt kê bằng chứng còn thiếu. Không sửa code, database hoặc cấu hình ở vòng đánh giá này.

### Đầu ra yêu cầu

1. **Kết luận:** đồng ý, đồng ý có điều kiện hoặc chưa nên triển khai; giải thích điểm quyết định.
2. **Bảng phân loại:** yêu cầu đã rõ, giả định đang dùng, quyết định chưa chốt, khả năng chưa được chứng minh.
3. **Bảng vấn đề:** mã, mức P0–P3, bước luồng liên quan, tình huống gây lỗi, ảnh hưởng, phương án sửa và ca kiểm thử.
4. **Luồng sửa đề xuất:** đăng ký → mở buổi → check-in → nhận dạng camera → hành vi → đối chiếu → đóng buổi; ghi rõ khác biệt so với bản này.
5. **Máy trạng thái:** điểm danh, liên kết track–danh tính và sự kiện hành vi; quy tắc chuyển, timeout, retry, unknown và conflict.
6. **Phương án kiến trúc tối thiểu:** tận dụng module hiện có, nguồn dữ liệu chính thức, phân chia xử lý điện thoại/backend/camera; chưa cần viết code.
7. **Phạm vi MVP:** bắt buộc, nên hoãn và không nên cam kết; giải thích theo giá trị đồ án và khả năng kiểm định.
8. **Kế hoạch đánh giá:** dataset, ground truth, metrics, chống giả mạo, hiệu năng và tiêu chí demo; không bịa kết quả.
9. **Quyền riêng tư và sai kết luận:** cách giảm lưu dữ liệu, quyền truy cập, cơ chế người dùng phản hồi và giảng viên xác nhận.
10. **Câu hỏi cho chủ project:** tối đa 5 câu thật sự ảnh hưởng quyết định, ưu tiên thiết bị/góc camera, số sinh viên, mạng, deadline và mức chống gian lận mong muốn.

Mỗi nhận xét nên gắn mã mục hoặc file/hàm/dòng nếu đã đọc mã. Phân biệt rõ lỗi đã tái hiện, lỗi xác nhận tĩnh, rủi ro và đề xuất.

## 12. Các quyết định cần thống nhất sau vòng đánh giá

- [ ] Chốt điện thoại cá nhân là nguồn check-in chính và phương án dự phòng.
- [ ] Chốt camera lớp có được tự ghi điểm danh hay chỉ quan sát/đối chiếu.
- [ ] Chốt cách đăng ký và duyệt danh tính lần đầu.
- [ ] Chốt cách nhận dạng, unknown, xác nhận lại và xử lý nhầm tên.
- [ ] Chốt nhãn hành vi đo được; loại bỏ cam kết suy đoán trạng thái tinh thần.
- [ ] Chốt vai trò ngữ cảnh nghe giảng/thảo luận/làm bài.
- [ ] Chốt phạm vi chống giả mạo và giới hạn xác minh vị trí.
- [ ] Chốt vị trí camera, vùng quan sát và yêu cầu chất lượng ở hàng cuối.
- [ ] Chốt dữ liệu lưu, quyền xem, thời hạn xóa và phương án thủ công.
- [ ] Chốt tiêu chí nghiệm thu và thứ tự xây dựng dựa trên mã hiện tại.

**Kết quả mong muốn của vòng phản biện:** một luồng thống nhất đủ rõ để triển khai và kiểm thử, không phải thêm danh sách tính năng vượt khả năng chứng minh của đồ án.
