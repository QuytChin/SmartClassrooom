# Đánh giá tracking và counting temporal

Cập nhật 21/12/2026.

## Kiểm tra kiến trúc

`demo_lop_hoc.py` và `smart_room.py` chạy một inference YOLO26n cho hai lớp, sau đó dùng tracker và temporal count filter riêng cho Head và Person. Count không cộng Head với Person. Bộ test kiểm tra cách ly tracker/count filter và khôi phục sau một occlusion ngắn; bộ test camera contract xác nhận count Head và Person được truyền riêng.

## Kết quả và giới hạn

- **Synthetic/unit behavior:** kiểm tra logic cách ly, grace-window recovery và count smoothing. Đây không phải IDF1/HOTA/MOTA hoặc kết quả tracking thực địa.
- **MOT17-09:** kết quả ở [mot17_09.md](mot17_09.md) chỉ là đối chứng pedestrian ngoài trời bằng YOLO11 COCO và EfficientDet Lite2; không kiểm tra tracker YOLO26n Head/Person trong lớp.
- **Public 4–5-person still images:** đánh giá detector/count trên từng ảnh, không có track IDs liên tiếp nên không đo ID switches, fragmentation, re-entry, occlusion recovery dài hay duplicate count qua thời gian.
- Chưa chạy ByteTrack/BoT-SORT vì chưa có video lớp độc lập có ground truth để chứng minh cải thiện. Không đổi tracker.

Kết luận: hai pipeline đếm độc lập được xác nhận ở mức code/unit test; độ chính xác tracking trên camera thật **NOT VERIFIED**.
