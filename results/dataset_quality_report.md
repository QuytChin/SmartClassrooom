# Chất lượng dữ liệu Head + Person

Cập nhật 21/12/2026. Dữ liệu công khai được lưu local dưới `.codex-build/` (Git ignored); không commit ảnh, checkpoint hoặc CSV annotation lớn.

## Nguồn và phân chia

| Split | Ảnh | Boxes Head | Boxes Person | Ghi chú |
|---|---:|---:|---:|---|
| Train v3 | 1.570 | — | — | Gồm 1.079 ảnh train cũ và 491 ảnh CC BY 2.0 mới có 4–8 người; thêm 2.401 Head và 2.560 Person boxes. |
| General validation | 585 | 1.216 | 1.029 | Open Images validation, dùng để theo dõi training. |
| Target validation 4–5 người | 59 | 219 | 255 | 40 ảnh có 4 người, 19 ảnh có 5 người; 37 ảnh từ subset validation cũ và 22 ảnh tải bổ sung. |
| Independent test 4–5 người | 100 | 405 | 450 | 50 ảnh có 4 người và 50 ảnh có 5 người, Open Images official test split. |

Các ảnh test không trùng train hoặc validation theo ImageID. Target validation là một tập chọn lọc từ Open Images validation, không phải test độc lập. Group-of, depiction và annotation không hợp lệ bị loại theo quy tắc chuẩn bị dữ liệu; occluded/truncated instance vẫn được giữ. Người trong ảnh public không đại diện cho lớp học hoặc webcam mục tiêu.

## License, checksum và QC

- Ảnh đã lọc CC BY 2.0; bounding box annotations CC BY 4.0. Per-image attribution nằm trong manifest local của từng dataset.
- High-density train source checksums: annotations `dfc9637907a6b105f87e435bac91a5ee9b29af3ff8391168f86c1d63879786b6`, metadata `5758734fae55dddf7ed6e4505e25a19c45ea5f6cff7f524eae1721b841b98a79`.
- Test annotation checksum `fe22e579b9453875601576859d14ef3304058165de139c66b725e599202bd7b1`, metadata `de55c6b8cbda32a79f4a20f28572d54e9c49d527a4006725675764074a51a36d`.
- Lỗi làm tròn YOLO cũ tạo 56 box biên vượt phạm vi rất nhỏ trong test labels. Labels đã được chuẩn hóa lại bằng cùng sanitizer; QC sau sửa: 855 test rows hợp lệ, 0 malformed rows, 0 boundary violations.
- Train/val/target/test đều decode được khi QC. Không có ảnh lỗi đọc; split test tách khỏi train và validation.

## Hạn chế

Nhãn Head/Person lấy từ Open Images có thể không khớp với định nghĩa vận hành “một đầu nhìn thấy” và “một người đang ngồi trong lớp”. Nhãn crowd/group bị loại nên các cảnh tập trung đông, che khuất nặng còn ít. Bộ 4–5 người nhỏ, cân bằng theo số Person và ảnh tĩnh; kết quả không thể khái quát sang lớp 50 người hoặc video realtime.

## Kích thước box và lệch phân phối

Tính trên box YOLO chuẩn hóa (`box_area = width × height`, chia cho diện tích ảnh):

| Split | Class | Boxes | Median box area | Boxes dưới 1% ảnh |
|---|---|---:|---:|---:|
| Train v3 | Head | 4.745 | 1,03% | 49,0% |
| Target validation | Head | 219 | 0,58% | 65,8% |
| Independent test | Head | 405 | 0,49% | 69,1% |
| Train v3 | Person | 4.982 | 7,43% | 13,6% |
| Target validation | Person | 255 | 3,23% | 23,9% |
| Independent test | Person | 450 | 3,00% | 25,3% |

Holdout có tỷ lệ box nhỏ cao hơn train, đặc biệt ở class Head. Đây là một lệch phân phối đo được và có thể góp phần vào Recall thấp, nhưng số liệu hiện tại không chứng minh quan hệ nhân quả. Cấu hình inference 1280 px chưa khắc phục được chênh lệch trên holdout. Cần đánh giá fine-tune/crop augmentation trên validation, sau đó giữ nguyên test để so sánh.
