# iPhone/Camo benchmark

**Trạng thái: NOT RUN.** Goal yêu cầu hoàn tất webcam laptop trước khi chuyển sang Camo; chưa có video Camo 4–5 người được gán ground truth trong dữ liệu hiện tại.

SMART ROOM hỗ trợ chọn camera kế tiếp bằng phím `C`; `CAMERA_CLASSROOM_GUIDE.md` có quy trình kết nối Camo. Chưa đo input resolution, detector FPS, processing FPS, CPU/RAM hoặc P/R/count accuracy qua Camo nên không tuyên bố pipeline iPhone đã benchmark.

Khi laptop webcam pilot đã có ground truth, đo lại cùng resolution/ánh sáng/cảnh, ghi rõ Camo camera index, dropped frames, latency và tách detector FPS với processing FPS. Không lưu hoặc commit video riêng tư nếu chưa được phép.
