# Benchmark laptop CPU/RAM

## Máy và đo lường

- Windows 11; Intel Core i7-13620H, 16 logical CPUs; Intel UHD; RAM hệ thống 15,74 GiB; PyTorch 2.16.0 CPU, CUDA không có.
- Open Images official test 100 ảnh, detector dual-class, imgsz 640, conf 0,05, original preprocessing. Warm-up 10 ảnh, sau đó đo 100 ảnh; latency chỉ là detector pipeline, không gồm webcam capture, face recognition, GUI hay HTTP dashboard.
- PyTorch baseline: mean 37,63 ms, median 35,83 ms, p95 48,57 ms; tương đương 26,58 ảnh/s từ mean. Process CPU peak sample 379% của một logical core (~23,7% toàn 16 logical CPUs); RSS sau load 452 MB, peak 676 MB.
- OpenVINO FP32 baseline: mean 20,37 ms, median 19,20 ms, p95 24,28 ms; tương đương 49,09 ảnh/s từ mean. Process CPU sample 256% của một logical core (~16,0% toàn máy); RSS sau load 436 MB, peak 955 MB.

Warm-up/steady-state OpenVINO nhanh hơn trong phép đo này nhưng dùng thêm peak RAM. Run OpenVINO target validation trước đó, không warm-up, trung bình 135,6 ms/ảnh do bao gồm compile/startup; vì vậy không dùng số đó để kết luận steady-state chậm hơn. Đây là một lần đo 100 ảnh, không phải p95 của camera realtime.

OpenVINO IR được giữ local trong `.codex-build/exports/`. SMART ROOM có thể trỏ `SMART_ROOM_HEAD_MODEL` tới thư mục export; default vẫn PyTorch `.pt`. Chưa kiểm tra GUI/Camo hay memory behavior suốt buổi học.
