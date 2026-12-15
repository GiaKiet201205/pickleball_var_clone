# AICheckVAR trong Pickleball VAR

Chạy từ thư mục gốc với môi trường Python của dự án. Đã thử trên Python 3.12 CPU.

```bash
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Giữ giao diện hiện có. Trong terminal thứ hai chạy `cd frontend && npm ci && npm run dev` nếu có package-lock.json, hoặc `cd frontend && npm install && npm run dev`.

## Kiểm tra model

```bash
curl -s http://127.0.0.1:8000/api/v1/health
curl -s -H 'Content-Type: image/jpeg' --data-binary @tests/fixtures/baseline_court_30.jpg http://127.0.0.1:8000/api/v1/vision/frame
```

- `selected` hiển thị tên file dùng cho phân tích. `cold` nghĩa là đã có file và chưa nạp, `ready` là đã nạp phiên ONNX. Nếu `failed`, xem log và khởi động lại sau khi sửa. API cũ `/api/health` giữ nguyên.
- API ảnh chỉ chẩn đoán ba model ONNX, tối đa 4 MiB, 8,5 triệu pixel, một yêu cầu tại một thời điểm. Tọa độ theo ảnh gốc, góc sân lần lượt xa trái, xa phải, gần phải, gần trái. Danh sách người có thể gồm khán giả. `near_wrist` chỉ cho biết bóng gần cổ tay. Không xác nhận vợt hay chạm sân từ ảnh tĩnh.
- Phân tích trận dùng `POST /api/analyze?buffered=true` với multipart trường `video`, sau đó `GET /api/analyze/{id}`. Camera trực tiếp dùng `/api/live`. Không cần chạy server thứ hai, không dùng dịch vụ VLM hay gửi video ra ngoài.

## Cấu hình

Các công tắc độc lập nằm trong `analyze.aicheckvar` của `configs/project.yaml`. Khởi động lại sau khi đổi.

| Tùy chọn | Tác dụng |
| --- | --- |
| fallback | Dùng ONNX CPU nếu thiếu file mặc định ball_candidate_v2.pt, yolo11s.pt hoặc yolo11s-pose.pt. Đường dẫn tùy chỉnh được giữ nguyên. |
| court | Khi mất vạch ở góc chính, đề xuất sân bằng 12 điểm, kiểm tra hình học và đối chiếu vạch biên, vạch bếp. |
| ball | Khi mất bóng trong video, dò vùng dự đoán của quỹ đạo đang theo dõi. Loại trường hợp nhiều ứng viên và điểm yếu gần chân. |
| still_objects | Loại vị trí lặp trong bán kính 6 px ở ít nhất 15 trong 60 lần dò toàn khung. Có thể bỏ sót bóng di chuyển rất chậm. |
| pose | Bổ sung người khi thiếu và đã có sân. Dùng chung tracker và bộ lọc người của dự án. |
| live_ball | Dò bổ sung khi WebSocket mất bóng, mặc định tắt để hạn chế độ trễ CPU. |

Để dùng lại đường chạy cũ, đặt cả sáu mục thành false và chuẩn bị đủ trọng số gốc. Khi bật fallback, model bóng ONNX nhận ảnh 640 × 640 và có thể hụt bóng nhỏ. Chưa có dữ liệu gắn nhãn để kết luận độ chính xác của từng góc quay.

## Nguồn và kiểm thử

Chuyển từ AICheckVAR-main.zip do chủ dự án cung cấp, thư mục models_weights. Giữ nguyên court_detection.onnx và yolov11n_ball.onnx, nén không mất dữ liệu yolov8n_pose.onnx bằng gzip. Nạp trực tiếp trong RAM. Các thuật toán tham khảo auto_court_detector.py, onnx_engine.py, ball_tracker.py, pose_detector.py và API health của minhtien525/AICheckVAR. Không có model vợt riêng. Không đưa thông tin đăng nhập, camera, webhook hoặc video mẫu vào repo.

```bash
python -m pip install pytest
python -m pytest -q tests/test_aicheckvar.py tests/test_primary_view.py tests/test_near_court.py tests/test_rules_and_ground.py tests/test_model_pool.py tests/test_buffered_landings.py
```
