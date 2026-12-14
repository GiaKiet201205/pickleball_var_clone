# Pickleball VAR — Court & Bounce (Side only)
Bản clone tập trung vào **nhận diện sân từ video và điểm bóng chạm mặt sân**. Không phát hiện vợt, suy luận người đánh hoặc tính điểm cú đánh/trận đấu. Nhận diện người được giữ để hỗ trợ lọc che khuất và điểm nảy giả.

## Chạy MVP từ video
```bash
python -m pip install -r requirements.txt
python -m pickvar.video_bounce --video input.mp4 --court-only
python -m pickvar.video_bounce --video input.mp4 --model models/ball_best.pt
```
Xem [hướng dẫn MVP và gắn nhãn/chấm bounce](docs/VIDEO_BOUNCE_MVP.md). Cần model bóng đã huấn luyện để nhận diện bóng; nếu chưa có, dùng dữ liệu bóng có sẵn để huấn luyện. Không phải mọi góc quay đều đủ bằng chứng nhận diện sân hoặc điểm chạm.

## Giao diện web
```bash
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --reload
```
Ở terminal thứ hai:
```bash
cd frontend
npm install
npm run dev
```
Chọn video, kiểm tra hình sân, quỹ đạo bóng và các điểm nảy. IN/OUT là đánh giá vị trí so với biên sân, không phải điểm trận. Điểm chạm trong phạm vi polygon sân nhận diện hoặc chạm biên tính IN; ngoài sân tính OUT. Không hiển thị trạng thái “CẦN XEM LẠI”. Viền sân luôn xanh liền, kể cả lúc giữ sân.

## Huấn luyện bóng
```bash
python scripts/01_extract_frames.py --cam side --stride 6
python scripts/02_prelabel.py --cam side
python scripts/03_label_ball.py --cam side
python scripts/04_prepare_dataset.py
python scripts/05_train.py
```
Dữ liệu bóng, mô hình sân, hiệu chuẩn, tracking, xác minh mặt sân và công cụ phát lại được giữ nguyên. Lịch sử Git chứa các phiên bản trước nếu cần phục hồi.

## Kiểm thử
```bash
python -m pytest tests/test_video_bounce.py tests/test_core.py tests/test_near_court.py
cd frontend && npm test
```

## Chẩn đoán bóng và dữ liệu mới (video offline)
Web phân tích toàn bộ video trước khi phát lại. Vòng xanh là detection đo được, vòng vàng nét đứt là vị trí ước tính, không dùng làm bằng chứng chạm đất. Viền xanh nhạt là hình sân nhận diện. Mặc định không fallback COCO, không tự đổi sang model Side, không dùng heuristic màu. Có thể chỉnh `configs/project.yaml`.

```bash
python scripts/24_diagnose_ball.py --video test.mp4 --max-frames 600 --output outputs/diag_test
python scripts/24_diagnose_ball.py --video test.mp4 --tiles --compare-filters --output outputs/diag_test_tiles
```
Xem `diagnostics.json` bằng `--report ... --view tracking` (MP4 chỉ khi bật `--save-video`): số frame có candidate không phải accuracy, cần kiểm tra hình thực tế. So sánh full/tile, filtered và final measured. Dùng `--with-pose` để so với web, `--max-frames 0` cho cả video.

Bản sửa giữ sân khi vạch bị che, phân loại điểm chạm IN/OUT theo phạm vi sân và kết quả fine-tune đã đo được ghi ở [docs/indoor_recovery.md](docs/indoor_recovery.md). Model fine-tune được lưu riêng; model cũ vẫn là mặc định vì ứng viên ngoài mục tiêu của bản mới tăng.

Thêm 300–500 ảnh đã duyệt mỗi video mới, gồm cả frame âm tính. Ví dụ:
```bash
python scripts/01_extract_frames.py --cam side --video test.mp4 --max-frames 500 --no-skip-static
python scripts/03_label_ball.py --cam side
python scripts/04_prepare_dataset.py --name ball_all_video --val-video test
python scripts/05_train.py --data data/dataset/ball_all_video/dataset.yaml --model models/ball_best.pt --epochs 40 --batch 4 --output-model models/ball_candidate.pt
```
Không ghi đè weights cũ. Giữ video validation riêng, không chọn model theo video test cuối cùng; các clip cùng trận không được nằm ở hai tập.

## Phạm vi camera
Web, phân tích video, luồng live và dataset mới chỉ dùng Side. `auto` cũ được ánh xạ về Side; không tự chuyển sang Top. Dữ liệu/weights và các hàm hình học Top cũ được giữ để phục hồi và đọc kết quả trước đây, không dùng trong luồng Side mặc định. Dataset hiện hữu không tự bị xóa hoặc tạo lại; chạy `python scripts/04_prepare_dataset.py --name ball_all_video --val-video validation --overwrite` nếu muốn tái tạo tập chỉ gồm Side. Mô hình cũ đã huấn luyện với Top vẫn giữ nguyên.

### Kiểm tra khả năng bám bóng hai nửa sân

Khi phân tích video tải lên bằng camera Side, `side_court_scope: full` cho phép xét cả hai nửa sân. Với tracker legacy, `ball_court_search: true` bổ sung một lượt YOLO trên vùng sân xa hoặc vùng quanh vị trí đo gần nhất khi mất dấu. Có thể tắt riêng tùy chọn này để so tốc độ và số lần bắt lại bóng trên cùng video. Theo dõi `court_search_candidates` và `patch_start_candidates` trong thống kê. Các số đếm này là ứng viên, không phải số bóng nảy đúng.

Bộ lọc phụ `pickvar/ball_patch.json` chỉ hỗ trợ khởi tạo quỹ đạo có chuyển động và ít nhất một điểm đủ độ tin cậy. Vẫn cần model bóng và pose cục bộ. Để huấn luyện lại bộ lọc, cài scikit-learn và chạy `python -m scripts.train_ball_patch`. Trên dữ liệu Side trong ball_all_video, AUC đạt 0,964 với 168 tâm bóng và 1.340 điểm sáng lấy mẫu làm đối chứng ở tập val. Cần video gốc cùng nhãn chạm sân/cú đánh để đánh giá độ chính xác IN/OUT và tỷ lệ bỏ sót theo nửa sân.

Với `ball_court_search` đang bật, `ball_highlight_search` bổ sung tối đa một vùng quét nhỏ cho bóng vàng xanh chuyển động. Điểm màu chỉ hướng dẫn vị trí quét. YOLO phải xác nhận điểm gần đó và các ngưỡng khởi tạo quỹ đạo vẫn áp dụng. Bộ đếm `highlight_model_frames` ghi số khung có thêm kết quả YOLO từ vùng này. Khung bao của lượt quét cục bộ được giữ trong bộ nhớ để kiểm tra lại điểm tiếp xúc.

Khi bóng đi nhanh giữa hai khung liên tiếp, bộ ước lượng so sánh vị trí đo với đường cong tại đúng khung đo. Nếu tâm bóng lúc chạm lệch hơn 10 px ở độ rộng 1280 px, đường cong phải khớp trong 2,5 px và có khung bao hợp lệ ở hai phía của thời điểm chạm. Chạy `python -m pytest tests/test_side_search.py -q` để kiểm tra các trường hợp này.
