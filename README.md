# Pickleball VAR — Court & Bounce
Bản clone tập trung vào **nhận diện sân từ video và điểm bóng chạm mặt sân**. Không phát hiện vợt, suy luận người đánh hoặc tính điểm cú đánh/trận đấu. Nhận diện người được giữ để hỗ trợ lọc che khuất và điểm nảy giả.

## Chạy MVP từ video
```bash
python -m pip install -r requirements.txt
python -m pickvar.video_bounce --video input.mp4 --court-only
python -m pickvar.video_bounce --video input.mp4 --model models/ball_best.pt
```
Xem [hướng dẫn MVP](docs/VIDEO_BOUNCE_MVP.md). Cần model bóng đã huấn luyện để nhận diện bóng; nếu chưa có, dùng dữ liệu bóng có sẵn để huấn luyện. Không phải mọi góc quay đều đủ bằng chứng nhận diện sân hoặc điểm chạm.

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
Chọn video, kiểm tra hình sân, quỹ đạo bóng và các điểm nảy. IN/OUT là đánh giá vị trí so với biên sân, không phải điểm trận. Các tình huống thiếu bằng chứng cần xem lại.

## Huấn luyện bóng
```bash
python scripts/01_extract_frames.py --cam all --stride 6
python scripts/02_prelabel.py --cam all
python scripts/03_label_ball.py --cam top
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
