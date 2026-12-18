# Pickleball VAR — Court & Bounce (Side only)
Bản clone tập trung vào **nhận diện sân từ video và điểm bóng chạm mặt sân**. Không phát hiện vợt, suy luận người đánh hoặc tính điểm cú đánh/trận đấu. Nhận diện người được giữ để hỗ trợ lọc che khuất và điểm nảy giả.

## Tích hợp AICheckVAR

Xem [cách chạy, kiểm tra model và cấu hình dự phòng](docs/AICHECKVAR.md). Bản web có sẵn model ONNX cho sân, bóng và người. File .pt mặc định trên máy vẫn được ưu tiên.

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

Luồng trực tiếp tách xử lý bóng và cảnh thành hai worker: bóng trả kết quả ngay sau detector/tracker; sân, pose và điểm chạm chạy từ frame mới nhất ở tối đa 10 Hz. Snapshot/heatmap gửi tối đa 1 Hz, bảng bên phải cập nhật tối đa 5 Hz. Overlay bám pixel của frame đang phát và ghép patch theo timestamp/epoch. Sân đã khóa được kiểm tra lại độ khít vạch mỗi khoảng 0,75 giây, chỉ cập nhật khi có cải thiện và chuyển góc mượt trong 250 ms. Xem [chi tiết và giới hạn kiểm chứng](docs/live_alignment.md).

### Sequential VAR: phát song song, sân xa và xác minh tiếp xúc

- Khi tải video, AI xử lý tuần tự toàn bộ ở nền. Giao diện tự phát ngay khi đã nhận đủ 10 giây video đã phân tích (không đợi hết trận). Nếu phát bắt kịp phần đã ổn định, video tạm dừng và tự phát tiếp khi có thêm 5 giây; đoạn cuối ngắn hơn có thể phát khi hoàn tất. Thanh tua chỉ cho xem đến mốc đã xử lý trong lúc AI chạy.
- Tạm dừng phát không dừng phân tích. Nếu AI chậm hơn FPS nguồn, có thể chọn 0,75×, 0,5× hoặc 0,25× để giảm đệm; tốc độ 1× có thể cần chờ thêm tùy GPU. Không bỏ frame AI để đạt tốc độ phát, không thay đổi quy trình xác minh tiếp xúc hay lượt phân tích cuối.

- Khi mất track, ưu tiên ROI nửa sân xa từ polygon sân (có khoảng không phía trên, vùng ngoài biên), rồi xen kẽ vùng quét khác. Giữ quét toàn ảnh và tối đa hai lượt YOLO mỗi frame. `buffered_far_roi_imgsz: 1280` chỉ tăng chi tiết vùng cần thiết; model ONNX cố định 640 vẫn hưởng lợi từ crop nguồn.
- Điểm yếu ở sân xa chỉ được khởi tạo khi có ba quan sát chuyển động nhất quán; không biến nội suy thành detection. Sân gần giữ ngưỡng khởi tạo cũ.
- Trước khi công bố IN/OUT cho một ứng viên đã ổn định, kiểm tra pose đúng frame tiếp xúc, thêm hai frame lân cận khi gần người; không loại bóng chỉ vì gần chân hoặc nằm trong bbox. Không nhận diện vợt độc lập nếu thiếu model/weights.
- Sau V8.2, chỉ thu hồi điểm đã công bố khi có lý do chạm tay/vợt hoặc nằm ngoài vùng sàn khả dĩ rõ ràng khớp cảnh, vị trí và thời điểm. Không xóa chỉ vì lần phân tích cuối bỏ sót. Kết quả `landing_reconciliation.withdrawn` và `blocked_final` ghi chẩn đoán các lần thu hồi/chặn.
- Vòng tròn dùng tâm và bán kính đo trên frame gốc, đồng bộ PTS frame trình duyệt đang trình chiếu. Khi thiếu YOLO, chỉ nối vòng tròn qua tối đa 4 frame nếu pixel bóng thật khớp với hai đầu đã đo; không dùng các điểm hiển thị đó để xét chạm đất.
- Lọc vùng nền không thay đổi qua nhiều frame trên cả crop và toàn ảnh. Giới hạn sàn phía sau baseline được ước tính từ homography với giả định apron tối đa 3 m (không phải ranh giới tường được đo); điểm phía trên giới hạn này không được phán OUT. Tham khảo [kiểm tra và kế hoạch train](docs/sequential_var_validation.md).
- Xem `contact_observations.far_roi_frames`, `far_roi_candidates` và log `bounce_rejections` để so sánh trước/sau. Đây là số ứng viên/quan sát chứ không phải recall thật; cần đối chiếu với các điểm bóng và điểm chạm đã gắn nhãn.

Kiểm thử hồi quy không yêu cầu weights:

```bash
python -m pytest tests/test_sequential_far_contact.py tests/test_buffered_landings.py tests/test_poster_and_ring.py tests/test_low_paddle_guard.py
```

## Chia sẻ link cho người khác (Linux)

Từ thư mục repo, chạy:
```bash
bash share_app.sh
```
Script build giao diện, chạy backend riêng ở cổng 8765 và tạo HTTPS URL tạm bằng Cloudflare Quick Tunnel. Nếu chưa có `cloudflared`, script tải binary chính thức về `outputs/share/`. Copy URL `https://…trycloudflare.com` trong terminal gửi cho người khác; họ mở bằng trình duyệt, không cần cài repo hay weights. Video được xử lý trên máy đang chạy script. Giữ máy và terminal mở; Ctrl+C dừng chia sẻ, lần chạy sau có URL mới. Cần môi trường Python của dự án, Node.js/npm, curl và kết nối Internet. Log backend: `outputs/share/backend.log`. Có thể đổi cổng bằng `SHARE_PORT=8766 bash share_app.sh`.

## Huấn luyện bóng
Đã có luồng [fine-tune 4 video 1588 trên GPU Google Colab](docs/TRAIN_COLAB_1588.md), dùng [notebook train_colab.ipynb](notebooks/train_colab.ipynb). Gói chuẩn bị: `outputs/colab_1588/colab_1588_bundle.zip`. Bốn video cùng buổi quay đều ở train; cần duyệt nhãn mới trên Colab trước khi train, không tự lấy gợi ý model làm nhãn thật. Máy cá nhân không chạy training trong luồng này.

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
Chế độ offline phân tích toàn bộ video trước khi phát lại. Luồng trực tiếp phân tích các frame đang phát. Viền sân luôn xanh liền. Mặc định không fallback COCO, không tự đổi sang model Side. Bộ bám pixel cho hiển thị được khởi tạo bằng detection; nó không thay thế detector. Có thể chỉnh `configs/project.yaml`.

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
