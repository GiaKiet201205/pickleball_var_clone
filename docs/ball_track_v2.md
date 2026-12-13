# Ball tracking v2: integration and measured limits

Đã đưa ba file được cung cấp vào `pickvar/`, `scripts/`, `tests/` và nối bộ xử lý
offline vào `analyze_camera`. Live preview vẫn dùng tracker trực tuyến để tìm ROI;
kết quả batch v2 dùng toàn bộ ứng viên detector của các frame được phân tích.

## Đo trên dữ liệu thật

Chạy lại trên cache `outputs/hard_train_refined/raw_candidates.json` của
`hard_train.mp4`, nhãn `data/bounce_labels_recovered.csv`, sai số cho phép ±2 frame:

| Phương án | TP | FP | FN | F1 |
| --- | ---: | ---: | ---: | ---: |
| Lõi legacy, cùng cache detector | 12 | 10 | 16 | 0.480 |
| Lõi v2 đã sửa, cùng cache detector | 14 | 9 | 14 | 0.549 |
| Pipeline đầy đủ đã lưu (`hard_train_quality_final`) | 22 | 4 | 6 | 0.815 |

Chỉ **809/3471 frame (23,3%) có ứng viên detector**. Đây là tỷ lệ có ứng viên,
không phải recall bóng thật: ứng viên có thể là bóng khác hoặc nhiễu, và video có
thể chứa thời gian nghỉ. Muốn đo recall detector phải có nhãn bóng từng frame
trong các rally, tách khỏi video huấn luyện.

Hai lõi dùng cùng detections, timestamp và ranh giới cảnh. Không đưa pose lấy mẫu
quanh ứng viên của pipeline tham chiếu vào hai lõi, vì như vậy sẽ thiên lệch phép
so sánh. Tham chiếu đầy đủ có thêm đo chuyển động trên ảnh và lọc tiếp xúc, nên
không thể coi chênh lệch của nó là đóng góp riêng của tracker. Cache chưa có
metadata xác thực nguồn video/weights; cần tái tạo cache khi thay model hoặc clip.

Đây vẫn chỉ là một clip đã từng dùng để phát triển. Không có tìm kiếm tham số
trên nhãn thật trong lần tích hợp này. **Giữ `legacy` mặc định** vì chưa có bằng
chứng v2 thay toàn bộ pipeline sẽ tốt hơn.

```bash
.venv/bin/python scripts/69_benchmark_ball_v2.py \
  --raw-candidates outputs/hard_train_refined/raw_candidates.json \
  --reference outputs/hard_train_quality_final/result.json \
  --labels data/bounce_labels_recovered.csv
```

Kết quả: `outputs/ball_v2_benchmark/report.json`, `result.json`. Script từ chối
cache thiếu frame hoặc nhãn không cùng video để tránh chấm clip ngắn như clip đầy đủ.
`result.json` là đầu ra lõi, chưa kiểm chứng tiếp xúc mặt sàn; không phải IN/OUT.
Video xem nhanh 300 frame đầu: `outputs/ball_v2_benchmark/preview.mp4`, vệt hồng
lấy từ đường hiển thị v2; đây là replay cache, chưa phải lượt inference mới.

## Bật thử trong pipeline

Trong bản cấu hình riêng, đổi `analyze.ball_tracking_backend` thành `v2`.
Các ngưỡng nằm trong `analyze.ball_track_v2`; không dùng ngưỡng tracker legacy
để khởi tạo Kalman v2. Có thể truyền file cấu hình riêng qua công cụ đang gọi
`load_config(path)` hoặc thay đổi dict trước khi gọi:

```python
from pickvar.config import load_config
from pickvar.pipeline import analyze_camera

cfg = load_config()
cfg['analyze']['ball_tracking_backend'] = 'v2'
result = analyze_camera(video, 'side', cfg, use_pose=True)
```

Hoặc chạy chẩn đoán có inference mới bằng `scripts/24_diagnose_ball.py` với
`--video VIDEO --ball-tracking-backend v2 --with-pose --tiles --output OUTPUT`.

Mỗi cảnh được chạy riêng; không nối bóng qua cut. Polygon chỉ dùng khi có sân
đầy đủ, không dùng polygon nửa sân để loại bóng ở phía xa. Timestamp nguồn được
giữ khi fit và khi xuất sự kiện. Đường hiển thị dùng Savitzky–Golay theo từng
đoạn, giữ đỉnh sự kiện và giới hạn tổng độ dài khoảng nội suy. `ball` giữ nguyên
tọa độ đo; `display_ball` có `display_only=true`, không dùng làm bằng chứng nảy.
Các bước kiểm tra sàn hiện có tiếp tục chạy sau v2. Khi bật Bounce V8.1, V8.1
vẫn quyết định danh sách bounce cuối; kết quả đó không còn là chỉ riêng lõi v2.

## Kiểm thử và bước huấn luyện

```bash
.venv/bin/python -m pytest tests/test_ball_track_v2.py -q
.venv/bin/python scripts/68_benchmark_synthetic.py --trials 30 --seed0 1000 --stride-pose 6
```

11 test v2 và nhóm hồi quy liên quan: **33 passed**. Chạy rộng (trừ
`test_web_api.py`, bị treo trong lượt chạy toàn bộ) có 18 lỗi. Nạp lại pipeline
và cấu hình nguyên gốc từ Git trong tiến trình riêng tái hiện đúng cùng 18 lỗi;
chi tiết ở `outputs/ball_v2_benchmark/verification.json`. Smoke test inference
thật trên 80 frame chạy thành công với CPU, không pose, imgsz 960, tắt tile/ROI
và nhận diện sân để kiểm tra tích hợp; không dùng smoke test làm số đo độ chính xác.

30 seed mô phỏng 1000–1029, pose stride 6: bounce F1 legacy **0.35**, v2 **0.72**;
v2 không polygon **0.71**. Recall HIT v2 **0.27**. Mô phỏng xác nhận một số hành
vi thuật toán, không thay thế nhãn video thật hay chứng minh tối ưu toàn cục.

Môi trường chạy lần này: `torch.cuda.is_available() == False`. Chưa huấn luyện
weights mới. Không có GPU nên ưu tiên xác minh thuật toán và tái dùng cache;
không ghi đè `ball_candidate_v2.pt` bằng model chưa đánh giá.

Để huấn luyện tiếp cần thêm nhãn **bbox bóng thật**, gồm frame bị che một phần,
bóng mờ và bóng xa, cùng negative frames có nhiễu dễ nhầm. Nhãn điểm nảy không
thay thế bbox detector. Dùng công cụ gán nhãn/chuẩn bị dataset có sẵn; chia theo
video/trận để tránh các frame gần nhau xuất hiện ở cả train lẫn validation.
Script `05_train.py` đã hỗ trợ checkpoint riêng, GPU/CPU và resume. Sau train,
đo detector trên video giữ riêng, rồi tái tạo cache và chạy lại benchmark event;
chỉ đổi model mặc định khi cả bám bóng lẫn sự kiện cải thiện trên video giữ riêng.
