# Sân bị che, bóng hụt và kết quả IN mặc định

## Những điều đã xác minh

Screencast `2026-12-13 19-28-10` dài 30,46 giây cho thấy mất viền sân ở khoảng
12–14 giây. File đang phát trong app (`2026-11-04-17-19-53-8.mp4`) trùng SHA256
với `/home/giakiet/Downloads/hard_train.mp4`:
`ac82563cfe1ee5837f87e13bf86aa3366a7b574bd812b66a870128bdc7e0702e`.

Cả `PrimaryViewGate` và `NearCourtTracker` có timeout khi hụt vạch sơn. Chỉ sửa
tracker sân sẽ không đủ vì gate có thể loại cả cảnh, làm ngừng chạy detector bóng.

Trước bản sửa, chính sách `user_default_in` từng chuyển điểm chạm chưa phân loại
thành IN. Chính sách hiện tại dùng polygon sân để phân biệt cả IN lẫn OUT,
thay vì gán IN cho mọi điểm.

## Sửa giữ sân và chính sách kết quả

`BackgroundAnchor` dùng ORB và RANSAC trên nền ngoài polygon sân, có khoảng đệm
loại vùng người chơi. Cần ít nhất 50 inlier, phân bố rộng trong ảnh, tỷ lệ inlier
>=65%, sai số trung vị <=1px. Reference không tiến theo mỗi lần giữ để tránh
cộng dồn drift. Khi khớp được nền, polygon được biến đổi từ reference gốc; chuyển
động quá lớn, zoom >2%, góc >1,5 độ hoặc đổi cảnh phải tìm lại sân.

`court_background_hold: true` bật cho cả batch và streaming. Giữ sân cần bằng
chứng nền mới ở mỗi lần refresh. Snapshot giữ thông tin sai số và nguồn gốc
nội bộ; giao diện luôn vẽ **một màu xanh liền**, không đổi sang vàng hay nét đứt.

Replay 30 giây đầu của **video nguồn**, dùng cùng detections sơn cho hai phương
án, không chèn giả lập mất detection:

| | Cũ | Giữ bằng nền |
|---|---:|---:|
| Mẫu có viền sân | 101/120 (84,2%) | 114/120 (95,0%) |
| Cửa sổ 11,8–14,6s có viền sân | 0/11 | 11/11 |

Số liệu là tỷ lệ **hiển thị hình học** tại nhịp kiểm tra khoảng 0,25 giây,
không phải độ chính xác IN/OUT hay kiểm chứng mọi frame. Phần đầu vẫn cần đủ ba
detection nhất quán để khoá; không dùng hình học của frame tương lai cho live.

```bash
.venv/bin/python scripts/71_audit_background_hold.py \
  --video /home/giakiet/Downloads/hard_train.mp4
```

Kết quả ở `outputs/indoor_recovery/court_hold/`, gồm report, toàn bộ mẫu và ảnh
đối chiếu khoảng 12,5/13,8 giây.

Quy tắc hiện tại theo yêu cầu người dùng: `contact_bounds_policy: true`.
Điểm chạm nằm trong polygon sân nhận diện hoặc chạm biên là **IN**, ngoài
polygon là **OUT**. Áp dụng cho các điểm chạm trước đây nằm trong nhóm chưa
phân loại, cả khi sân đang được giữ bằng nền. Không hiển thị trạng thái, nhãn
hay danh sách “CẦN XEM LẠI”. Video chính và replay chỉ hiển thị IN/OUT.

Kết quả cũ cũng được phân loại lại từ tọa độ sân đã lưu ở frontend, bao gồm
các điểm từng được gán IN mặc định nhưng thực tế nằm ngoài polygon. Không dùng
hình chữ nhật bao sân thay cho polygon phối cảnh và không mượn sân qua cảnh
camera khác. Điểm có phán quyết đã đo được vẫn được giữ.

Đã sửa thêm metadata truyền polygon sang v2: `scope=near` chỉ giới hạn vùng
phán quyết, trong khi bốn góc của `DetectedCourt` bao toàn sân. Trước đó pipeline
kiểm tra trường `coverage` không có trong snapshot này nên v2 không nhận polygon
tự động. Snapshot mới có `corner_scope=full`, giúp v2 giảm trọng số bóng sân bên
cạnh. Backend legacy vẫn là mặc định cho đến khi đo được lợi ích tổng thể của v2.

## Hàng đợi nhãn và train

`70_mine_gap_frames.py` chỉ tạo ảnh và prelabel, không ghi `data/labels/`.
Các đề xuất quỹ đạo cần hai phía có đủ điểm đo, không nối qua scene/segment,
không qua sự kiện đã biết, có giới hạn residual và độ bất đồng giữa hai chân.
Các frame khó chưa có vị trí bóng được xuất riêng bằng `--unknown-frames`;
không gắn nhãn âm tính tự động. Nơi không có prediction, người duyệt cần tự tìm
bóng hoặc xác nhận không thấy bóng.

Đã xuất **307 ảnh** vào `data/frames/side`: 19 ảnh có gợi ý vị trí từ quỹ đạo và
288 ảnh thiếu bóng chưa định vị được. Manifest có SHA256 video, frame nguồn,
context fit và cờ `reviewed=false`:

```bash
.venv/bin/python scripts/03_label_ball.py \
  --queue outputs/indoor_recovery/training_queue.json
```

Mỗi ảnh phải được duyệt. Phím `x` bỏ hộp; `d` lưu/tiếp; `f` bỏ qua không lưu.
Không có căn cứ để nói hộp gợi ý trên dữ liệu thật luôn sai dưới 6px. Test quỹ đạo
mô phỏng kiểm tra logic, không thay thế việc nhìn thấy bóng trong ảnh.

`72_finetune_indoor_ball.py` chuẩn bị crop native 512px từ **nhãn đã có trong
data/labels**, không lấy prelabel mới. Train gồm 555 crop (402 dương, 153 âm) từ
`hard_train`, `test`, và một phần video broadcast để giữ bối cảnh khác; `test`
đã nằm trong train của weights cũ, nên tên đó không có nghĩa là tập test độc lập.
Validation gồm 358 crop lưới cố định (94 dương, 264 âm) từ `validation`, không
chọn tâm crop theo vị trí nhãn. Video validation không vào train mới, nhưng đã
được dùng chọn model trước đây, nên vẫn cần clip mới để kiểm chứng cuối cùng.

Máy không có CUDA khả dụng. Lượt CPU fine-tune 5 epoch chỉ mở head Detect của
`ball_candidate_v2.pt`, giữ checkpoint gốc. Checkpoint mới được lưu dưới tên
candidate riêng, không tự thay model đang phục vụ app.

Đã hoàn tất cả 5 epoch (1.665 giây theo log train, khoảng 27,8 phút). Checkpoint:
`models/ball_indoor_head_candidate.pt`. Các metric cuối trên crop validation:
precision 0,517; recall 0,638; mAP50 0,451; mAP50–95 0,273. Đây không phải số đo
đầu-cuối về quỹ đạo, cú nảy hay IN/OUT. Script đánh giá trên ảnh gốc được chạy
riêng và quyết định có nên thay model.

```bash
.venv/bin/python scripts/72_finetune_indoor_ball.py --epochs 5
.venv/bin/python scripts/73_evaluate_ball_candidates.py \
  --models models/ball_candidate_v2.pt models/ball_indoor_head_candidate.pt \
  --samples-per-source 24 --output outputs/indoor_recovery/detector_comparison.json
```

Đánh giá dùng ảnh gốc và cùng full-frame/tile/conf như app. Khoảng cách tâm cho
phép 6px tại rộng 1280px, co giãn theo kích thước ảnh. Báo cáo riêng trên clip
train và clip validation, kể cả số ảnh âm có prediction. Nhãn chỉ có bóng chính,
nên bóng sân bên cạnh sẽ được tính là ứng viên ngoài mục tiêu; không gọi đây là
precision detector *mọi bóng* trong ảnh.

Không suy ra recall detector bằng `721/3471`: video có thời gian nghỉ, bóng bị
che hoặc ngoài hình. Cần đếm đúng trên frame có nhãn bóng thật; model mới phải
giảm hụt mà không làm tăng ứng viên sai trước khi đổi mặc định.

Kết quả ảnh gốc sau lượt train, cùng confidence 0,05, imgsz, tile và nhãn:

| Bộ ảnh | Model | TP | Ứng viên ngoài mục tiêu | FN | F1 |
|---|---|---:|---:|---:|---:|
| 24 ảnh `hard_train` | Cũ | 12 | 3 | 2 | 0,828 |
| 24 ảnh `hard_train` | Fine-tune 5 epoch | 13 | 17 | 1 | 0,591 |
| 30 ảnh `validation` | Cũ | 16 | 37 | 8 | 0,416 |
| 30 ảnh `validation` | Fine-tune 5 epoch | 22 | 60 | 2 | 0,415 |

30 ảnh validation gồm 24 ảnh lấy mẫu đều và thêm 6 ảnh âm đã duyệt. Hai model
dùng đúng cùng ảnh và SHA256 nhãn. Số liệu này là bài toán **bóng chính**, nên
ứng viên ngoài mục tiêu còn có thể là bóng thật ở sân bên cạnh. Đây là mẫu nhỏ,
không phải đánh giá toàn bộ clip hay bộ test cuối độc lập.

Giữ `models/ball_candidate_v2.pt` và confidence 0,05 làm mặc định. Model fine-tune
tăng recall nhưng tăng ứng viên ngoài mục tiêu; trên lưới ngưỡng 0,05–0,44 bước
0,005 không có mức vừa giữ/tăng TP vừa không tăng FP trên từng source so với model
cũ. Kiểm tra ngưỡng này dùng dữ liệu phát triển, không phải kết quả test mới.
Quyết định và báo cáo chi tiết ở `outputs/indoor_recovery/model_decision.json`,
`detector_baseline.json`, `detector_final.json`.

## Clip mới từ Drive và ranh giới dữ liệu

Đã tải chọn lọc từ thư mục Drive được cung cấp, không tải toàn bộ:

| Clip | Vai trò | Số ảnh đã trích để duyệt |
|---|---|---:|
| `moc_2026-11-04_18-08-06.mp4` | Nguồn bổ sung chưa có nhãn | 200 |
| `moc_2026-11-12_17-19-03_17-22-03.mp4` | Buổi quay mới, giữ riêng để kiểm tra | 60 |

Files ở `data/videos/drive_indoor/`. `outputs/indoor_recovery/drive_sources.json`
lưu ID Drive, ngày, vai trò, đường dẫn và SHA256. Đã xem clip 12/11: cùng sân Mộc,
nhưng người chơi và hình học ảnh khác clip train. Người dùng xác nhận các clip
này **chưa có nhãn**. Không báo precision/recall trên đó khi chưa có đáp án thật.
Không có ảnh từ hai clip này đi vào lượt fine-tune vừa hoàn tất.

Đã replay phần giữ sân trên 30 giây đầu của clip 12/11 với cùng detection cho hai
phương án: cả hai có viền ở 126/128 mẫu (98,4%), hai mẫu đầu là thời gian khoá
sân. Không có suy giảm độ phủ trong đoạn kiểm tra này. Đây chỉ là kiểm tra hành
vi hiển thị sân, không dùng làm điểm số detector/nảy/IN-OUT. Báo cáo ở
`outputs/indoor_recovery/heldout_court/report.json`.

Có thể duyệt gộp 307 ảnh khó của clip cũ và 200 ảnh bổ sung bằng một lệnh:

```bash
.venv/bin/python scripts/03_label_ball.py \
  --queue outputs/indoor_recovery/all_training_queue.json
```

Hàng đợi gộp có 507 ảnh, không chứa 60 ảnh của buổi giữ riêng để kiểm tra.

```bash
# Bổ sung train sau khi duyệt:
.venv/bin/python scripts/03_label_ball.py \
  --queue outputs/indoor_recovery/additional_training_queue.json

# Giữ riêng để chấm, không train:
.venv/bin/python scripts/03_label_ball.py \
  --queue outputs/indoor_recovery/heldout_queue.json
```

`dataset.exclude_from_training` giữ source clip 12/11 ngoài script chuẩn bị
dataset kể cả sau khi nhãn của nó xuất hiện. Test CLI xác minh nhãn giữ riêng
không lọt vào train/validation. Các clip khác thuộc cùng buổi 12/11 cũng cần
được giữ cùng nhóm nếu bổ sung chúng sau này.

Sau khi duyệt nhãn bổ sung, dùng thư mục dataset mới để không tái sử dụng crop
cũ. `--source-limit 0` giữ toàn bộ ảnh đã duyệt ở nguồn chính và nguồn bổ sung:

```bash
.venv/bin/python scripts/72_finetune_indoor_ball.py \
  --dataset data/dataset/ball_indoor_reviewed_v2 \
  --train-source moc_2026-11-04_18-08-06 --source-limit 0 \
  --name ball_indoor_reviewed_v2 --epochs 5
```

Lệnh từ chối source giữ riêng và source chưa có nhãn; không đọc ảnh chưa duyệt
hay prelabel vào train. Lượt này chưa chạy vì nhãn mới chưa có.

55 test Python liên quan đi qua; frontend test và production build thành công.
Bộ test rộng hơn có 18 lỗi trùng danh sách lỗi code gốc, không có tên lỗi mới
trong phép so sánh đã chạy; đã loại `test_web_api.py` như lần baseline vì module
này bị treo ở luồng nạp model. Chi tiết ở `outputs/indoor_recovery/`.

Khởi động lại backend và phân tích lại video để tạo annotation giữ sân mới.
Video đã phân tích trước đó vẫn dùng tọa độ sân cũ đã lưu; thay code không tự
tính lại annotation của một job hoàn tất.

## Giới hạn về méo ống kính

Giữ sân không sửa được méo radial và cũng không chứng minh đa giác đang đúng.
Ảnh so sánh vẫn dùng phép chiếu phẳng bốn góc. Lệch vạch có thể gồm cả sai số fit
vạch và méo ống kính. Không tự áp một hệ số k1 đoán từ một tứ giác: nó có thể làm
sai thêm vị trí bóng lẫn vạch. Để hiệu chỉnh có kiểm chứng cần profile đúng camera,
hoặc nhiều điểm trên các vạch thẳng/ảnh calibration, rồi biến đổi nhất quán cả
khung ảnh, nhãn bóng, sân và overlay. Phần này chưa được áp dụng trong bản sửa.
