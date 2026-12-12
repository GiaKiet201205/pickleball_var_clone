# Phục hồi pha bị che và OUT

Bản vá áp dụng cho phân tích video upload (batch). Hai cấu hình
`rally_bounce_recovery` và `occluded_bounce_recovery` đã bật trong
`configs/project.yaml`. Cần chạy lại phân tích video để nhận kết quả mới;
kết quả JSON cũ không tự thay đổi.

## Các loại dấu trên video

Giao diện chỉ hiển thị **1 — IN** hoặc **2 — OUT**, với dấu `+` nhỏ
(mỗi nhánh 4 CSS px, nét 1 CSS px). Không gửi marker bị che ra API và
không hiển thị trạng thái thứ ba. Các giả thuyết bị che chưa đủ bằng chứng
chỉ được giữ nội bộ để kiểm tra, không tự đổi thành IN/OUT.

Nhánh OUT 4 điểm trước / 2 điểm sau vẫn cần vạch sân và bộ lọc người/vợt.
Loại bằng chứng được lưu trong metadata; nhãn hiển thị thống nhất `2 — OUT`.
LAST SEEN vẫn là lần thấy cuối của bóng rời khung, không phải điểm chạm sàn.

## Fit cong cho đoạn che dài

Đường fit nhìn thấy giữ mặc định khoảng cách `.20 s`, tổng cửa sổ `.50 s`.
Nhánh bị che dùng riêng `.36 s` / `.75 s`, tối đa 10 frame mất. Hai giới
hạn thời gian và số frame cùng áp dụng. Cần ít nhất 7 điểm đo, ít nhất 3
mỗi chân; không dùng điểm dự đoán. Cho phép tracker khởi động lại giữa
hai chân nhưng mỗi chân phải liên tục về segment, toàn cửa sổ cùng scene
và geometry epoch. Không chèn detection vào đoạn mất.

Fit chỉ đề xuất giả thuyết. Pipeline vẫn cần ngữ cảnh người che và kiểm tra
cổ tay/vợt/cú đánh. Mã `marker_only` chặn nhánh cong bị che đi vào bộ xuất
IN/OUT. Đặc trưng `impact_speed_ratio` được lưu để nghiên cứu, chưa dùng
làm điều kiện quyết định bounce/cú đánh.

OUT không còn bắt buộc lịch sử đã ở trong sân nếu có chân vào gần biên
đang đi ra, khoảng cách có hướng tới sân giảm liên tục, và tiếp tuyến ngược
ngắn đi vào đúng sân chính. Giữ giới hạn khoảng cách để tránh nhận bóng
ở sân bên cạnh. Nhánh 2 điểm sau không ngoại suy điểm chạm vượt quá lần
thấy cuối; cần đủ hai phía của khoảng va chạm và kiểm tra bbox/vạch sân.

## Gắn nhãn và chấm điểm

CSV cũ 5 cột vẫn đọc được. CSV mới:

```csv
video,frame,type,x,y,call
/home/giakiet/Downloads/hard_train.mp4,123,bounce_occluded,600,420,OUT
```

Dòng trên chỉ minh họa, **không phải nhãn thật**. Frame bắt đầu từ 0.
`call` để trống nếu không xác định được. `bounce_occluded` chỉ dùng khi
người gắn nhãn đã kiểm tra toàn bộ tình huống và xác định có chạm sàn;
không biến mọi giả thuyết nội bộ thành ground truth.

```bash
python -m pickvar.bounce_evaluation label \
  --video /home/giakiet/Downloads/hard_train.mp4 \
  --labels data/bounce_labels_recovered.csv
```

Phím: `b` bounce, `o` bounce bị che, `h` cú đánh; sau khi tạo nhãn dùng
`i` IN, `u` OUT, `c` xóa call. `a/d` từng frame, `j/l` 10 frame,
`x` xóa nhãn, `q` lưu. Di chuyển frame không làm mất call đã ghi.

```bash
python -m pickvar.bounce_evaluation evaluate \
  --labels data/bounce_labels_recovered.csv \
  --results outputs/hard_train_quality/result.json \
  --tolerance 2 --output outputs/hidden_out_recovery/evaluation.json
```

Hỗ trợ JSON offline `contacts`, pipeline `events`, và API `landing_estimates`.
Khi có kết quả công khai, ưu tiên nó thay vì cộng trùng các proposal nội bộ.
Video trong JSON phải khớp chính xác video trong CSV. CSV phải bao phủ
trọn các clip được chấm; không dùng một vài nhãn rời rạc để suy ra precision.

Báo cáo thêm recall theo `bounce`/`bounce_occluded`, thống kê từng loại
prediction và call đúng/sai/không kết luận/bỏ sót. `--include-review` chấm
thêm các giả thuyết bị che; đây là đánh giá khả năng đề xuất để xem lại,
không phải recall của bounce xác nhận. LAST SEEN không tính là bounce.
Nhãn thiếu `call` không bị suy diễn thành IN hay OUT.

## Kiểm chứng có thể chạy lại

```bash
python scripts/67_audit_hidden_out.py --trials 100 --seed 20261212 \
  --cached-result outputs/hard_train_quality/result.json \
  --output outputs/hidden_out_recovery/audit.json
```

Mô phỏng 0,8 px nhiễu, 100 lượt mỗi tổ hợp, tỷ lệ fit ra điểm cách thời
điểm dựng dữ liệu không quá 2 frame:

| Frame bị che | 30 fps: tuyến tính → cong | 60 fps: tuyến tính → cong |
| --- | --- | --- |
| 2 | .62 → .97 | .11 → .74 |
| 4 | .26 → .96 | .02 → .65 |
| 6 | .06 → .94 | .03 → .50 |
| 8 | .01 → .91 | .00 → .30 |

Đây là kết quả của **mô phỏng này**, không xác nhận các con số đề xuất ban
đầu hoặc độ chính xác video thật. Cả hai fit không nhận quỹ đạo parabol
thuần trong mẫu thử này. Fit cong nhận nhiều cú đánh bị che có hình học
giống bounce; vì vậy không được bỏ kiểm tra người/vợt hay nâng marker
nội bộ thành bounce xác nhận.

Với cache `hard_train_quality/result.json`, công cụ tạo 5 ứng viên thật chờ
xem lại (frame 423, 480, 1195, 2314, 3414), không phải 5 bounce đúng.
Danh sách nằm trong `real_track_review.candidates`; ở bước audit chưa chạy
pose/vạch sân và chưa xuất call. Không sửa hoặc tự tạo nhãn manual.
Cần 30–50 pha bị che và 30–50 pha OUT được người xem kiểm tra để đo lợi
ích thực tế. Bóng bị che toàn bộ/ra khỏi khung, thiếu chân ra, hoặc không
có vạch sân đủ rõ vẫn có thể không cho kết luận.
