# Sửa các pha chạm sàn bị bỏ trong Sequential VAR

Đã kiểm tra `train_1588_1.mp4` bằng cấu hình/model hiện tại của máy trên hai đoạn 60–69 giây và 99–109 giây. Không thay weights. Quỹ đạo, pose, ảnh bóng đổ và hình học sân được lưu ở `outputs/bounce_recovery_1588/baseline_60s.json` và `baseline_99s.json`; sau đó phát lại các tầng xác minh và xuất sự kiện trên chính dữ liệu này để so sánh trước/sau, không chạy detector khác để làm đẹp kết quả.

Một cú nảy thật ở frame 3754, khoảng **62,629 giây**, bị loại bởi `powered_rebound`. Có đủ detection liên tục cả hai phía; vị trí fit [1000,693; 445,899] px, sai số fit khoảng 0,51 px, hai nhánh gặp nhau cách 0,13 px. Fit ba điểm đến cho vy≈3,20 px/frame; ba điểm đi cho vy≈−4,71 px/frame. Ngưỡng cũ là 1,45×3,20=4,64, nên chỉ một ít dao động đo đã khiến nó bị loại. Ảnh chuỗi xác minh ở `outputs/bounce_recovery_1588/event_3754.jpg`.

Thay đổi:
- Dung sai kiểm tra tốc độ bật lên tính thêm sai số fit hai nhánh. Cú đánh tăng tốc mạnh vẫn bị loại, và mọi ứng viên vẫn qua pose đúng frame.
- Thêm nhánh tìm điểm gãy theo phối cảnh cho Sequential VAR. Bóng bay ra xa có thể tiếp tục đi lên trên ảnh ở cả hai phía của cú nảy; bóng về gần có thể tiếp tục đi xuống. Các trường hợp này cần xung lực rõ, hai nhánh liên tục và đồng nhất, fit gãy tốt hơn parabol trơn, vị trí trong sân và không có bằng chứng tiếp xúc vợt. Nhánh OUT thiếu bằng chứng sàn vẫn cần bóng đổ.
- Dùng thêm cửa sổ bốn điểm mỗi phía để phân biệt gãy với độ cong trơn, và dung sai số thực khi giao điểm nằm đúng mép frame.
- Khôi phục chính sách người dùng: điểm chạm đã có bằng chứng nằm trong/chạm biên sân là IN, ngoài sân là OUT. Độ bất định hình học sát vạch không tự bỏ dấu; các kiểm tra chạm sàn, pose, vợt và vùng trên sàn khả dĩ vẫn giữ.
- Viền và vạch sân hiển thị xanh liền.

Kết quả replay có kiểm tra pose thực và `LiveEventSummary` thực:

| Đoạn | Dấu xuất trước sửa | Dấu xuất sau sửa |
|---|---:|---:|
| 60–69 giây | 1 | 2 |
| 99–109 giây | 1 | 1 |

Dấu thêm là **IN tại 62,629 giây**, đã đi qua cả cổng bằng chứng và danh sách sự kiện xuất cho giao diện. Hai dấu trước đó được giữ. Đây là kết quả trên hai đoạn ngắn, không phải precision/recall của toàn trận, và không xác nhận mọi ảnh chụp đều được khôi phục. Ở các đoạn này vẫn có khoảng không đo được bóng; sửa tầng sự kiện không thể tự xác nhận tiếp xúc nếu không có đủ quan sát.

Chi tiết: `outputs/bounce_recovery_1588/evidence_replay.json`. Phiên phân tích cũ không tự cập nhật; cần khởi động lại backend và tạo phiên phân tích video mới.

## Bổ sung theo đề xuất nối quỹ đạo và half-volley

Sequential VAR có thêm `short_gap_contact.py` để tìm giao điểm hai nhánh khi hụt 1–3 frame. Dùng 4–5 detection liên tục mỗi phía, cùng segment/cảnh và timestamp nguồn hợp lệ. Vị trí giao phải nằm giữa hai quan sát, hai nhánh phải gặp nhau, có xung lực phù hợp và fit gãy rõ hơn quỹ đạo cong trơn. Không thêm detection nội suy vào track. Sự kiện giữ `ground_contact=estimated`, `unmeasured_contact=true` và bằng chứng `bounded_gap_rebound`; vẫn phải qua pose đúng frame và điều kiện vùng sàn.

Ứng viên được tạo cả ngoài polygon sân, rồi mới phân loại IN/OUT bằng hình học sân. Nhánh gap chỉ có thể được xuất trong sân hoặc vùng đệm tối đa 2 m quanh sân; điểm sau baseline xa vẫn cần bóng đổ để tránh nhận nhầm tường. Homography dùng định vị mặt sân, không được dùng để khẳng định độ cao hoặc vận tốc 3D của bóng đang bay.

Trong nhánh fit dành riêng cho Sequential VAR, khoảng thời gian tự loại ứng viên gần một hit giảm từ 0,12 giây xuống khoảng 0,033 giây (ít nhất một frame). Cú đánh sáu frame sau ở 60 FPS không tự xóa cú nảy trước. Kiểm tra cổ tay/cẳng tay đúng frame vẫn có thể loại ứng viên. Không hạ toàn bộ thời gian gộp các bounce, vì điều đó có thể xuất nhiều dấu cho cùng một cú nảy.

Đã kiểm thử trường hợp hụt 1/2/3 frame, nhảy track/cảnh, timestamp sai, chuyển ngang đột ngột, bóng đứng yên, quỹ đạo trơn, cú đánh mạnh, pose không có/khẳng định hit, half-volley và giữ dấu qua tổng kết cuối video. Với quỹ đạo thật của cú nảy 62,629 giây, thử **chủ động che** 1/2/3 frame quanh tiếp xúc vẫn khôi phục được vị trí cách fit gốc dưới 1 px và qua kiểm tra pose thành IN. Đây là thử nghiệm tạo gap trên dữ liệu thật, không phải đo recall của các frame vốn đã mất trong video.

Replay trên hai đoạn nguyên bản vẫn xuất đúng các dấu đã có sau bản sửa trước (hai dấu ở đoạn 60–69 giây, một dấu ở đoạn 99–109 giây). Chưa tìm thấy thêm gap tự nhiên đủ điều kiện trong hai đoạn ngắn này; chưa thể tuyên bố tỷ lệ bỏ sót của toàn trận đã giảm. Chi tiết kiểm chứng ở `outputs/bounce_recovery_1588/evidence_replay_proposal.json` và `masked_real_gap_check.json`.

## Thử thêm vùng sàn, cổ chân và lượt detector ROI

- Khi có pose tin cậy, `ball_hidden_by_person` dùng cổ chân, cổ tay, thân và cánh tay thay vì coi toàn bộ 70% phía trên bbox là bóng trên không. Bóng cạnh cổ chân được giữ làm ứng viên; tiếp xúc cổ tay rõ vẫn bị loại. Thiếu pose vẫn dùng nhánh cũ. Thay đổi này không khẳng định cứ gần chân là đã chạm đất.
- Margin `above_floor_limit` tính đúng scale ảnh gốc và sai số fit vạch đã đo (`pixel_uncertainty_px`). Giữ mức nền `max(3,4*scale)` nếu không có sai số; khi có, dùng tối đa `12*scale`, thay vì nới cố định cho mọi ảnh. Sai số hai snapshot được lấy mức lớn hơn khi nội suy sân. Hai ứng viên trên sàn khả dĩ bị chặn trong cache có khoảng cách −27,92 px và −11,54 px so với đường giới hạn; không có bằng chứng để tự gọi chúng là cú nảy bị veto nhầm.
- Sửa crop hồi phục khi đầu/cuối đoạn gần trùng nhau: bán kính chọn detection dựa cả vận tốc trước gap, để không loại mất đỉnh chữ V ở xa đoạn nối thẳng.
- Kiểm tra frame gốc 3754 cho thấy crop 128/256 px với inference 640/1024 đều hụt, crop 384/640 bắt được (~0,122), crop 512/640 bắt được (~0,172), còn crop 512/1024 chỉ ~0,031. Vì vậy lượt ROI giữ 512 px ngữ cảnh và inference 640, thay vì phóng một crop nhỏ lên 1024. Không có thêm lượt quét đa tỉ lệ trong app; phép thử đa tỉ lệ chỉ để chọn cấu hình.
- ROI gọi YOLO từ conf 0,025. Điểm dưới ngưỡng thông thường cần hai neo model ≥0,1, pixel chuyển động, kích thước hợp lý và blob ảnh độc lập; poster đứng yên vẫn bị loại. Giữ ngân sách tối đa 8 lượt bổ sung mỗi giây nguồn, không chạy `f−8…f+8` không giới hạn.

Khi chủ động bỏ các detection quanh cú nảy 3754 rồi chạy lại YOLO trên ảnh gốc, cấu hình mới đo lại được toàn bộ frame bị che trong cả ba trường hợp: 1/1, 2/2, 3/3. Confidence các điểm khôi phục khoảng 0,174–0,297. Cấu hình crop nhỏ 1024 trước đó không khôi phục điểm nào ở phép thử này. Đây là phép thử mất detection có chủ đích trên một cú nảy, chưa phải recall toàn video. Chi tiết: `roi_scale_probe.json`, `roi_real_recheck.json`, `roi_context_recheck.json` trong thư mục audit.

Chưa bật khử méo ống kính: chưa có K/D hiệu chuẩn của camera này. Tự đặt `k1/k2` hoặc chỉ sửa tọa độ bóng trong khi homography/overlay vẫn ở hệ ảnh cũ sẽ làm lệch vị trí. Cũng không hạ đồng loạt bằng chứng xuống hai điểm mỗi phía hoặc thêm nhãn “sát vạch”; vẫn dùng IN/OUT và kiểm tra tay/vợt đúng frame.
