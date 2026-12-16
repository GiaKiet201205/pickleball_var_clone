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
