# Sequential VAR — vòng bóng, poster và nửa sân xa

## Thay đổi

- UI không giới hạn bán kính 5 px, không dùng bán kính mặc định khi thiếu phép đo. Vòng bóng của file chỉ lấy frame PTS gần nhất trong dung sai 0,45 frame. Tâm và bán kính ưu tiên thành phần màu vàng/xanh nhỏ, gọn, gần hộp YOLO trên ảnh gốc; nếu không đủ chắc chắn thì dùng hộp đo được. Không làm mượt tâm vòng qua nhiều frame.
- Khoảng hụt tối đa 4 frame: ngoài YOLO ROI backfill, có phép đo pixel chỉ dành cho vòng hiển thị, cần hai đầu cùng segment có màu/radius đo được, chuyển động và hình dạng hợp lý. Không thêm phép đo này vào raw track, bounce, ground shadow hoặc IN/OUT. Không vẽ khi không có chứng cứ.
- Crop sân xa 1280 từ ảnh gốc, quét ba lượt liên tiếp khi mất track, giữ một lượt toàn ảnh định kỳ và không quá hai suy luận YOLO chính/frame. ROI kiểm tra lại vùng xa nếu hụt; gap backfill có ngân sách riêng. Ngưỡng 0,05 chỉ dùng khởi tạo xa khi có đủ ba quan sát nhất quán. Lọc patch nền không thay đổi qua nhiều frame trên các đường crop/toàn ảnh (chưa đầy đủ khi camera rung mạnh).
- Kiểm tra giới hạn sàn phía sau từ homography ngay trước xếp IN/OUT, trong V8.2 và khi chấm điểm proxy. Vùng sàn giả định kéo dài tối đa 3 m sau baseline với dung sai pixel; không phải phép đo vị trí tường. Không ép điểm trên poster xuống sàn; giữ lại điểm sàn ngoài biên còn có bằng chứng. Thu hồi/chặn bằng lý do `above_floor_limit`, không dùng phép chiếu sân như bằng chứng chạm đất.
- Các guard chạm vợt giữ nguyên. Các điểm trên không hoặc không đủ bằng chứng có thể bị bỏ qua thay vì tạo OUT sai.

## Đo lại trên video thực

Chạy fresh analysis sau khi restart frontend/backend. Giữ model `models/ball_candidate_v2.pt` cho A/B đầu tiên. Dùng `train_1588_1.mp4`, kiểm tra ít nhất 0:10–0:35 ở tốc độ 0,25x và các đoạn sân xa khác. So với baseline cùng video, cùng weights và cấu hình nguồn:
1. Gán nhãn tâm+bbox bóng chính cho từng frame của một số đoạn (không chỉ frame AI nhận ra). Đo recall của track theo vùng gần/xa và sai số tâm/radius trên frame đang trình chiếu. Tách missing thật do che khuất khỏi missing dù thấy bóng.
2. Gán nhãn điểm chạm sàn thật, điểm chạm vợt, bóng bay qua poster, và các pha OUT ở sàn ngoài baseline. Đo precision/recall chạm đất; đếm false OUT trên poster và false bounce khi chạm vợt riêng. Đo sai số thời điểm và pixel điểm chạm.
3. Kiểm tra trong lúc xử lý và sau 100%, khi tua trước/sau. Không dùng số `far_roi_candidates` như recall. Xem `contact_observations` và `landing_reconciliation` để chẩn đoán có bao nhiêu ứng viên bị bỏ.
4. Đo FPS xử lý / RAM / thời gian đệm trên GPU thật: tăng ROI 960 lên 1280 có đánh đổi tốc độ. Không cam kết FPS cũ.

## Có cần train tiếp?

Có, nếu muốn tăng recall detector xa một cách bền vững. Báo cáo [so sánh 1588](ball_1588_comparison.md) chỉ đạt 109/168 và 111/168 match tâm bóng chính tại cấu hình đã đo. Không tự chuyển model mới mặc định; nhãn bóng phụ giữa các tập chưa thống nhất.

- Chọn thêm các frame bóng xa thấy rõ nhưng detector bỏ sót, bóng mờ khi chuyển động, bóng đi ngang người/vợt, gần vạch/lưới và trước poster. Gán bbox sát phần bóng thực, không gán vùng quỹ đạo hoặc bóng in trên poster.
- Thêm hard negatives thật có poster, hình quả bóng in, logo/chữ vàng, giày, vạch và phản chiếu; ảnh không có bất cứ bóng thật nào phải có file label rỗng. Nếu có bóng thật trong ảnh, vẫn gán hết bóng thật thấy được (kể cả bóng phụ); tracker mới là nơi lựa chọn bóng chính.
- Bổ sung crop vùng xa ở độ phân giải gốc, remap nhãn và giữ cảnh gốc. Mọi crop/frame từ cùng một video phải thuộc cùng train hoặc val/test. Không chia ngẫu nhiên các frame liền kề sang validation. Chọn một buổi quay chưa từng dùng train để kiểm tra.
- Có thể fine-tune từ checkpoint cũ đã đo bằng pipeline Colab hiện hữu (`TRAIN_COLAB_1588.md`), imgsz 1280–1536, 40–60 epoch làm lượt thử, batch phù hợp VRAM. Không tăng epoch chỉ để bù dữ liệu nhãn thiếu/sai.
- So sánh ứng viên với weights đang chạy bằng `scripts/73_evaluate_ball_candidates.py` trên nhãn đồng nhất, thêm tập các đoạn rally độc lập được gán nhãn bóng chính, sàn/vợt. Chỉ đổi default nếu cả recall xa và false/nhầm mục tiêu cải thiện; giữ model cũ để rollback.

Các unit test sử dụng hình/track tổng hợp, không thay thế phép kiểm tra GPU và video thực.
