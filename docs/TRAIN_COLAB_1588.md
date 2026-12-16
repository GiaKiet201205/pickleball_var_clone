# Fine-tune 4 video 60 FPS trên Colab

4 file `train_1588_1.mp4` đến `train_1588_4.mp4` là cùng một buổi quay, mỗi file 37.316 frame, 1920×1080, khoảng 59,94 FPS và dài 10 phút 23 giây. Chúng chưa có nhãn bóng. Không train trực tiếp trên video hoặc coi dự đoán là nhãn đúng.

Đã chuẩn bị `notebooks/train_colab.ipynb` để trích ảnh, gợi ý hộp, sửa nhãn, train và đánh giá trên GPU hosted của Colab. Máy cá nhân không chạy training. Notebook chỉ yêu cầu bạn đăng nhập Drive, bật GPU và duyệt nhãn. Phiên hiện tại không có công cụ điều khiển tài khoản/runtime Colab của bạn nên chưa khởi chạy được job trên Google.

1. Gói đã tạo: `outputs/colab_1588/colab_1588_bundle.zip` (~153 MB), gồm `ball_candidate_v2.pt`, 300 ảnh/nhãn train cũ và 197 ảnh/nhãn validation cũ. Cần tạo lại sau khi đổi code, nhãn cũ hoặc model: `.venv/bin/python scripts/74_prepare_colab.py`.
2. Trong Google Drive tạo `MyDrive/pickvar_1588/`. Upload bundle vào đó. Tạo thư mục con `videos/`, upload nguyên bốn video vào. Không cần chuyển video vào `data/videos/side` và không cần nén thêm 4 GB video trên máy.
3. Mở <https://colab.research.google.com/>, chọn Upload notebook và mở `notebooks/train_colab.ipynb`. Runtime → Change runtime type → GPU. Dùng runtime do Colab cấp, không chọn local runtime.
4. Chạy lần lượt các cell đến giao diện gán nhãn. Colab lấy đều 150 ảnh/video (600 ảnh), giữ nguyên ảnh Full HD, rồi GPU gợi ý hộp bằng model đang dùng. Không trích toàn bộ 149.264 frame.
5. Duyệt hộp: trái thêm, phải xóa gần nhất, di chuột xem kính lúp. Chỉnh cỡ hộp vừa bóng. Gán mọi bóng nhìn thấy, kể cả bóng nằm yên; không đoán bóng bị che. **Lưu + tiếp** xác nhận hộp, **Không thấy bóng** xác nhận âm tính. Mỗi ảnh được lưu ngay vào Drive. Tối thiểu 80 ảnh/video, nên hoàn thành 150 ảnh/video. Không bấm Run all xuyên qua bước này.
6. Sau khi duyệt, chạy cell tạo dataset và các cell train. Các file chưa duyệt không được dùng, kể cả model đã gợi ý hộp. Bốn video mới chỉ nằm ở train; validation dùng video `validation` cũ, không có frame 1588. 300 ảnh cũ được train xen kẽ để giảm quên dữ liệu cũ.
7. Fine-tune 60 epoch từ checkpoint hiện tại, ảnh 1536, batch 2, patience 15. Nếu thiếu VRAM thử batch 1 và tên run mới. Không tự giảm ảnh xuống 640 vì bóng nhỏ. Các con số là cấu hình khởi đầu, chưa được chọn theo kết quả 1588.
8. `best.pt`, `last.pt`, CSV và cấu hình được lưu mỗi epoch vào `MyDrive/pickvar_1588/runs/ball_1588_v1/`. Nếu Colab ngắt, chạy lại cell chuẩn bị, dùng đúng tên run và `RESUME=True`; notebook kiểm tra dataset/cấu hình không đổi. Đã hoàn thành hoặc sửa nhãn thì tạo run mới.
9. Cell cuối so baseline và candidate bằng cùng validation, rồi tải `ball_1588_result.zip`, có `ball_1588_candidate.pt`. Model mới chưa được tự đưa vào app. Giữ model cũ và chạy so sánh trước.

Validation cũ là bộ phát triển đã dùng trước đây, không chứng minh khả năng tổng quát trên một trận mới. Hiện chưa có clip khác buổi đã gán nhãn để kiểm tra độc lập. Không tách video 1588 thứ tư làm holdout độc lập khi cả bốn cùng buổi quay. Colab không bảo đảm luôn được cấp GPU hoặc thời lượng phiên cố định; checkpoint trên Drive giúp tiếp tục sau gián đoạn.

Nguồn: [Ultralytics training](https://docs.ultralytics.com/modes/train/), [Google Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Tiếp tục sau lượt V1 (EarlyStopping ở epoch 16)

Dùng notebook [train_colab_v2.ipynb](../notebooks/train_colab_v2.ipynb). Mở Colab → File → Upload notebook, chọn file mới từ repo. Nếu mở từ GitHub private thì cần kết nối GitHub của chính bạn; không đổi repo thành public.

Không cần tạo bundle lại, không upload lại 4 video, không gán lại 600 ảnh đã lưu ở `MyDrive/pickvar_1588/review/labels`. V1 đã hoàn thành và checkpoint được strip, nên V2 **fine-tune mới** từ `runs/ball_1588_v1/best.pt`, lưu riêng `runs/ball_1588_v2`. Không dùng resume V1.

1. Chạy cell GPU + mount Drive và cell logic nhúng. Kiểm tra 4 ảnh xem trước, khung vàng là ROI tìm sân xa, đường đỏ là dải gợi ý poster (ROI rộng `(.22,.16,.80,.64)`, không phải đường biên hoặc vùng chạm sàn).
2. Dò tối đa 240 frame/video; xếp hạng sai khác full/crop, bóng nhỏ, poster, chuyển động màu. Chọn tối đa 80 mới/video. Chỉ là proposal; có thể bỏ sót bóng và đề xuất nhầm nền. Plan/proposal cache trên Drive.
3. Duyệt ảnh mới (tối đa 320); gợi ý không tự trở thành nhãn. Duyệt 197 validation cũ theo quy ước gán mọi bóng thật thấy được; sửa nhãn vào bản riêng trên Drive, giữ nguyên bundle. Cả bốn video 1588 vẫn ở train.
4. Tạo dataset có 600 ảnh cũ + frame mới + 300 replay + tối đa 60 crop dương và 12 crop âm/video từ nhãn đã duyệt. Crop cắt qua hộp bóng bị bỏ. Không dùng crop để đánh giá độc lập.
5. Train 60 epoch, patience 60, imgsz 1536, batch 2, AdamW lr 0.0003. Giữ best và last. Với Colab T4, thêm dữ liệu khiến mỗi epoch lâu hơn; không cam kết đủ quota GPU một phiên. Khi gián đoạn, chạy lại cùng notebook, không sửa nhãn hay cấu hình; V2 tự resume theo fingerprint. Đổi tên run nếu thực sự cần đổi dataset hoặc tham số. Run đã xong sẽ không train lại.
6. Đo model gốc, V1 và V2 cùng validation đã sửa; so mAP, match tâm và recall bóng nhỏ (bbox ≤12px quy về ảnh rộng 1280), không phải recall sân xa độc lập hay độ chính xác VAR. Tải `ball_1588_v2_result.zip`. Giữ model cũ, chỉ promote ứng viên sau khi kiểm chứng.

Mã V2 được nhúng ngay trong notebook để tương thích bundle cũ. Kiểm thử đơn vị: `python -m pytest tests/test_colab_training.py tests/test_colab_training_v2.py`. Chưa có kết quả train V2 hoặc benchmark trên GPU/video thực.
