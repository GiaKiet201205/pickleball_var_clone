# Kiểm tra checkpoint Colab 1588

Đã nhận `outputs/colab_1588/ball_1588_result.zip`, giải nén checkpoint riêng vào `models/ball_1588_candidate.pt`. SHA-256 model gốc trên máy khớp `weights_sha256` trong cấu hình Colab. Model đang dùng trong app vẫn là `models/ball_candidate_v2.pt`.

Đã chạy trên GPU RTX 4050, toàn bộ 197 ảnh validation hiện có, gồm 168 tâm bóng chính được gán nhãn. Cả hai dùng cùng cỡ ảnh 1536, conf 0,05, tile 960 và cấu hình quét của app. Một điểm đúng khi khớp một tâm nhãn trong bán kính 6 px ở ảnh rộng 1280; đây là phép đo tâm detector, không phải IoU mAP hay độ chính xác điểm nảy.

| Trước bước lọc tĩnh cuối của detector | Model cũ | Ứng viên 1588 |
|---|---:|---:|
| Khớp tâm bóng chính | 109/168 | 111/168 |
| Bỏ sót bóng chính | 59 | 57 |
| Recall tâm | 64,9% | 66,1% |
| Candidate ngoài tâm nhãn | 252 | 291 |
| Sai số tâm trung bình khi khớp | 1,41 px | 1,40 px |

Không được gọi toàn bộ candidate ngoài tâm nhãn là nhận nhầm nền. Nhãn validation cũ chỉ ghi bóng chính, trong khi nhãn 1588 mới ghi mọi bóng thật nhìn thấy. Kiểm tra crop tại khoảng (289,347) cho thấy một quả bóng thật nằm yên cạnh ghế, không có nhãn trong ảnh `validation_000000.jpg`; nó được cả hai model phát hiện, và model mới thường cho confidence cao hơn. Crop xác minh: `outputs/colab_1588/persistent_candidate_crop.jpg`. Vì vậy cả precision và mAP cũ có thể phạt những detection đúng của bóng phụ chưa được gán nhãn.

Đã bổ sung `--stage filtered` cho `scripts/73_evaluate_ball_candidates.py` để kiểm tra đầu ra sau bộ lọc tĩnh: model cũ khớp 87/168, còn 44 candidate ngoài nhãn; ứng viên khớp 88/168, còn 94 candidate ngoài nhãn. Đây chỉ là replay chuỗi ảnh nhãn thưa theo thời gian. Bộ lọc tĩnh dùng số lượt quan sát, nên thời gian giữ lịch sử khác với phát liên tục; **không dùng các số này làm benchmark toàn video hay kết luận độ chính xác thực tế của tracker**.

Đã xuất đối chiếu tại giây 30 của cả bốn video mới bằng full-frame 1280, conf 0,05, tương ứng một lượt global scan live. Ảnh ở `outputs/colab_1588/new_videos_contact_sheet.jpg`: hai model đều bắt được bóng đang bay trong hai ảnh đầu và nhiều bóng thật trên sàn trong hai ảnh sau. Ứng viên bỏ được một detection trên poster mà bản cũ còn nhận ở ảnh đầu. Đây là kiểm tra hình ảnh trên buổi quay đã dùng train, không có nhãn kiểm tra độc lập; số hộp phát hiện không phải recall/precision.

Kết quả Colab được giữ nguyên trong ZIP: baseline mAP50 0,2292; ứng viên 0,1784. Recall báo cáo lần lượt 0,4405 và 0,5893. Các số P/R do Ultralytics báo cáo không phải cùng ngưỡng 0,05 và không thể thay thế so sánh cố định ở trên. CSV trong ZIP chứa epoch 3–16 sau resume; log đã ghi best ở epoch 1, nên không suy luận lịch sử epoch 1–2 từ CSV này.

Chưa đủ bằng chứng để chọn ứng viên làm mặc định: trên nhãn bóng chính hiện có chỉ tăng hai lần khớp, còn candidate ngoài mục tiêu tăng. Cần thống nhất nhãn mọi bóng thật cho tập đánh giá khác buổi quay và đo cả việc chọn bóng chính trước khi kết luận cải thiện. Nhãn và model 1588 vẫn có giá trị để tiếp tục kiểm tra/fine-tune; không cần gán lại 600 ảnh chỉ vì kết quả này.

Các báo cáo đầy đủ:
- `outputs/colab_1588/compare_app_validation.json`
- `outputs/colab_1588/compare_app_filtered_validation.json`
- `outputs/colab_1588/new_video_global_scans.json`
- `outputs/colab_1588/validation_comparison.jpg`

Lệnh tái hiện:
```bash
.venv/bin/python scripts/73_evaluate_ball_candidates.py --models models/ball_candidate_v2.pt models/ball_1588_candidate.pt --sources validation --samples-per-source 197 --min-negatives 0 --device 0 --output outputs/colab_1588/compare_app_validation.json
.venv/bin/python scripts/73_evaluate_ball_candidates.py --models models/ball_candidate_v2.pt models/ball_1588_candidate.pt --sources validation --samples-per-source 197 --min-negatives 0 --device 0 --stage filtered --output outputs/colab_1588/compare_app_filtered_validation.json
```
