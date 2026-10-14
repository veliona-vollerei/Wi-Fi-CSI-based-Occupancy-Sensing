# Kiểm tra phòng trống — Node 1

Người vận hành xác nhận “bắt đầu empty”. Khoảng đánh giá: 15/10/2026, 04:36:05–04:38:05 (UTC+7). Chỉ lấy các window 3 giây nằm hoàn toàn trong khoảng này: 39 window (117 giây dữ liệu), bỏ hai phần biên. Không gán nhãn dữ liệu trước xác nhận. Không thay model, threshold hoặc feature pipeline.

## Kết quả
- Model chính: HistGradientBoostingClassifier, Node1 / CSI-only.
- Dự đoán thô EMPTY đúng: 10/39 = 25,64%.
- Dự đoán thô OCCUPIED sai: 29/39 = 74,36%.
- OOD: 39/39 = 100%.
- Quyết định ổn định được hệ thống chấp nhận: 0/39. Tỷ lệ đúng trên quyết định được chấp nhận không xác định vì không có quyết định nào.
- Đây là tỷ lệ nhận đúng lớp EMPTY trong một lượt ngắn, không phải accuracy chung cho cả EMPTY và OCCUPIED. Các window liên tiếp không phải mẫu độc lập.
- RF chẩn đoán: 10/39 EMPTY đúng. LR chẩn đoán: 18/39 EMPTY đúng. Không đổi sang model khác dựa trên lượt này.

## Khác biệt với train
Trung vị live / trung vị EMPTY train:
- Motion energy: 1,350 / 3,576.
- Mean temporal STD: 1,833 / 3,891.
- RMS difference: 4,232 / 8,238.
- Mean amplitude: 14,090 / 15,491.
- RSSI: -24,98 / -27,97 dBm.
- CSI 384B mỗi window: 54 / 28 packet.
Trong lượt này: 33–91 packet/window; trung bình 19,49 packet/giây, khác điều kiện train khoảng 10 packet/giây.

Generator kiểm tra riêng trong một phút gần lượt đo vẫn khoảng 9,9 calls/giây, 594 replies, không timeout. Số CSI không bằng số request ICMP; chưa xác định nguồn traffic làm tăng số CSI. Không đủ bằng chứng kết luận lỗi firmware, packet trùng hoặc có người bên ngoài.

## Diễn giải
Phòng trống hiện tại có feature khác tập EMPTY train. Model trả xác suất cao không đồng nghĩa dự đoán đúng trên phân bố mới.
OOD của phiên này còn bị giữ bởi kiểm tra 20 window khởi đầu: temporal_rms_difference có median 3,108 nằm ngoài cả hai khoảng Tukey của hai lớp. Vì vậy không diễn giải 39/39 OOD là từng window đều vượt min/max train.
Báo cáo temporal drift trước đây cho thấy cả năm feature Node 1 được kiểm tra đều không đạt tiêu chí separation ổn định qua sáu block; drift lớn hơn class gap. Đây là dấu hiệu session confound, chưa đủ để xác định một nguyên nhân duy nhất.

Hình người mờ trên web biểu diễn dự đoán thô OOD, không phải xác nhận có người. Việc này dễ gây hiểu nhầm. Không nên sử dụng phiên hiện tại để kết luận phòng có người.

## Bước tiếp theo
Kiểm tra traffic nền và sự thay đổi vị trí/hướng ESP, router, kênh Wi-Fi, môi trường so với lúc train. Cần khôi phục và đo lại điều kiện đầu vào, sau đó thực hiện các lượt EMPTY/OCCUPIED có nhãn và phiên độc lập. Không tự hạ threshold hoặc đổi nhãn để làm kết quả trông đúng.

Evaluation is same-session temporal holdout, not independent-session validation.
Câu trên mô tả đánh giá baseline gốc; lượt live này là phép kiểm tra EMPTY riêng, không thay thế validation đủ hai lớp.
