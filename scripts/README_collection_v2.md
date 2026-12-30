# Thu bổ sung Node 1 và lọc thử nghiệm

Kế hoạch đã thống nhất: 15 phút EMPTY, 15 phút OCCUPIED. Mỗi lượt có tối đa 300 window 3 giây; mỗi nhãn chỉ bắt đầu sau xác nhận mới của người vận hành. Không dùng lại xác nhận EMPTY của lượt đánh giá trước.
Có 120 giây pre-roll trước khoảng 900 giây được gán nhãn; pre-roll luôn UNKNOWN. Giữ nguyên trạng thái phòng qua cả pre-roll và lượt thu. Không tự chuyển nhãn khi hết lượt.

Chỉ một chương trình sở hữu UDP 5005. Tạm dừng demo bằng scripts/live_demo_manager.py stop trước khi chạy collector; web được khởi động lại khi kết thúc. Collector tự từ chối nếu cổng đang bận.
Chạy từ thư mục gốc, sau xác nhận tương ứng:
```powershell
py -3 scripts/collect_presence_session.py --label EMPTY --confirm-label EMPTY --seconds 900 --pre-roll 120 --activity empty
py -3 scripts/collect_presence_session.py --label OCCUPIED --confirm-label OCCUPIED --seconds 900 --pre-roll 120 --activity occupied
```
Đây là hai lệnh riêng, không tự chạy liên tiếp. OCCUPIED cần ghi chú có người ngồi yên/di chuyển và thời điểm thay đổi; không suy ra hoạt động nếu chưa được xác nhận.

Raw mới: raw/additional_sessions/<session>/packets.jsonl, metadata.json, traffic.jsonl.
Lưu nguyên datagram Base64 kể cả payload 128/256/384 và malformed; file ghi nhãn gắn vào metadata, không làm thay đổi byte packet. Raw cũ không bị sửa.
Sequence và datagram hash được dùng đếm lặp, không tự xóa packet. Tần suất request không được xem là tần suất CSI.

Sau khi session hoàn thành, chạy `train_deep_learning.bat` ở thư mục gốc để tự quét phiên mới và train lại 5 mô hình Deep Learning.

Ghi chú lịch sử (pipeline lọc thử nghiệm cũ, đã gỡ bỏ):
Kết quả riêng trong processed/additional_sessions/<session>. Chỉ 384B, window 3 giây không chồng lấn, gọi lại amplitude/window_features gốc. Không shuffle. UNKNOWN không dùng cho supervised training.
So sánh unfiltered và filtered_candidate; window dưới 24 packet được đánh dấu thiếu packet, không lấp dữ liệu.
Bộ lọc causal_hampel_5_mad3_floor1_window_v1: dùng 5 packet trước, median/MAD từng CSI pair, ngưỡng 3 x max(1.4826 MAD, 1 amplitude unit), thay outlier bằng median. Reset mỗi window, không dùng packet tương lai hoặc label. Raw không bị lọc.
Đây là ứng viên thử nghiệm, có thể xóa cả biến đổi do người; tham số chưa được chọn bằng validation.
Không gắn vào model baseline_v1 vì model đó train trên feature chưa lọc. Muốn vận hành với lọc cần train/validation lại trên pipeline cùng phiên bản và kiểm tra bằng session độc lập.
Không kết luận data mới tốt chỉ vì feature mượt hơn.

Smoke test 30 giây UNKNOWN: 571 CSI 384B, 4 CSI 128B, 1 CSI 256B, 79 non-CSI; 300 calls/300 replies, 0 timeout. Có 2 lặp nguyên datagram và sequence. 10 window có 32–86 packet; rate 19.03 CSI 384B/s vẫn lệch train. Không đủ bằng chứng nguyên nhân traffic dư.
5 unit tests PASS; pipeline gốc và model không thay đổi.
