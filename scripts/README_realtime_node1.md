# CLI realtime Node 1

Chạy từ D:\\wifi_presence_dataset với Python 3.12. Không có web endpoint, không train/fit, không ghi raw CSI.

## Nguồn và hợp đồng

- Primary cố định: models/baseline_v1/Node1__A_CSI_only__HistGradientBoostingClassifier.joblib.
- RF và LogisticRegression cùng Node1/A_CSI_only chỉ ghi kết quả đối chiếu ở model_outputs; không tự chọn model theo live.
- CSI-only theo đúng thứ tự manifest: temporal_motion_energy, mean_temporal_std, temporal_rms_difference, csi_mean_amplitude.
- Import trực tiếp csi_viewer.amplitude và csi_viewer.window_features; xác minh SHA256 csi_viewer.py theo manifest. Load nguyên pipeline/scaler đã lưu, không fit mới.
- Generator import WindowsIcmp/run_schedule từ C:/Users/dinht/ruview-traffic/windows_traffic.py. ICMP64B, 10/s, timeout1000ms, deadline100ms, late>50ms thì skip; không gửi bù.
- Laptop cần giữ alias192.168.1.89 và ESP192.168.1.137. Bind0.0.0.0:5005, lọc source/node1/CSI384B. 128/256, foreign source, other node, non-CSI và malformed được đếm riêng.
- Window nửa kín [start,end), đúng3s không chồng lấn theo perf_counter_ns; thời gian UTC trong CSV chỉ để đọc/audit, không là feature.
- Dưới24 packet: ĐANG THU TÍN HIỆU, prediction/probabilities trống, reset smoothing. Buffer đầy: không dự đoán. Không nội suy.

## Kiểm tra chưa có nhãn

```powershell
py -3 scripts/realtime_node1.py --windows 25 --pre-roll 120
```

20 window đủ packet đầu tiên chỉ kiểm tra feature distribution, không prediction. Mỗi feature được so với đúng split train của cả EMPTY/OCCUPIED: median,p25,p75,min/max,tỷ lệ nằm ngoài range. Nếu window thiếu packet, giai đoạn này kéo dài; không bỏ qua cổng kiểm tra.

OOD là heuristic minh bạch, không phải detector đã validate: một feature có median live ngoài min/max train tổng hợp hoặc >50% calibration windows ngoài range, hoặc median live nằm ngoài cả hai khoảng [p25 - 1.5*IQR, p75 + 1.5*IQR] của từng lớp => cờ severe cố định. Policy: train_range_plus_both_class_tukey_1.5iqr_v1; chốt trước mọi lượt có nhãn. Sau calibration, window có bất kỳ feature ngoài range hoặc calibration severe => OUT OF DISTRIBUTION. Xác suất vẫn có thể ghi để chẩn đoán nhưng trạng thái hiển thị là OOD, stable_state trống. Không coi kết quả đó đáng tin. Không tự mở rộng range theo live.

predict dùng classes_ để map0/1. Confidence=max(predict_proba), không chỉnh xác suất. Stable state chỉ xuất hiện khi có3 prediction liên tiếp IN_RANGE, lấy đa số2/3; prediction hiện tại và confidence gốc ghi riêng. Window thiếu dữ liệu/OOD xóa lịch sử.

## Lượt operator có nhãn

CHỈ chạy sau khi operator gửi rõ BẮT ĐẦU EMPTY hoặc BẮT ĐẦU OCCUPIED. Dữ liệu chạy trước đó không có nhãn và không đánh giá accuracy.
Dùng cùng calibration-run của lần chưa nhãn đã hoàn tất cho cả A/B; CLI kiểm tra hash feature source và cả3 model. Không đổi model/threshold giữa lượt.

```powershell
py -3 scripts/realtime_node1.py --windows 40 --pre-roll 0 --calibration-run analysis/realtime_inference/<run-chua-nhan> --operator-label EMPTY
py -3 scripts/realtime_node1.py --windows 40 --pre-roll 0 --calibration-run analysis/realtime_inference/<cung-run-chua-nhan> --operator-label OCCUPIED
```

Mỗi lượt40 window=120giây. Khi khởi động lại generator, window đầu có thể thiếu packet và sẽ không predict. Operator giữ trạng thái phòng trong toàn lượt. Tỷ lệ đúng chỉ tính trên các window thực sự có prediction; phải đọc kèm số window không prediction/OOD, không coi là production accuracy.

## Kết quả

analysis/realtime_inference/predictions_live.csv: append, mỗi run có run_id, operator_label trống nếu chưa xác nhận; timestamp/window start/end, packet count/rate, mọi feature, p_empty/p_occupied/confidence, prediction/stable_state/OOD. Không sửa dữ liệu cũ khi rerun; sai schema thì dừng.
Mỗi run có summary.json, generator.jsonl, feature_distribution_20.csv (lần calibration). Receiver/generator dừng sạch khi hết số window hoặc Ctrl+C; không có tiến trình ẩn chạy lâu dài.

Test: py -3 -m unittest discover -s scripts -p test_realtime_node1.py -v
