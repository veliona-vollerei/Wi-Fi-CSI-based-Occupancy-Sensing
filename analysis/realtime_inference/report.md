# Báo cáo CLI realtime Node 1 — CHỜ OPERATOR

CLI và smoke test kỹ thuật đã hoạt động. CHƯA tuyên bố realtime inference PASS vì chưa có kiểm tra EMPTY/OCCUPIED được operator xác nhận. Mọi dữ liệu hiện tại đều LIVE CHƯA CÓ NHÃN; không tính accuracy/confusion matrix.

Run cuối: 20261013T140200. HGB CSI-only là primary cố định; RF/LR chỉ đối chiếu, không chọn model theo live.
Artifact chính: models/baseline_v1/Node1__A_CSI_only__HistGradientBoostingClassifier.joblib.
Feature: temporal_motion_energy, mean_temporal_std, temporal_rms_difference, csi_mean_amplitude.

Import trực tiếp amplitude()/window_features() từ csi_viewer.py có hash khớp manifest lúc train. Đối chiếu 6 window raw (3 EMPTY + 3 OCCUPIED) với dataset_node1.csv đạt rtol/atol=1e-12. Sáu unit/regression tests PASS, gồm load/probability, thiếu packet, payload sai, calibration gate, smoothing và OOD trong global range. Không train, không fit scaler, không sửa firmware/raw.

## Traffic và packet

Generator cũ WindowsIcmp/run_schedule, ICMP64B tới192.168.1.137, rate10/s; receiver chỉ feature từ source này/node1/384B. Pre-roll120s, 25 windows3s (75s). 750 actual calls, 750 replies, 0 timeout. 749 CSI384B trong25window=9.987/s, min29/median30/p9530/max30. Không malformed hoặc queue overflow ghi nhận. Các counter tổng trong summary bao gồm pre-roll; packet_count trong CSV chỉ từng window.

## 20-window feature distribution

Các khoảng dưới đây là p25–p75; min/max và tỷ lệ ngoài range chỉ dùng split train Node1. Không nội suy packet.

| Feature | Live median [p25,p75] | EMPTY train | OCCUPIED train | Train min-max | Outside |
|---|---|---|---|---|---|
| temporal_motion_energy | 2.071 [1.44, 3.043] | 3.576 [3.07, 4.254] | 4.29 [3.282, 4.897] | 0.743 - 6.514 | 0.0% |
| mean_temporal_std | 3.526 [2.572, 4.101] | 3.891 [3.517, 4.18] | 4.289 [3.942, 4.377] | 0.666 - 4.92 | 10.0% |
| temporal_rms_difference | 4.277 [3.802, 6.574] | 8.238 [7.447, 9.127] | 9.31 [7.471, 10.126] | 1.135 - 11.896 | 0.0% |
| csi_mean_amplitude | 14.492 [14.294, 15.026] | 15.491 [15.028, 16.005] | 16.285 [15.476, 16.963] | 13.485 - 18.521 | 0.0% |

## Diễn giải OOD

Policy cố định: train_range_plus_both_class_tukey_1.5iqr_v1. Severe nếu median live ngoài global min/max, >50% calibration windows ngoài range, hoặc median ngoài cả hai class fences [p25−1.5IQR,p75+1.5IQR]. Window prediction có feature ngoài range hoặc calibration severe được hiển thị OUT OF DISTRIBUTION, không có stable state đáng tin; xác suất diagnostic không bị sửa.

Run cuối: không severe trên20window; mean_temporal_std có10% windows ngoài min/max train. Cả5prediction sau calibration là IN_RANGE. Motion/RMS median vẫn thấp hơn train đáng kể; heuristic không phát hiện mọi dạng distribution shift, không chứng minh toàn bộ distribution đã tương đương.

Run trước 20261013T114956 dùng kiểm tra min–max sơ bộ và bỏ sót lệch RMS median2.07; báo cáo/log gốc giữ nguyên để audit. Policy đã sửa và test lại TRƯỚC mọi lượt có nhãn. Chỉ dùng run cuối/policy cuối cho cả EMPTY và OCCUPIED.

## Prediction mẫu thực từ HGB

| Window | Prediction | p_empty | p_occupied | Confidence | OOD |
|---|---|---|---|---|---|
| 20 | OCCUPIED | 0.0587 | 0.9413 | 94.13% | IN_RANGE |
| 21 | OCCUPIED | 0.0587 | 0.9413 | 94.13% | IN_RANGE |
| 22 | OCCUPIED | 0.1989 | 0.8011 | 80.11% | IN_RANGE |
| 23 | OCCUPIED | 0.0661 | 0.9339 | 93.39% | IN_RANGE |
| 24 | OCCUPIED | 0.0587 | 0.9413 | 94.13% | IN_RANGE |

Confidence là max(predict_proba), không phải accuracy đã kiểm chứng. Primary không đổi dù LogisticRegression có một prediction khác HGB/RF. Stable state là majority3window, tách khỏi prediction và probability hiện tại.

## Trạng thái chờ

Generator/receiver đã dừng sau phép thử; không có service web, không nối demo. Chỉ bắt đầu nhãn khi operator gửi BẮT ĐẦU EMPTY hoặc BẮT ĐẦU OCCUPIED. Cả hai lượt dùng đúng artifact, feature source, OOD policy và calibration-run20261013T140200, mỗi lượt40window=120s; không retrain/đổi threshold giữa lượt.
Lệnh do agent chạy SAU xác nhận:

```powershell
py -3 scripts/realtime_node1.py --windows 40 --pre-roll 0 --calibration-run analysis/realtime_inference/20261013T140200 --operator-label EMPTY
```

Lượt OCCUPIED đổi duy nhất operator-label. Không tự chạy các lệnh này trước xác nhận. Window thiếu24packet không prediction và vẫn được log.
