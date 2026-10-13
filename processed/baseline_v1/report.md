# Báo cáo mô hình cơ sở thăm dò phát hiện hiện diện — phiên bản 1

**Đây là đánh giá trên phần dữ liệu giữ lại theo thời gian trong cùng phiên thu, không phải kiểm chứng trên phiên thu độc lập.**

> Evaluation is same-session temporal holdout, not independent-session validation.

## Phạm vi và giới hạn

Kết quả này không phải kiểm chứng để triển khai thực tế. Mỗi nhãn chỉ có một phiên thu, vì vậy ảnh hưởng của nhãn và ảnh hưởng riêng của phiên thu chưa thể tách rời. Các cửa sổ gần nhau có thể phụ thuộc theo thời gian. Bộ đặc trưng đã được lựa chọn sau những phân tích trước đó trên chính hai phiên thu này, nên phần kiểm tra cuối không phải một tập dữ liệu nghiên cứu hoàn toàn chưa từng được khảo sát.

Dữ liệu gồm `presence_empty_002` và `presence_occupied_002`. EMPTY nghĩa là **không có người**, OCCUPIED nghĩa là **có người**. Nhãn dương là OCCUPIED.

Không sửa dữ liệu gốc, không thay đổi chương trình trên thiết bị, không xáo trộn cửa sổ và không chia ngẫu nhiên.

## Dữ liệu và cách chia theo thời gian

Chỉ sử dụng CSI có phần dữ liệu dài 384 byte trong khoảng đã gán nhãn 1.800 giây. Cửa sổ dài 3 giây, không chồng lấn. Mỗi nhãn có 600 cửa sổ, được chia theo thứ tự thời gian:

| Phần dữ liệu | Tỷ lệ | Số cửa sổ mỗi nhãn | Khoảng thời gian tương đối |
| --- | --- | --- | --- |
| Huấn luyện | 60% | 360 | [0, 1.080) giây |
| Kiểm tra trung gian (validation) | 20% | 120 | [1.080, 1.440) giây |
| Kiểm tra cuối (test) | 20% | 120 | [1.440, 1.800) giây |

Mỗi mô hình có tổng cộng 720 cửa sổ huấn luyện, 240 cửa sổ kiểm tra trung gian và 240 cửa sổ kiểm tra cuối. Kết hợp hai nút bằng cách ghép đúng cùng nhãn và cùng cửa sổ thời gian, rồi nối các cột đặc trưng của Nút 1 và Nút 2.

Ba bộ đặc trưng:

- **A — Chỉ CSI:** mức biến động giữa hai gói liên tiếp (`temporal_motion_energy`), trung bình độ lệch chuẩn theo thời gian của các cặp CSI (`mean_temporal_std`), căn trung bình bình phương sai khác giữa hai gói (`temporal_rms_difference`) và biên độ CSI trung bình (`csi_mean_amplitude`).
- **B — Chỉ RSSI:** RSSI trung bình (`mean_rssi`) và độ lệch chuẩn RSSI (`std_rssi`).
- **C — CSI + RSSI + thời gian nhận gói:** cả A và B, thêm trung vị khoảng cách thời gian giữa các gói (`median_iat_ms`) và số gói trong cửa sổ (`packet_count`).

Tên phiên thu, nhãn, số thứ tự cửa sổ và mốc thời gian chỉ phục vụ ghép dữ liệu, chia tập và kiểm tra; không được đưa vào đầu vào mô hình. Bộ C không sử dụng dấu thời gian tuyệt đối hay chỉ số gói làm đặc trưng.

## Cấu hình huấn luyện

Mọi cấu hình được cố định trước lần huấn luyện này. Không điều chỉnh tham số hoặc huấn luyện lại bằng dữ liệu kiểm tra trung gian hay kiểm tra cuối. Không chọn mô hình dựa trên kết quả kiểm tra cuối. Ngưỡng phân loại là 0,5 khi áp dụng; trường hợp bằng ngưỡng được xử lý theo hàm dự đoán của mô hình.

- **LogisticRegression — hồi quy logistic:** sử dụng StandardScaler, chỉ học các tham số chuẩn hóa từ phần huấn luyện.
- **RandomForestClassifier — rừng ngẫu nhiên:** 200 cây, độ sâu tối đa 8, tối thiểu 5 mẫu mỗi lá; `bootstrap=False`, không lấy mẫu lại các dòng.
- **HistGradientBoostingClassifier — tăng cường gradient dựa trên biểu đồ tần suất:** 150 vòng lặp, tối đa 15 lá, hệ số L2 bằng 1; `early_stopping=False`, không tạo tập kiểm tra ngẫu nhiên nội bộ.
- **Đối chứng lớp đa số:** chỉ dựa vào nhãn của tập huấn luyện. Hai lớp cân bằng nên quy tắc xử lý hòa chọn EMPTY.

Các mô hình có tham số ngẫu nhiên đều dùng `random_state=42`. Nếu có cửa sổ thiếu dữ liệu hoặc không đủ gói, chương trình dừng báo lỗi thay vì âm thầm loại cửa sổ đó.

## Cách đọc các chỉ số

Các chỉ số trong bảng dùng thang 0–1; ví dụ 0,9458 tương ứng khoảng 94,58%. Bảng giữ dấu chấm thập phân của kết quả gốc.

- **Độ chính xác:** tỷ lệ dự đoán đúng trên toàn bộ mẫu.
- **Độ chính xác cân bằng:** trung bình tỷ lệ nhận biết đúng của hai lớp.
- **Độ chuẩn xác (precision):** tỷ lệ thực sự có người trong các dự đoán có người.
- **Độ bao phủ (recall):** tỷ lệ phát hiện được trong các mẫu thực sự có người.
- **F1:** trung bình điều hòa của độ chuẩn xác và độ bao phủ.
- **ROC-AUC:** diện tích dưới đường ROC, đánh giá khả năng xếp hạng hai lớp qua các ngưỡng.
- **Ma trận nhầm lẫn:** hàng là nhãn thật, cột là nhãn dự đoán; thứ tự hai lớp là [EMPTY, OCCUPIED]. Dạng bảng là [[không người dự đoán đúng, báo có người sai], [bỏ sót có người, có người dự đoán đúng]].

Khi mô hình không dự đoán mẫu nào là có người, độ chuẩn xác được quy ước bằng 0. Mô hình đối chứng có độ chính xác cân bằng và ROC-AUC bằng 0,5.

## Kết quả kiểm tra trung gian

| Nguồn dữ liệu | Bộ đặc trưng | Mô hình | Độ chính xác | Độ chính xác cân bằng | Độ chuẩn xác | Độ bao phủ | F1 | ROC-AUC | Ma trận nhầm lẫn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nút 1 | A — Chỉ CSI | LogisticRegression | 0.6250 | 0.6250 | 0.6596 | 0.5167 | 0.5794 | 0.6555 | [[88, 32], [58, 62]] |
| Nút 1 | A — Chỉ CSI | RandomForestClassifier | 0.6833 | 0.6833 | 0.7444 | 0.5583 | 0.6381 | 0.7617 | [[97, 23], [53, 67]] |
| Nút 1 | A — Chỉ CSI | HistGradientBoostingClassifier | 0.7542 | 0.7542 | 0.8020 | 0.6750 | 0.7330 | 0.8120 | [[100, 20], [39, 81]] |
| Nút 1 | B — Chỉ RSSI | LogisticRegression | 0.6417 | 0.6417 | 0.6735 | 0.5500 | 0.6055 | 0.6375 | [[88, 32], [54, 66]] |
| Nút 1 | B — Chỉ RSSI | RandomForestClassifier | 0.7917 | 0.7917 | 0.7778 | 0.8167 | 0.7967 | 0.8641 | [[92, 28], [22, 98]] |
| Nút 1 | B — Chỉ RSSI | HistGradientBoostingClassifier | 0.7667 | 0.7667 | 0.7667 | 0.7667 | 0.7667 | 0.8567 | [[92, 28], [28, 92]] |
| Nút 1 | C — CSI + RSSI + thời gian nhận gói | LogisticRegression | 0.6333 | 0.6333 | 0.6569 | 0.5583 | 0.6036 | 0.6497 | [[85, 35], [53, 67]] |
| Nút 1 | C — CSI + RSSI + thời gian nhận gói | RandomForestClassifier | 0.7375 | 0.7375 | 0.7478 | 0.7167 | 0.7319 | 0.7937 | [[91, 29], [34, 86]] |
| Nút 1 | C — CSI + RSSI + thời gian nhận gói | HistGradientBoostingClassifier | 0.7500 | 0.7500 | 0.7586 | 0.7333 | 0.7458 | 0.8342 | [[92, 28], [32, 88]] |
| Nút 1 | Không dùng đặc trưng | Đối chứng lớp đa số | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | [[120, 0], [120, 0]] |
| Nút 2 | A — Chỉ CSI | LogisticRegression | 0.9708 | 0.9708 | 0.9913 | 0.9500 | 0.9702 | 0.9951 | [[119, 1], [6, 114]] |
| Nút 2 | A — Chỉ CSI | RandomForestClassifier | 0.9667 | 0.9667 | 0.9912 | 0.9417 | 0.9658 | 0.9957 | [[119, 1], [7, 113]] |
| Nút 2 | A — Chỉ CSI | HistGradientBoostingClassifier | 0.9792 | 0.9792 | 0.9915 | 0.9667 | 0.9789 | 0.9978 | [[119, 1], [4, 116]] |
| Nút 2 | B — Chỉ RSSI | LogisticRegression | 0.9083 | 0.9083 | 0.9153 | 0.9000 | 0.9076 | 0.9837 | [[110, 10], [12, 108]] |
| Nút 2 | B — Chỉ RSSI | RandomForestClassifier | 0.9042 | 0.9042 | 0.8540 | 0.9750 | 0.9105 | 0.9517 | [[100, 20], [3, 117]] |
| Nút 2 | B — Chỉ RSSI | HistGradientBoostingClassifier | 0.9000 | 0.9000 | 0.8478 | 0.9750 | 0.9070 | 0.9336 | [[99, 21], [3, 117]] |
| Nút 2 | C — CSI + RSSI + thời gian nhận gói | LogisticRegression | 0.9958 | 0.9958 | 1.0000 | 0.9917 | 0.9958 | 1.0000 | [[120, 0], [1, 119]] |
| Nút 2 | C — CSI + RSSI + thời gian nhận gói | RandomForestClassifier | 0.9917 | 0.9917 | 1.0000 | 0.9833 | 0.9916 | 1.0000 | [[120, 0], [2, 118]] |
| Nút 2 | C — CSI + RSSI + thời gian nhận gói | HistGradientBoostingClassifier | 0.9833 | 0.9833 | 1.0000 | 0.9667 | 0.9831 | 1.0000 | [[120, 0], [4, 116]] |
| Nút 2 | Không dùng đặc trưng | Đối chứng lớp đa số | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | [[120, 0], [120, 0]] |
| Kết hợp hai nút | A — Chỉ CSI | LogisticRegression | 0.9750 | 0.9750 | 0.9914 | 0.9583 | 0.9746 | 0.9982 | [[119, 1], [5, 115]] |
| Kết hợp hai nút | A — Chỉ CSI | RandomForestClassifier | 0.9625 | 0.9625 | 0.9664 | 0.9583 | 0.9623 | 0.9954 | [[116, 4], [5, 115]] |
| Kết hợp hai nút | A — Chỉ CSI | HistGradientBoostingClassifier | 0.9750 | 0.9750 | 0.9831 | 0.9667 | 0.9748 | 0.9968 | [[118, 2], [4, 116]] |
| Kết hợp hai nút | B — Chỉ RSSI | LogisticRegression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | [[120, 0], [0, 120]] |
| Kết hợp hai nút | B — Chỉ RSSI | RandomForestClassifier | 0.9458 | 0.9458 | 0.9084 | 0.9917 | 0.9482 | 0.9974 | [[108, 12], [1, 119]] |
| Kết hợp hai nút | B — Chỉ RSSI | HistGradientBoostingClassifier | 0.9250 | 0.9250 | 0.8696 | 1.0000 | 0.9302 | 0.9965 | [[102, 18], [0, 120]] |
| Kết hợp hai nút | C — CSI + RSSI + thời gian nhận gói | LogisticRegression | 0.9917 | 0.9917 | 1.0000 | 0.9833 | 0.9916 | 1.0000 | [[120, 0], [2, 118]] |
| Kết hợp hai nút | C — CSI + RSSI + thời gian nhận gói | RandomForestClassifier | 0.9917 | 0.9917 | 1.0000 | 0.9833 | 0.9916 | 1.0000 | [[120, 0], [2, 118]] |
| Kết hợp hai nút | C — CSI + RSSI + thời gian nhận gói | HistGradientBoostingClassifier | 0.9875 | 0.9875 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | [[120, 0], [3, 117]] |
| Kết hợp hai nút | Không dùng đặc trưng | Đối chứng lớp đa số | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | [[120, 0], [120, 0]] |

## Kết quả kiểm tra cuối

| Nguồn dữ liệu | Bộ đặc trưng | Mô hình | Độ chính xác | Độ chính xác cân bằng | Độ chuẩn xác | Độ bao phủ | F1 | ROC-AUC | Ma trận nhầm lẫn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nút 1 | A — Chỉ CSI | LogisticRegression | 0.5667 | 0.5667 | 0.6053 | 0.3833 | 0.4694 | 0.6021 | [[90, 30], [74, 46]] |
| Nút 1 | A — Chỉ CSI | RandomForestClassifier | 0.7542 | 0.7542 | 0.7798 | 0.7083 | 0.7424 | 0.7857 | [[96, 24], [35, 85]] |
| Nút 1 | A — Chỉ CSI | HistGradientBoostingClassifier | 0.8125 | 0.8125 | 0.8505 | 0.7583 | 0.8018 | 0.8357 | [[104, 16], [29, 91]] |
| Nút 1 | B — Chỉ RSSI | LogisticRegression | 0.6625 | 0.6625 | 0.6585 | 0.6750 | 0.6667 | 0.6733 | [[78, 42], [39, 81]] |
| Nút 1 | B — Chỉ RSSI | RandomForestClassifier | 0.8458 | 0.8458 | 0.7748 | 0.9750 | 0.8635 | 0.9211 | [[86, 34], [3, 117]] |
| Nút 1 | B — Chỉ RSSI | HistGradientBoostingClassifier | 0.8333 | 0.8333 | 0.7632 | 0.9667 | 0.8529 | 0.9424 | [[84, 36], [4, 116]] |
| Nút 1 | C — CSI + RSSI + thời gian nhận gói | LogisticRegression | 0.5958 | 0.5958 | 0.6162 | 0.5083 | 0.5571 | 0.5948 | [[82, 38], [59, 61]] |
| Nút 1 | C — CSI + RSSI + thời gian nhận gói | RandomForestClassifier | 0.8125 | 0.8125 | 0.7698 | 0.8917 | 0.8263 | 0.9015 | [[88, 32], [13, 107]] |
| Nút 1 | C — CSI + RSSI + thời gian nhận gói | HistGradientBoostingClassifier | 0.8625 | 0.8625 | 0.8425 | 0.8917 | 0.8664 | 0.9335 | [[100, 20], [13, 107]] |
| Nút 1 | Không dùng đặc trưng | Đối chứng lớp đa số | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | [[120, 0], [120, 0]] |
| Nút 2 | A — Chỉ CSI | LogisticRegression | 0.9458 | 0.9458 | 1.0000 | 0.8917 | 0.9427 | 0.9918 | [[120, 0], [13, 107]] |
| Nút 2 | A — Chỉ CSI | RandomForestClassifier | 0.9417 | 0.9417 | 1.0000 | 0.8833 | 0.9381 | 0.9852 | [[120, 0], [14, 106]] |
| Nút 2 | A — Chỉ CSI | HistGradientBoostingClassifier | 0.9458 | 0.9458 | 0.9908 | 0.9000 | 0.9432 | 0.9763 | [[119, 1], [12, 108]] |
| Nút 2 | B — Chỉ RSSI | LogisticRegression | 0.9583 | 0.9583 | 0.9435 | 0.9750 | 0.9590 | 0.9885 | [[113, 7], [3, 117]] |
| Nút 2 | B — Chỉ RSSI | RandomForestClassifier | 0.9000 | 0.9000 | 0.8380 | 0.9917 | 0.9084 | 0.9635 | [[97, 23], [1, 119]] |
| Nút 2 | B — Chỉ RSSI | HistGradientBoostingClassifier | 0.8958 | 0.8958 | 0.8322 | 0.9917 | 0.9049 | 0.9717 | [[96, 24], [1, 119]] |
| Nút 2 | C — CSI + RSSI + thời gian nhận gói | LogisticRegression | 0.9583 | 0.9583 | 1.0000 | 0.9167 | 0.9565 | 1.0000 | [[120, 0], [10, 110]] |
| Nút 2 | C — CSI + RSSI + thời gian nhận gói | RandomForestClassifier | 0.9667 | 0.9667 | 1.0000 | 0.9333 | 0.9655 | 0.9992 | [[120, 0], [8, 112]] |
| Nút 2 | C — CSI + RSSI + thời gian nhận gói | HistGradientBoostingClassifier | 0.9667 | 0.9667 | 1.0000 | 0.9333 | 0.9655 | 1.0000 | [[120, 0], [8, 112]] |
| Nút 2 | Không dùng đặc trưng | Đối chứng lớp đa số | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | [[120, 0], [120, 0]] |
| Kết hợp hai nút | A — Chỉ CSI | LogisticRegression | 0.9667 | 0.9667 | 1.0000 | 0.9333 | 0.9655 | 0.9994 | [[120, 0], [8, 112]] |
| Kết hợp hai nút | A — Chỉ CSI | RandomForestClassifier | 0.9708 | 0.9708 | 1.0000 | 0.9417 | 0.9700 | 0.9930 | [[120, 0], [7, 113]] |
| Kết hợp hai nút | A — Chỉ CSI | HistGradientBoostingClassifier | 0.9583 | 0.9583 | 1.0000 | 0.9167 | 0.9565 | 0.9921 | [[120, 0], [10, 110]] |
| Kết hợp hai nút | B — Chỉ RSSI | LogisticRegression | 0.9917 | 0.9917 | 0.9836 | 1.0000 | 0.9917 | 1.0000 | [[118, 2], [0, 120]] |
| Kết hợp hai nút | B — Chỉ RSSI | RandomForestClassifier | 0.9375 | 0.9375 | 0.8889 | 1.0000 | 0.9412 | 0.9996 | [[105, 15], [0, 120]] |
| Kết hợp hai nút | B — Chỉ RSSI | HistGradientBoostingClassifier | 0.9208 | 0.9208 | 0.8633 | 1.0000 | 0.9266 | 1.0000 | [[101, 19], [0, 120]] |
| Kết hợp hai nút | C — CSI + RSSI + thời gian nhận gói | LogisticRegression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | [[120, 0], [0, 120]] |
| Kết hợp hai nút | C — CSI + RSSI + thời gian nhận gói | RandomForestClassifier | 0.9875 | 0.9875 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | [[120, 0], [3, 117]] |
| Kết hợp hai nút | C — CSI + RSSI + thời gian nhận gói | HistGradientBoostingClassifier | 0.9750 | 0.9750 | 1.0000 | 0.9500 | 0.9744 | 1.0000 | [[120, 0], [6, 114]] |
| Kết hợp hai nút | Không dùng đặc trưng | Đối chứng lớp đa số | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | [[120, 0], [120, 0]] |

## Tệp kết quả và mô hình đã lưu

- `processed/baseline_v1/window_features.csv`: bảng ghép đặc trưng của hai nút.
- `dataset_node1.csv`, `dataset_node2.csv`, `dataset_fusion.csv`: ba bộ dữ liệu riêng, cùng nằm trong thư mục trên.
- `metrics.csv`: kết quả trên cả phần huấn luyện, kiểm tra trung gian và kiểm tra cuối.
- `predictions_test.csv`: toàn bộ dự đoán của phần kiểm tra cuối.
- `plots/`: ma trận nhầm lẫn, đường ROC và biểu đồ dự đoán theo thời gian cho từng cấu hình. Có thêm độ quan trọng đặc trưng của rừng ngẫu nhiên và hệ số hồi quy logistic sau chuẩn hóa. Hai loại này không phải bằng chứng về quan hệ nhân quả. HGB và mô hình đối chứng không cung cấp trực tiếp độ quan trọng đặc trưng nên không tạo giá trị thay thế.
- `models/baseline_v1/`: 30 mô hình đã lưu, gồm 27 mô hình được huấn luyện và 3 mô hình đối chứng.
- `models/baseline_v1/manifest.json`: phiên bản thư viện, danh sách đặc trưng đầu vào, thông tin kiểm tra quá trình huấn luyện và mã băm dữ liệu nguồn.

Tổng cộng có **90 dòng chỉ số, 7.200 dự đoán kiểm tra cuối và 108 biểu đồ PNG**. Các cột thông tin mô tả chỉ phục vụ đối chiếu; đầu vào mô hình bị giới hạn bằng danh sách đặc trưng cho phép.

## Kết quả xác minh

**Cả 4 kiểm tra độc lập đều đạt.** Đã nạp lại toàn bộ 30 mô hình, tái tạo các chỉ số và 7.200 dự đoán kiểm tra cuối. Khi đọc lại CSV, sử dụng `float_precision="round_trip"` để giữ nguyên độ chính xác của số thực.

Đã kiểm tra các tham số chuẩn hóa và số mẫu chỉ khớp với tập huấn luyện; ranh giới chia tập theo thời gian; việc ghép đúng cửa sổ giữa hai nút; danh sách đặc trưng đầu vào; mô hình đối chứng và các biểu đồ đã xuất. **Mã băm SHA-256 của cả 18 tệp dữ liệu gốc không thay đổi.**

## Nhận xét về kết quả thăm dò

Nút 2 và dữ liệu kết hợp hai nút nhìn chung cho kết quả tốt hơn Nút 1 trên phần dữ liệu giữ lại này.

Với bộ chỉ RSSI, hồi quy logistic kết hợp hai nút đạt độ chính xác cân bằng **0,991667** trên phần kiểm tra cuối. Vì vậy, điểm cao không chứng minh sự tách biệt chỉ đến từ tác động hiện diện lên CSI; RSSI và thông tin nhận gói có thể phản ánh điều kiện riêng của phiên thu.

Với CSI + RSSI + thời gian nhận gói, hồi quy logistic kết hợp hai nút đạt độ chính xác cân bằng **1,0** trên phần kiểm tra cuối và **0,991667** trên phần kiểm tra trung gian. Đây là quan sát thăm dò, không phải lựa chọn mô hình để triển khai. Không mô hình nào được chọn dựa trên điểm kiểm tra cuối.

Cần các phiên thu độc lập, lặp lại ở cả hai trạng thái để phân biệt ảnh hưởng của hiện diện với điều kiện riêng của phiên thu. Kết quả hiện tại chưa chứng minh hệ thống sẵn sàng sử dụng thực tế.

**Đây là đánh giá trên phần dữ liệu giữ lại theo thời gian trong cùng phiên thu, không phải kiểm chứng trên phiên thu độc lập.**

> Evaluation is same-session temporal holdout, not independent-session validation.
