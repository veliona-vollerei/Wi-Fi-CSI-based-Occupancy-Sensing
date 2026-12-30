# Báo cáo Huấn luyện 2 Giai đoạn (EHUNAM Multi-Room Pretrain + Chống Báo Giả Quạt/Máy → Fine-tune ESP32-S3)

> **Phương pháp luận (Hướng 1):** Toàn bộ 5 kiến trúc Deep Learning được tiền huấn luyện trên kho dữ liệu quốc tế **`EHUNAM` (`raw/EHUNAM/`, 32.7 GB, 1.134 phiên đo hợp lệ qua 4 môi trường thực tế)** kết hợp chương trình dạy **kháng báo giả do cánh quạt quay / mô-tơ máy móc rung**, sau đó tinh chỉnh (Fine-tune) có bộ đệm chống quên sang phần cứng **ESP32-S3 Node 1** thực tế của repo.

---

## 1. Kho Dữ Liệu Tiền Huấn Luyện `EHUNAM` & Mô Hình Vật Lý Nhiễu Quạt/Máy

1. **Chuẩn hóa 32.7 GB `EHUNAM` về không gian vật lý ESP32-S3 (`scripts/prepare_ehunam_pretrain.py`):**
   - Quét toàn bộ `1.135` tệp `.mat` trong `raw/EHUNAM/` (tự động loại bỏ 1 tệp bị cụt byte khi cắt archive), trích xuất **5.315 cửa sổ CSI 3 giây** nén thành `ehunam_pretrain_corpus.npz` (`39.36 MB`) trải trên **4 môi trường** (*Basement Room, Classroom, Laboratory, Storage Room*) và **7 chiến dịch đo** (`MC1_01A..MC1_05`).
   - Lọc bỏ toàn bộ sóng mang rỗng, pilot và cột hằng số metadata của Nexmon theo `Subcarrier.m`; hạ nhịp lấy mẫu từ 800–1000 Hz xuống nhịp UDP thực tế của ESP32-S3 (`28–46` gói / 3 giây); nội suy phức `(real, imag)` về `192` cặp subcarrier và căn chỉnh trung vị biên độ mỗi phiên về thang `int8` của ESP32-S3 (`15.5`).
2. **Dạy chống báo giả do quạt / máy móc (`synthesize_fan_machine_iq` trong `scripts/csi_tensor_v3.py`):**
   - Mô phỏng 3 chế độ vi-Doppler cơ học bậc 1 chồng trực tiếp lên sóng phức I/Q của phòng trống (`EMPTY`) tại đúng dấu thời gian gói không đều `ts_ns` (giữ nguyên hiện tượng gập phổ aliasing ở 10–16 Hz) và gán nhãn **`target = 0 (KHÔNG CÓ NGƯỜI)`**:
     - *Chế độ 0:* Cánh quạt điện quay nhanh (tần số cánh quét `12–45 Hz` kèm họa âm bậc 2, 3).
     - *Chế độ 1:* Quạt cây đảo đầu / cánh đảo gió điều hòa (`15–38 Hz` điều biến biên độ chu kỳ chậm `0.08–0.16 Hz`).
     - *Chế độ 2:* Mô-tơ / máy nén rung cơ học dải hẹp (`3.5–9.5 Hz`).

---

## 2. Kết Quả Stage 1 — Tiền Huấn Luyện Đa Phòng Trên `EHUNAM` (`7.049` Cửa Sổ)

- **Stage 1A (Tự giám sát `CSI-MAE`):** Huấn luyện che 50% patch 2D Thời gian × Subcarrier trên **7.049 cửa sổ** (`5.315` cửa sổ `EHUNAM` + `1.734` cửa sổ ESP32 ngoại phiên), giảm sai số tái tạo Masked MSE từ **`0.4018 → 0.1286`** (giảm 68%).
- **Stage 1B (Pretrain cả 5 backbone trên 4 phòng `EHUNAM` + Nhiễu quạt/máy — `5.734` train / `781` val):**

| Mô hình | Số tham số | `EHUNAM` 4-Room Val Acc | `EHUNAM` Val Bal. Acc | `EHUNAM` Val ROC-AUC | Tỷ lệ Kháng Quạt/Máy (Stage 1) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **`ModernTCN_SE_Attn`** | 80,307 | **98.46%** | **98.32%** | 0.9939 | **99.38%** |
| **`CfC_ContinuousRNN`** | 136,131 | 97.57% | 97.68% | **0.9983** | 96.30% |
| **`TinyPatchConformer`** | 176,258 | 97.95% | 97.91% | 0.9965 | 98.77% |
| **`CSI_MAE_Classifier`** | 184,206 | 94.11% | 94.03% | 0.9898 | 98.77% |
| **`DeepSVDD_VAE_OOD`** | 130,290 | 98.21% | 98.19% | 0.9968 | 96.91% |

---

## 3. Kết Quả Stage 2 — Tinh Chỉnh Cho Mạch `ESP32-S3` & Kháng Báo Giả Quạt/Máy

Đánh giá bằng **5-Block Temporal Cross-Validation** trên dữ liệu ESP32-S3 Node 1 (`464` cửa sổ thực) đồng thời kiểm tra trên **328 cửa sổ phòng trống ESP32 độc lập có nhiễu quạt/máy** (tạo nghiêm ngặt từ các cửa sổ `EMPTY` của tập test từng fold với tần số chưa từng gặp):

| Mô hình | ESP32 5-Block CV Acc | CV Bal. Acc | CV ROC-AUC | Holdout Block-4 Acc | **Tỷ lệ Báo Giả Quạt/Máy (FPR ↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Đối chứng: Train từ đầu KHÔNG có EHUNAM/Anti-Fan* | — | — | — | — | **71.21%** *(Báo nhầm nặng)* |
| **1. `ModernTCN_SE_Attn`** | 96.54% ± 3.32% | 97.06% | 0.9938 | **100.00%** | **0.30%** |
| **2. `CfC_ContinuousRNN`** | 96.97% ± 3.03% | 97.39% | 0.9952 | 98.92% | **0.00%** |
| **3. `TinyPatchConformer`** | 93.75% ± 3.99% | 93.93% | 0.9840 | 94.62% | **0.00%** |
| **4. `CSI_MAE_Classifier`** | 95.45% ± 5.03% | 96.50% | **0.9997** | **100.00%** | **0.00%** |
| **5. `DeepSVDD_VAE_OOD`** | **97.41% ± 1.89%** | 97.31% | 0.9908 | 96.77% | **0.30%** |
| **`Presence_v3_DL_Ensemble` (Tổ hợp 5 Model)** | **97.84% ± 2.38%** | **98.33%** | **0.9992** | **100.00% (93/93)** | **0.00% (Kháng 100%)** |

**Nhận xét cốt lõi:**
- Mô hình đối chứng không qua chương trình chống nhiễu cơ học bị **báo giả tới `71.21%`** khi phòng trống có sóng phản xạ tuần hoàn của quạt/mô-tơ (do năng lượng biến thiên biên độ cao tương đương có người).
- Sau quy trình **Pretrain đa phòng `EHUNAM` + Anti-Fan → Fine-tune ESP32-S3**, tổ hợp 5 mô hình **`Presence_v3_DL_Ensemble` kéo tỷ lệ báo giả quạt/máy từ `71.21%` xuống `0.00%` tuyệt đối**, trong khi vẫn đạt **`97.84% CV Accuracy` (`98.33% Balanced Accuracy`, `0.9992 ROC-AUC`)** và **`100.00%` trên khối kiểm tra cuối (`Block 4`)**.
- Trên tập trôi kênh 30 phút `v1 Node 1` (`1.200` cửa sổ), **`CSI_MAE_Classifier`** tiếp tục dẫn đầu với **`100.00%` Val / `99.58%` Test (AUC `1.0000`)** và **`64.69%` Cross-Session Balanced Accuracy**.

---

## 4. Hiệu Năng Xuất ONNX Runtime Đơn Luồng & Phát Hiện OOD

| Mô hình | Kích thước `.onnx` | Sai lệch `|P_torch - P_onnx|` | PyTorch CPU (1 thread) | **ONNX Runtime (1 thread)** | **OOD AUROC** |
| :--- | ---: | :---: | ---: | ---: | :---: |
| **`ModernTCN_SE_Attn`** | 345.8 KB | `1.19e-07` | 1.85 ms | **0.63 ms** | 0.9103 |
| **`CfC_ContinuousRNN`** | 1,273.3 KB | `1.19e-07` | 15.06 ms | **3.57 ms** | 0.6940 |
| **`TinyPatchConformer`** | 758.0 KB | `1.19e-07` | 1.99 ms | **0.58 ms** | 0.3275 |
| **`CSI_MAE_Classifier`** | 645.2 KB | `1.19e-07` | 1.21 ms | **0.73 ms** | 0.6859 |
| **`DeepSVDD_VAE_OOD`** | 524.8 KB | `1.19e-07` | 1.36 ms | **0.44 ms** | **0.9712 (Gác cổng OOD chính)** |

- Tổng thời gian suy luận đồng thời cả 5 mạng trong `Presence_v3_DL_Ensemble` qua ONNX Runtime chỉ mất **`5.95 ms / cửa sổ 3.000 ms`**.
- Nhánh gác cổng OOD của tổ hợp dùng trực tiếp `ood_score` từ **`DeepSVDD_VAE_OOD`** (**OOD AUROC tăng lên `0.9712`**).

---

## 5. Lệnh Vận Hành & Huấn Luyện Lại

```powershell
# Chạy lại toàn bộ quy trình (tự nạp kho nén ehunam_pretrain_corpus.npz + dữ liệu ESP32 mới)
.\train_deep_learning.bat

# Chạy Demo phòng 3D phát lại hoặc kết nối trực tiếp ESP32-S3
.\start_presence_3d_replay.bat
.\start_presence_3d_demo.bat
```
