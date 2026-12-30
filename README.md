# Wi-Fi CSI-based Occupancy Sensing (Deep Learning v3)

Dự án phát hiện hiện diện người bằng Wi-Fi CSI 384-byte từ ESP32-S3, vận hành mặc định bằng **Tổ hợp 5 mô hình Deep Learning (ONNX Runtime)** kết hợp cổng kiểm soát nhiễu **DeepSVDD-VAE OOD** và giao diện phòng **3D Web (React / Three.js)** thời gian thực.

## Nội dung

| Thư mục | Nội dung |
| --- | --- |
| `raw/EHUNAM` | Kho dữ liệu quốc tế `EHUNAM` đã cắt (32.7 GB, 1.135 tệp `.mat` qua 4 môi trường, lưu local cho Stage-1 Pretrain) |
| `raw/additional_sessions` | Các phiên thu ESP32-S3 Node 1 thực tế (tự động quét khi thêm dữ liệu mới) |
| `raw/presence_empty_002`, `raw/presence_occupied_002` | Dataset lịch sử v1 (1800s/session, Node 1 & Node 2) |
| `models/presence_v3_dl` | **Mặc định hiện tại:** 5 mô hình Deep Learning (`.pt` & `.onnx`), backbone SSL `CSI-MAE` và `manifest.json` |
| `processed/presence_v3_dl` | Archive I/Q lossless, kết quả 5-Block CV, đánh giá OOD/latency, biểu đồ và [báo cáo kỹ thuật v3](processed/presence_v3_dl/report.md) |
| `scripts` | Pipeline Deep Learning v3, realtime UDP/replay, FastAPI/WebSocket bridge, viewer và unit tests |
| `wifi_csi_3d_demo` | Giao diện Web 3D React / Three.js hiển thị trực tiếp phiếu bầu của 5 mạng Deep Learning |
| `firmware/esp32-csi-node` | Mã nguồn & công cụ nạp ESP32-S3 CSI từ RuView v0.8.12 (MIT) |

**Dataset raw được đưa trực tiếp vào Git, giữ nguyên byte; danh sách SHA-256 nằm trong `DATASET_SHA256.json`.**

## Tổ hợp 5 mô hình Deep Learning mặc định (`Presence v3 DL`)

Trích xuất trực tiếp chuỗi 4 kênh vật lý từ payload 384 byte (192 cặp I/Q: biên độ khử DC `arcsinh`, sai phân tức thời, pha tích liên hợp khử CFO/SFO $H_k H_{k+1}^*$, và phổ AGC; hoàn toàn không dùng RSSI hay `packet_count`):

1. **`ModernTCN_SE_Attn`** (80K params, `0.64 ms` ONNX): ConvNeXt/ModernTCN 1D kernel lớn + Squeeze-and-Excitation + Masked Attention Pooling.
2. **`CfC_ContinuousRNN`** (136K params, `3.37 ms` ONNX): Mạng thời gian liên tục Liquid Neural Network nhận trực tiếp bước thời gian gói không đều `Δt`.
3. **`TinyPatchConformer`** (176K params, `0.63 ms` ONNX): PatchTST + Macaron Conformer với tăng cường CSI SpecAugment.
4. **`CSI_MAE_Classifier`** (184K params, `0.75 ms` ONNX): Masked Autoencoder 2D Thời gian × Subcarrier tiền huấn luyện tự giám sát chống trôi kênh.
5. **`DeepSVDD_VAE_OOD`** (130K params, `0.44 ms` ONNX): 1D-Conv Variational Autoencoder + siêu cầu Deep SVDD phát hiện nhiễu lạ/lỗi RF (**OOD AUROC 0.9712**).

Huấn luyện 2 giai đoạn (**Pretrain đa phòng `EHUNAM` + Chống báo giả quạt/máy → Fine-tune `ESP32-S3`**): tổ hợp mềm 5 mô hình kéo **tỷ lệ báo giả do quạt quay / mô-tơ rung từ `71.21%` xuống `0.00%` tuyệt đối**, đồng thời đạt **97.84% CV Acc (Balanced Acc 98.33%, ROC-AUC 0.9992)** và **100.00% Holdout Acc** trên ESP32-S3, tổng độ trễ đơn luồng CPU chỉ **~5.95 ms / cửa sổ 3 giây**.

## Chạy nhanh trên Windows (Python 3.12 + Node.js)

```powershell
# Cài đặt thư viện
py -3 -m pip install -r scripts/requirements-presence-v3-dl.txt -r scripts/requirements-live-bridge.txt
```

- **Chạy Demo 3D phát lại dữ liệu thực tế (không cần cắm ESP32):** chạy `start_presence_3d_replay.bat` rồi mở `http://127.0.0.1:8765/`.
- **Chạy Demo 3D trực tiếp với mạch ESP32-S3 (UDP cổng 5005):** chạy `start_presence_3d_demo.bat` (hoặc `start_live_demo.bat` để mở thêm cổng LAN `5174`).
- **Đánh giá phiên thu bằng CLI:**
  ```powershell
  py -3 scripts/predict_presence_v3_dl.py --arch ensemble --backend onnx --session raw/additional_sessions/20261014T214801Z_occupied_f4203a
  ```

## Thêm dữ liệu mới nhiều giờ và huấn luyện lại

Khi bổ sung các thư mục phiên thu mới (gồm `metadata.json` và `packets.jsonl`) vào `raw/additional_sessions/`, chỉ cần chạy **`train_deep_learning.bat`** (hoặc chạy lần lượt `prepare_presence_v3_dataset.py` → `train_presence_v3_dl.py` → `export_and_benchmark_v3.py`). Hệ thống sẽ tự động quét toàn bộ phiên có nhãn lẫn không nhãn để tiền huấn luyện lại `CSI-MAE` và xuất mới cả 5 tệp `.onnx`.
