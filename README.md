# Wi-Fi CSI-based Occupancy Sensing

Dự án nghiên cứu phát hiện hiện diện người bằng Wi-Fi CSI từ ESP32-S3, gồm dataset, phân tích, baseline và web minh họa 3D kết nối inference Node 1.

## Nội dung

| Thư mục | Nội dung |
| --- | --- |
| raw/presence_empty_002 | Session EMPTY, Node 1 và Node 2 |
| raw/presence_occupied_002 | Session OCCUPIED, Node 1 và Node 2 |
| processed/baseline_v1 | Window features, metrics, prediction, biểu đồ và báo cáo |
| models/baseline_v1 | Model đã train và manifest |
| scripts | Viewer, phân tích, baseline, realtime và test |
| wifi_csi_3d_demo | Web React / Three.js |
| analysis | Báo cáo kiểm tra UDP, traffic và dữ liệu live |
| firmware/esp32-csi-node | Mã nguồn & công cụ nạp ESP32-S3 CSI từ RuView v0.8.12 (MIT) |

**Dataset raw được đưa trực tiếp vào Git, không phải link tải ngoài.** File raw giữ nguyên byte; danh sách SHA-256 nằm trong `DATASET_SHA256.json`. Không đưa thư viện cài sẵn, build output hoặc log tiến trình tạm lên Git.

## Dataset và đánh giá

- Hai labeled interval, mỗi session 1800 giây.
- Feature analysis / baseline: CSI payload 384 byte, window 3 giây không chồng lấn.
- Không trộn vector CSI 128 / 256 / 384 byte.
- Split thời gian trong mỗi label: train 60%, validation 20%, test 20%; không shuffle.
- CSI pair index không được diễn giải là tần số subcarrier thực.
- Dataset hiện có chứa địa chỉ IP LAN và metadata thu thập.

**Evaluation is same-session temporal holdout, not independent-session validation.**

Đây là baseline thăm dò, chưa production-ready. Dữ liệu realtime chưa có nhãn không được dùng để báo cáo accuracy.

## Chạy trên Windows

Python 3.12 và Node.js/npm là các điều kiện cần.

Viewer:

```powershell
py -3 -m pip install -r scripts/requirements-csi-viewer.txt
py -3 -m streamlit run scripts/csi_viewer.py
```

Web:

```powershell
cd wifi_csi_3d_demo
npm ci
npm run build
npm run dev -- --host 127.0.0.1 --port 5174
```

Realtime: đọc [README_LIVE_DEMO.md](README_LIVE_DEMO.md) và [hướng dẫn CLI](scripts/README_realtime_node1.md). Cấu hình hiện tại phụ thuộc đường dẫn Windows, model đã lưu, IP mạng LAN và traffic generator gốc tại `C:/Users/dinht/ruview-traffic`; clone repo chưa tự cấu hình các thành phần này.

Không thay đổi firmware hoặc train lại khi khởi động demo. Confidence lấy từ model thật; dữ liệu OOD chỉ dùng chẩn đoán.
