# Hướng dẫn Vận hành Hệ thống Nhận diện Hiện diện 3D Thực tế (ESP32-S3 + Deep Learning v3)

Hệ thống chạy trực tiếp bằng **Tổ hợp 5 mô hình Deep Learning + Cổng gác OOD `DeepSVDD_VAE_OOD` (`.onnx`, chỉ `3.55 MB`)** với độ trễ `~5.95 ms / cửa sổ 3 giây` trên CPU, đã được tiền huấn luyện chống báo giả do quạt/máy móc trên `EHUNAM` và tinh chỉnh cho mạch **ESP32-S3**.

---

## 1. Kiến trúc mạng & Vai trò của 2 địa chỉ IP

Để hệ thống hoạt động trên bất kỳ mạng Wi-Fi nào (ví dụ dải `192.168.0.x` hoặc `192.168.1.x`), chỉ có **2 thông số mạng** nằm gọn trong file [network_config.json](file:///d:/Wi-Fi-CSI-v2/network_config.json):

```json
{
  "laptop_ip": "auto",
  "udp_port": 5005,
  "esp32_ip": "auto",
  "com_port": "COM5",
  "wifi_ssid": "TOTO",
  "node_id": 1,
  "ping_hz": 10
}
```

1. **`laptop_ip` (IP Wi-Fi của Laptop — để `"auto"` sẽ tự nhận, ví dụ `192.168.0.6`):**
   - Mạch **ESP32-S3** kết nối vào cùng Wi-Fi **2.4 GHz** với Laptop và bắn các gói UDP CSI 384-byte (`magic = 0xC5110001`) về địa chỉ `laptop_ip:5005`.
   - Khi bạn đổi sang mạng Wi-Fi mới hoặc đổi Laptop (làm IP Laptop thay đổi), bạn cần cắm cáp USB nạp lại Wi-Fi + `laptop_ip` mới xuống bộ nhớ NVS của mạch ESP32-S3 (Bước 2 bên dưới).
2. **`esp32_ip` (IP của mạch ESP32-S3 do Router cấp — để `"auto"` sẽ tự bắt):**
   - Ngay khi mạch ESP32-S3 gửi gói UDP đầu tiên về cổng `5005`, Laptop sẽ **tự động bắt địa chỉ IP thực tế của mạch** và kích hoạt bộ bắn xung ICMP Ping `10 Hz` thuần Windows (`iphlpapi.dll`, không cần quyền Admin) để duy trì tốc độ thu ổn định `~28–45 gói / 3 giây`.
   - Nếu muốn chỉ định cố định, bạn có thể điền trực tiếp IP (ví dụ `"192.168.0.105"`) vào [network_config.json](file:///d:/Wi-Fi-CSI-v2/network_config.json).

---

## 2. Cách nạp Wi-Fi & IP mới cho ESP32-S3 và mở Firewall (Chỉ làm 1 lần khi đổi mạng)

### Bước 2.1 — Mở Windows Firewall cho cổng UDP `5005` (Chạy 1 lần bằng Administrator)
Mở **PowerShell (Run as Administrator)** tại thư mục repo và chạy:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\allow_lan_demo.ps1
```
Lệnh này mở cổng **UDP `5005`** (nhận gói CSI từ ESP32-S3 trong mạng nội bộ `LocalSubnet`) và **TCP `5174`, `8765`** (xem giao diện 3D trên Laptop hoặc Điện thoại cùng Wi-Fi).

### Bước 2.2 — Cài đặt Wi-Fi & IP Laptop xuống mạch ESP32-S3 (`COM5`)
Cắm cáp USB của mạch ESP32-S3 vào Laptop, sau đó bấm đúp chạy:
- **[setup_esp32_network.bat](file:///d:/Wi-Fi-CSI-v2/setup_esp32_network.bat)** *(Menu tiếng Việt từng bước)*

Hoặc chạy trực tiếp bằng dòng lệnh:
```powershell
py -3 scripts\setup_esp32_network.py --provision --port COM5 --ssid "TEN_WIFI_2.4GHZ" --password "MAT_KHAU_WIFI" --verify-udp 8
```
Công cụ sẽ tự động:
1. Dò IP Wi-Fi hiện tại của Laptop (ví dụ `192.168.0.6`).
2. Nạp `SSID`, `Password`, `target_ip = <IP_Laptop>`, `target_port = 5005`, `node_id = 1` vào phân vùng NVS `0x9000` của ESP32-S3 (giữ nguyên hoàn toàn firmware trên mạch, và **không lưu mật khẩu Wi-Fi ra file trên máy tính**).
3. Đọc IP của ESP32-S3 khi mạch khởi động và kiểm tra thu gói CSI 384-byte trực tiếp trong 8 giây.

> **Mẹo điền tay nhanh (khi mạch đã nạp sẵn Wi-Fi):** Bạn chỉ cần mở [network_config.json](file:///d:/Wi-Fi-CSI-v2/network_config.json) bằng Notepad hoặc chạy:
> ```powershell
> py -3 scripts\setup_esp32_network.py --set-esp-ip 192.168.0.105 --set-laptop-ip auto --status
> ```

---

## 3. Khởi động Hệ thống Nhận diện 3D Thời gian thực

Sau khi mạch ESP32-S3 đã nối Wi-Fi (có thể rút khỏi Laptop và cắm sạc dự phòng / củ sạc USB 5V đặt ở góc phòng, cách Router Wi-Fi 2–5 mét):

### Cách 1 — Chạy trực tiếp 1 cửa sổ gọn nhẹ (Khuyên dùng)
Bấm đúp chạy **[start_presence_3d_demo.bat](file:///d:/Wi-Fi-CSI-v2/start_presence_3d_demo.bat)** rồi mở trình duyệt tại:
- Trên Laptop: **http://127.0.0.1:8765/**
- Trên Điện thoại (cùng Wi-Fi): **`http://<IP_Laptop>:8765/`** (ví dụ `http://192.168.0.6:8765/`)

### Cách 2 — Chạy nền kèm Vite Dev Server (`5174`)
- Khởi động: bấm đúp **[start_live_demo.bat](file:///d:/Wi-Fi-CSI-v2/start_live_demo.bat)** $\rightarrow$ mở **http://127.0.0.1:5174/** (hoặc `http://<IP_Laptop>:5174/` trên điện thoại).
- Dừng sạch tiến trình nền: bấm đúp **[stop_live_demo.bat](file:///d:/Wi-Fi-CSI-v2/stop_live_demo.bat)**.

### Cách 3 — Chạy thử Giao diện 3D & 5 Mô hình DL khi chưa cắm mạch (Replay Mode)
- Bấm đúp **[start_presence_3d_replay.bat](file:///d:/Wi-Fi-CSI-v2/start_presence_3d_replay.bat)** $\rightarrow$ mở **http://127.0.0.1:8765/**.

---

## 4. Ý nghĩa các trạng thái trên Giao diện 3D

- **`CSI LIVE` + `ĐANG THU TÍN HIỆU` (`CALIBRATING`):** 5 cửa sổ đầu tiên (~15 giây đầu) hoặc khi cửa sổ 3 giây có `< 20` gói CSI 384B.
- **`KHÔNG CÓ NGƯỜI` (`EMPTY`) / `CÓ NGƯỜI` (`OCCUPIED`):** Kết quả tổ hợp từ 5 mạng Deep Learning (`ModernTCN-SE`, `CfC Liquid`, `PatchConformer`, `CSI-MAE`, `DeepSVDD-VAE`), xác nhận ổn định qua bộ lọc đa số cửa sổ liên tiếp. Nhiễu quạt quay / rung máy móc được ép về `KHÔNG CÓ NGƯỜI`.
- **`TÍN HIỆU NGOÀI PHÂN BỐ` (`OOD`):** Khi `ood_score > ood_threshold` từ `DeepSVDD_VAE_OOD` (ví dụ cục phát Wi-Fi hoặc mạch ESP32 vừa bị xê dịch vị trí mạnh hoặc nhiễu RF bão hòa) — giao diện sẽ cảnh báo rõ và xóa trạng thái ổn định để tránh báo sai.
- **`MẤT TÍN HIỆU` (`OFFLINE`):** Không nhận được gói UDP CSI 384B hợp lệ trong `>= 6 giây`.

---

## 5. Bảng xử lý nhanh sự cố thực tế

| Hiện tượng | Nguyên nhân phổ biến | Cách khắc phục ngay |
| :--- | :--- | :--- |
| Giao diện báo `CSI OFFLINE` dù mạch sáng đèn | 1. Windows Firewall chặn UDP `5005`<br/>2. IP Laptop bị DHCP đổi mới<br/>3. Nhập nhầm mật khẩu Wi-Fi (chữ `O` và số `0`) hoặc chọn nhầm băng tần `5 GHz` | 1. Chạy `scripts\allow_lan_demo.ps1` bằng Administrator<br/>2. Cắm mạch vào `COM5` và chạy lại `setup_esp32_network.bat` (chỉ dùng Wi-Fi **2.4 GHz**) |
| Nhận được gói nhưng `< 20 packet / 3 giây` (`CHẤT LƯỢNG CSI THẤP`) | Router đặt quá xa (`RSSI < -75 dBm`) hoặc nhiễu kênh nặng | Đặt mạch ESP32-S3 cách Router 2–6 m (`RSSI` lý tưởng `-25` đến `-65 dBm`) |
| Điện thoại cùng Wi-Fi không mở được trang 3D | Router bật *AP Isolation / Client Isolation* hoặc chưa mở Firewall `5174`/`8765` | Chạy `scripts\allow_lan_demo.ps1` (Admin) và tắt *AP Isolation* trên Router |
