# Kiểm tra ESP → UDP laptop

- Không dùng SSH tiếp sau khi người dùng yêu cầu bỏ qua.
- IP laptop: 192.168.1.239; ESP: 192.168.1.137; cổng serial: COM3.
- HTTP GET /ota/status xác nhận firmware 0.8.12, build Sep 28 2026 16:42:24.
- Source tham chiếu công khai: https://github.com/ruvnet/RuView/tree/a1ca023ee872683d160250d47ae3d4d228af55a0/firmware/esp32-csi-node/main . Đây là source upstream, chưa xác minh trùng binary trên ESP.
- serial_onboarding_protocol.c định nghĩa HELLO: RUVIEW_HELLO_V1 <32-hex-nonce>.
- CONFIG: RUVIEW_CONFIG_V1 <cùng-nonce> 1 192.168.1.239 5005 KEEP KEEP.
- Source quy định CONFIG lưu target_ip/target_port/node_id vào NVS, giữ Wi-Fi và tự reboot; nonce hiệu lực 60 giây.
- Chỉ gửi HELLO. Không có HELLO_OK. Thao tác ghi timeout với pyserial cả DTR/RTS false và true; đọc log vẫn được. Không gửi CONFIG; chưa đổi destination. Giá trị gần nhất được log xác nhận: 192.168.1.89:5005.
- Receiver bind thành công 0.0.0.0:5005, đo 35.006889 giây: 0 UDP, 0 CSI, 0 CSI 384B, 0 packet/s. Không có source/node quan sát được qua UDP. Malformed đếm 0 nhưng không đánh giá được chất lượng khi không có dữ liệu.
- Receiver decoder kiểm tra bằng packet tổng hợp 128/256/384B, header thiếu và sai độ dài: PASS. Không trộn payload, header 20B, node byte4, RSSI/noise signed byte16/17.
- Firewall cả ba profile bật; truy vấn rule chi tiết bị Windows Access is denied. Chưa tạo rule. Chưa chứng minh UDP bị firewall chặn.
- Chưa build/flash/erase/reset factory, chưa sửa raw, chưa train/inference hay nối web.

## Bước tiếp theo

Xác định cổng UART/console nhận lệnh của board. Nếu board có cổng USB thứ hai ghi UART/COM, thử cổng đó rồi kiểm tra HELLO; không được tự gửi CONFIG khi chưa có HELLO xác minh node/config. Việc USB Serial/JTAG đọc log được không chứng minh firmware đọc stdin từ cổng này.

Nếu cần mở firewall, chạy PowerShell với quyền Administrator, chỉ cho ESP gửi tới UDP 5005 của laptop:

```powershell
New-NetFirewallRule -DisplayName "CSI Node1 UDP 5005" -Direction Inbound -Action Allow -Protocol UDP -LocalPort 5005 -LocalAddress 192.168.1.239 -RemoteAddress 192.168.1.137 -Profile Any
```

Rule này không khắc phục destination sai. Chỉ đo lại sau khi cấu hình ESP được xác nhận.
