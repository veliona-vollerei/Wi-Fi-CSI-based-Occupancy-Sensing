# Web 3D realtime Node 1

Chỉ chạy local trên laptop. Dữ liệu live chưa có nhãn; EMPTY chưa được xác nhận độc lập. Không tuyên bố production accuracy.

## Khởi động / dừng

- start_live_demo.bat: khởi động supervisor, API/inference + traffic generator và Vite. Chạy lần nữa không tạo process trùng.
- stop_live_demo.bat: yêu cầu API dừng generator/receiver và đóng log, rồi dừng Vite do launcher sở hữu. Không kill process theo tên hoặc theo port bất kỳ.
- Web: http://127.0.0.1:5174/
- Status: http://127.0.0.1:8765/api/status
- WebSocket: ws://127.0.0.1:8765/ws
- Control launcher: localhost8764, không expose ra LAN.

Laptop cần giữ alias192.168.1.89/24, IP chính192.168.1.239 và ESP192.168.1.137. Launcher không sửa mạng/firewall/firmware. Nếu alias mất sau reboot, chạy lại script add_ip_alias.ps1 bằng Administrator đã chuẩn bị trước đó.

API chạy một phiên demo tối đa1200window3s (~1giờ); sau đó dừng thu và yêu cầu khởi động lại. Lúc startup thu20window đủpacket (~60giây) để kiểm tra phân bố; không prediction trong giai đoạn này. Đây là demo chưa có nhãn, không gán nhãn từ hình người trên web.

## Pipeline dùng chung

scripts/realtime_node1.py vẫn dùng nguyên viewer.amplitude/window_features đã xác minh bằng manifest và replay6window raw. main nhận callback on_window/on_status và stop_event; CLI/API dùng cùng mã, không đọc lại CSV, không duplicate feature.
Model chính: Node1__A_CSI_only__HistGradientBoostingClassifier.joblib. Nguyên saved pipeline, không fit/scaler mới. RF/LR chỉ ghi diagnostic cũ, không tự chọn model.
Traffic WindowsIcmp/run_schedule từ C:/Users/dinht/ruview-traffic/windows_traffic.py: ICMP64B 10/s. Receiver lọc source.137, node1,384B. Không ghi rawCSI.

## Trạng thái

- CALIBRATING/thiếu24packet: không prediction và không hiển thị EMPTY/OCCUPIED đáng tin.
- Stable state chỉ có sau3window IN_RANGE, majority2/3. Scene/tiêu đề theo stable_state; prediction cửa sổ hiện tại hiển thị riêng.
- Confidence cửa sổ=max(predict_proba). Phần xác suất trạng thái ổn định dùng probability của lớp stable, có thể khác lớp hiện tại; nhãn giao diện phân biệt rõ.
- OOD: cảnh báo, xóa stable/person; probability chỉ để chẩn đoán. OOD policy giữ nguyên train_range_plus_both_class_tukey_1.5iqr_v1.
- Khi không có CSI384B hợp lệ>=6giây, backend chuyển OFFLINE, xóa probabilities/stable. Client cũng watchdog6giây nếu không có WebSocket update. Heartbeat WebSocket mỗi250ms không làm mới tuổi packet/window.
- MODEL ERROR/TRAFFIC ERROR: không giữ trạng thái cũ.
- Node2 chỉ minh họa màu xám, chưa kết nối; Node1 pulse theo sequence window thật. Pause chỉ dừng hoạt cảnh, không dừng inference.

## File

- scripts/live_bridge.py: FastAPI, WebSocket, callback hub và watchdog.
- scripts/live_demo_manager.py: lifecycle process local, shutdown bearer token chỉ trong memory/env process.
- Web: App.jsx, RecognitionPanel.jsx, Controls.jsx, Scene.jsx, EspNode.jsx, useLive.js, styles.css.
- Module confidence giả cũ đã xóa khỏi source và test.x
- Không hiển thị Fusion97.08% hoặc accuracy giả. Không Math.random trong production source.
- Log: analysis/live_demo/*.log; predictions vẫn append analysis/realtime_inference/predictions_live.csv; từng run có calibration/report như CLI.

## Kiểm tra

- npm run build: PASS (chỉ advisory bundle lớn của Three.js).
- Python:4test bridge +6test CLI PASS.
- Playwright:2test PASS: các trạng thái, probabilities đúng payload fixture, stale6s, OOD, errors, sparse packet, camera rotate/zoom/reset, responsive canvas.
- REST/WebSocket no-CSI được test bằng worker tắt; ngắt cập nhật được mô phỏng trong bridge/browser test, KHÔNG rút ESP vật lý.
- Đã start thật, nhận Node1 ~29–30packet/window và prediction/probability thật. Có OOD thật trong phiên đầu; web cảnh báo đúng, không ép về OCCUPIED.
- Đã kiểm tra chạy start lần2 không nhân process, stop sạch các port rồi start lại thành công. Đã xem ảnh actual-live.png từ backend thật.

Nếu cần cài thêm bridge: py -3 -m pip install -r scripts/requirements-live-bridge.txt (môi trường CLI hiện tại đã có các dependency).


Cập nhật hiển thị: OOD vẫn xóa stable_state, nhưng nếu prediction hiện tại=1 thì scene hiện người mờ với nhãn 'OOD · Chưa xác nhận' theo yêu cầu người dùng. Không hiện người khi thiếu packet, offline hoặc model/traffic error. Panel thêm window sequence, timestamp, tuổi packet và4feature thật; không tạo biến động giả. Build,4test bridge và2test browser PASS. Đã sửa restart Windows TIME_WAIT bằng socket reuse kèm khóa process độc quyền.


## Phone access on the same Wi-Fi

Open http://192.168.1.239:5174/ on the phone while the laptop demo is running. The launcher now listens on all IPv4 interfaces; Windows Firewall permits TCP 5174 only from LocalSubnet on Wi-Fi. The browser uses the same host for /ws; Vite forwards only this live stream to the local backend. API port 8765 and launcher control remain loopback-only. This is LAN access, not Internet hosting.

If the firewall rule needs reinstalling, run scripts/allow_lan_demo.ps1 as Administrator. If the laptop DHCP IP changes, use the new Wi-Fi IP. Keep the laptop awake. Build and UI tests passed; HTTP and real WebSocket were verified through the LAN IP.
