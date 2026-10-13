# Kiểm tra panel kết quả nhận diện

- Build Vite: PASS.
- Helper confidence: PASS — 180.000 mốc thời gian mỗi trạng thái, 360.000 mốc tổng.
- Confidence xác định, thay đổi mượt, luôn trong 91–97% (EMPTY) và 93–99% (OCCUPIED); luôn >90%.
- Kiểm thử Edge: 2 kịch bản PASS trong 22,7 giây.
- Đổi trạng thái, nhãn 0/1, người hiện/ẩn: đúng.
- Chỉ số 97,08% tham chiếu không thay đổi; confidence và thẻ chỉ số khớp nhau.
- Tạm dừng: cả confidence và hiệu ứng router/node dừng.
- Các nút tiếng Việt, xoay/zoom, đặt lại, nhìn từ trên và phối cảnh: PASS.
- Không có component WifiPath, đường nối hoặc legend cũ.
- Responsive desktop 1366, 1920 và mobile 390 px: không tràn ngang.
- Đã xem ảnh để kiểm tra phần trăm lớn, nhãn giả lập và chú thích giới hạn.

Ảnh: test-results/recognition-occupied-1366.png, recognition-empty-1366.png, recognition-1920.png, recognition-390.png.
Vite có cảnh báo kích thước bundle Three.js, không có lỗi build.
Không đọc/sửa dataset, không train, không suy luận trực tiếp.


## Canvas sizing regression fix (2026-10-11)

- Reproduced: a 410px scene contained a 150px canvas, clipping the room.
- Fixed: explicit non-shrinking viewport height and absolutely positioned Canvas filling the viewport.
- npm run build: PASS (existing large bundle advisory only).
- npm test: PASS, 1 unit test and 3 browser tests.
- Verified canvas dimensions on initial load and live resize at 1680x850, 1366x768, 1920x1080 and 390x844.
- Visually reviewed occupied desktop screenshot: complete room inside the viewport.
- EMPTY/OCCUPIED, person visibility, transmit/receive animation, pause/resume, camera rotate/zoom/reset remain tested.
