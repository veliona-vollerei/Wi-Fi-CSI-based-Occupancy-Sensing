# Demo 3D Wi-Fi CSI — kết quả nhận diện minh họa

## Chạy trên Windows
```bat
cd /d D:\wifi_presence_dataset\wifi_csi_3d_demo
npm install
npm run dev
```
Cần mạng để cài dependency lần đầu. Demo dùng geometry nội bộ, không backend, không đọc raw hoặc model.

## Chức năng
- EMPTY / Không có người và OCCUPIED / Có người.
- Tạm dừng / Tiếp tục: dừng/chạy cả hoạt cảnh và độ tin cậy giả lập.
- Đặt lại góc nhìn, Nhìn từ trên, Góc phối cảnh. Kéo chuột để xoay, cuộn để zoom.
- Một phòng, router phát vòng sóng, hai node có pulse thu CSI, người ở trạng thái OCCUPIED.
- Không có đường nối thiết bị hay tia phản xạ.
- Panel Kết quả nhận diện: trạng thái, nhãn, độ tin cậy, chỉ số tham chiếu, trạng thái thiết bị và 4 thẻ chỉ số.

## Hai loại chỉ số khác nhau
Độ tin cậy hiện tại là số giả lập, không phải xác suất từ mô hình. Hàm xác định trong src/data/confidence.js tạo các mốc theo mỗi giây rồi nội suy smoothstep. UI cập nhật 100 ms để chuyển tiếp mượt.
EMPTY: giới hạn 91–97%; OCCUPIED: 93–99%. Không dùng số ngẫu nhiên. Đồng hồ chung với scene dừng khi Pause.

97,08% là độ chính xác cân bằng tham chiếu: Fusion CSI-only, RandomForestClassifier, tập test của baseline_v1 đã thực hiện trước đó. Hằng số được ghi trong mã demo; không đọc dataset/model.
Đánh giá trước đó là giữ lại theo thời gian trong cùng phiên thu, không phải phiên độc lập. Không diễn giải thành hiệu quả triển khai thực tế.

Trạng thái do người xem chọn. Demo không đo CSI hoặc suy luận trực tiếp.
Mô hình minh họa nguyên lý Wi-Fi CSI, không phải mô phỏng vật lý sóng RF chính xác.

## Kiểm tra
```bat
npm run build
npm test
```
Test helper bao phủ 1.800 giây ở bước 0,01 giây cho mỗi trạng thái. Test trình duyệt bằng Edge trên Windows: đổi trạng thái, confidence, pause/play, camera, nhãn tiếng Việt, không có đường truyền và responsive.
Ảnh ở test-results/, báo cáo ở playwright-report/.

## File chính
src/components/RecognitionPanel.jsx: panel kết quả.
src/data/confidence.js: helper confidence và accuracy tham chiếu.
src/components/Controls.jsx: các nút tiếng Việt.
src/App.jsx: bố cục.
Các component Scene, Room, Router, EspNode, Person: scene 3D.
