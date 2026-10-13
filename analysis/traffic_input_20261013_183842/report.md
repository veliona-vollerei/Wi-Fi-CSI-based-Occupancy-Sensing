# REALTIME INPUT PASS — Node 1

Kết luận PASS giới hạn ở traffic cadence, CSI transport và số packet CSI 384B/window; chưa xác nhận toàn bộ feature distribution hay chất lượng inference.

## Implementation cũ được tái sử dụng

- C:/Users/dinht/ruview-traffic/windows_traffic.py: WindowsIcmp và run_schedule, import trực tiếp, không viết lại scheduler.
- presence_windows.py dùng chính hai thành phần này. Log presence_empty_002 và presence_occupied_002 xác nhận REAL_ICMP, rate=10, hai target .137/.141 và reply payload 64 byte.
- Lần này chỉ target Node 1 192.168.1.137; không chạy Node 2 hay phối hợp điều khiển/đồng bộ clock với Pi.
- Protocol ICMP Echo qua IcmpSendEcho; payload struct <8sQQ gồm RUVCSI15, node ID, sequence, pad 64 byte.
- Deadline tuyệt đối mỗi 100ms trên perf_counter_ns, timeout API 1000ms. Worker tối đa 64, tối đa 32 request đang chờ mỗi node.
- Trễ quá nửa chu kỳ (50ms), hết phase hoặc hết slot thì skipped; kiểm tra lại ngay trước API. Không catch-up burst, không retry/bù request.
- Reply thành công khi API trả count>0, status=0 và source đúng target. Timeout status=11010. Actual calls đo tại API, không phải đo trực tiếp packet on-air.
- Pre-roll 120 giây, đo 60 giây cùng clock với receiver; 20 window không chồng lấn, mỗi window 3 giây. Không ghi raw.

## Đo thực tế 60 giây

| Chỉ số | Kết quả |
|---|---:|
| Requested rate | 10/s |
| Scheduled requests | 600 |
| Actual calls | 599 (9.9833/s) |
| Replies | 599 |
| Timeout / API errors | 0 / 0 |
| Skipped | 1 (expired_before_api) |
| Pacing error median / p95 / max | 9.06 / 16.14 / 19.05 ms |
| UDP | 700 (11.6667/s) |
| CSI | 603 (10.05/s) |
| CSI 384B | 596 (9.9333/s) |
| CSI 128B | 7 (0.1167/s) |
| CSI 256B | 0 |
| CSI malformed | 0 |
| Source IP / node | 192.168.1.137 / 1 |

97 datagram khác CSI v1 được đếm riêng theo magic, không đưa vào feature hay số packet CSI.

## So sánh với đúng split train của dataset_node1.csv

| Thống kê CSI 384B | EMPTY train (360 windows) | OCCUPIED train (360 windows) | Live (20 windows) |
|---|---:|---:|---:|
| Packet/s | 9.3370 | 9.7250 | 9.9333 |
| Window 3s min | 24 | 25 | 28 |
| Window 3s median | 28 | 29 | 30 |
| Window 3s p95 | 30 | 31 | 30 |
| Window 3s max | 31 | 32 | 30 |

Live rate cao hơn EMPTY train khoảng 6.39%, OCCUPIED train khoảng 2.14%; tất cả live windows nằm trong khoảng min–max của cả hai label train. 60/60 giây đều có CSI 384B (8–10 packet/giây). Tăng khoảng 9.15 lần so với mức trước 1.0854/s. Phép đo không có nhãn live để đánh giá classifier.

Generator và receiver đã dừng sau phép đo. Muốn giữ cadence này khi inference phải chạy generator cũ đồng thời receiver. Chưa inference, chưa dùng confidence và chưa nối web. Không sửa firmware/NVS, không sửa raw, không train model.
