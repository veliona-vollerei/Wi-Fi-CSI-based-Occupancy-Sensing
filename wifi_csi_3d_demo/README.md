# Giao diện 3D Wi-Fi CSI — Deep Learning v3 Live / Replay

Ứng dụng React + Vite + Three.js kết nối WebSocket `/ws` từ `scripts/live_bridge.py` để hiển thị trạng thái hiện diện (`KHÔNG CÓ NGƯỜI` / `CÓ NGƯỜI` / `OOD`), điểm bất thường `DeepSVDD-VAE` và xác suất trực tiếp của cả 5 mô hình Deep Learning.

## Build & kiểm thử trên Windows

```powershell
cd wifi_csi_3d_demo
npm ci
npm run build
npx playwright test
```

Bản build tĩnh `dist/` được phục vụ trực tiếp bởi `scripts/live_bridge.py` tại `http://127.0.0.1:8765/`.
