@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================================
echo   KHOI DONG HE THONG NHAN DIEN HIEN DIEN 3D (DEEP LEARNING V3)
echo   Engine: To hop 5 Mo hinh Deep Learning + DeepSVDD OOD (ONNX)
echo ==================================================================
py -3 scripts\setup_esp32_network.py --status
echo.
echo   [1] Mo trinh duyet tai: http://127.0.0.1:8765/
echo   [2] Neu doi Wi-Fi hoac doi Laptop, chay: setup_esp32_network.bat
echo.
set CSI_VERSION=v3
set CSI_DL_ARCH=ensemble
py -3 scripts\live_bridge.py %*
pause
