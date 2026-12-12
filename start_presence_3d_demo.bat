@echo off
cd /d "%~dp0"
echo ========================================================
echo   KHOI DONG HE THONG NHAN DIEN HIEN DIEN 3D (PRESENCE V2)
echo ========================================================
echo.
echo   [1] Mo trinh duyet tai: http://127.0.0.1:8765/
echo   [2] Ket noi truc tiep ESP32 Node 1 qua UDP cong 5005
echo.
py -3 scripts\live_bridge.py %*
pause
