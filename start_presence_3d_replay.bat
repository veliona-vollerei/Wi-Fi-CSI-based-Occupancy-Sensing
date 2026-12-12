@echo off
cd /d "%~dp0"
echo ========================================================
echo   CHAY DEMO 3D PHAT LAI DU LIEU THUC TE (REPLAY SESSIONS)
echo ========================================================
echo.
echo   [1] Mo trinh duyet tai: http://127.0.0.1:8765/
echo   [2] Phat lai lien tuc cac phien thu thuc te (EMPTY va OCCUPIED)
echo       de xem phong 3D phan hoi theo thoi gian thuc!
echo.
set CSI_REPLAY=1
py -3 scripts\live_bridge.py --replay
pause
