@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================================
echo   CAI DAT MANG WI-FI VA IP CHO ESP32-S3 ^& LAPTOP (DEEP LEARNING V3)
echo ==================================================================
py -3 scripts\setup_esp32_network.py %*
echo.
pause
