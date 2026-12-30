@echo off
cd /d "%~dp0"
echo ==================================================================
echo   CHAY DEMO 3D PHAT LAI DU LIEU THUC TE (DEEP LEARNING V3 · 5 DL)
echo   Engine: ModernTCN + CfC + Conformer + CSI-MAE + DeepSVDD (ONNX)
echo ==================================================================
echo.
echo   [1] Mo trinh duyet tai: http://127.0.0.1:8765/
echo   [2] Phat lai lien tuc cac phien thu thuc te (EMPTY va OCCUPIED)
echo       voi to hop 5 mang Deep Learning theo thoi gian thuc!
echo.
set CSI_REPLAY=1
set CSI_VERSION=v3
set CSI_DL_ARCH=ensemble
py -3 scripts\live_bridge.py --replay %*
pause
