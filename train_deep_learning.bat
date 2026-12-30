@echo off
cd /d "%~dp0"
echo ========================================================================
echo   HUAN LUYEN TO HOP 5 MO HINH DEEP LEARNING (EHUNAM PRETRAIN + ESP32)
echo   Stage 1: Pretrain da phong tren raw\EHUNAM + Day chong bao gia may/quat
echo   Stage 2: Fine-tune cho mach ESP32-S3 trong raw\additional_sessions\
echo ========================================================================
echo.
if exist "raw\EHUNAM" (
    if not exist "processed\presence_v3_dl\ehunam_pretrain_corpus.npz" (
        echo [BUOC 0] Trich xuat kho du lieu tien huan luyen tu raw\EHUNAM...
        py -3 -B scripts\prepare_ehunam_pretrain.py
        if errorlevel 1 goto :err
    )
)
py -3 -B scripts\prepare_presence_v3_dataset.py
if errorlevel 1 goto :err
py -3 -B scripts\train_presence_v3_dl.py %*
if errorlevel 1 goto :err
py -3 -B scripts\export_and_benchmark_v3.py
if errorlevel 1 goto :err
del /f /q "processed\presence_v3_dl\holdout_block4_models.pt" 2>nul
echo.
echo [HOAN TAT] Da cap nhat xong ca 5 model .pt va .onnx trong models\presence_v3_dl\
pause
exit /b 0
:err
echo.
echo [LOI] Qua trinh huan luyen dung do co loi.
pause
exit /b 1
