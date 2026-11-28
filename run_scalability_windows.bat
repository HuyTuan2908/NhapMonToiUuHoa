@echo off
setlocal
cd /d "%~dp0"
python validate_dataset.py
if errorlevel 1 goto :error
python demo.py scale --dataset seer --out results\scalability
if errorlevel 1 goto :error
echo.
echo Hoan tat thuc nghiem Scalability. Kiem tra results\scalability.
pause
exit /b 0
:error
echo.
echo Co loi khi chay Scalability. Hay doc thong bao o tren.
pause
exit /b 1
