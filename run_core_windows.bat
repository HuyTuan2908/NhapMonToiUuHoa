@echo off
setlocal
cd /d "%~dp0"
python validate_dataset.py
if errorlevel 1 goto :error
if not exist results mkdir results
python -m pip freeze > results\requirements-lock.txt
python demo.py full --datasets seer --budget 18 --seeds 10 --out results\full
if errorlevel 1 goto :error
python demo.py show --dir results\full
if errorlevel 1 goto :error
python verify_results.py
if errorlevel 1 goto :error
echo.
echo Hoan tat thi nghiem chinh. Kiem tra results\full.
pause
exit /b 0
:error
echo.
echo Co loi. Hay doc thong bao o tren va kiem tra dataset/thu vien.
pause
exit /b 1
