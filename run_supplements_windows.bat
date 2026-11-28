@echo off
setlocal
cd /d "%~dp0"
python validate_dataset.py
if errorlevel 1 goto :error
if not exist results\supplement mkdir results\supplement
python supplement_experiments.py summarize --trials results\full\trials.csv --out results\supplement
if errorlevel 1 goto :error
python supplement_experiments.py threshold --dir results\full --out results\threshold_sensitivity
if errorlevel 1 goto :error
python supplement_experiments.py ablation --out results\ablation
if errorlevel 1 goto :error
python supplement_experiments.py split --out results\split_generalization
if errorlevel 1 goto :error
python supplement_experiments.py budget --out results\budget_sensitivity
if errorlevel 1 goto :error
echo.
echo Hoan tat cac thi nghiem bo sung. Kiem tra thu muc results.
pause
exit /b 0
:error
echo.
echo Co loi. Hay doc thong bao o tren va kiem tra dataset/thu vien.
pause
exit /b 1
