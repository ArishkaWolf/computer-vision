@echo off
cd /d "%~dp0lab8"
if not exist "..\.venv\Scripts\python.exe" (
    echo Follow the setup steps in README.md first.
    pause
    exit /b 1
)
if not exist "database.csv" (
    echo Run prepare.py first. See README.md.
    pause
    exit /b 1
)
set OMP_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=1
"..\.venv\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --browser.serverAddress=127.0.0.1 --browser.gatherUsageStats=false
if errorlevel 1 pause
