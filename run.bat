@echo off
REM =========================================================
REM ScholarLens AI - One-Click Launcher for Windows
REM =========================================================

cd /d "%~dp0"

echo =========================================================
echo 🔬 ScholarLens AI: Final-Year Capstone System (Windows)
echo =========================================================

REM 1. Check for Virtual Environment
if not exist "venv" (
    echo [*] Creating Python Virtual Environment 'venv'...
    python -m venv venv
)

REM 2. Activate Virtual Environment
call venv\Scripts\activate

REM 3. Upgrade Pip & Install Dependencies
echo [*] Checking and Installing dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

REM 4. Pre-flight Check
python setup_check.py

echo.
echo Select Action:
echo 1) Train Custom Embedding Neural Network (python train_model.py)
echo 2) Launch Streamlit Web Dashboard (streamlit run app.py)
echo 3) Run Academic Benchmark (python benchmark.py)
echo 4) Generate Publication Figures (python generate_charts.py)
echo.
set /p choice="Enter choice [1-4, default=2]: "
if "%choice%"=="" set choice=2

if "%choice%"=="1" (
    python train_model.py
) else if "%choice%"=="2" (
    streamlit run app.py
) else if "%choice%"=="3" (
    python benchmark.py
) else if "%choice%"=="4" (
    python generate_charts.py
) else (
    streamlit run app.py
)

pause
