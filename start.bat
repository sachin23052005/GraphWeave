
@echo off
setlocal

:: ============================================================
:: Hybrid RAG -- Windows setup + launch
:: Replaces the Linux start.sh script
:: ============================================================

cd /d "%~dp0"

echo ============================================================
echo  Hybrid RAG -- Setup
echo ============================================================

set "VENV=.venv"

echo.
echo [1/3] Creating virtual environment at .\%VENV% ...

if not exist "%VENV%\Scripts\python.exe" (
    python -m venv "%VENV%"
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo.
echo Activating virtual environment...
call "%VENV%\Scripts\activate.bat"

echo.
echo [2/3] Installing packages (takes a few minutes the first time)...

python -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: Failed to upgrade pip.
    pause
    exit /b 1
)

python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install requirements.
    pause
    exit /b 1
)

echo.
echo [3/3] Done! Launching web app...
echo       Open http://localhost:8000 in your browser.
echo.

python app.py

if errorlevel 1 (
    echo.
    echo ERROR: Application exited with an error.
    pause
    exit /b 1
)

endlocal
