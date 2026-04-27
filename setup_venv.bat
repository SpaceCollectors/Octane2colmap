@echo off
echo === Octane2COLMAP Setup ===

if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
) else (
    echo Virtual environment already exists.
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Installing dependencies...
pip install -r requirements.txt

echo.
echo Setup complete! Activate the venv with:
echo   venv\Scripts\activate.bat
pause
