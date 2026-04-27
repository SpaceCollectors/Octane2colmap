@echo off
call venv\Scripts\activate.bat
python gui.py %*
echo.
echo Exit code: %ERRORLEVEL%
pause
