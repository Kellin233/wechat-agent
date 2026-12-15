@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -X utf8 "%~dp0scripts\voice_test_local.py" start
if errorlevel 1 (
    pause
    exit /b 1
)
