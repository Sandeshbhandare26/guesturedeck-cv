@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Please create venv and run: pip install -r requirements.txt
    pause
    exit /b 1
)
call "venv\Scripts\activate.bat"
python aircommand_app.py
