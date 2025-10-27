@echo off
echo Starting ML Model Validator...
echo.
python main.py
if errorlevel 1 (
    echo.
    echo Error: Application failed to start
    echo Please ensure Python and all dependencies are installed
    echo Run: pip install -r requirements.txt
    pause
)
