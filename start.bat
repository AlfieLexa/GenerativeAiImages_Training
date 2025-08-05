@echo off
title Enhanced AI Image Generator - RTX 3050 Optimized

echo 🎨 Enhanced AI Image Generator - RTX 3050 Optimized
echo ==================================================

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Check if virtual environment exists
if not exist "venv" (
    echo 📦 Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo 🔧 Activating virtual environment...
call venv\Scripts\activate.bat

REM Install requirements
echo 📦 Installing requirements...
pip install -r requirements_web.txt

REM Check for trained model
if not exist "enhanced_gan_checkpoint.pth" (
    echo ❌ No trained model found!
    echo 🏃‍♂️ Would you like to train the model now? (y/n)
    set /p response=
    if /i "%response%"=="y" (
        echo 🏋️ Training model... This may take a while on RTX 3050
        python enhanced_train_gan.py
    ) else (
        echo ❌ Cannot start without trained model. Exiting.
        pause
        exit /b 1
    )
)

REM Launch the application
echo 🚀 Launching web application...
python launch.py --host 0.0.0.0 --port 5000

echo 👋 Application stopped.
pause
