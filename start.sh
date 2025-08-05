#!/bin/bash

# Enhanced AI Image Generator Startup Script
# Optimized for RTX 3050

echo "🎨 Enhanced AI Image Generator - RTX 3050 Optimized"
echo "=================================================="

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed or not in PATH"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "📦 Installing requirements..."
pip install -r requirements_web.txt

# Check for trained model
if [ ! -f "enhanced_gan_checkpoint.pth" ]; then
    echo "❌ No trained model found!"
    echo "🏃‍♂️ Would you like to train the model now? (y/n)"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        echo "🏋️ Training model... This may take a while on RTX 3050"
        python enhanced_train_gan.py
    else
        echo "❌ Cannot start without trained model. Exiting."
        exit 1
    fi
fi

# Launch the application
echo "🚀 Launching web application..."
python launch.py --host 0.0.0.0 --port 5000

echo "👋 Application stopped."
