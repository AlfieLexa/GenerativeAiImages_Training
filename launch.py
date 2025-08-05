#!/usr/bin/env python3
"""
Enhanced AI Image Generator Launcher
Optimized for RTX 3050
"""

import os
import sys
import subprocess
import argparse
import webbrowser
import time
from pathlib import Path

def check_requirements():
    """Check if all requirements are installed"""
    required_packages = [
        'flask', 'flask-socketio', 'torch', 'torchvision', 
        'pillow', 'numpy', 'python-socketio'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Install missing packages with:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False
    
    return True

def check_model():
    """Check if the trained model exists"""
    model_path = "enhanced_gan_checkpoint.pth"
    if not os.path.exists(model_path):
        print("❌ Trained model not found!")
        print(f"   Looking for: {model_path}")
        print("\n🏃‍♂️ Train the model first by running:")
        print("   python enhanced_train_gan.py")
        return False
    
    print("✅ Trained model found!")
    return True

def setup_directories():
    """Create necessary directories"""
    directories = [
        'static/generated',
        'static/temp',
        'templates'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directories created!")

def launch_web_app(host='localhost', port=5000, debug=False, open_browser=True):
    """Launch the web application"""
    print("🚀 Launching Enhanced AI Image Generator Web App")
    print("=" * 60)
    
    # Check requirements
    if not check_requirements():
        return False
    
    # Check model
    if not check_model():
        return False
    
    # Setup directories
    setup_directories()
    
    # Set environment variables
    os.environ['FLASK_APP'] = 'app.py'
    if debug:
        os.environ['FLASK_ENV'] = 'development'
    
    print(f"🌐 Starting server on http://{host}:{port}")
    print("🎨 Features available:")
    print("   • Real-time image generation")
    print("   • RTX 3050 optimized performance")
    print("   • Interactive web interface")
    print("   • Progress tracking with WebSockets")
    print("   • Image gallery and downloads")
    print("   • System monitoring")
    print("=" * 60)
    
    # Open browser
    if open_browser:
        def open_browser_delayed():
            time.sleep(2)  # Wait for server to start
            webbrowser.open(f'http://{host}:{port}')
        
        import threading
        browser_thread = threading.Thread(target=open_browser_delayed)
        browser_thread.daemon = True
        browser_thread.start()
    
    # Launch the app
    try:
        from app import app, socketio
        socketio.run(app, host=host, port=port, debug=debug)
    except KeyboardInterrupt:
        print("\n👋 Shutting down gracefully...")
    except Exception as e:
        print(f"❌ Error launching app: {str(e)}")
        return False
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Launch Enhanced AI Image Generator Web App")
    parser.add_argument('--host', default='localhost', help='Host to bind to (default: localhost)')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to (default: 5000)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--no-browser', action='store_true', help='Don\'t open browser automatically')
    parser.add_argument('--install-deps', action='store_true', help='Install required dependencies')
    parser.add_argument('--train-model', action='store_true', help='Train the model before launching')
    
    args = parser.parse_args()
    
    # Install dependencies if requested
    if args.install_deps:
        print("📦 Installing dependencies...")
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements_web.txt'])
        print("✅ Dependencies installed!")
    
    # Train model if requested
    if args.train_model:
        print("🏃‍♂️ Training model...")
        subprocess.run([sys.executable, 'enhanced_train_gan.py'])
    
    # Launch the web app
    success = launch_web_app(
        host=args.host,
        port=args.port,
        debug=args.debug,
        open_browser=not args.no_browser
    )
    
    if success:
        print("✅ Application launched successfully!")
    else:
        print("❌ Failed to launch application!")
        sys.exit(1)

if __name__ == "__main__":
    main()
