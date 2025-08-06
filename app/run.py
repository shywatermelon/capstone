
"""
Weapon Detection System Startup Script
Integrated three models: Random Forest, YOLO, MobileNetV3
"""

import os
import sys

# Add parent directory to path for model imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app

if __name__ == '__main__':
    print("=" * 50)
    print("Weapon Detection System - Three Models Integration")
    print("=" * 50)
    print("Starting server...")
    print("Access URL: http://localhost:5000")
    print("Press Ctrl+C to stop server")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000) 