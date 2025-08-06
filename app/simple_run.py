#!/usr/bin/env python3
"""
简化的武器检测系统启动脚本
"""

import os
import sys

# 确保当前工作目录是app文件夹
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 添加父目录到Python路径
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

try:
    from main import app, load_models
    
    print("=" * 60)
    print("🔫 武器检测系统 - 三模型集成")
    print("=" * 60)
    print("📋 系统信息:")
    print(f"   - 工作目录: {os.getcwd()}")
    print(f"   - Python路径: {sys.path[0]}")
    print(f"   - 模型目录: {parent_dir}")
    print()
    
    # 检查模型文件
    model_files = [
        ('rf_model.joblib', '随机森林模型'),
        ('best.pt', 'YOLO检测模型'),
        ('mobilenetv3_best.pth', 'MobileNetV3模型')
    ]
    
    print("🔍 检查模型文件:")
    for filename, description in model_files:
        filepath = os.path.join(parent_dir, filename)
        if os.path.exists(filepath):
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"   ✅ {description}: {filename} ({size_mb:.1f}MB)")
        else:
            print(f"   ❌ {description}: {filename} (未找到)")
    
    print()
    print("🚀 正在启动服务器...")
    print("🌐 访问地址: http://localhost:5000")
    print("⏹️  按 Ctrl+C 停止服务器")
    print("=" * 60)
    
    # 启动应用
    app.run(debug=True, host='0.0.0.0', port=5000)
    
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    print("💡 请确保已安装所有依赖: pip install -r requirements.txt")
except Exception as e:
    print(f"❌ 启动失败: {e}")
    print("�� 请检查模型文件是否存在且路径正确") 