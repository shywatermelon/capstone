"""
模型测试脚本
用于验证三个模型是否能正常加载和运行
"""

import os
import sys
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

# 添加父目录到路径
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

def test_rf_model():
    """测试随机森林模型"""
    print("🔍 测试随机森林模型...")
    try:
        import joblib
        from torchvision import transforms, models
        
        # 检查模型文件
        rf_path = os.path.join(parent_dir, 'rf_model.joblib')
        if not os.path.exists(rf_path):
            print("   ❌ 模型文件不存在")
            return False
        
        # 加载模型
        rf_model = joblib.load(rf_path)
        print("   ✅ 模型加载成功")
        
        # 创建测试图像
        test_image = Image.new('RGB', (224, 224), color='red')
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
        image_tensor = transform(test_image)
        
        # 提取特征
        resnet = models.resnet18(pretrained=True)
        resnet.fc = torch.nn.Identity()
        resnet.eval()
        
        with torch.no_grad():
            features = resnet(image_tensor.unsqueeze(0))
            features = features.numpy()
        
        # 预测
        prediction = rf_model.predict(features)
        probabilities = rf_model.predict_proba(features)
        
        print(f"   ✅ 预测成功: 类别={prediction[0]}, 置信度={max(probabilities[0]):.3f}")
        return True
        
    except Exception as e:
        print(f"   ❌ 测试失败: {e}")
        return False

def test_yolo_model():
    """测试YOLO模型"""
    print("🔍 测试YOLO模型...")
    try:
        yolo_model = YOLO('best.pt')
        print("   ✅ 模型加载成功")
        # 创建测试图像
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        # 推理
        results = yolo_model(test_image)
        if isinstance(results, list):
            result = results[0]
        else:
            result = results
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": conf,
                "class": cls
            })
        print(f"   ✅ 预测成功: 检测到 {len(detections)} 个目标")
        return True
    except Exception as e:
        print(f"   ❌ 测试失败: {e}")
        return False

def test_mobilenet_model():
    """测试MobileNetV3模型"""
    print("🔍 测试MobileNetV3模型...")
    try:
        from torchvision import transforms, models
        import torch.nn.functional as F
        
        # 检查模型文件
        mobilenet_path = os.path.join(parent_dir, 'mobilenetv3_best.pth')
        if not os.path.exists(mobilenet_path):
            print("   ❌ 模型文件不存在")
            return False
        
        # 加载模型
        mobilenet_model = models.mobilenet_v3_large(pretrained=False)
        mobilenet_model.classifier[-1] = torch.nn.Linear(mobilenet_model.classifier[-1].in_features, 5)
        mobilenet_model.load_state_dict(torch.load(mobilenet_path, map_location='cpu'))
        mobilenet_model.eval()
        print("   ✅ 模型加载成功")
        
        # 创建测试图像
        test_image = Image.new('RGB', (224, 224), color='blue')
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image_tensor = transform(test_image).unsqueeze(0)
        
        # 预测
        with torch.no_grad():
            outputs = mobilenet_model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][prediction].item()
        
        print(f"   ✅ 预测成功: 类别={prediction}, 置信度={confidence:.3f}")
        return True
        
    except Exception as e:
        print(f"   ❌ 测试失败: {e}")
        return False

def predict_yolo(image):
    """YOLO目标检测（Ultralytics YOLO v8）"""
    if yolo_model is None:
        return {"error": "YOLO模型未加载"}
    try:
        # 推理
        results = yolo_model(image)
        if isinstance(results, list):
            result = results[0]
        else:
            result = results
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": conf,
                "class": YOLO_CLASSES[cls] if cls < len(YOLO_CLASSES) else str(cls)
            })
        return {
            "detections": detections,
            "count": len(detections)
        }
    except Exception as e:
        return {"error": f"YOLO预测失败: {str(e)}"}

def main():
    """主测试函数"""
    print("=" * 60)
    print("🧪 武器检测模型测试")
    print("=" * 60)
    
    # 检查Python环境
    print("📋 Python环境:")
    print(f"   - Python版本: {sys.version}")
    print(f"   - PyTorch版本: {torch.__version__}")
    print(f"   - CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   - CUDA版本: {torch.version.cuda}")
    print()
    
    # 测试各个模型
    results = []
    
    results.append(test_rf_model())
    print()
    
    results.append(test_yolo_model())
    print()
    
    results.append(test_mobilenet_model())
    print()
    
    # 总结
    print("=" * 60)
    print("📊 测试结果总结:")
    print(f"   - 随机森林: {'✅ 通过' if results[0] else '❌ 失败'}")
    print(f"   - YOLO检测: {'✅ 通过' if results[1] else '❌ 失败'}")
    print(f"   - MobileNetV3: {'✅ 通过' if results[2] else '❌ 失败'}")
    
    if all(results):
        print("🎉 所有模型测试通过！可以启动Web应用了。")
        print("💡 运行命令: python simple_run.py")
    else:
        print("⚠️  部分模型测试失败，请检查模型文件和依赖。")
    
    print("=" * 60)

if __name__ == '__main__':
    main() 