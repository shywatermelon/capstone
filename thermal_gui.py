import sys
import os
import cv2
import torch
import torch.nn as nn
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QListWidget, QFileDialog, QComboBox
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO
from torchvision import models, transforms
import joblib
from PIL import Image
import torch.nn.functional as F
from datetime import datetime
import math
import colorsys





# RetinaNet相关类定义
class Anchors(nn.Module):
    """RetinaNet的anchor生成模块"""
    def __init__(self, pyramid_levels=None, strides=None, sizes=None, ratios=None, scales=None):
        super(Anchors, self).__init__()
        
        if pyramid_levels is None:
            self.pyramid_levels = [3, 4, 5, 6, 7]
        else:
            self.pyramid_levels = pyramid_levels
            
        if strides is None:
            self.strides = [2 ** x for x in self.pyramid_levels]
        else:
            self.strides = strides
            
        if sizes is None:
            self.sizes = [2 ** (x + 2) for x in self.pyramid_levels]
        else:
            self.sizes = sizes
            
        if ratios is None:
            self.ratios = np.array([0.5, 1, 2])
        else:
            self.ratios = ratios
            
        if scales is None:
            self.scales = np.array([2 ** 0, 2 ** (1.0 / 3.0), 2 ** (2.0 / 3.0)])
        else:
            self.scales = scales
    
    def forward(self, image):
        image_shape = image.shape[2:]
        image_shape = np.array(image_shape)
        image_shapes = [(image_shape + 2 ** x - 1) // (2 ** x) for x in self.pyramid_levels]
        
        all_anchors = np.zeros((0, 4)).astype(np.float32)
        
        for idx, p in enumerate(self.pyramid_levels):
            anchors = generate_anchors(base_size=self.sizes[idx], ratios=self.ratios, scales=self.scales)
            shifted_anchors = shift(image_shapes[idx], self.strides[idx], anchors)
            all_anchors = np.append(all_anchors, shifted_anchors, axis=0)
        
        all_anchors = np.expand_dims(all_anchors, axis=0)
        return torch.from_numpy(all_anchors.astype(np.float32)).cuda() if torch.cuda.is_available() else torch.from_numpy(all_anchors.astype(np.float32))

def generate_anchors(base_size=16, ratios=None, scales=None):
    """生成anchor"""
    if ratios is None:
        ratios = np.array([0.5, 1, 2])
    
    if scales is None:
        scales = np.array([2 ** 0, 2 ** (1.0 / 3.0), 2 ** (2.0 / 3.0)])
    
    num_anchors = len(ratios) * len(scales)
    anchors = np.zeros((num_anchors, 4))
    anchors[:, 2:] = base_size * np.tile(scales, (2, len(ratios))).T
    
    areas = anchors[:, 2] * anchors[:, 3]
    anchors[:, 2] = np.sqrt(areas / np.repeat(ratios, len(scales)))
    anchors[:, 3] = anchors[:, 2] * np.repeat(ratios, len(scales))
    
    anchors[:, 0::2] -= np.tile(anchors[:, 2] * 0.5, (2, 1)).T
    anchors[:, 1::2] -= np.tile(anchors[:, 3] * 0.5, (2, 1)).T
    
    return anchors

def shift(shape, stride, anchors):
    """将anchor应用到feature map上"""
    shift_x = (np.arange(0, shape[1]) + 0.5) * stride
    shift_y = (np.arange(0, shape[0]) + 0.5) * stride
    
    shift_x, shift_y = np.meshgrid(shift_x, shift_y)
    
    shifts = np.vstack((
        shift_x.ravel(), shift_y.ravel(),
        shift_x.ravel(), shift_y.ravel()
    )).transpose()
    
    A = anchors.shape[0]
    K = shifts.shape[0]
    all_anchors = (anchors.reshape((1, A, 4)) + shifts.reshape((1, K, 4)).transpose((1, 0, 2)))
    all_anchors = all_anchors.reshape((K * A, 4))
    
    return all_anchors

class PyramidFeatures(nn.Module):
    """RetinaNet的特征金字塔网络"""
    def __init__(self, C3_size, C4_size, C5_size, feature_size=256):
        super(PyramidFeatures, self).__init__()
        
        self.P5_1 = nn.Conv2d(C5_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P5_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        
        self.P4_1 = nn.Conv2d(C4_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P4_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        
        self.P3_1 = nn.Conv2d(C3_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P3_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        
        self.P6 = nn.Conv2d(C5_size, feature_size, kernel_size=3, stride=2, padding=1)
        
        self.P7_1 = nn.ReLU()
        self.P7_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=2, padding=1)
        
    def forward(self, inputs):
        C3, C4, C5 = inputs
        _, _, h4, w4 = C4.size()
        _, _, h3, w3 = C3.size()
        
        P3_x = self.P3_1(C3)
        P4_x = self.P4_1(C4)
        P5_x = self.P5_1(C5)
        
        P5_upsampled_x = F.interpolate(P5_x, size=(h4, w4))
        P4_x = P5_upsampled_x + P4_x
        P4_upsampled_x = F.interpolate(P4_x, size=(h3, w3))
        P3_x = P3_x + P4_upsampled_x
        
        P3_x = self.P3_2(P3_x)
        P4_x = self.P4_2(P4_x)
        P5_x = self.P5_2(P5_x)
        
        P6_x = self.P6(C5)
        P7_x = self.P7_2(self.P7_1(P6_x))
        
        return [P3_x, P4_x, P5_x, P6_x, P7_x]

class RegressionModel(nn.Module):
    """RetinaNet的回归头"""
    def __init__(self, num_features_in, num_anchors=9, feature_size=256):
        super(RegressionModel, self).__init__()
        
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.output = nn.Conv2d(feature_size, num_anchors * 4, kernel_size=3, padding=1)
        
    def forward(self, x):
        out = self.conv1(x)
        out = F.relu(out)
        out = self.conv2(out)
        out = F.relu(out)
        out = self.conv3(out)
        out = F.relu(out)
        out = self.conv4(out)
        out = F.relu(out)
        out = self.output(out)
        
        out = out.permute(0, 2, 3, 1)
        return out.contiguous().view(out.shape[0], -1, 4)

class ClassificationModel(nn.Module):
    """RetinaNet的分类头"""
    def __init__(self, num_features_in, num_anchors=9, num_classes=80, feature_size=256):
        super(ClassificationModel, self).__init__()
        
        self.num_classes = num_classes
        
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.output = nn.Conv2d(feature_size, num_anchors * num_classes, kernel_size=3, padding=1)
        self.output_act = nn.Sigmoid()
        
    def forward(self, x):
        out = self.conv1(x)
        out = F.relu(out)
        out = self.conv2(out)
        out = F.relu(out)
        out = self.conv3(out)
        out = F.relu(out)
        out = self.conv4(out)
        out = F.relu(out)
        out = self.output(out)
        out = self.output_act(out)
        
        out1 = out.permute(0, 2, 3, 1)
        return out1.contiguous().view(out.shape[0], -1, self.num_classes)

class ResNet(nn.Module):
    """简化的ResNet backbone"""
    def __init__(self, num_layers):
        super(ResNet, self).__init__()
        if num_layers == 18:
            self.resnet = models.resnet18(pretrained=True)
        elif num_layers == 34:
            self.resnet = models.resnet34(pretrained=True)
        elif num_layers == 50:
            self.resnet = models.resnet50(pretrained=True)
        elif num_layers == 101:
            self.resnet = models.resnet101(pretrained=True)
        elif num_layers == 152:
            self.resnet = models.resnet152(pretrained=True)
        else:
            raise ValueError('Unsupported model depth, must be one of 18, 34, 50, 101, 152')
        
        del self.resnet.fc
        del self.resnet.avgpool
        
    def forward(self, inputs):
        x = self.resnet.conv1(inputs)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        x1 = self.resnet.layer1(x)
        x2 = self.resnet.layer2(x1)
        x3 = self.resnet.layer3(x2)
        x4 = self.resnet.layer4(x3)
        
        return [x2, x3, x4]

class RetinaNet(nn.Module):
    """简化的RetinaNet模型"""
    def __init__(self, num_classes, phi=2):
        super(RetinaNet, self).__init__()
        self.num_classes = num_classes
        
        # ResNet backbone
        if phi == 0:  # ResNet18
            resnet = ResNet(18)
            fpn_sizes = [128, 256, 512]
        elif phi == 1:  # ResNet34
            resnet = ResNet(34)
            fpn_sizes = [128, 256, 512]
        elif phi == 2:  # ResNet50
            resnet = ResNet(50)
            fpn_sizes = [512, 1024, 2048]
        elif phi == 3:  # ResNet101
            resnet = ResNet(101)
            fpn_sizes = [512, 1024, 2048]
        elif phi == 4:  # ResNet152
            resnet = ResNet(152)
            fpn_sizes = [512, 1024, 2048]
        else:
            raise ValueError('Unsupported phi value')
        
        self.resnet = resnet
        self.fpn = PyramidFeatures(fpn_sizes[0], fpn_sizes[1], fpn_sizes[2])
        self.regressionModel = RegressionModel(256)
        self.classificationModel = ClassificationModel(256, num_classes=num_classes)
        self.anchors = Anchors()
        
    def forward(self, inputs):
        features = self.resnet(inputs)
        features = self.fpn(features)
        
        regression = torch.cat([self.regressionModel(feature) for feature in features], dim=1)
        classification = torch.cat([self.classificationModel(feature) for feature in features], dim=1)
        anchors = self.anchors(inputs)
        
        return features, regression, classification, anchors

def retinanet_resnet50(num_classes):
    """创建RetinaNet ResNet50模型"""
    return RetinaNet(num_classes, phi=2)



class MultiModelDetector:
    def __init__(self):
        """初始化多模型检测器"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载YOLO模型 - 仅使用最新的OD训练模型
        try:
            # 最新OD训练模型路径
            new_od_model_path = r'G:\capstone\OD\runs\detect\train\weights\best.pt'
            
            if os.path.exists(new_od_model_path):
                self.yolo_model = YOLO(new_od_model_path)
                self.current_model_name = "YOLOv11 (最新训练模型) 🚀"
                self.current_model_path = new_od_model_path
                print(f"🚀 YOLOv11模型加载成功: {new_od_model_path}")
                print("   📊 数据集: 最新OD武器检测数据集")
                print("   🎯 架构: YOLOv11 (C3k2 + C2PSA优化)")
                print("   🔥 类别: knife, handgun, grenade, mobile (4类)")
                print("   ⚡ 性能: 6-8ms推理速度, 9.4M参数")
                print("   🎖️  状态: 最新YOLO架构模型")
            else:
                print(f"❌ YOLO模型文件不存在: {new_od_model_path}")
                print("❌ 系统仅支持最新OD训练模型，请检查模型文件路径")
                self.yolo_model = None
                self.current_model_name = "模型文件不存在"
                self.current_model_path = ""
                
        except Exception as e:
            print(f"❌ YOLO模型加载失败: {e}")
            self.yolo_model = None
            self.current_model_name = "加载失败"
            self.current_model_path = ""
            

            
        # Load Random Forest model
        try:
            self.rf_model = joblib.load('model_outputs/rf_model.joblib')
            # ResNet18 for feature extraction
            self.resnet = models.resnet18(pretrained=True)
            self.resnet.fc = torch.nn.Identity()  # type: ignore
            self.resnet.to(self.device)
            self.resnet.eval()
            print("Random Forest model loaded successfully")
        except Exception as e:
            print(f"Failed to load Random Forest model: {e}")
            self.rf_model = None
            self.resnet = None
            
        # Load MobileNetV3 model
        try:
            self.mobilenet_model = models.mobilenet_v3_small(pretrained=False)
            in_features = self.mobilenet_model.classifier[-1].in_features  # type: ignore
            
            # Load checkpoint
            checkpoint = torch.load('model_outputs/mobilenetv3_best.pth', map_location=self.device)
            
            # Manually handle the classifier layer mismatch (5 classes -> 4 classes)
            if 'classifier.3.weight' in checkpoint and 'classifier.3.bias' in checkpoint:
                # Remove the 'bat' class (index 4) weights and bias
                old_weight = checkpoint['classifier.3.weight']  # Shape: [5, 1024]
                old_bias = checkpoint['classifier.3.bias']       # Shape: [5]
                
                # Keep only first 4 classes (remove 'bat' class)
                checkpoint['classifier.3.weight'] = old_weight[:4, :]  # Shape: [4, 1024]
                checkpoint['classifier.3.bias'] = old_bias[:4]         # Shape: [4]
            
            self.mobilenet_model.classifier[-1] = torch.nn.Linear(in_features, 4)  # type: ignore
            self.mobilenet_model.load_state_dict(checkpoint, strict=True)
            self.mobilenet_model.to(self.device)
            self.mobilenet_model.eval()
            print("MobileNetV3 model loaded successfully (adapted from 5 to 4 classes)")
        except Exception as e:
            print(f"Failed to load MobileNetV3 model: {e}")
            self.mobilenet_model = None
            
        # Load RetinaNet model - 使用原始RetinaNet实现
        try:
            import sys
            sys.path.append('retinanet-pytorch-master')
            from retinanet import Retinanet
            
            print("🔄 使用原始RetinaNet实现加载模型...")
            
            # 使用原始RetinaNet类
            self.retinanet_original = Retinanet(
                model_path=r'G:\capstone\retinanet-pytorch-master\logs\best_epoch_weights.pth',
                classes_path=r'G:\capstone\retinanet-pytorch-master\model_data\voc_classes.txt',
                confidence=0.3,
                nms_iou=0.3,
                phi=3,  # ResNet101 (匹配权重文件架构)
                cuda=torch.cuda.is_available()
            )
            
            self.retinanet_model = self.retinanet_original
            print("✅ RetinaNet模型加载成功 (使用原始实现)")
            
        except Exception as e:
            print(f"❌ 原始RetinaNet加载失败: {e}")
            # 降级方案：使用我们自己的实现但不加载权重
            try:
                print("🔄 尝试创建未训练的RetinaNet模型...")
                self.retinanet_model = retinanet_resnet50(num_classes=4)
                self.retinanet_model.to(self.device)
                self.retinanet_model.eval()
                self.retinanet_original = None
                print("✅ 创建了未训练的RetinaNet模型 (仅用于测试)")
            except Exception as e2:
                print(f"❌ 创建RetinaNet模型也失败: {e2}")
                self.retinanet_model = None
                self.retinanet_original = None
            
        # 类别标签 - 更新为最新的4类（已移除bat类）
        self.yolo_classes = ['knife', 'handgun', 'grenade', 'mobile']
        self.rf_classes = ['knife', 'handgun', 'grenade', 'mobile']
        self.mobilenet_classes = ['knife', 'handgun', 'grenade', 'mobile']
        self.retinanet_classes = ['knife', 'handgun', 'grenade', 'mobile']
        
        print("🎯 检测类别: knife(刀具), handgun(手枪), grenade(手榴弹), mobile(手机)")
        
        # Data preprocessing
        self.rf_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
        
        self.mobilenet_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.retinanet_transform = transforms.Compose([
            transforms.Resize((600, 600)),
            transforms.ToTensor(),
        ])


    def predict_yolo(self, frame):
        """YOLO detection"""
        if self.yolo_model is None:
            return [], "YOLO model not loaded"
            
        try:
            results = self.yolo_model.predict(frame, conf=0.25, iou=0.45)[0]
            detections = []
            
            if results.boxes is not None:
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': conf,
                        'class': self.yolo_classes[cls] if cls < len(self.yolo_classes) else str(cls),
                        'type': 'detection'
                    })
            
            return detections, "YOLO detection completed"
        except Exception as e:
            return [], f"YOLO detection failed: {e}"



    def predict_rf(self, frame):
        """Random Forest classification"""
        if self.rf_model is None or self.resnet is None:
            return [], "Random Forest model not loaded"
            
        try:
            # Convert to PIL image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # Extract features
            image_tensor = self.rf_transform(pil_image)
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.resnet(image_tensor).cpu().numpy()
                
            # Predict
            prediction = self.rf_model.predict(features)[0]
            probabilities = self.rf_model.predict_proba(features)[0]
            
            result = [{
                'class': self.rf_classes[prediction],
                'confidence': float(max(probabilities)),
                'type': 'classification'
            }]
            
            return result, "Random Forest classification completed"
        except Exception as e:
            return [], f"Random Forest prediction failed: {e}"

    def predict_mobilenet(self, frame):
        """MobileNetV3 classification"""
        if self.mobilenet_model is None:
            return [], "MobileNetV3 model not loaded"
            
        try:
            # Convert to PIL image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # Preprocess
            image_tensor = self.mobilenet_transform(pil_image)
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.mobilenet_model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)
                prediction = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][prediction].item()
            
            result = [{
                'class': self.mobilenet_classes[prediction],
                'confidence': float(confidence),
                'type': 'classification'
            }]
            
            return result, "MobileNetV3 classification completed"
        except Exception as e:
            return [], f"MobileNetV3 prediction failed: {e}"

    def predict_retinanet(self, frame):
        """RetinaNet detection"""
        if self.retinanet_model is None:
            return [], "RetinaNet model not loaded"
            
        try:
                        # 转换为PIL图像
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # 使用原始RetinaNet实现
            if hasattr(self, 'retinanet_original') and self.retinanet_original is not None:
                try:
                    # 导入必要的工具函数
                    import sys
                    sys.path.append('retinanet-pytorch-master')
                    from utils.utils import cvtColor, preprocess_input, resize_image
                    from utils.utils_bbox import decodebox, non_max_suppression
                    
                    # 图像预处理
                    image_shape = np.array(np.shape(pil_image)[0:2])
                    image = cvtColor(pil_image)
                    image_data = resize_image(image, (self.retinanet_original.input_shape[1], self.retinanet_original.input_shape[0]), self.retinanet_original.letterbox_image)
                    image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, dtype='float32')), (2, 0, 1)), 0)
                    
                    # 模型推理
                    with torch.no_grad():
                        images = torch.from_numpy(image_data)
                        if self.retinanet_original.cuda:
                            images = images.cuda()
                        _, regression, classification, anchors = self.retinanet_original.net(images)
                        
                        # 解码检测结果
                        outputs = decodebox(regression, anchors, self.retinanet_original.input_shape)
                        results = non_max_suppression(torch.cat([outputs, classification], axis=-1), 
                                                  self.retinanet_original.input_shape,
                                                  image_shape, 
                                                  self.retinanet_original.letterbox_image, 
                                                  conf_thres=self.retinanet_original.confidence,
                                                  nms_thres=self.retinanet_original.nms_iou)
                        
                        # 处理检测结果
                        if results[0] is None or len(results[0]) == 0:
                            return [], "RetinaNet detection completed (原始实现 - 无检测)"
                        
                        # 提取检测信息
                        top_label = np.array(results[0][:, 5], dtype='int32')
                        top_conf = results[0][:, 4]
                        top_boxes = results[0][:, :4]
                        
                        # 转换为标准格式
                        result = []
                        for i in range(len(top_label)):
                            class_id = int(top_label[i])
                            confidence = float(top_conf[i])
                            box = top_boxes[i]
                            
                            if class_id < len(self.retinanet_original.class_names):
                                # 转换坐标格式
                                top, left, bottom, right = box
                                x1, y1, x2, y2 = int(left), int(top), int(right), int(bottom)
                                
                                result.append({
                                    'class': self.retinanet_original.class_names[class_id],
                                    'confidence': confidence,
                                    'bbox': [x1, y1, x2, y2],
                                    'type': 'detection'
                                })
                        
                        return result, f"RetinaNet detection completed (原始实现 - 检测到{len(result)}个对象)"
                        
                except Exception as e:
                    return [], f"RetinaNet original implementation failed: {str(e)}"
            
            # 使用我们自己的实现（未训练模型）
            try:
                # 图像预处理
                image_resized = pil_image.resize((600, 600), Image.BICUBIC)
                image_array = np.array(image_resized, dtype='float32')
                
                # 标准化
                image_array /= 255.0
                mean = np.array([0.406, 0.456, 0.485])
                std = np.array([0.225, 0.224, 0.229])
                image_array = (image_array - mean) / std
                
                # 转换为tensor
                image_tensor = torch.from_numpy(np.transpose(image_array, (2, 0, 1))).float()
                image_tensor = image_tensor.unsqueeze(0).to(self.device)
                
            except Exception as e:
                return [], f"RetinaNet custom implementation failed: {str(e)}"
                
                with torch.no_grad():
                    _, regression, classification, anchors = self.retinanet_model(image_tensor)
                    
                    # 简化的后处理 - 选择最高置信度的预测
                    scores = torch.max(classification, dim=2)[0]
                    max_scores, max_indices = torch.max(scores, dim=1)
                    
                    if max_scores[0] > 0.3:  # 置信度阈值
                        class_id = torch.max(classification[0, max_indices[0]], dim=0)[1].item()
                        confidence = max_scores[0].item()
                        
                        if class_id < len(self.retinanet_classes):
                            result = [{
                                'class': self.retinanet_classes[class_id],
                                'confidence': float(confidence),
                                'type': 'detection'
                            }]
                        else:
                            result = []
                    else:
                        result = []
            
                return result, "RetinaNet detection completed (未训练模型)"
            
        except Exception as e:
            return [], f"RetinaNet prediction failed: {e}"

    def process_frame(self, frame, apply_thermal=False, model_type='all'):
        """Process single frame"""
        if apply_thermal:
            # 确保图像是8位格式并应用官方OpenCV COLORMAP_INFERNO热成像效果
            frame_normalized = np.zeros(frame.shape, dtype=np.uint8)
            cv2.normalize(frame, frame_normalized, 0, 255, cv2.NORM_MINMAX)
            frame = cv2.applyColorMap(frame_normalized, cv2.COLORMAP_INFERNO)
            # 轻微增强对比度以保持INFERNO滤镜的标准外观
            frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=5)
            
        results = []
        status_messages = []
        annotated_frame = frame.copy()
        h, w = frame.shape[:2]
        
        # 优化处理逻辑，避免重复计算
        selected_models = []
        if model_type == 'all':
            selected_models = ['yolo', 'rf', 'mobilenet', 'retinanet']
        else:
            selected_models = [model_type]
            
        for model in selected_models:
            if model == 'yolo':
                yolo_results, yolo_status = self.predict_yolo(frame)
                results.extend(yolo_results)
                status_messages.append(yolo_status)
                
                # Draw YOLO detection boxes
                for result in yolo_results:
                    if result['type'] == 'detection':
                        x1, y1, x2, y2 = result['bbox']
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"YOLO-{result['class']}: {result['confidence']:.2f}"
                        cv2.putText(annotated_frame, label, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                  
            elif model == 'rf':
                rf_results, rf_status = self.predict_rf(frame)
                results.extend(rf_results)
                status_messages.append(rf_status)
                
                # Draw Random Forest classification box
                for result in rf_results:
                    if result['type'] == 'classification':
                        x1, y1 = 10, 10
                        x2, y2 = w//3, h//3
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        label = f"RF-{result['class']}: {result['confidence']:.2f}"
                        cv2.putText(annotated_frame, label, (x1, y1-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                
            elif model == 'mobilenet':
                mobilenet_results, mobilenet_status = self.predict_mobilenet(frame)
                results.extend(mobilenet_results)
                status_messages.append(mobilenet_status)
                
                # Draw MobileNet classification box
                for result in mobilenet_results:
                    if result['type'] == 'classification':
                        x1, y1 = w-w//3-10, 10
                        x2, y2 = w-10, h//3
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        label = f"MobileNet-{result['class']}: {result['confidence']:.2f}"
                        cv2.putText(annotated_frame, label, (x1, y1-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                  
            elif model == 'retinanet':
                retinanet_results, retinanet_status = self.predict_retinanet(frame)
                results.extend(retinanet_results)
                status_messages.append(retinanet_status)
                
                # Draw RetinaNet detection/classification box
                for result in retinanet_results:
                    if result['type'] == 'detection':
                        # 使用真实的检测框坐标
                        if 'bbox' in result:
                            x1, y1, x2, y2 = result['bbox']
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                            label = f"RetinaNet-{result['class']}: {result['confidence']:.2f}"
                            cv2.putText(annotated_frame, label, (x1, y1-10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
                        else:
                            # 如果没有bbox，显示为分类结果
                            x1, y1 = w-w//3-10, h//2
                            x2, y2 = w-10, h//2 + h//4
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                            label = f"RetinaNet-{result['class']}: {result['confidence']:.2f}"
                            cv2.putText(annotated_frame, label, (x1, y1-10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
                    elif result['type'] == 'classification':
                        # 作为分类结果显示
                        x1, y1 = w-w//3-10, h//2
                        x2, y2 = w-10, h//2 + h//4
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                        label = f"RetinaNet-{result['class']}: {result['confidence']:.2f}"
                        cv2.putText(annotated_frame, label, (x1, y1-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            
        return annotated_frame, results, status_messages

    def frame_to_qt(self, frame):
        """Convert OpenCV frame to Qt format"""
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(qt_image)

class ThermalDetectorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Multi-Model Thermal Weapon Detection System")
        self.setGeometry(100, 100, 1400, 900)
        
        # Initialize variables
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # Initialize multi-model detector
        self.detector = MultiModelDetector()
        
        # Print model loading status
        print("\n" + "="*50)
        print("🚀 热成像武器检测系统 - 模型加载状态")
        print("="*50)
        print(f"YOLO Model: {self.detector.current_model_name}")
        print(f"    Path: {self.detector.current_model_path}")
        if "YOLOv11" in self.detector.current_model_name:
            print("    🚀 特性: YOLOv11架构 - C3k2+C2PSA优化 + 超快推理")
        print(f"Random Forest: {'✅ 已加载' if self.detector.rf_model is not None else '❌ 失败'}")
        print(f"MobileNetV3: {'✅ 已加载' if self.detector.mobilenet_model is not None else '❌ 失败'}")
        print(f"RetinaNet: {'✅ 已加载' if self.detector.retinanet_model is not None else '❌ 失败'}")
        print("="*50)
        print("🔥 热成像滤镜: OpenCV COLORMAP_INFERNO (官方标准)")
        print("="*50)
        
        # Setup UI
        self.init_ui()
        
    def init_ui(self):
        # Main layout: horizontal
        main_layout = QHBoxLayout()
        
        # Left side: vertical layout (control panel + video display)
        left_layout = QVBoxLayout()
        
        # Control panel
        control_layout = QVBoxLayout()
        
        # Model selection (without label)
        self.model_combo = QComboBox()
        self.model_combo.addItems(['All Models', 'YOLO Detection', 'Random Forest', 'MobileNetV3', 'RetinaNet'])
        control_layout.addWidget(self.model_combo)
        
        # Control buttons
        button_layout = QHBoxLayout()
        
        self.start_button = QPushButton('Start Detection')
        self.start_button.clicked.connect(self.toggle_detection)
        button_layout.addWidget(self.start_button)
        
        self.image_button = QPushButton('Image Detection')
        self.image_button.clicked.connect(self.image_detection_dialog)
        button_layout.addWidget(self.image_button)
        
        self.video_button = QPushButton('Video Detection')
        self.video_button.clicked.connect(self.video_detection_dialog)
        button_layout.addWidget(self.video_button)
        
        self.save_button = QPushButton('Save Result')
        self.save_button.clicked.connect(self.save_current_frame)
        button_layout.addWidget(self.save_button)
        
        self.model_info_button = QPushButton('Model Info')
        self.model_info_button.clicked.connect(self.show_model_info)
        button_layout.addWidget(self.model_info_button)
        
        control_layout.addLayout(button_layout)
        left_layout.addLayout(control_layout)
        
        # Video display
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(900, 700)
        self.video_label.setStyleSheet("border: 1px solid black;")
        left_layout.addWidget(self.video_label)
        
        # Right side: detection results list
        right_layout = QVBoxLayout()
        result_label = QLabel("Detection Results:")
        result_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        right_layout.addWidget(result_label)
        
        self.result_list = QListWidget()
        self.result_list.setFixedWidth(450)
        right_layout.addWidget(self.result_list)
        
        # Status information
        status_label = QLabel("Status Information:")
        status_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        right_layout.addWidget(status_label)
        
        self.status_list = QListWidget()
        self.status_list.setFixedWidth(450)
        self.status_list.setMaximumHeight(150)
        right_layout.addWidget(self.status_list)
        
        # Combine main layout
        main_layout.addLayout(left_layout)
        main_layout.addLayout(right_layout)
        
        # Set main window widget
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

    def get_selected_model(self):
        """Get selected model type"""
        model_map = {
            'All Models': 'all',
            'YOLO Detection': 'yolo', 
            'Random Forest': 'rf',
            'MobileNetV3': 'mobilenet',
            'RetinaNet': 'retinanet'
        }
        return model_map[self.model_combo.currentText()]
        
    def toggle_detection(self):
        if self.timer.isActive():
            self.timer.stop()
            if self.cap is not None and hasattr(self.cap, 'isOpened') and self.cap.isOpened():
                # 在停止检测前，显示最后一帧的热成像效果
                ret, frame = self.cap.read()
                if ret:
                    processed_frame = cv2.applyColorMap(frame, cv2.COLORMAP_INFERNO)
                    self.display_results(processed_frame, [], ['Detection stopped'])
                self.cap.release()
            else:
                # 如果摄像头已关闭，显示黑色的热成像效果帧
                blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                processed_frame = cv2.applyColorMap(blank_frame, cv2.COLORMAP_INFERNO)
                self.display_results(processed_frame, [], ['Camera disconnected'])
            self.start_button.setText('Start Detection')
        else:
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not (hasattr(self.cap, 'isOpened') and self.cap.isOpened()):
                # 如果摄像头打开失败，显示黑色的热成像效果帧
                blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                processed_frame = cv2.applyColorMap(blank_frame, cv2.COLORMAP_INFERNO)
                self.display_results(processed_frame, [], ['Failed to open camera'])
                self.result_list.addItem('Failed to open camera!')
                self.cap = None
                return
                
            # 设置摄像头参数以提高帧率
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*'MJPG'))
            
            # 立即显示第一帧的热成像效果
            ret, frame = self.cap.read()
            if ret:
                processed_frame = cv2.applyColorMap(frame, cv2.COLORMAP_INFERNO)
                self.display_results(processed_frame, [], ['Detection started'])
            
            self.timer.start(20)  # 降低到20ms以提高帧率
            self.start_button.setText('Stop Detection')
            
    def update_frame(self):
        if self.cap is not None and hasattr(self.cap, 'read') and hasattr(self.cap, 'isOpened') and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # 始终应用热成像效果
                model_type = self.get_selected_model()
                processed_frame, results, status_messages = self.detector.process_frame(frame, True, model_type)
                
                # 检查是否是视频文件（不是摄像头）
                if hasattr(self.cap, 'get'):
                    current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                    total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    
                    # 如果是视频文件，添加进度信息
                    if total_frames > 0:
                        progress = (current_frame / total_frames) * 100
                        status_messages.append(f"视频进度: {current_frame}/{total_frames} ({progress:.1f}%)")
                
                # Display results
                self.display_results(processed_frame, results, status_messages)
            else:
                # 视频播放结束
                self.timer.stop()
                self.cap.release()
                self.cap = None
                
                # 显示播放结束信息
                blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                processed_frame = cv2.applyColorMap(blank_frame, cv2.COLORMAP_INFERNO)
                self.display_results(processed_frame, [], ['✅ 视频检测完成'])
                
                self.result_list.addItem("✅ 视频检测完成")
                self.start_button.setText('Start Detection')
        else:
            # 如果摄像头未就绪，显示黑色的热成像效果帧
            blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            processed_frame = cv2.applyColorMap(blank_frame, cv2.COLORMAP_INFERNO)
            self.display_results(processed_frame, [], ['Camera not ready or disconnected'])
            
    def image_detection_dialog(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Image Files (*.png *.jpg *.jpeg)")
        if file_name:
            frame = cv2.imread(file_name)
            if frame is not None:
                model_type = self.get_selected_model()
                processed_frame, results, status_messages = self.detector.process_frame(frame, True, model_type)
                self.display_results(processed_frame, results, status_messages)

    def video_detection_dialog(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Video Files (*.mp4 *.avi *.mov *.mkv)")
        if file_name:
            # 停止当前摄像头检测（如果正在运行）
            if self.timer.isActive():
                self.timer.stop()
                if self.cap is not None:
                    self.cap.release()
                self.start_button.setText('Start Detection')
            
            # 打开视频文件
            self.cap = cv2.VideoCapture(file_name)
            if not self.cap.isOpened():
                self.result_list.clear()
                self.result_list.addItem(f"❌ 无法打开视频文件: {file_name}")
                return
            
            # 获取视频信息
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            
            self.result_list.clear()
            self.result_list.addItem(f"📹 视频文件: {os.path.basename(file_name)}")
            self.result_list.addItem(f"📊 帧率: {fps:.1f} FPS")
            self.result_list.addItem(f"⏱️ 时长: {duration:.1f} 秒")
            self.result_list.addItem(f"🎬 总帧数: {frame_count}")
            self.result_list.addItem("🚀 开始视频检测...")
            
            # 设置定时器播放视频（调整速度以匹配原始帧率）
            timer_interval = max(1, int(1000 / fps)) if fps > 0 else 33  # 至少1ms间隔
            self.timer.start(timer_interval)
            self.start_button.setText('Stop Video')
        
    def display_results(self, frame, results, status_messages):
        self.result_list.clear()
        self.status_list.clear()
        
        # Display detection results
        if results and len(results) > 0:
            for i, result in enumerate(results):
                try:
                    # 检查结果格式
                    if not isinstance(result, dict):
                        continue
                    if 'type' not in result or 'class' not in result or 'confidence' not in result:
                        continue
                        
                    if result['type'] == 'detection':
                        if 'bbox' in result:
                            x1, y1, x2, y2 = result['bbox']
                            item_text = f"[Detection] {result['class']}: {result['confidence']:.3f} Location: ({x1},{y1})-({x2},{y2})"
                            self.result_list.addItem(item_text)
                        else:
                            # 检测结果但没有bbox，当作分类处理
                            item_text = f"[Detection-NoBox] {result['class']}: {result['confidence']:.3f}"
                            self.result_list.addItem(item_text)
                    elif result['type'] == 'classification':
                        item_text = f"[Classification] {result['class']}: {result['confidence']:.3f}"
                        self.result_list.addItem(item_text)
                    else:
                        # 未知类型，安全显示
                        item_text = f"[{result.get('type', 'Unknown')}] {result['class']}: {result['confidence']:.3f}"
                        self.result_list.addItem(item_text)
                except Exception as e:
                    # 如果单个结果处理失败，跳过并记录
                    error_text = f"[Error] Failed to display result {i}: {str(e)}"
                    self.result_list.addItem(error_text)
                    continue
        else:
            self.result_list.addItem("No objects detected")
            
        # Display status information
        for status in status_messages:
            self.status_list.addItem(status)
            
        # Convert and display image
        qt_image = self.detector.frame_to_qt(frame)
        self.video_label.setPixmap(qt_image.scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            
    def save_current_frame(self):
        """保存当前检测结果帧"""
        try:
            current_pixmap = self.video_label.pixmap()
            if current_pixmap is not None:
                file_name, _ = QFileDialog.getSaveFileName(
                    self, "保存检测结果", 
                    f"thermal_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                    "PNG Files (*.png);;JPG Files (*.jpg);;All Files (*)"
                )
                if file_name:
                    current_pixmap.save(file_name)
                    self.result_list.addItem(f"✅ 已保存: {os.path.basename(file_name)}")
            else:
                self.result_list.addItem("❌ 没有可保存的图像")
        except Exception as e:
            self.result_list.addItem(f"❌ 保存失败: {str(e)}")
    
    def show_model_info(self):
        """显示详细的模型信息"""
        self.result_list.clear()
        self.result_list.addItem("=" * 50)
        self.result_list.addItem("🤖 当前模型详细信息")
        self.result_list.addItem("=" * 50)
        
        # YOLO模型信息
        if self.detector.yolo_model is not None:
            self.result_list.addItem(f"✅ YOLO模型: {self.detector.current_model_name}")
            self.result_list.addItem(f"📁 路径: {self.detector.current_model_path}")
            
            # 显示模型特点信息
            if "YOLOv11" in self.detector.current_model_name:
                self.result_list.addItem("🚀 YOLOv8模型特点:")
                self.result_list.addItem("   • 最新架构: YOLOv8 ")
                self.result_list.addItem("   • 核心优化: C3k2模块 + C2PSA注意力机制")
                self.result_list.addItem("   • 超快推理: 6-8ms推理速度")
                self.result_list.addItem("   • 轻量参数: 9.4M参数, 18.29MB模型大小")
                self.result_list.addItem("   • OD数据集: 专业武器检测数据集训练")
                self.result_list.addItem("   • GPU加速: 支持CUDA优化推理")
                self.result_list.addItem("   • 4类检测: knife, handgun, grenade, mobile")
            else:
                self.result_list.addItem("⚠️ 模型状态: 未能加载指定模型")
            
            self.result_list.addItem(f"🎯 检测类别: {', '.join(self.detector.yolo_classes)}")
            self.result_list.addItem(f"💻 运行设备: {self.detector.device}")
        else:
            self.result_list.addItem("❌ YOLO模型未加载")
        
        self.result_list.addItem("")
        
        # 其他模型状态
        models_status = [
            ("Random Forest", self.detector.rf_model is not None),
            ("MobileNetV3", self.detector.mobilenet_model is not None),
            ("RetinaNet", self.detector.retinanet_model is not None)
        ]
        
        for model_name, is_loaded in models_status:
            status = "✅ 已加载" if is_loaded else "❌ 未加载"
            self.result_list.addItem(f"{model_name}: {status}")
        
        self.result_list.addItem("")
        self.result_list.addItem("🔥 热成像滤镜: OpenCV COLORMAP_INFERNO")
        self.result_list.addItem("📊 检测类别数: 4类")
        self.result_list.addItem("🎨 界面框架: PyQt5")
        self.result_list.addItem("=" * 50)

    def closeEvent(self, event):
        if self.cap is not None and hasattr(self.cap, 'release'):
            self.cap.release()
        if self.timer.isActive():
            self.timer.stop()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = ThermalDetectorGUI()
    window.show()
    sys.exit(app.exec_()) 