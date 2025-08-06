from ultralytics import YOLO
import os
# import torch
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# torch.cuda.device_count()
# 加载模型
model = YOLO('yolo11s.yaml').load('yolo11s.pt')  # 从YAML构建并转移权重
# model = YOLO('./runs/detect/train3/weights/last.pt')
if __name__ == '__main__':
    # 训练模型
    results = model.train(data=r'E:\OD\OD-WeaponDetection-thermal_balanced_custom\data.yaml', mode='detection',epochs=200, imgsz=640, batch=32, device='0',workers=8,resume=True)

    metrics = model.val()

