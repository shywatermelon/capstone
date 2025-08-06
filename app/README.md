# 武器检测系统 - 三模型集成

这是一个基于Flask的武器检测Web应用，集成了三个不同的机器学习模型：

1. **随机森林分类器** - 基于ResNet18特征提取的分类模型
2. **YOLO目标检测** - 实时目标检测模型
3. **MobileNetV3分类器** - 轻量级深度学习分类模型

## 功能特点

- 🖼️ 支持图片上传和拖拽
- 🔍 三模型协同检测
- 📊 实时结果显示
- 🎨 现代化UI界面
- 📱 响应式设计
- ⚡ 实时健康状态监控

## 系统要求

- Python 3.8+
- CUDA支持（可选，用于GPU加速）
- 至少4GB内存

## 安装步骤

### 1. 安装依赖

```bash
cd app
pip install -r requirements.txt
```

### 2. 确保模型文件存在

确保以下模型文件在项目根目录中：
- `rf_model.joblib` - 随机森林模型
- `best.pt` - YOLO检测模型
- `mobilenetv3_best.pth` - MobileNetV3分类模型

### 3. 启动应用

```bash
python run.py
```

或者直接运行：

```bash
python main.py
```

### 4. 访问应用

打开浏览器访问：http://localhost:5000

## 使用说明

### 上传图片
1. 点击上传区域或拖拽图片到指定区域
2. 支持JPG、PNG、JPEG格式
3. 最大文件大小16MB

### 检测过程
1. 选择图片后点击"开始检测"
2. 系统会同时运行三个模型
3. 等待检测完成（通常几秒钟）

### 查看结果
- **随机森林结果**：显示分类结果和各类别概率
- **YOLO检测结果**：显示检测到的目标位置和置信度
- **MobileNetV3结果**：显示分类结果和置信度

## 模型说明

### 随机森林分类器
- 基于ResNet18提取的特征
- 支持5个类别：knife, handgun, grenade, mobile, bat
- 快速分类，适合实时应用

### YOLO目标检测
- 基于YOLOv5架构
- 检测武器目标位置
- 提供边界框坐标和置信度

### MobileNetV3分类器
- 轻量级深度学习模型
- 支持5个类别分类
- 平衡速度和准确性

## API接口

### 健康检查
```
GET /health
```

### 图像检测
```
POST /detect
Content-Type: application/json

{
    "image": "base64_encoded_image_data"
}
```

## 故障排除

### 模型加载失败
1. 检查模型文件是否存在
2. 确认文件路径正确
3. 检查模型文件是否损坏

### 内存不足
1. 关闭其他应用程序
2. 使用CPU模式（修改device设置）
3. 减少批处理大小

### CUDA错误
1. 检查CUDA版本兼容性
2. 安装对应版本的PyTorch
3. 使用CPU模式作为备选

## 开发说明

### 项目结构
```
app/
├── main.py              # Flask应用主文件
├── run.py               # 启动脚本
├── requirements.txt     # 依赖包列表
├── templates/
│   └── index.html      # 前端页面
└── README.md           # 说明文档
```

### 添加新模型
1. 在`load_models()`函数中添加模型加载代码
2. 创建对应的预测函数
3. 在`process_image()`中集成新模型
4. 更新前端显示逻辑

### 自定义类别
修改以下变量：
- `RF_CLASSES`
- `YOLO_CLASSES` 
- `MOBILENET_CLASSES`

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，请联系开发团队。 