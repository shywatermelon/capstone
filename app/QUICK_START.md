# 🚀 快速启动指南

## 第一步：安装依赖

```bash
cd app
pip install -r requirements.txt
```

## 第二步：测试模型

```bash
python test_models.py
```

这个脚本会检查：
- ✅ 三个模型文件是否存在
- ✅ 模型是否能正常加载
- ✅ 模型是否能进行预测

## 第三步：启动Web应用

```bash
python simple_run.py
```

## 第四步：访问应用

打开浏览器访问：http://localhost:5000

## 常见问题

### ❌ 模型文件不存在
确保以下文件在项目根目录：
- `rf_model.joblib`
- `best.pt` 
- `mobilenetv3_best.pth`

### ❌ 依赖安装失败
```bash
# 升级pip
pip install --upgrade pip

# 安装PyTorch (CPU版本)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 安装其他依赖
pip install flask opencv-python pillow numpy scikit-learn joblib ultralytics
```

### ❌ CUDA错误
如果遇到CUDA错误，系统会自动使用CPU模式。

### ❌ 端口被占用
修改端口号：
```python
# 在simple_run.py中修改
app.run(debug=True, host='0.0.0.0', port=5001)  # 改为5001
```

## 使用说明

1. **上传图片**：点击或拖拽图片到上传区域
2. **开始检测**：点击"开始检测"按钮
3. **查看结果**：三个模型的结果会同时显示
4. **重新检测**：点击"重新选择"按钮

## 系统要求

- Python 3.8+
- 4GB+ 内存
- 支持的操作系统：Windows, macOS, Linux

## 获取帮助

如果遇到问题，请：
1. 运行 `python test_models.py` 检查模型状态
2. 查看控制台错误信息
3. 确认所有依赖已正确安装 