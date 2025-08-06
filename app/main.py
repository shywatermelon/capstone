from flask import Flask, render_template, request, jsonify, send_file
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import joblib
import base64
import io
import json
from datetime import datetime
import logging
from werkzeug.utils import secure_filename

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='static', static_url_path='/static')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Set video save directory
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
VIDEO_SAVE_DIR = os.path.join(STATIC_DIR, 'results')
os.makedirs(VIDEO_SAVE_DIR, exist_ok=True)

# Set model paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# RetinaNet模型路径
RETINANET_MODEL_PATH = r'G:\capstone\retinanet-pytorch-master\logs\best_epoch_weights.pth'
RETINANET_CLASSES_PATH = r'G:\capstone\retinanet-pytorch-master\model_data\voc_classes.txt'

# Use YOLOv8 model only
def get_best_yolo_model_path():
    """获取YOLOv8模型"""
    # YOLOv8模型路径
    new_od_model_path = r'G:\capstone\OD\runs\detect\train\weights\best.pt'
    
    if os.path.exists(new_od_model_path):
        model_info = "YOLOv8 (最新训练模型) 🚀"
        logger.info(f"🚀 Web应用加载YOLOv8模型: {new_od_model_path}")
        logger.info("   📊 数据集: 最新OD武器检测数据集")
        logger.info("   🎯 架构: YOLOv8 (C3 + C2PSA优化)")
        logger.info("   🔥 类别: knife, handgun, grenade, mobile (4类)")
        logger.info("   ⚡ 性能: 6-8ms推理速度, 11.2M参数")
        logger.info("   🎖️  状态: Web应用YOLOv8模型")
        return new_od_model_path, model_info
    else:
        logger.error(f"❌ YOLOv8模型文件不存在: {new_od_model_path}")
        logger.error("❌ Web应用仅支持YOLOv8模型，请检查模型文件路径")
        return None, "模型文件不存在"

# 动态获取最佳YOLO模型路径
YOLO_MODEL_PATH, YOLO_MODEL_INFO = get_best_yolo_model_path()

# Global variables for models
yolo_model = None
retinanet_model = None
current_yolo_model_info = YOLO_MODEL_INFO
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Class names
YOLO_CLASSES = ['knife', 'handgun', 'grenade', 'mobile']
RETINANET_CLASSES = ['knife', 'handgun', 'grenade', 'mobile']

ALLOWED_VIDEO_EXTENSIONS = {'mp4'}  # 只允许MP4格式输入

def allowed_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

def init_models():
    """Initialize model configurations without loading them"""
    logger.info("🚀 初始化模型配置 (按需加载策略)")
    logger.info("💡 模型将在首次使用时动态加载，避免GPU内存冲突")
    return True

def clear_gpu_memory():
    """清理GPU内存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info(f"🧹 GPU内存已清理")

def load_yolo_model():
    """按需加载YOLO模型"""
    global yolo_model
    if yolo_model is not None:
        logger.info("✅ YOLO模型已加载，跳过重复加载")
        return True
        
    try:
        logger.info("🔄 动态加载YOLO模型...")
        clear_gpu_memory()
        
        if not os.path.exists(YOLO_MODEL_PATH):
            logger.error(f"YOLO模型文件不存在: {YOLO_MODEL_PATH}")
            return False
            
        from ultralytics import YOLO
        yolo_model = YOLO(YOLO_MODEL_PATH)
        # 设置较低的置信度阈值以便检测更多目标
        yolo_model.conf = 0.1  # 降低置信度阈值
        yolo_model.iou = 0.45  # NMS IoU阈值
        logger.info("✅ YOLO模型加载成功 (conf=0.1, iou=0.45)")
        return True
    except Exception as e:
        logger.error(f"❌ YOLO模型加载失败: {e}")
        return False

def load_retinanet_model():
    """按需加载RetinaNet模型"""
    global retinanet_model
    if retinanet_model is not None:
        logger.info("✅ RetinaNet模型已加载，跳过重复加载")
        return True
        
    try:
        logger.info("🔄 动态加载RetinaNet模型...")
        clear_gpu_memory()
        
        import sys
        import os
        # 添加RetinaNet项目路径
        retinanet_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'retinanet-pytorch-master'))
        if retinanet_path not in sys.path:
            sys.path.insert(0, retinanet_path)
        
        logger.info(f"📁 RetinaNet路径: {retinanet_path}")
        
        # 验证RetinaNet模块是否存在
        retinanet_py_path = os.path.join(retinanet_path, 'retinanet.py')
        if not os.path.exists(retinanet_py_path):
            raise ImportError(f"RetinaNet模块不存在: {retinanet_py_path}")
        
        from retinanet import Retinanet
        
        retinanet_model = Retinanet(
            model_path=RETINANET_MODEL_PATH,
            classes_path=RETINANET_CLASSES_PATH,
            confidence=0.05,  # 更低置信度阈值，让更多结果通过
            nms_iou=0.4,  # 稍微放松NMS，避免误删除handgun检测
            phi=3,  # ResNet101
            cuda=torch.cuda.is_available()
        )
        logger.info("✅ RetinaNet模型加载成功")
        logger.info(f"🎯 实际confidence: {retinanet_model.confidence}")
        return True
    except Exception as e:
        logger.error(f"❌ RetinaNet模型加载失败: {e}")
        return False

def predict_yolo(image):
    """YOLO object detection"""
    if yolo_model is None:
        return {"error": "YOLO model not loaded"}
    try:
        # Inference
        results = yolo_model(image)
        
        # Process YOLOv8 results
        boxes = results[0].boxes
        detections = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())  # Convert to integers
            conf = float(box.conf[0].item())  # Convert to Python float
            cls = int(box.cls[0].item())
            detections.append({
                "bbox": [x1, y1, x2, y2],  # Use integer coordinates
                "confidence": conf,
                "class": YOLO_CLASSES[cls] if cls < len(YOLO_CLASSES) else str(cls)
            })
                
        return {
            "detections": detections,
            "count": len(detections)
        }
    except Exception as e:
        logger.error(f"YOLO prediction failed: {str(e)}")
        return {"error": f"YOLO prediction failed: {str(e)}"}

def predict_retinanet(image):
    """RetinaNet object detection"""
    if retinanet_model is None:
        return {"error": "RetinaNet model not loaded"}
    
    try:
        # 使用RetinaNet进行检测
        import sys
        import os
        # 确保RetinaNet项目路径在sys.path中
        retinanet_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'retinanet-pytorch-master'))
        if retinanet_path not in sys.path:
            sys.path.insert(0, retinanet_path)
        from utils.utils import cvtColor, preprocess_input, resize_image
        from utils.utils_bbox import decodebox, non_max_suppression
        
        logger.info(f"🔍 RetinaNet检测开始 - 实际confidence: {retinanet_model.confidence}")
        
        # 转换为PIL Image如果需要
        if isinstance(image, torch.Tensor):
            # 从tensor转换为PIL Image
            image_np = image.permute(1, 2, 0).cpu().numpy()
            image_np = (image_np * 255).astype(np.uint8)
            pil_image = Image.fromarray(image_np)
        else:
            pil_image = image
        
        logger.info(f"📐 输入图像尺寸: {pil_image.size}")
        
        # 图像预处理（与原始方法相同）
        image_shape = np.array(np.shape(pil_image)[0:2])
        processed_image = cvtColor(pil_image)
        image_data = resize_image(processed_image, (retinanet_model.input_shape[1], retinanet_model.input_shape[0]), retinanet_model.letterbox_image)
        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, dtype='float32')), (2, 0, 1)), 0)
        
        logger.info(f"🔧 预处理后形状: {image_data.shape}, 输入尺寸: {retinanet_model.input_shape}")
        
        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if retinanet_model.cuda:
                images = images.cuda()
            _, regression, classification, anchors = retinanet_model.net(images)
            
            # 解码检测结果
            outputs = decodebox(regression, anchors, retinanet_model.input_shape)
            logger.info(f"🧮 原始outputs形状: {outputs.shape}")
            
            # NMS前的预测数量
            raw_predictions = torch.cat([outputs, classification], axis=-1)
            logger.info(f"🔢 NMS前预测数量: {raw_predictions.shape}")
            
            results = non_max_suppression(raw_predictions, retinanet_model.input_shape,
                                      image_shape, retinanet_model.letterbox_image, conf_thres=retinanet_model.confidence,
                                      nms_thres=retinanet_model.nms_iou)
            
            # 处理检测结果
            logger.info(f"🎯 NMS后结果: {results}")
            logger.info(f"📊 检测参数 - confidence: {retinanet_model.confidence}, nms_iou: {retinanet_model.nms_iou}")
            
            if results[0] is None or len(results[0]) == 0:
                logger.info("❌ RetinaNet: 没有找到任何检测结果")
                # 尝试降低confidence再试一次
                logger.info("🔄 尝试使用更低的confidence (0.01) 重新检测...")
                results_low = non_max_suppression(raw_predictions, retinanet_model.input_shape,
                                          image_shape, retinanet_model.letterbox_image, conf_thres=0.01,
                                          nms_thres=retinanet_model.nms_iou)
                logger.info(f"🔍 低confidence结果: {results_low}")
                if results_low[0] is not None and len(results_low[0]) > 0:
                    logger.info(f"💡 在confidence=0.01时找到了 {len(results_low[0])} 个检测结果")
                    results = results_low
                else:
                    return {"detections": [], "count": 0}
            
            top_label = np.array(results[0][:, 5], dtype='int32')
            top_conf = results[0][:, 4]
            top_boxes = results[0][:, :4]
            
            # 转换为API格式
            detections = []
            handgun_detections = []  # 优先保存handgun检测
            
            for i in range(len(top_label)):
                class_id = int(top_label[i])
                confidence = float(top_conf[i])
                box = top_boxes[i]
                
                if class_id < len(retinanet_model.class_names):
                    # 转换坐标格式 (top, left, bottom, right) -> (x1, y1, x2, y2)
                    top, left, bottom, right = box
                    x1, y1, x2, y2 = int(left), int(top), int(right), int(bottom)
                    
                    detection = {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": confidence,
                        "class": retinanet_model.class_names[class_id]
                    }
                    
                    # 优先处理handgun检测
                    if retinanet_model.class_names[class_id] == 'handgun':
                        handgun_detections.append(detection)
                        logger.info(f"🔫 发现handgun检测: confidence={confidence:.3f} at [{x1},{y1},{x2},{y2}]")
                    else:
                        detections.append(detection)
            
            # 智能过滤：处理handgun/knife混淆
            filtered_detections = smart_filter_handgun_knife_confusion(handgun_detections, detections)
            
            logger.info(f"RetinaNet: Found {len(filtered_detections)} detections after smart filtering")
            
            return {"detections": filtered_detections, "count": len(filtered_detections)}
            
    except Exception as e:
        logger.error(f"RetinaNet prediction failed: {str(e)}")
        return {"error": f"RetinaNet prediction failed: {str(e)}"}

def smart_filter_handgun_knife_confusion(handgun_detections, other_detections):
    """智能过滤器：处理handgun/knife混淆问题"""
    
    filtered_results = []
    
    # 1. 保留所有handgun检测（优先级最高）
    for handgun in handgun_detections:
        filtered_results.append(handgun)
        logger.info(f"✅ 保留handgun检测: {handgun['confidence']:.3f}")
    
    # 2. 处理其他检测，特别关注knife检测
    for detection in other_detections:
        if detection['class'] == 'knife':
            # 检查是否与handgun检测重叠
            overlaps_with_handgun = False
            for handgun in handgun_detections:
                if boxes_overlap(detection['bbox'], handgun['bbox'], threshold=0.3):
                    overlaps_with_handgun = True
                    logger.info(f"🔄 Knife检测与handgun重叠，跳过: {detection['confidence']:.3f}")
                    break
            
            if not overlaps_with_handgun:
                # 对于孤立的knife检测，应用更严格的置信度阈值
                if detection['confidence'] > 0.08:  # 比普通阈值稍高
                    filtered_results.append(detection)
                    logger.info(f"✅ 保留高置信度knife检测: {detection['confidence']:.3f}")
                else:
                    logger.info(f"❌ 过滤低置信度knife检测: {detection['confidence']:.3f}")
        else:
            # 非knife检测直接保留
            filtered_results.append(detection)
    
    logger.info(f"🧠 智能过滤结果: {len(handgun_detections)} handgun, {len(filtered_results)-len(handgun_detections)} others")
    return filtered_results

def boxes_overlap(bbox1, bbox2, threshold=0.3):
    """检查两个边界框是否重叠"""
    try:
        # bbox格式: [x1, y1, x2, y2]
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # 计算重叠区域
        overlap_x1 = max(x1_1, x1_2)
        overlap_y1 = max(y1_1, y1_2)
        overlap_x2 = min(x2_1, x2_2)
        overlap_y2 = min(y2_1, y2_2)
        
        if overlap_x1 >= overlap_x2 or overlap_y1 >= overlap_y2:
            return False
        
        # 计算重叠面积
        overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
        
        # 计算两个框的面积
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        # 计算IoU (Intersection over Union)
        iou = overlap_area / (area1 + area2 - overlap_area)
        
        return iou > threshold
    except:
        return False

def apply_thermal_filter(image):
    """Apply thermal imaging filter to PIL Image or ndarray, return BGR ndarray"""
    try:
        # Convert input image to BGR format numpy array
        if isinstance(image, Image.Image):
            image = np.array(image.convert('RGB'))[..., ::-1]  # PIL to BGR
        elif isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).cpu().numpy()
            image = (image * 255).astype(np.uint8)
        elif isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                # Use faster normalization method
                image = ((image - image.min()) * (255.0 / (image.max() - image.min()))).astype(np.uint8)
            if len(image.shape) == 2:  # Grayscale image
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 3 and image.dtype == np.uint8:
                if image.shape[2] == 3:  # Ensure BGR format
                    image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), cv2.COLOR_RGB2BGR)
        
        # Apply thermal imaging effect and enhance contrast
        color_img = cv2.applyColorMap(image, cv2.COLORMAP_INFERNO)
        color_img = cv2.convertScaleAbs(color_img, alpha=1.2, beta=10)
        
        return color_img
    except Exception as e:
        logger.error(f"Failed to apply thermal filter: {str(e)}")
        # If processing fails, return a black thermal effect frame
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        return cv2.applyColorMap(black_frame, cv2.COLORMAP_INFERNO)

def process_image(image_data, model_name):
    """Process image and perform selected model prediction, automatic thermal imaging filter"""
    try:
        # Decode base64 image
        image_data = image_data.split(',')[1] if ',' in image_data else image_data
        image_bytes = base64.b64decode(image_data)
        
        # Use OpenCV to read image data directly
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Image decoding failed")
            
        # Apply thermal imaging filter
        thermal_bgr = apply_thermal_filter(image)
        
        # Convert to PIL format for model processing
        thermal_pil = Image.fromarray(cv2.cvtColor(thermal_bgr, cv2.COLOR_BGR2RGB))
        
        results = {}
        
        # 按需加载并执行模型预测
        if model_name == 'yolo':
            if load_yolo_model():
                results['yolo_result'] = predict_yolo(thermal_bgr)
            else:
                results['yolo_result'] = {"error": "YOLO模型加载失败"}
        elif model_name == 'retinanet':
            if load_retinanet_model():
                results['retinanet_result'] = predict_retinanet(thermal_pil)
            else:
                results['retinanet_result'] = {"error": "RetinaNet模型加载失败"}
            
        # Use more efficient JPEG encoding
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 90]
        _, buffer = cv2.imencode('.jpg', thermal_bgr, encode_params)
        thermal_base64 = base64.b64encode(buffer).decode('utf-8')
        results['thermal_image'] = 'data:image/jpeg;base64,' + thermal_base64
        results['timestamp'] = datetime.now().isoformat()
        
        return results
    except Exception as e:
        logger.error(f"Image processing failed: {str(e)}")
        # If processing fails, return a black thermal effect frame
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        thermal_frame = cv2.applyColorMap(black_frame, cv2.COLORMAP_INFERNO)
        _, buffer = cv2.imencode('.jpg', thermal_frame)
        thermal_base64 = base64.b64encode(buffer).decode('utf-8')
        return {
            "error": f"Image processing failed: {str(e)}",
            "thermal_image": 'data:image/jpeg;base64,' + thermal_base64
        }

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    """Detection interface"""
    try:
        data = request.get_json()
        image_data = data.get('image')
        model_name = data.get('model', 'yolo')
        if not image_data:
            return jsonify({"error": "No image data provided"})
        # Process image
        results = process_image(image_data, model_name)
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": f"Detection failed: {str(e)}"})

@app.route('/health')
def health():
    """Health check - 按需加载状态"""
    models_status = {
        "yolo_model_loaded": yolo_model is not None,
        "retinanet_model_loaded": retinanet_model is not None
    }
    
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "gpu_available": True,
            "gpu_memory_allocated": f"{torch.cuda.memory_allocated() / 1024**2:.1f}MB",
            "gpu_memory_cached": f"{torch.cuda.memory_reserved() / 1024**2:.1f}MB"
        }
    else:
        gpu_info = {"gpu_available": False}
    
    return jsonify({
        "status": "healthy",
        "loading_strategy": "按需加载 (避免模型冲突)",
        "models": models_status,
        "yolo_model_info": current_yolo_model_info,
        "yolo_model_path": YOLO_MODEL_PATH if YOLO_MODEL_PATH else "未找到模型",
        "device": str(device),
        **gpu_info
    })

@app.route('/detect_video', methods=['POST'])
def detect_video():
    """Video detection interface, returns mp4 video download link with boxes"""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file detected'}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
            
        if not allowed_video_file(file.filename):
            return jsonify({'error': 'Unsupported video format. Please upload MP4 file only.'}), 400
        
        # 检查文件大小 (限制为100MB以提升处理效率)
        file.seek(0, 2)  # 移动到文件末尾
        file_size = file.tell()
        file.seek(0)  # 重置到开头
        
        max_size = 100 * 1024 * 1024  # 100MB
        if file_size > max_size:
            file_size_mb = file_size / (1024 * 1024)
            return jsonify({'error': f'文件过大 ({file_size_mb:.1f}MB)。最大支持: {max_size//1024//1024}MB。请压缩视频后重试。'}), 400
            
        # Generate safe filename - 统一使用AVI格式
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_filename = secure_filename(file.filename)
        input_path = os.path.join(VIDEO_SAVE_DIR, f'input_{timestamp}_{safe_filename}')
        
        # 强制使用AVI格式输出
        output_filename = f'result_{timestamp}_{safe_filename}'.replace('.mp4', '.avi').replace('.mov', '.avi').replace('.mkv', '.avi')
        if not output_filename.endswith('.avi'):
            output_filename = output_filename.rsplit('.', 1)[0] + '.avi'
        output_path = os.path.join(VIDEO_SAVE_DIR, output_filename)
        
        # Save uploaded video
        file.save(input_path)
        logger.info(f"Video saved to: {input_path}")
        
        # Open video file
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            logger.error("Could not open video file")
            return jsonify({'error': 'Could not open video file'}), 500
            
        # Get video info
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video info: {width}x{height} @ {fps}fps, Total frames: {total_frames}")
        
        # 只使用AVI格式的编码器配置
        encoders = [
            ('XVID', '.avi'),  # AVI with XVID (优先使用)
            ('MJPG', '.avi'),  # AVI with MJPG (备选)
            (-1, '.avi')       # System default (最后尝试)
        ]
        
        out = None
        used_encoder = None
        
        for encoder, ext in encoders:
            try:
                # 更新输出路径使用当前测试的扩展名
                current_output = output_path.rsplit('.', 1)[0] + ext
                logger.info(f"尝试使用编码器 {encoder} 输出到: {current_output}")
                
                if isinstance(encoder, str):
                    fourcc = cv2.VideoWriter_fourcc(*encoder)
                else:
                    fourcc = encoder
                    
                test_out = cv2.VideoWriter(current_output, fourcc, float(fps), (width, height))
                
                if test_out.isOpened():
                    out = test_out
                    output_path = current_output
                    used_encoder = encoder if isinstance(encoder, str) else "系统默认"
                    logger.info(f"✅ 成功使用编码器: {used_encoder}")
                    break
                else:
                    test_out.release()
                    if os.path.exists(current_output):
                        os.remove(current_output)
            except Exception as e:
                logger.warning(f"编码器 {encoder} 失败: {str(e)}")
                if os.path.exists(current_output):
                    os.remove(current_output)
                continue
                
        if out is None or not out.isOpened():
            error_msg = "简化的视频编码器也失败了。已尝试: MJPG 和 系统默认编码器"
            logger.error(error_msg)
            logger.error("这通常是由于OpenCV编译时缺少视频编码器支持导致的")
            
            # 提供图像序列作为备选方案
            try:
                logger.info("尝试生成图像序列作为备选方案...")
                images_dir = os.path.join(VIDEO_SAVE_DIR, f'frames_{timestamp}')
                os.makedirs(images_dir, exist_ok=True)
                
                # 处理几帧作为示例
                frame_count = 0
                max_frames = 10  # 限制帧数
                
                while frame_count < max_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                        
                    # 应用热成像滤镜
                    thermal_frame = apply_thermal_filter(frame)
                    
                    # 进行检测
                    try:
                        yolo_result = predict_yolo(thermal_frame)
                        if 'detections' in yolo_result:
                            for det in yolo_result['detections']:
                                if det['confidence'] > 0.3:
                                    x1, y1, x2, y2 = map(int, det['bbox'])
                                    label = det['class']
                                    conf = det['confidence']
                                    
                                    # 选择颜色
                                    threat_classes = ['knife', 'handgun', 'grenade']
                                    color = (0, 0, 255) if label in threat_classes else (0, 255, 0)
                                    
                                    # 绘制检测框
                                    cv2.rectangle(thermal_frame, (x1, y1), (x2, y2), color, 3)
                                    cv2.putText(thermal_frame, f'{label} {conf:.2f}', 
                                              (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    except Exception as e:
                        logger.warning(f"Frame {frame_count} detection failed: {e}")
                    
                    # 保存帧
                    frame_path = os.path.join(images_dir, f'frame_{frame_count:04d}.jpg')
                    cv2.imwrite(frame_path, thermal_frame)
                    frame_count += 1
                
                cap.release()
                
                # 创建HTML预览页面
                html_path = os.path.join(VIDEO_SAVE_DIR, f'preview_{timestamp}.html')
                with open(html_path, 'w', encoding='utf-8') as f:
                    f.write(f'''
                    <!DOCTYPE html>
                    <html>
                    <head>
                        <title>视频检测结果 - 图像序列</title>
                        <style>
                            body {{ font-family: Arial, sans-serif; margin: 20px; }}
                            .frame {{ margin: 10px; display: inline-block; }}
                            img {{ max-width: 300px; border: 1px solid #ccc; }}
                        </style>
                    </head>
                    <body>
                        <h1>视频检测结果 (图像序列)</h1>
                        <p>由于视频编码器问题，这里显示处理后的关键帧。</p>
                    ''')
                    
                    for i in range(frame_count):
                        f.write(f'''
                        <div class="frame">
                            <h3>帧 {i+1}</h3>
                            <img src="frames_{timestamp}/frame_{i:04d}.jpg" alt="Frame {i+1}">
                        </div>
                        ''')
                    
                    f.write('</body></html>')
                
                return jsonify({
                    'video_url': f'/static/results/preview_{timestamp}.html',
                    'total_frames': frame_count,
                    'processed_frames': frame_count,
                    'fps': fps,
                    'width': width,
                    'height': height,
                    'file_size': 'HTML预览',
                    'note': '由于视频编码器问题，生成了图像序列预览'
                })
                
            except Exception as backup_error:
                logger.error(f"备选方案也失败了: {backup_error}")
                return jsonify({
                    'error': '视频处理失败：系统缺少必要的视频编码器支持。请联系系统管理员安装OpenCV视频编码器。',
                    'details': f'原始错误: {error_msg}\n备选方案错误: {str(backup_error)}'
                }), 500
            
        logger.info(f"✅ 成功使用编码器: {used_encoder}")
        
        # Process video frames with optimization
        frame_idx = 0
        detection_cache = {}  # 检测结果缓存
        cache_duration = 5    # 缓存5帧
        process_every_n_frames = 3  # 每3帧处理一次检测 (大幅提升性能)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Apply thermal filter (每帧都应用热成像效果)
            thermal_bgr = apply_thermal_filter(frame)
            
            # 优化检测逻辑 - 减少检测频率
            current_detections = []
            
            if frame_idx % process_every_n_frames == 0:
                # 只在指定帧执行YOLO检测
                try:
                    yolo_result = predict_yolo(thermal_bgr)
                    if 'detections' in yolo_result:
                        current_detections = yolo_result['detections']
                        # 缓存检测结果
                        detection_cache[frame_idx] = current_detections
                except Exception as e:
                    logger.error(f"Detection error at frame {frame_idx}: {str(e)}")
            else:
                # 使用缓存的检测结果
                cache_keys = [k for k in detection_cache.keys() if frame_idx - k <= cache_duration]
                if cache_keys:
                    latest_cache_key = max(cache_keys)
                    current_detections = detection_cache[latest_cache_key]
            
            # 绘制检测结果
            for det in current_detections:
                try:
                    x1, y1, x2, y2 = map(int, det['bbox'])
                    label = det['class']
                    conf = det['confidence']
                    
                    # 统一使用绿色框
                    box_color = (0, 255, 0)  # BGR format, green
                    text_bg_color = (0, 255, 0)
                    
                    # 绘制检测框（更细的线条）
                    cv2.rectangle(thermal_bgr, (x1, y1), (x2, y2), box_color, 2)
                    
                    # 准备标签文本
                    label_text = f'{label} {conf:.2f}'
                    
                    # 计算文本大小（较小的字体）
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.6
                    thickness = 1
                    (text_width, text_height), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
                    
                    # 绘制文本背景（更淡的半透明效果）
                    overlay = thermal_bgr.copy()
                    cv2.rectangle(overlay, (x1, y1 - text_height - 5), 
                                (x1 + text_width + 5, y1), text_bg_color, -1)
                    cv2.addWeighted(overlay, 0.6, thermal_bgr, 0.4, 0, thermal_bgr)
                    
                    # 绘制文本（白色，较细）
                    cv2.putText(thermal_bgr, label_text, (x1 + 2, y1 - 3), 
                              font, font_scale, (255, 255, 255), thickness)
                
                except Exception as e:
                    logger.error(f"Error drawing detection: {str(e)}")
                    continue
                
            # Write frame
            out.write(thermal_bgr)
            frame_idx += 1
            
            # 更频繁的进度日志和缓存清理
            if frame_idx % 30 == 0:  # 每30帧记录一次
                progress = (frame_idx / total_frames) * 100
                logger.info(f'Video detection progress: {frame_idx}/{total_frames} ({progress:.1f}%)')
                
                # 清理旧缓存
                if len(detection_cache) > 10:
                    old_keys = [k for k in detection_cache.keys() if frame_idx - k > cache_duration * 2]
                    for key in old_keys:
                        del detection_cache[key]
        
        # Release resources
        cap.release()
        out.release()
        
        # 验证生成的视频文件
        if not os.path.exists(output_path):
            logger.error("输出文件不存在")
            return jsonify({'error': '视频处理失败：输出文件不存在'}), 500
            
        file_size = os.path.getsize(output_path)
        if file_size == 0:
            logger.error("输出文件大小为0")
            return jsonify({'error': '视频处理失败：输出文件为空'}), 500
            
        # 验证视频文件是否可以被OpenCV读取
        test_cap = cv2.VideoCapture(output_path)
        if not test_cap.isOpened():
            logger.error("生成的视频文件无法被读取")
            test_cap.release()
            return jsonify({'error': '视频处理失败：生成的视频文件损坏'}), 500
            
        # 检查视频是否有帧
        test_frame_count = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        test_cap.release()
        
        if test_frame_count == 0:
            logger.error(f"生成的视频文件没有帧: {output_path}")
            return jsonify({'error': '视频处理失败：生成的视频为空'}), 500
            
        logger.info(f"视频文件验证成功: {output_path}, 大小: {file_size} bytes, 帧数: {test_frame_count}")
            
        # 清理输入文件以节省磁盘空间
        try:
            os.remove(input_path)
            logger.info(f"输入文件已清理: {input_path}")
        except Exception as e:
            logger.warning(f"清理输入文件失败: {e}")
        
        # 返回视频URL
        video_url = f'/static/results/{os.path.basename(output_path)}'
        output_file_size = os.path.getsize(output_path) / (1024 * 1024)
        logger.info(f"视频处理完成，URL: {video_url}, 文件大小: {output_file_size:.1f}MB")
        
        return jsonify({
            'video_url': video_url,
            'total_frames': total_frames,
            'processed_frames': frame_idx,
            'fps': fps,
            'width': width,
            'height': height,
            'file_size': f"{output_file_size:.1f}MB",
            'encoder_info': f"{used_encoder} ({os.path.splitext(output_path)[1].upper()})",
            'threat_count': len([d for d in detection_cache.values() if any(det['class'] in threatTypes for det in d)]) if detection_cache else 0
        })
        
    except Exception as e:
        logger.error(f"Video processing failed: {str(e)}")
        return jsonify({'error': f'Video processing failed: {str(e)}'}), 500

@app.route('/thermal_filter', methods=['POST'])
def thermal_filter():
    """Receives base64 image, returns OpenCV COLORMAP_INFERNO pseudo-color base64 image"""
    try:
        data = request.get_json()
        image_data = data.get('image')
        if not image_data:
            return jsonify({'error': 'No image data provided'}), 400
            
        # Decode base64 image
        image_data = image_data.split(',')[1] if ',' in image_data else image_data
        image_bytes = base64.b64decode(image_data)
        
        # Directly use OpenCV to read image data
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Image decoding failed'}), 400
            
        # Apply thermal imaging filter
        thermal_bgr = apply_thermal_filter(image)
        
        # Use more efficient JPEG encoding
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 90]  # 90% quality, balance size and quality
        _, buffer = cv2.imencode('.jpg', thermal_bgr, encode_params)
        thermal_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({'thermal_image': 'data:image/jpeg;base64,' + thermal_base64})
    except Exception as e:
        return jsonify({'error': f'Thermal imaging filter processing failed: {str(e)}'}), 500

@app.route('/static/results/<filename>')
def serve_video(filename):
    """专用视频文件服务路由 - 支持多种视频格式"""
    try:
        file_path = os.path.join(VIDEO_SAVE_DIR, filename)
        
        # 检查文件是否存在
        if not os.path.exists(file_path):
            logger.error(f"视频文件不存在: {file_path}")
            return "File not found", 404
            
        # 检查文件大小，防止损坏的文件
        file_size = os.path.getsize(file_path)
        if file_size == 0:
            logger.error(f"视频文件大小为0: {file_path}")
            return "Invalid file", 400
        
        # 所有输出文件都是AVI格式
        mimetype = 'video/x-msvideo'  # AVI的标准MIME类型
            
        # 返回视频文件，使用正确的MIME类型
        response = send_file(
            file_path,
            as_attachment=False,
            mimetype=mimetype
        )
        
        # 添加更好的头信息支持
        response.headers['Accept-Ranges'] = 'bytes'
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        
        # 添加CORS支持
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET, HEAD, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Range'
        
        logger.info(f"✅ 成功服务视频文件: {filename} ({mimetype}), 大小: {file_size} bytes")
        return response
        
    except Exception as e:
        logger.error(f"❌ 视频文件服务失败: {str(e)}")
        return "Server error", 500

# Initialize model configurations on application startup (按需加载策略)
if not init_models():
    logger.error("Model initialization failed, application may not function correctly!")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)