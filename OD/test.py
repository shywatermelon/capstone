import cv2
import os
from ultralytics import YOLO
from pathlib import Path

# 加载 YOLO 模型
model = YOLO("./runs/detect/train/weights/best.pt")

# 设置运行模式：
# 'video' 表示处理视频文件
# 'webcam' 表示使用摄像头
# 'image' 表示处理单张图片
# 'dir' 表示处理图片文件夹
mode = "video"  # 可改为 "webcam", "image", 或 "dir"

# ---------------------------------------------#
# 公共配置
# ---------------------------------------------#
# 定义视频编码器（用于视频和摄像头模式）
fourcc = cv2.VideoWriter_fourcc(*'H264')  # 使用 H264 编码
# 是否保存输出结果（视频或图片）
save_output = True  # 设置为 False 如果不希望保存结果

if mode == "webcam":
    # ---------------------------------------------#
    # 使用摄像头进行实时目标检测
    # ---------------------------------------------#
    # 打开默认摄像头（索引 0 通常为默认摄像头）
    cap = cv2.VideoCapture(0)

    # 检查摄像头是否成功打开
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        exit()

    # 获取摄像头属性
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30  # 如果无法获取帧率，默认设置为 30

    # 定义输出视频路径（如果保存）
    if save_output:
        output_path = "webcam_output.mp4"  # 输出视频路径
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 循环处理摄像头帧
    while cap.isOpened():
        # 读取一帧
        success, frame = cap.read()

        if success:
            # 对帧进行 YOLO 目标检测
            results = model(frame)

            # 在帧上可视化检测结果
            annotated_frame = results[0].plot()

            # 如果启用了保存，将带注释的帧写入输出视频
            if save_output:
                out.write(annotated_frame)

            # 显示带注释的帧
            cv2.imshow("YOLO 摄像头检测", annotated_frame)

            # 按 'q' 键退出循环
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            # 如果读取帧失败，退出循环
            break

    # 释放摄像头和视频写入对象（如果使用），关闭显示窗口
    cap.release()
    if save_output:
        out.release()
    cv2.destroyAllWindows()

elif mode == "video":
    # ---------------------------------------------#
    # 处理视频文件并保存检测结果
    # ---------------------------------------------#
    # 打开视频文件
    video_path = "512201328.mp4"
    cap = cv2.VideoCapture(video_path)

    # 检查视频是否成功打开
    if not cap.isOpened():
        print("错误：无法打开视频文件")
        exit()

    # 获取视频属性
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # 定义输出视频路径（如果保存）
    if save_output:
        output_path = "output_video.mp4"  # 输出视频路径
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 循环处理视频帧
    while cap.isOpened():
        # 读取一帧
        success, frame = cap.read()

        if success:
            # 对帧进行 YOLO 目标检测
            results = model(frame)

            # 在帧上可视化检测结果
            annotated_frame = results[0].plot()

            # 如果启用了保存，将带注释的帧写入输出视频
            if save_output:
                out.write(annotated_frame)

            # 显示带注释的帧
            cv2.imshow("YOLO 视频检测", annotated_frame)

            # 按 'q' 键退出循环
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            # 如果视频结束，退出循环
            break

    # 释放视频捕获和写入对象，关闭显示窗口
    cap.release()
    if save_output:
        out.release()
    cv2.destroyAllWindows()

elif mode == "image":
    # ---------------------------------------------#
    # 处理单张图片并保存检测结果
    # ---------------------------------------------#
    # 指定单张图片路径
    image_path = "test_image.jpg"  # 替换为你的图片路径

    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误：无法加载图片 {image_path}")
        exit()

    # 对图片进行 YOLO 目标检测
    results = model(image)

    # 在图片上可视化检测结果
    annotated_image = results[0].plot()

    # 显示检测结果
    cv2.imshow("YOLO 单张图片检测", annotated_image)
    cv2.waitKey(0)  # 按任意键关闭窗口
    cv2.destroyAllWindows()

    # 如果启用了保存，保存带注释的图片
    if save_output:
        output_image_path = "output_image.jpg"  # 输出图片路径
        cv2.imwrite(output_image_path, annotated_image)
        print(f"检测结果已保存到 {output_image_path}")

elif mode == "dir":
    # ---------------------------------------------#
    # 处理图片文件夹并保存检测结果
    # ---------------------------------------------#
    # 指定输入和输出文件夹
    input_dir = "images"  # 输入图片文件夹
    output_dir = "images_output"  # 输出图片文件夹

    # 创建输出文件夹（如果不存在）
    if save_output and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 支持的图片格式
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

    # 遍历文件夹中的图片
    for image_name in os.listdir(input_dir):
        if image_name.lower().endswith(image_extensions):
            image_path = os.path.join(input_dir, image_name)
            image = cv2.imread(image_path)
            if image is None:
                print(f"错误：无法加载图片 {image_path}")
                continue

            # 对图片进行 YOLO 目标检测
            results = model(image)

            # 在图片上可视化检测结果
            annotated_image = results[0].plot()

            # 显示检测结果（可选）
            cv2.imshow("YOLO 图片文件夹检测", annotated_image)
            cv2.waitKey(1)  # 短暂显示，1ms后自动切换到下一张

            # 如果启用了保存，保存带注释的图片
            if save_output:
                output_image_path = os.path.join(output_dir, image_name)
                cv2.imwrite(output_image_path, annotated_image)
                print(f"检测结果已保存到 {output_image_path}")

    # 关闭显示窗口
    cv2.destroyAllWindows()

else:
    print("错误：无效的模式。请将 mode 设置为 'video'、'webcam'、'image' 或 'dir'")