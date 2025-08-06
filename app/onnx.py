from ultralytics import YOLO

model = YOLO("G:/capstone/model_outputs/thermal_weapon_v72/weights/best.pt")
model.export(format="tflite")