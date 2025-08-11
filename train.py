from ultralytics import YOLO
import os

# Get absolute path to data.yaml
data_path = os.path.join(os.path.dirname(__file__), "dataset", "data.yaml")

# Debug print
print("🔍 Using dataset config at:", data_path)
print("✅ Exists?", os.path.exists(data_path))

# Load pretrained YOLOv8n and start training
model = YOLO("yolov8n.pt")
results = model.train(
    data=data_path,
    epochs=50,
    imgsz=640,
    batch=16,
    name="sugarcane-model"
)

# Save best.pt to project root
import shutil
shutil.copy("runs/detect/sugarcane-model/weights/best.pt", "best.pt")
print("✅ Training complete. Model saved as best.pt")
