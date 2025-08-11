from ultralytics import YOLO
from PIL import Image
import os

# Load trained model
model = YOLO("best.pt")

# Run prediction on a local image
results = model.predict(source="test.jpeg", conf=0.25, save=True)

# Display the result
output_dir = results[0].save_dir
output_img_path = os.path.join(output_dir, "test.jpg")

img = Image.open(output_img_path)
img.show()
