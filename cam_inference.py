from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ✅ Apply Gaussian filter to reduce noise
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)

    # Run YOLO prediction on filtered frame
    results = model.predict(source=blurred, conf=0.3, verbose=False)
    annotated = results[0].plot()

    # Display output
    cv2.imshow("Bud/Node Detection (Noise Reduced)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
