
from ultralytics import YOLO
from pathlib import Path

# Load your trained YOLO model
MODEL_PATH = (
    "runs/weed_detection/maize_weed_yolo/weights/best.pt"
)

# Image to test
IMAGE_PATH = (
    "perception/weed_dataset/maize_dataset/data/"
    "Langsenkamp_210722_bonirob_color_03679.png"
)

# Load model
model = YOLO(MODEL_PATH)

# Run detection
results = model.predict(
    source=IMAGE_PATH,
    conf=0.25,
    iou=0.45,
    max_det=30,
    save=True,
    project="runs/weed_detection",
    name="rover_demo",
    exist_ok=True
)

# Print detected objects
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        print(
            f"{class_name}: {confidence:.2f} | "
            f"Box: ({x1:.0f}, {y1:.0f}, "
            f"{x2:.0f}, {y2:.0f})"
        )

print("Detection completed.")
