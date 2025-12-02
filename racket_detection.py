import csv
from pathlib import Path
import cv2
from ultralytics import YOLO

# -----------------------------
# Step 1: Configuration
# -----------------------------
INPUT_VIDEO_PATH = "Crouin_v_Cardenas__German_Open_2025_QFs__FREE_Full_Match_trimmed (2).mp4"
OUTPUT_DIR = Path("yolo_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Step 2: Load YOLO model
# -----------------------------
print("Loading YOLOv8 model...")
model = YOLO("yolov8l-world.pt")
model.set_classes(["person", "sports racket"])

# -----------------------------
# Step 3: Process video and detect objects
# -----------------------------
print(f"Processing video: {INPUT_VIDEO_PATH}")
cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video file: {INPUT_VIDEO_PATH}")

frame_count = 0
results_data = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Perform object tracking
    results = model.track(frame, persist=True, classes=[0, 79], conf=0.5)

    # Extract data
    if results and results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        track_ids = results[0].boxes.id.cpu().numpy().astype(int) if results[0].boxes.id is not None else [None] * len(boxes)

        for i, (box, conf, cls_id, track_id) in enumerate(zip(boxes, confs, class_ids, track_ids)):
            x1, y1, x2, y2 = box
            class_name = model.names[cls_id]
            results_data.append([frame_count, track_id, class_name, x1, y1, x2, y2, conf])

    frame_count += 1
    if frame_count % 100 == 0:
        print(f"Processed {frame_count} frames...")

cap.release()
print("Finished video processing.")

# -----------------------------
# Step 4: Save results to CSV
# -----------------------------
csv_path = OUTPUT_DIR / "detection_data.csv"
print(f"Saving detection data to: {csv_path}")

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame", "track_id", "class_name", "x1", "y1", "x2", "y2", "conf"])
    writer.writerows(results_data)

print(f"Detection data saved successfully.")
