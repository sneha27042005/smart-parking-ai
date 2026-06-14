import cv2
import pickle
import numpy as np
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Load saved parking spots
with open("parking_spots.pkl", "rb") as f:
    parking_spots = pickle.load(f)

# Open parking video
cap = cv2.VideoCapture("videos/parking.mp4")

# COCO class IDs for vehicles: car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASSES = [2, 3, 5, 7]

def check_occupancy(spot, detections):
    """Check if a parking spot overlaps with any detected vehicle."""
    sx, sy, sw, sh = spot
    for x1, y1, x2, y2 in detections:
        ix1 = max(sx, x1)
        iy1 = max(sy, y1)
        ix2 = min(sx + sw, x2)
        iy2 = min(sy + sh, y2)
        if ix1 < ix2 and iy1 < iy2:
            return True
    return False

while True:
    ret, frame = cap.read()
    if not ret:
        # Restart video when it ends
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Run YOLO detection
    results = model(frame, verbose=False)

    # Collect vehicle bounding boxes
    detections = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls in VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append((x1, y1, x2, y2))

    # Check each parking spot
    occupied_count = 0
    available_count = 0

    for spot in parking_spots:
        sx, sy, sw, sh = spot
        if check_occupancy(spot, detections):
            color = (0, 0, 255)  # Red = Occupied
            occupied_count += 1
        else:
            color = (0, 255, 0)  # Green = Available
            available_count += 1
        cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), color, 2)

    # Display counts
    cv2.putText(frame, f"Available: {available_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Occupied: {occupied_count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Smart Parking Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()