"""
Log real-time occupancy from video to CSV for historical analysis.
Run alongside or instead of generate_data.py for real detected occupancy logs.
"""

import os
import csv
import pickle
import cv2
from datetime import datetime
from ultralytics import YOLO

LOG_PATH = "occupancy_log.csv"
VIDEO_PATH = "videos/parking.mp4"
MAX_FRAMES = 100
LOG_INTERVAL = 5  # log every N frames

VEHICLE_CLASSES = [2, 3, 5, 7]


def check_occupancy(spot, detections):
    sx, sy, sw, sh = spot
    for x1, y1, x2, y2 in detections:
        ix1 = max(sx, x1)
        iy1 = max(sy, y1)
        ix2 = min(sx + sw, x2)
        iy2 = min(sy + sh, y2)
        if ix1 < ix2 and iy1 < iy2:
            return True
    return False


def main():
    with open("parking_spots.pkl", "rb") as f:
        spots = pickle.load(f)

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_spots = len(spots)

    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "hour", "weekday", "occupied", "available", "total"])

        frame_count = 0
        logged = 0
        while logged < MAX_FRAMES:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            frame_count += 1
            if frame_count % LOG_INTERVAL != 0:
                continue

            results = model(frame, verbose=False)
            detections = []
            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) in VEHICLE_CLASSES:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        detections.append((x1, y1, x2, y2))

            occupied = sum(1 for s in spots if check_occupancy(s, detections))
            now = datetime.now()
            writer.writerow([
                now.isoformat(),
                now.hour,
                now.weekday(),
                occupied,
                total_spots - occupied,
                total_spots,
            ])
            logged += 1

    cap.release()
    print(f"Logged {logged} occupancy records to {LOG_PATH}")


if __name__ == "__main__":
    main()
