"""
Create a PKLot-compatible sample dataset from the project video.
Extracts frames, labels spots using reference-frame differencing, and writes XML annotations.
"""

import os
import pickle
import cv2
import numpy as np
from ultralytics import YOLO
from pklot_utils import write_pklot_xml

SAMPLE_DIR = "data/pklot_sample"
VIDEO_PATH = "videos/parking.mp4"
NUM_FRAMES = 20


def label_spots_from_frame(frame, spots, model):
    """Label spots using YOLO vehicle detections (consistent with detection pipeline)."""
    from pklot_utils import get_vehicle_detections, check_occupancy

    detections = get_vehicle_detections(model, frame)
    labeled = []
    for spot in spots:
        occupied = check_occupancy(spot, detections)
        labeled.append({"bbox": spot, "occupied": occupied})
    return labeled


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ Video not found: {VIDEO_PATH}")
        return

    with open("parking_spots.pkl", "rb") as f:
        spots = pickle.load(f)

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, max(total_frames - 1, 1), NUM_FRAMES, dtype=int)

    os.makedirs(SAMPLE_DIR, exist_ok=True)

    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ret, frame = cap.read()
        if not ret:
            continue

        img_name = f"frame_{i:03d}.jpg"
        xml_name = f"frame_{i:03d}.xml"
        img_path = os.path.join(SAMPLE_DIR, img_name)
        xml_path = os.path.join(SAMPLE_DIR, xml_name)

        cv2.imwrite(img_path, frame)
        labeled = label_spots_from_frame(frame, spots, model)
        write_pklot_xml(labeled, xml_path)

    cap.release()
    print(f"✅ Created {len(indices)} PKLot-style samples in {SAMPLE_DIR}/")
    print("   Run: python evaluate_detection.py")


if __name__ == "__main__":
    main()
