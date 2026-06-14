import cv2
import easyocr
import re
import time
import threading
from datetime import datetime

print("⏳ Loading LPR engine...")
reader = easyocr.Reader(['en'], gpu=False)
print("✅ LPR Engine Ready!")

# Shared state for live LPR results
lpr_state = {
    "last_detected": [],
    "last_update": None,
    "total_detected": 0
}

# Track unique plates (avoid duplicates within 30 seconds)
recent_plates = {}


def clean_plate(text):
    """Clean and validate plate text"""
    cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
    if 6 <= len(cleaned) <= 12:
        return cleaned
    return None


def detect_plates_in_frame(frame):
    """Detect license plates in a single frame"""
    try:
        # Resize for faster processing
        small_frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        
        detections = reader.readtext(gray, detail=1)
        
        plates = []
        for (bbox, text, confidence) in detections:
            clean = clean_plate(text)
            if clean and confidence > 0.4:
                plates.append({
                    'text': clean,
                    'confidence': float(confidence),
                    'time': datetime.now().strftime('%H:%M:%S')
                })
        return plates
    except Exception as e:
        print(f"LPR Error: {e}")
        return []


def process_plate_detection(plates, log_callback=None):
    """Handle plate detection - log entries, avoid duplicates"""
    current_time = time.time()
    new_detections = []
    
    for plate in plates:
        plate_text = plate['text']
        
        # Skip if same plate detected in last 30 seconds
        if plate_text in recent_plates:
            if current_time - recent_plates[plate_text] < 30:
                continue
        
        recent_plates[plate_text] = current_time
        new_detections.append(plate)
        
        # Determine entry/exit (alternating for demo)
        action = 'entry' if lpr_state["total_detected"] % 2 == 0 else 'exit'
        lpr_state["total_detected"] += 1
        
        plate['action'] = action
        
        # Callback to log to database
        if log_callback:
            log_callback(plate_text, action, plate['confidence'])
        
        print(f"🚗 {action.upper()}: {plate_text} ({plate['confidence']:.2f})")
    
    if new_detections:
        lpr_state["last_detected"] = new_detections[-5:]  # Keep last 5
        lpr_state["last_update"] = datetime.now().strftime('%H:%M:%S')
    
    # Cleanup old entries (>5 mins)
    cutoff = current_time - 300
    for plate in list(recent_plates.keys()):
        if recent_plates[plate] < cutoff:
            del recent_plates[plate]


def get_lpr_state():
    return lpr_state