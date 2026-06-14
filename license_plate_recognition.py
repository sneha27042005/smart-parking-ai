import cv2
import easyocr
import re
from datetime import datetime

# Initialize OCR reader (one-time load)
print("⏳ Loading OCR model (first time takes 1-2 mins)...")
reader = easyocr.Reader(['en'], gpu=False)
print("✅ OCR Ready!")


def detect_license_plate(frame):
    """
    Detect and extract license plate text from a frame.
    Returns: list of (plate_text, confidence, bbox)
    """
    results = []
    
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Use EasyOCR to detect text
    detections = reader.readtext(gray)
    
    for (bbox, text, confidence) in detections:
        # Clean text - only keep letters & numbers
        clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Indian plate format: usually 8-10 chars (e.g., MH12AB1234)
        if 6 <= len(clean_text) <= 12 and confidence > 0.4:
            # Extract bbox corners
            (tl, tr, br, bl) = bbox
            x1, y1 = int(tl[0]), int(tl[1])
            x2, y2 = int(br[0]), int(br[1])
            
            results.append({
                'text': clean_text,
                'confidence': float(confidence),
                'bbox': (x1, y1, x2, y2)
            })
    
    return results


def test_lpr_on_video(video_path="videos/parking.mp4"):
    """Test LPR on a video file"""
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    detected_plates = set()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        # Process every 30th frame (saves CPU)
        if frame_count % 30 != 0:
            continue
        
        plates = detect_license_plate(frame)
        
        for plate in plates:
            x1, y1, x2, y2 = plate['bbox']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.putText(frame, plate['text'], (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            
            if plate['text'] not in detected_plates:
                detected_plates.add(plate['text'])
                print(f"🚗 Detected: {plate['text']} (confidence: {plate['confidence']:.2f})")
        
        cv2.imshow("License Plate Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n✅ Total unique plates detected: {len(detected_plates)}")
    return detected_plates


if __name__ == "__main__":
    test_lpr_on_video()