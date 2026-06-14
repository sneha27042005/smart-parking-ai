import cv2
import pickle

# Load video
cap = cv2.VideoCapture("videos/parking.mp4")

# Read first frame
ret, frame = cap.read()
cap.release()

if not ret:
    print("Error: Could not read video.")
    exit()

# List to store parking spot coordinates
parking_spots = []

# Mouse click event
def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        # Add a rectangle of fixed size (width=60, height=30)
        parking_spots.append((x, y, 60, 30))
        print(f"Spot added at: ({x}, {y})")

    if event == cv2.EVENT_RBUTTONDOWN:
        # Remove spot if right-clicked inside it
        for i, (sx, sy, sw, sh) in enumerate(parking_spots):
            if sx < x < sx + sw and sy < y < sy + sh:
                parking_spots.pop(i)
                print(f"Spot removed at: ({sx}, {sy})")
                break

while True:
    temp_frame = frame.copy()

    # Draw all spots
    for (x, y, w, h) in parking_spots:
        cv2.rectangle(temp_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Mark Parking Spots", temp_frame)
    cv2.setMouseCallback("Mark Parking Spots", click_event)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        # Save spots to file
        with open("parking_spots.pkl", "wb") as f:
            pickle.dump(parking_spots, f)
        print("✅ Parking spots saved!")
        break
    elif key == ord('q'):
        break

cv2.destroyAllWindows()