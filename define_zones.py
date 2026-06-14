import pickle

# Load existing parking spots
with open("parking_spots.pkl", "rb") as f:
    parking_spots = pickle.load(f)

print(f"Total spots: {len(parking_spots)}")

# Assign each spot to a zone (A, B, C)
# Strategy: divide based on x-coordinate (left, middle, right)
zones = {}

# Find x range
x_coords = [s[0] for s in parking_spots]
min_x, max_x = min(x_coords), max(x_coords)
range_x = max_x - min_x if max_x > min_x else 1

for i, spot in enumerate(parking_spots):
    x = spot[0]
    # Divide into 3 zones based on x position
    relative_pos = (x - min_x) / range_x
    if relative_pos < 0.33:
        zone = "A"
    elif relative_pos < 0.66:
        zone = "B"
    else:
        zone = "C"

    if zone not in zones:
        zones[zone] = []
    zones[zone].append(spot)

# Save zones
with open("parking_zones.pkl", "wb") as f:
    pickle.dump(zones, f)

print("\n✅ Zones created:")
for zone, spots in zones.items():
    print(f"  Zone {zone}: {len(spots)} spots")

print("\n✅ Saved to parking_zones.pkl")