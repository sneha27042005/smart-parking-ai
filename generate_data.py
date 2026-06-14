import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle

# Load total parking spots
with open("parking_spots.pkl", "rb") as f:
    parking_spots = pickle.load(f)

TOTAL_SPOTS = len(parking_spots)

# Generate 30 days of hourly data
start_date = datetime.now() - timedelta(days=30)
data = []

for day in range(30):
    for hour in range(24):
        timestamp = start_date + timedelta(days=day, hours=hour)
        weekday = timestamp.weekday()  # 0=Mon, 6=Sun

        # Simulate realistic occupancy patterns
        if weekday < 5:  # Weekday
            if 8 <= hour <= 10:        # Morning rush
                occupancy_rate = np.random.uniform(0.75, 0.95)
            elif 11 <= hour <= 14:     # Lunch
                occupancy_rate = np.random.uniform(0.80, 0.98)
            elif 15 <= hour <= 18:     # Evening rush
                occupancy_rate = np.random.uniform(0.70, 0.90)
            elif 19 <= hour <= 22:     # Evening
                occupancy_rate = np.random.uniform(0.40, 0.65)
            else:                       # Night/early morning
                occupancy_rate = np.random.uniform(0.10, 0.30)
        else:  # Weekend
            if 10 <= hour <= 20:
                occupancy_rate = np.random.uniform(0.60, 0.85)
            else:
                occupancy_rate = np.random.uniform(0.15, 0.40)

        occupied = int(TOTAL_SPOTS * occupancy_rate)
        available = TOTAL_SPOTS - occupied

        data.append({
            "timestamp": timestamp,
            "hour": hour,
            "weekday": weekday,
            "occupied": occupied,
            "available": available,
            "total": TOTAL_SPOTS
        })

# Save to CSV
df = pd.DataFrame(data)
df.to_csv("parking_history.csv", index=False)

print(f"✅ Generated {len(df)} records")
print(f"✅ Total parking spots: {TOTAL_SPOTS}")
print(f"✅ Saved to parking_history.csv")
print("\nSample data:")
print(df.head(10))