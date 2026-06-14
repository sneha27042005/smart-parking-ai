import random
import json

# Simulation parameters
TOTAL_SPOTS = 5
NUM_DRIVERS = 100
AVG_TIME_PER_SPOT_CHECK = 8  # seconds to check one spot manually

def simulate_no_guidance(occupancy_rate):
    """Driver randomly checks spots until finding one."""
    times = []
    for _ in range(NUM_DRIVERS):
        spots_checked = 0
        while True:
            spots_checked += 1
            # Random spot — chance of being free
            if random.random() > occupancy_rate:
                break
            if spots_checked > TOTAL_SPOTS * 3:
                break
        times.append(spots_checked * AVG_TIME_PER_SPOT_CHECK)
    return sum(times) / len(times)

def simulate_ai_guidance(occupancy_rate):
    """AI directly guides driver to nearest free spot."""
    times = []
    for _ in range(NUM_DRIVERS):
        # AI instantly tells driver — only travel time
        travel_time = random.uniform(5, 15)
        times.append(travel_time)
    return sum(times) / len(times)

# Test at different occupancy levels
results = []
for rate in [0.3, 0.5, 0.7, 0.9]:
    baseline = simulate_no_guidance(rate)
    ai_time = simulate_ai_guidance(rate)
    reduction = ((baseline - ai_time) / baseline) * 100
    results.append({
        "occupancy": f"{int(rate*100)}%",
        "baseline_sec": round(baseline, 1),
        "ai_sec": round(ai_time, 1),
        "reduction_pct": round(reduction, 1)
    })

print("📊 Search Time Comparison Results:")
print(f"{'Occupancy':<12}{'Baseline (s)':<15}{'AI (s)':<10}{'Reduction':<10}")
print("-" * 50)
for r in results:
    print(f"{r['occupancy']:<12}{r['baseline_sec']:<15}{r['ai_sec']:<10}{r['reduction_pct']}%")

# Save results
with open("search_time_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n✅ Saved to search_time_results.json")