"""
Generate Matplotlib performance charts for project report.
Saves PNG files to static/charts/
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHARTS_DIR = "static/charts"


def ensure_dirs():
    os.makedirs(CHARTS_DIR, exist_ok=True)


def chart_search_time():
    """Bar chart: baseline vs AI-guided search time."""
    with open("search_time_results.json", "r") as f:
        data = json.load(f)

    labels = [d["occupancy"] for d in data]
    baseline = [d["baseline_sec"] for d in data]
    ai = [d["ai_sec"] for d in data]
    reduction = [d["reduction_pct"] for d in data]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, baseline, width, label="Without AI Guidance", color="#ff4d4d", alpha=0.85)
    ax.bar(x + width / 2, ai, width, label="With AI Guidance", color="#00d4ff", alpha=0.85)
    ax.set_xlabel("Lot Occupancy Level")
    ax.set_ylabel("Average Search Time (seconds)")
    ax.set_title("Parking Search Time: Baseline vs AI Guidance")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for i, r in enumerate(reduction):
        ax.annotate(f"-{r}%", xy=(i, max(baseline[i], ai[i]) + 2),
                    ha="center", fontsize=10, color="#00aa55", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "search_time_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ {path}")


def chart_occupancy_pattern():
    """Line chart: 24-hour predicted occupancy pattern."""
    with open("models/parking_predictor.pkl", "rb") as f:
        model = pickle.load(f)

    with open("parking_spots.pkl", "rb") as f:
        total_spots = len(pickle.load(f))

    hours = list(range(24))
    weekday = 2  # Wednesday
    occupied = [int(model.predict([[h, weekday]])[0]) for h in hours]
    available = [total_spots - o for o in occupied]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(hours, occupied, "o-", color="#ff4d4d", label="Occupied", linewidth=2)
    ax.plot(hours, available, "o-", color="#00ff7f", label="Available", linewidth=2)
    ax.fill_between(hours, occupied, alpha=0.15, color="#ff4d4d")
    ax.fill_between(hours, available, alpha=0.15, color="#00ff7f")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Number of Spots")
    ax.set_title("24-Hour Parking Occupancy Prediction Pattern")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "occupancy_pattern.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ {path}")


def chart_model_performance():
    """Bar chart: prediction model metrics."""
    if not os.path.exists("evaluation_results.json"):
        return

    with open("evaluation_results.json", "r") as f:
        eval_data = json.load(f)

    pred = eval_data.get("prediction")
    if not pred:
        return

    metrics = ["MAE", "R² Score", "Spot Acc %", "Class Acc %"]
    values = [pred["mae"], pred["r2_score"], pred["spot_accuracy_pct"], pred["class_accuracy_pct"]]
    colors = ["#ff9944", "#00d4ff", "#00ff7f", "#aa88ff"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(metrics, values, color=colors, alpha=0.85)
    ax.set_title("Occupancy Prediction Model Performance")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val}", ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "model_performance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ {path}")


def chart_detection_accuracy():
    """Bar chart: detection accuracy metrics."""
    if not os.path.exists("evaluation_results.json"):
        return

    with open("evaluation_results.json", "r") as f:
        eval_data = json.load(f)

    det = eval_data.get("detection")
    if not det:
        return

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    values = [det["accuracy_pct"], det["precision_pct"], det["recall_pct"], det["f1_pct"]]
    colors = ["#00ff7f", "#00d4ff", "#ff9944", "#aa88ff"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(metrics, values, color=colors, alpha=0.85)
    ax.set_ylim(0, 100)
    ax.set_title("Parking Occupancy Detection Accuracy (YOLOv8 + PKLot)")
    ax.set_ylabel("Percentage (%)")
    ax.axhline(y=90, color="#ff4d4d", linestyle="--", alpha=0.6, label="90% Target")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val}%", ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "detection_accuracy.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ {path}")


def chart_historical_occupancy():
    """Line chart from parking_history.csv."""
    df = pd.read_csv("parking_history.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    sample = df.iloc[::6]  # every 6 hours for readability

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sample["timestamp"], sample["occupied"], color="#ff4d4d", linewidth=1.5, label="Occupied")
    ax.plot(sample["timestamp"], sample["available"], color="#00ff7f", linewidth=1.5, label="Available")
    ax.set_xlabel("Date")
    ax.set_ylabel("Spots")
    ax.set_title("Historical Parking Occupancy (30 Days)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.xticks(rotation=30)
    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "historical_occupancy.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"✅ {path}")


def main():
    print("📊 Generating Performance Charts")
    print("=" * 50)
    ensure_dirs()
    chart_search_time()
    chart_occupancy_pattern()
    chart_historical_occupancy()
    chart_model_performance()
    chart_detection_accuracy()
    print(f"\n✅ All charts saved to {CHARTS_DIR}/")


if __name__ == "__main__":
    main()
