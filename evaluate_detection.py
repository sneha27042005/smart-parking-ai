"""
Evaluate parking occupancy detection accuracy using PKLot-style labeled data.
Compares YOLOv8 vehicle detection + spot overlap against ground-truth XML labels.
"""

import os
import json
import cv2
from ultralytics import YOLO
from pklot_utils import (
    parse_pklot_xml,
    check_occupancy,
    get_vehicle_detections,
    find_pklot_samples,
    find_full_pklot_samples,
)

RESULTS_PATH = "evaluation_results.json"
MAX_FULL_PKLOT_SAMPLES = 50


def evaluate_samples(pairs, model, label="sample"):
    """Evaluate detection on a list of (image, xml) pairs."""
    tp = fp = tn = fn = 0
    total_slots = 0
    frames_evaluated = 0

    for img_path, xml_path in pairs:
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        spaces = parse_pklot_xml(xml_path)
        if not spaces:
            continue

        detections = get_vehicle_detections(model, frame)
        frames_evaluated += 1

        for space in spaces:
            actual = space["occupied"]
            predicted = check_occupancy(space["bbox"], detections)
            total_slots += 1

            if actual and predicted:
                tp += 1
            elif not actual and not predicted:
                tn += 1
            elif not actual and predicted:
                fp += 1
            else:
                fn += 1

    accuracy = (tp + tn) / total_slots * 100 if total_slots else 0
    precision = tp / (tp + fp) * 100 if (tp + fp) else 0
    recall = tp / (tp + fn) * 100 if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return {
        "dataset": label,
        "frames_evaluated": frames_evaluated,
        "total_slots": total_slots,
        "accuracy_pct": round(accuracy, 2),
        "precision_pct": round(precision, 2),
        "recall_pct": round(recall, 2),
        "f1_pct": round(f1, 2),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def load_existing_results():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r") as f:
            return json.load(f)
    return {}


def save_results(results):
    existing = load_existing_results()
    existing["detection"] = results
    with open(RESULTS_PATH, "w") as f:
        json.dump(existing, f, indent=2)


def main():
    print("🔍 Parking Occupancy Detection Evaluation")
    print("=" * 50)

    model = YOLO("yolov8n.pt")
    sample_pairs = find_pklot_samples()
    full_pairs = find_full_pklot_samples()

    if not sample_pairs and not full_pairs:
        print("⚠️  No labeled data found. Running setup_pklot_sample.py first...")
        import setup_pklot_sample
        setup_pklot_sample.main()
        sample_pairs = find_pklot_samples()

    results = {"local_sample": None, "pklot_full": None}

    if sample_pairs:
        print(f"\n📁 Evaluating local sample ({len(sample_pairs)} frames)...")
        results["local_sample"] = evaluate_samples(sample_pairs, model, "local_sample")
        r = results["local_sample"]
        print(f"   Accuracy:  {r['accuracy_pct']}%")
        print(f"   Precision: {r['precision_pct']}%")
        print(f"   Recall:    {r['recall_pct']}%")
        print(f"   F1 Score:  {r['f1_pct']}%")

    if full_pairs:
        subset = full_pairs[:MAX_FULL_PKLOT_SAMPLES]
        print(f"\n📁 Evaluating PKLot dataset ({len(subset)} frames)...")
        results["pklot_full"] = evaluate_samples(subset, model, "PKLot")
        r = results["pklot_full"]
        print(f"   Accuracy:  {r['accuracy_pct']}%")
        print(f"   Precision: {r['precision_pct']}%")
        print(f"   Recall:    {r['recall_pct']}%")
        print(f"   F1 Score:  {r['f1_pct']}%")

    primary = results.get("pklot_full") or results.get("local_sample")
    if primary:
        save_results(primary)
        print(f"\n✅ Detection results saved to {RESULTS_PATH}")
        if primary["accuracy_pct"] >= 90:
            print(f"🎯 Target met: {primary['accuracy_pct']}% ≥ 90% detection accuracy")
        else:
            print(f"ℹ️  Detection accuracy: {primary['accuracy_pct']}% (target: 90-95%)")
    else:
        print("❌ Evaluation failed — no data available")


if __name__ == "__main__":
    main()
