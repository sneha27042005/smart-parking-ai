"""
Run the complete project pipeline end-to-end.
Executes data generation, training, evaluation, simulation, and chart creation.
"""

import subprocess
import sys

STEPS = [
    ("Setup PKLot sample dataset", "setup_pklot_sample.py"),
    ("Generate historical occupancy data", "generate_data.py"),
    ("Train prediction model", "train_model.py"),
    ("Evaluate detection accuracy", "evaluate_detection.py"),
    ("Evaluate prediction accuracy", "evaluate_prediction.py"),
    ("Run search time simulation", "search_time_simulation.py"),
    ("Generate Matplotlib charts", "generate_charts.py"),
]


def run_step(name, script):
    print(f"\n{'=' * 60}")
    print(f"> {name}")
    print(f"  python {script}")
    print("=" * 60)
    result = subprocess.run([sys.executable, script], cwd=".")
    if result.returncode != 0:
        print(f"WARNING: Step failed: {script} (exit code {result.returncode})")
        return False
    return True


def main():
    print("Smart Parking AI - Full Pipeline")
    print("=" * 60)

    failed = []
    for name, script in STEPS:
        if not run_step(name, script):
            failed.append(script)

    print("\n" + "=" * 60)
    if failed:
        print(f"WARNING: Pipeline completed with {len(failed)} failed step(s): {failed}")
    else:
        print("Pipeline completed successfully!")
    print("\nNext: python app.py")
    print("Open: http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
