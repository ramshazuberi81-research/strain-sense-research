import json
import numpy as np

DATA_FILE = "weekly_data.json"
THRESHOLD = 0.15


def main():
    with open(DATA_FILE, "r") as f:
        data = json.load(f)

    if len(data) == 0:
        print("No data available.")
        return

    days = sorted(data.keys())
    values = np.array([data[d] for d in days], dtype=float)

    avg_7_days = values[-7:].mean()
    persistence_score = np.sum(values[-7:] > THRESHOLD)

    print("\n--- Weekly Evaluation ---")
    print(f"Days evaluated: {len(values)}")
    print(f"Average deviation (7 days): {avg_7_days:.4f}")
    print(f"Persistence score (> threshold): {persistence_score}/7")

    if persistence_score >= 3:
        print("⚠ Persistent stress pattern detected (non-diagnostic advisory).")
    else:
        print("No persistent stress pattern detected.")


if __name__ == "__main__":
    main()