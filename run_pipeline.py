# run_pipeline.py
import cv2
import json
import os
import numpy as np
from datetime import datetime
from model.feature_extraction import SimpleFaceExtractor
from model.baseline import Baseline
from model.deviation import cosine_distance
from model.temporal import TemporalMonitor

# ---------------- CONFIG ----------------
BASELINE_FRAMES = 50
MONITOR_WINDOW = 50
THRESHOLD = 0.15
CONSECUTIVE_DAYS_LIMIT = 3
DATA_FILE = "weekly_data.json"
# --------------------------------------

def load_weekly_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {}

def save_weekly_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

def main():
    extractor = SimpleFaceExtractor()
    baseline_calc = Baseline()
    monitor = TemporalMonitor(window_size=MONITOR_WINDOW)

    baseline_buffer = []
    daily_data = load_weekly_data()
    today = datetime.now().strftime("%Y-%m-%d")

    cap = cv2.VideoCapture(0)
    print(f"Pipeline started for {today}. Press ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        features = extractor.extract(frame)

        if features is not None:
            features = np.asarray(features, dtype=np.float32)

            if baseline_calc.get() is None:
                baseline_buffer.append(features)
                print(f"Collecting baseline: {len(baseline_buffer)}/{BASELINE_FRAMES}", end="\r")

                if len(baseline_buffer) == BASELINE_FRAMES:
                    baseline_calc.compute(baseline_buffer)
                    print("\nBaseline established. Monitoring started.")

            else:
                dev = cosine_distance(features, baseline_calc.get())
                monitor.update(float(dev))
                print(f"Deviation: {dev:.4f} | Moving Avg: {monitor.mean():.4f}", end="\r")

        cv2.imshow("Stress Monitor", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    today_mean = monitor.mean() or 0.0
    daily_data[today] = float(today_mean)
    save_weekly_data(daily_data)

    consecutive_days = 0
    for day in sorted(daily_data.keys())[-7:]:
        if daily_data[day] > THRESHOLD:
            consecutive_days += 1
        else:
            consecutive_days = 0

    print("\n--- DAILY SUMMARY ---")
    print(f"Mean deviation: {today_mean:.4f}")
    print(f"Consecutive high-stress days: {consecutive_days}")

    if consecutive_days >= CONSECUTIVE_DAYS_LIMIT:
        print("⚠️ Persistent stress detected. Recommend consulting a doctor.")
    else:
        print("✅ No persistent stress detected.")

if __name__ == "__main__":
    main()
