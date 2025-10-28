#!/usr/bin/env python3
import jetson.inference
import jetson.utils
import time
import csv
import math
import pandas as pd

# -------------------------------------------------------
#  Load Pretrained Object Detection Network
# -------------------------------------------------------
net = jetson.inference.detectNet("ssd-mobilenet-v2", threshold=0.5)

# Setup camera and display
camera = jetson.utils.videoSource("/dev/video0")   # USB Camera
display = jetson.utils.videoOutput("display://0")  # On-screen window

# CSV setup
logfile = open("anomaly_log.csv", "w", newline="")
writer = csv.writer(logfile)
writer.writerow(["timestamp", "anomaly_reason", "detected_objects"])

# Initialize Pandas DataFrame
df = pd.DataFrame(columns=["timestamp", "anomaly_reason", "detected_objects"])

# -------------------------------------------------------
#  Detection Loop
# -------------------------------------------------------
frame_count = 0
save_interval = 10  # Save Pandas CSV every 10 anomaly frames

while display.IsStreaming():
    img = camera.Capture()
    detections = net.Detect(img)

    # Collect detected object labels
    classes = [net.GetClassDesc(d.ClassID).lower() for d in detections]
    anomaly_reason = None

    print("Detected:", classes)  # Debug print

    # ---------------------------------------------------
    # RULE 1: Food/Drink objects in restricted area
    # ---------------------------------------------------
    food_items = ["bottle", "cup", "banana", "apple", "sandwich"]
    for f in food_items:
        if f in classes:
            anomaly_reason = f"Food/Drink not allowed: {f}"

    # ---------------------------------------------------
    # RULE 2: Jewelry on persons
    # ---------------------------------------------------
    jewelry_items = ["tie", "necklace", "watch", "bracelet", "ring"]
    for j in jewelry_items:
        if j in classes:
            anomaly_reason = f"Jewelry detected on person: {j}"

    # ---------------------------------------------------
    # RULE 3: Bags in restricted area
    # ---------------------------------------------------
    bag_items = ["backpack", "handbag", "suitcase", "briefcase"]
    for b in bag_items:
        if b in classes:
            anomaly_reason = f"Bag detected: {b}"

    # ---------------------------------------------------
    # Log and visualize anomalies
    # ---------------------------------------------------
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    if anomaly_reason:
        print(f"[ALERT] {timestamp} -> {anomaly_reason}")

        # Draw red rectangles ONLY around anomaly objects (3-channel RGB)
        for d in detections:
            label = net.GetClassDesc(d.ClassID).lower()
            if (
                label in food_items or
                label in jewelry_items or
                label in bag_items
            ):
                jetson.utils.cudaDrawRect(img,
                    (int(d.Left), int(d.Top), int(d.Right), int(d.Bottom)),
                    (255, 0, 0)  # 3-channel RGB red
                )

        # Write to CSV
        writer.writerow([timestamp, anomaly_reason, ", ".join(classes)])
        logfile.flush()

        # Append to pandas DataFrame
        df.loc[len(df)] = [timestamp, anomaly_reason, ", ".join(classes)]

        # Save pandas CSV periodically
        frame_count += 1
        if frame_count % save_interval == 0:
            df.to_csv("anomaly_log_pandas.csv", index=False)
            print(f"[INFO] Saved {len(df)} anomaly records to anomaly_log_pandas.csv")

        # Save screenshot of anomaly frame
        filename = f"anomaly_{timestamp.replace(':', '-')}.jpg"
        jetson.utils.saveImage(filename, img)
        print(f"[INFO] Saved anomaly screenshot: {filename}")

    # Render video
    display.Render(img)
    display.SetStatus(f"Anomaly: {anomaly_reason if anomaly_reason else 'None'}")

# -------------------------------------------------------
#  Cleanup
# -------------------------------------------------------
if not df.empty:
    df.to_csv("anomaly_log_pandas.csv", index=False)
    print(f"[INFO] Final anomaly records saved: {len(df)}")
else:
    print("[INFO] No anomalies detected.")
logfile.close()
