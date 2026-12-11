"""Measure how well the video fake score separates real from fake, without any threshold."""

import csv
import statistics
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/video_predictions_ff_50.csv"

with open(path) as f:
    rows = [r for r in csv.DictReader(f) if r["predicted"] != "NoFace"]

fake = [float(r["mean_fake"]) for r in rows if r["truth"] == "Fake"]
real = [float(r["mean_fake"]) for r in rows if r["truth"] == "Real"]

# AUC = chance that a random fake video scores higher than a random real video.
wins = sum(1.0 if f > r else 0.5 if f == r else 0.0 for f in fake for r in real)
auc = wins / (len(fake) * len(real))

print(f"Real videos: {len(real)}  mean fake score {statistics.mean(real):.3f}  median {statistics.median(real):.3f}")
print(f"Fake videos: {len(fake)}  mean fake score {statistics.mean(fake):.3f}  median {statistics.median(fake):.3f}")
print(f"AUC: {auc:.3f}  (0.5 = no better than chance, 1.0 = perfect separation)")