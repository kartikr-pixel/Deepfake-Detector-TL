"""Evaluate video-level predictions on folders of labeled videos.

Expected layout: <root>/original/*.mp4 (real) and <root>/<method>/*.mp4 (fake).
"""

import argparse
import csv
from pathlib import Path

from src.prediction import load_classifier
from src.video import analyze_video

VIDEO_TYPES = {".mp4", ".mov", ".avi"}
OUTCOMES = ["Real", "Inconclusive", "Fake", "NoFace"]


def true_label(path):
    """Videos in a folder named 'original' are real; every other folder holds fakes."""
    return "Real" if path.parent.name.lower() == "original" else "Fake"


def pick_evenly(paths, limit):
    """Pick `limit` videos spread across the sorted list (not just the first few)."""
    if not limit or len(paths) <= limit:
        return paths
    step = len(paths) / limit
    return [paths[int(i * step)] for i in range(limit)]


def summarize(rows):
    print("\nVideo-level results (rows = truth, columns = predicted)")
    print(f"{'':<10}" + "".join(f"{name:>14}" for name in OUTCOMES))
    for truth in ("Real", "Fake"):
        counts = [
            sum(1 for r in rows if r["truth"] == truth and r["predicted"] == name)
            for name in OUTCOMES
        ]
        print(f"True {truth:<5}" + "".join(f"{c:>14}" for c in counts))

    total = len(rows)
    decided = [r for r in rows if r["predicted"] in ("Real", "Fake")]
    correct = sum(1 for r in rows if r["truth"] == r["predicted"])
    decided_correct = sum(1 for r in decided if r["truth"] == r["predicted"])

    print(f"\nVideos evaluated: {total}")
    if total:
        print(f"Accuracy (inconclusive counted as wrong): {correct / total:.3f}")
    if decided:
        print(f"Accuracy on decided videos only:          {decided_correct / len(decided):.3f}")
        print(f"Share of videos given a decision:         {len(decided) / total:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/ff/extracted")
    parser.add_argument("--frames", type=int, default=16, help="frames sampled per video")
    parser.add_argument("--limit", type=int, default=None, help="max videos per folder")
    parser.add_argument("--out", default="results/video_predictions_ff.csv")
    args = parser.parse_args()

    classifier = load_classifier()
    rows = []

    for folder in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_TYPES)
        paths = pick_evenly(paths, args.limit)

        for i, path in enumerate(paths, start=1):
            try:
                result = analyze_video(path, classifier, num_frames=args.frames)
            except ValueError as error:
                print(f"{folder.name}/{path.name}: ERROR {error}")
                continue

            rows.append({
                "video": f"{folder.name}/{path.name}",
                "truth": true_label(path),
                "predicted": result["label"] or "NoFace",
                "mean_fake": round(result["mean_fake"], 3),
                "frames_with_faces": result["frames_with_faces"],
                "frames_sampled": result["frames_sampled"],
            })
            if i % 10 == 0:
                print(f"{folder.name}: {i}/{len(paths)} done")

    out_file = Path(args.out)
    out_file.parent.mkdir(exist_ok=True)
    with open(out_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["video", "truth", "predicted", "mean_fake", "frames_with_faces", "frames_sampled"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summarize(rows)
    print(f"\nPer-video results saved to {out_file}")


if __name__ == "__main__":
    main()