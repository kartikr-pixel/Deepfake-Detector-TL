"""Pick a decision threshold on the validation split, then report it on the test split."""

import csv
from pathlib import Path

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]


def load(split):
    """Read saved predictions as a list of (truth, fake_score)."""
    with open(Path("results") / f"{split}_predictions.csv") as f:
        return [(r["truth"], float(r["fake_score"])) for r in csv.DictReader(f)]


def evaluate(rows, threshold):
    """Call an image Fake when fake_score >= threshold, and count the outcomes."""
    tp = sum(1 for truth, s in rows if truth == "Fake" and s >= threshold)
    fn = sum(1 for truth, s in rows if truth == "Fake" and s < threshold)
    fp = sum(1 for truth, s in rows if truth == "Real" and s >= threshold)
    tn = sum(1 for truth, s in rows if truth == "Real" and s < threshold)

    fake_recall = tp / (tp + fn) if (tp + fn) else 0.0
    real_recall = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "threshold": threshold,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "accuracy": (tp + tn) / len(rows),
        "fake_recall": fake_recall,
        "real_recall": real_recall,
        "balanced": (fake_recall + real_recall) / 2,
    }


def show(result):
    print(
        f"{result['threshold']:>9.2f}  {result['accuracy']:>8.3f}  "
        f"{result['fake_recall']:>11.3f}  {result['real_recall']:>11.3f}  {result['balanced']:>8.3f}"
    )


def main():
    validation = load("validation")
    test = load("test")

    header = f"{'threshold':>9}  {'accuracy':>8}  {'fake_recall':>11}  {'real_recall':>11}  {'balanced':>8}"

    print("VALIDATION split (used to choose the threshold)")
    print(header)
    results = [evaluate(validation, t) for t in THRESHOLDS]
    for r in results:
        show(r)

    best = max(results, key=lambda r: r["balanced"])
    print(f"\nBest threshold on validation (highest balanced accuracy): {best['threshold']:.2f}")

    print("\nTEST split (untouched until now)")
    print(header)
    show(evaluate(test, 0.50))
    final = evaluate(test, best["threshold"])
    show(final)

    print(f"\nTest confusion matrix at threshold {best['threshold']:.2f}")
    print("             Pred Real   Pred Fake")
    print(f"True Real    {final['tn']:9d}   {final['fp']:9d}")
    print(f"True Fake    {final['fn']:9d}   {final['tp']:9d}")


if __name__ == "__main__":
    main()