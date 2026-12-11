"""Evaluate the image pipeline on a labeled dataset with REAL/ and FAKE/ subfolders."""

import argparse
import csv
from pathlib import Path

from src.face_detection import detect_faces, load_image
from src.prediction import MODEL_NAME, classify_face, load_classifier
from src.preprocessing import crop_face

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def predict_file(classifier, path):
    """Return the model's result for the largest face in an image, or None if no face."""
    image = load_image(path)
    faces = detect_faces(image)
    if not faces:
        return None
    x, y, w, h, _ = max(faces, key=lambda f: f[2] * f[3])
    return classify_face(classifier, crop_face(image, (x, y, w, h)))


def print_metrics(rows):
    """Treat 'Fake' as the positive class and print the standard numbers."""
    tp = sum(1 for r in rows if r["truth"] == "Fake" and r["predicted"] == "Fake")
    fn = sum(1 for r in rows if r["truth"] == "Fake" and r["predicted"] == "Real")
    fp = sum(1 for r in rows if r["truth"] == "Real" and r["predicted"] == "Fake")
    tn = sum(1 for r in rows if r["truth"] == "Real" and r["predicted"] == "Real")

    total = tp + fn + fp + tn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print("\nConfusion matrix (rows = truth, columns = predicted)")
    print(f"             Pred Real   Pred Fake")
    print(f"True Real    {tn:9d}   {fp:9d}")
    print(f"True Fake    {fn:9d}   {tp:9d}")
    print(f"\nImages evaluated: {total}")
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Precision: {precision:.3f}  (of images called Fake, how many really were)")
    print(f"Recall:    {recall:.3f}  (of real fakes, how many we caught)")
    print(f"F1 score:  {f1:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/face-classification/face_classification_dataset")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None, help="max images per class (for quick tests)")
    parser.add_argument("--model", default=MODEL_NAME, help="Hugging Face model id to evaluate")
    args = parser.parse_args()

    classifier = load_classifier(args.model)
    rows = []
    skipped = {"Real": 0, "Fake": 0}

    for truth in ("Real", "Fake"):
        folder = Path(args.root) / args.split / truth.upper()
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)
        if args.limit:
            paths = paths[: args.limit]

        for i, path in enumerate(paths, start=1):
            try:
                result = predict_file(classifier, path)
            except ValueError:
                result = None
            if result is None:
                skipped[truth] += 1
            else:
                rows.append({
                    "file": f"{truth.upper()}/{path.name}",
                    "truth": truth,
                    "predicted": result["label"],
                    "fake_score": round(result["scores"]["Fake"], 4),
                })
            if i % 50 == 0:
                print(f"{truth}: {i}/{len(paths)} done")

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    suffix = "" if args.model == MODEL_NAME else "_" + args.model.split("/")[-1]
    out_file = out_dir / f"{args.split}_predictions{suffix}.csv"
    with open(out_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "truth", "predicted", "fake_score"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSkipped (no face found): Real={skipped['Real']}, Fake={skipped['Fake']}")
    print_metrics(rows)
    print(f"\nPer-image results saved to {out_file}")


if __name__ == "__main__":
    main()