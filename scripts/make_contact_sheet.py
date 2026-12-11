"""Build a contact sheet: top row = REAL test images, bottom row = FAKE test images."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/face-classification/face_classification_dataset/test")
TYPES = {".jpg", ".jpeg", ".png"}

rows = []
for cls in ("REAL", "FAKE"):
    paths = sorted(p for p in (ROOT / cls).iterdir() if p.suffix.lower() in TYPES)[:8]
    tiles = [cv2.resize(cv2.imread(str(p)), (160, 160)) for p in paths]
    rows.append(np.hstack(tiles))

Path("results").mkdir(exist_ok=True)
cv2.imwrite("results/contact_sheet.jpg", np.vstack(rows))
print("Saved results/contact_sheet.jpg")