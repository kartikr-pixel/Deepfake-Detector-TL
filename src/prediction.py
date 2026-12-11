"""Real/Fake classification of cropped faces using a pretrained ViT model."""

import cv2
from PIL import Image
from transformers import pipeline

MODEL_NAME = "prithivMLmods/Deep-Fake-Detector-v2-Model"

# The model's own labels -> the labels we show users.
LABEL_MAP = {"Realism": "Real", "Deepfake": "Fake"}


def load_classifier():
    """Load the pretrained model once. This is slow, so call it only once per app run."""
    return pipeline("image-classification", model=MODEL_NAME)


def classify_face(classifier, face_bgr):
    """Classify one cropped face (a BGR array straight from crop_face).

    Returns a dict like:
        {"label": "Fake", "confidence": 0.74, "scores": {"Real": 0.26, "Fake": 0.74}}
    """
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    results = classifier(Image.fromarray(rgb))

    scores = {LABEL_MAP[r["label"]]: float(r["score"]) for r in results}
    label = max(scores, key=scores.get)
    return {"label": label, "confidence": scores[label], "scores": scores}