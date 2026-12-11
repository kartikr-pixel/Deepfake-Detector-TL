"""Real/Fake classification of cropped faces using a pretrained ViT model."""

import cv2
from PIL import Image
from transformers import pipeline

MODEL_NAME = "prithivMLmods/Deep-Fake-Detector-v2-Model"


def normalize_label(label):
    """Map any model's label ('Realism', 'Deepfake', 'Real', 'Fake') to 'Real' or 'Fake'."""
    text = label.lower()
    if "fake" in text:
        return "Fake"
    if "real" in text:
        return "Real"
    raise ValueError(f"Don't know how to interpret model label: {label!r}")


def load_classifier(model_name=MODEL_NAME):
    """Load a pretrained model once. This is slow, so call it only once per app run."""
    return pipeline("image-classification", model=model_name)


def classify_face(classifier, face_bgr):
    """Classify one cropped face (a BGR array straight from crop_face).

    Returns a dict like:
        {"label": "Fake", "confidence": 0.74, "scores": {"Real": 0.26, "Fake": 0.74}}
    """
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    results = classifier(Image.fromarray(rgb))

    scores = {normalize_label(r["label"]): float(r["score"]) for r in results}
    label = max(scores, key=scores.get)
    return {"label": label, "confidence": scores[label], "scores": scores}