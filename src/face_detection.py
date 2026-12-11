"""Face detection using OpenCV's YuNet model."""

from pathlib import Path

import cv2

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"


def load_image(path):
    """Read an image from disk as a BGR NumPy array. Raises if it can't be read."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image
_detector = None


def _get_detector(width, height, score_threshold):
    """Create the YuNet detector on first use, then reuse it for every call."""
    global _detector
    if _detector is None:
        _detector = cv2.FaceDetectorYN.create(
            str(MODEL_PATH), "", (width, height), score_threshold
        )
    _detector.setInputSize((width, height))
    _detector.setScoreThreshold(score_threshold)
    return _detector

def detect_faces(image, score_threshold=0.7):
    """Return a list of (x, y, w, h, score) for each face found in the image."""
    height, width = image.shape[:2]
    detector = _get_detector(width, height, score_threshold)
    _, faces = detector.detect(image)

    if faces is None:
        return []

    results = []
    for face in faces:
        x, y, w, h = (int(v) for v in face[:4])
        score = float(face[-1])
        results.append((x, y, w, h, score))
    return results
def draw_faces(image, faces):
    """Return a copy of the image with a green box and score around each face."""
    annotated = image.copy()
    for x, y, w, h, score in faces:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            annotated, f"{score:.2f}", (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )
    return annotated