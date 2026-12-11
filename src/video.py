"""Helpers for reading videos and sampling frames."""

import cv2
from src.face_detection import detect_faces
from src.prediction import classify_face
from src.preprocessing import crop_face


def sample_frames(video_path, num_frames=16):
    """Return up to num_frames frames spread evenly across the video (BGR arrays)."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        capture.release()
        raise ValueError(f"Video has no readable frames: {video_path}")

    step = max(total // num_frames, 1)
    frames = []
    for index in range(0, total, step):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if ok:
            frames.append(frame)
        if len(frames) == num_frames:
            break

    capture.release()
    return frames
def analyze_video(video_path, classifier, num_frames=16, margin=0.1):
    """Classify a video by averaging the fake probability over sampled frames.

    Returns a dict with the overall label, confidence, and per-frame details.
    If no face is found in any frame, label is None.
    """
    frames = sample_frames(video_path, num_frames)

    fake_scores = []
    for frame in frames:
        faces = detect_faces(frame)
        if not faces:
            continue
        # Use the largest face in the frame (assumed to be the main subject).
        x, y, w, h, _ = max(faces, key=lambda f: f[2] * f[3])
        result = classify_face(classifier, crop_face(frame, (x, y, w, h)))
        fake_scores.append(result["scores"]["Fake"])

    if not fake_scores:
        return {"label": None, "confidence": 0.0, "mean_fake": 0.0,
                "frames_sampled": len(frames), "frames_with_faces": 0,
                "frame_scores": []}

    mean_fake = sum(fake_scores) / len(fake_scores)
    if mean_fake >= 0.5 + margin:
        label = "Fake"
    elif mean_fake <= 0.5 - margin:
        label = "Real"
    else:
        label = "Inconclusive"
    return {
        "label": label,
        "confidence": max(mean_fake, 1 - mean_fake),
        "mean_fake": mean_fake,
        "frames_sampled": len(frames),
        "frames_with_faces": len(fake_scores),
        "frame_scores": fake_scores,
    }