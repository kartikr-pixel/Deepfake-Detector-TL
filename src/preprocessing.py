"""Helpers for turning detected face boxes into cropped face images."""
import cv2
import numpy as np

def crop_face(image, box, margin=0.2):
    """Crop one face from the image, with extra margin around the box.

    box is (x, y, w, h). margin=0.2 adds 20% of the box size on each side,
    which keeps the hairline and jaw that classifiers often rely on.
    The crop is clamped so it never goes outside the image.
    """
    x, y, w, h = box
    img_h, img_w = image.shape[:2]

    pad_x = int(w * margin)
    pad_y = int(h * margin)

    x1 = max(x - pad_x, 0)
    y1 = max(y - pad_y, 0)
    x2 = min(x + w + pad_x, img_w)
    y2 = min(y + h + pad_y, img_h)

    return image[y1:y2, x1:x2]


def crop_faces(image, faces, margin=0.2):
    """Crop every detected face. faces is the list from detect_faces()."""
    return [crop_face(image, (x, y, w, h), margin) for x, y, w, h, _ in faces]
def prepare_face(face, size=224):
    """Resize a cropped face to size x size, convert BGR -> RGB, scale to 0-1.

    Returns a float32 array of shape (size, size, 3).
    """
    resized = cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0