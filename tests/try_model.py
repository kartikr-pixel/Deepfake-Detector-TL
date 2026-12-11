"""Scratch script: run detect -> crop -> classify on each image given."""
import sys

import cv2
from PIL import Image
from transformers import pipeline

from src.face_detection import load_image, detect_faces
from src.preprocessing import crop_faces

pipe = pipeline("image-classification", model="prithivMLmods/Deep-Fake-Detector-v2-Model")

for path in sys.argv[1:]:
    img = load_image(path)
    crops = crop_faces(img, detect_faces(img))
    if not crops:
        print(path, "-> no face found")
        continue
    rgb = cv2.cvtColor(crops[0], cv2.COLOR_BGR2RGB)
    print(path, pipe(Image.fromarray(rgb)))