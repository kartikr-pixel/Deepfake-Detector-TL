"""Streamlit web app: upload an image, detect faces, classify each as Real or Fake."""

import cv2
import numpy as np
import streamlit as st

from src.face_detection import detect_faces, draw_faces
from src.prediction import classify_face, load_classifier
from src.preprocessing import crop_faces


@st.cache_resource
def get_classifier():
    """Load the model once and reuse it across reruns."""
    return load_classifier()


st.title("Deepfake Detector")
st.write("Upload a photo containing a face to check whether it looks real or AI-manipulated.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    data = np.frombuffer(uploaded.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Could not read that file as an image.")
    else:
        faces = detect_faces(image)

        if not faces:
            st.warning("No face detected. Try a clearer, front-facing photo.")
            st.image(image, channels="BGR", caption="Uploaded image")
        else:
            st.image(draw_faces(image, faces), channels="BGR", caption="Detected faces")

            classifier = get_classifier()
            with st.spinner("Analyzing..."):
                crops = crop_faces(image, faces)
                results = [classify_face(classifier, crop) for crop in crops]

            for i, (crop, result) in enumerate(zip(crops, results), start=1):
                st.subheader(f"Face {i}: {result['label']}")
                st.image(crop, channels="BGR", width=200)
                st.write(f"Confidence: {result['confidence'] * 100:.1f}%")
                st.progress(result["scores"]["Fake"], text="Probability of being fake")