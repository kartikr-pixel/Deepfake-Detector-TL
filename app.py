"""Streamlit web app: check images and short videos for AI manipulation."""

import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from src.face_detection import detect_faces, draw_faces
from src.prediction import classify_face, load_classifier
from src.preprocessing import crop_faces
from src.video import analyze_video


@st.cache_resource
def get_classifier():
    """Load the model once and reuse it across reruns."""
    return load_classifier()


def image_tab():
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"], key="image")
    if uploaded is None:
        return

    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not read that file as an image.")
        return

    faces = detect_faces(image)
    if not faces:
        st.warning("No face detected. Try a clearer, front-facing photo.")
        st.image(image, channels="BGR", caption="Uploaded image")
        return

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


def video_tab():
    uploaded = st.file_uploader("Choose a short video", type=["mp4", "mov", "avi"], key="video")
    if uploaded is None:
        return

    st.video(uploaded.getvalue())
    suffix = os.path.splitext(uploaded.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        path = tmp.name

    try:
        with st.spinner("Analyzing frames (this can take a little while)..."):
            result = analyze_video(path, get_classifier())
    except ValueError as error:
        st.error(str(error))
        return
    finally:
        os.remove(path)

    if result["label"] is None:
        st.warning("No face detected in any sampled frame.")
        return

    st.subheader(f"Result: {result['label']}")
    st.write(f"Average probability of being fake: {result['mean_fake'] * 100:.1f}%")
    st.write(f"Frames with a face: {result['frames_with_faces']} of {result['frames_sampled']}")
    st.line_chart(result["frame_scores"])
    st.caption("Fake probability for each sampled frame. Large swings mean the model is unsure.")


st.title("Deepfake Detector")
st.write("Upload a photo or short video containing a face to check whether it looks real or AI-manipulated.")

tab_image, tab_video = st.tabs(["Image", "Video"])
with tab_image:
    image_tab()
with tab_video:
    video_tab()