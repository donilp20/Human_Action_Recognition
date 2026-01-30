import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
from tensorflow.keras.applications.vgg16 import preprocess_input
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

# =====================================================
# CONFIG
# =====================================================
MODEL_PATH = "vgg16_finetuned.keras"
CSV_PATH = "Human Action Recognition/Training_set.csv"
IMG_SIZE = 160

st.set_page_config(page_title="Live Human Action Recognition", layout="centered")

# =====================================================
# LOAD LABELS
# =====================================================
@st.cache_data
def load_labels():
    df = pd.read_csv(CSV_PATH)
    return sorted(df["label"].unique())

LABELS = load_labels()

# =====================================================
# LOAD MODEL
# =====================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# =====================================================
# FRAME PREPROCESS
# =====================================================
def preprocess_frame(frame):
    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    frame = preprocess_input(frame.astype(np.float32))
    frame = np.expand_dims(frame, axis=0)
    return frame

# =====================================================
# VIDEO PROCESSOR
# =====================================================
class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.last_prediction = "Detecting..."
        self.last_confidence = 0.0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        # Convert BGR -> RGB
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Predict
        input_tensor = preprocess_frame(rgb)
        preds = model.predict(input_tensor, verbose=0)[0]

        idx = np.argmax(preds)
        self.last_prediction = LABELS[idx]
        self.last_confidence = preds[idx] * 100

        # Overlay prediction
        text = f"{self.last_prediction} ({self.last_confidence:.1f}%)"
        cv2.putText(
            img,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# =====================================================
# STREAMLIT UI
# =====================================================
st.title("🎥 Live Human Action Recognition")
st.write("Perform an action in front of your webcam.")

webrtc_streamer(
    key="human-action",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    }
)

st.info("Tip: Keep your full body or hands clearly visible for better accuracy.")
