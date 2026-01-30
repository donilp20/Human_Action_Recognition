import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.applications.vgg16 import preprocess_input

# =====================================================
# CONFIG
# =====================================================
MODEL_PATH = "vgg16_finetuned.keras"
CSV_PATH = "Human Action Recognition/Training_set.csv"
IMG_SIZE = 160

st.set_page_config(
    page_title="Human Action Recognition",
    layout="centered"
)

# =====================================================
# LOAD LABELS
# =====================================================
@st.cache_data
def load_labels():
    df = pd.read_csv(CSV_PATH)
    labels = sorted(df["label"].unique())
    return labels

LABELS = load_labels()

# =====================================================
# LOAD MODEL
# =====================================================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# =====================================================
# IMAGE PREPROCESSING
# =====================================================
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image)
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)
    return image

# =====================================================
# UI
# =====================================================
st.title("🤖 Human Action & Gesture Recognition")
st.write("Upload an image to predict the human action.")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Predict"):
        with st.spinner("Predicting..."):
            input_tensor = preprocess_image(image)
            preds = model.predict(input_tensor)[0]

            top_idx = np.argsort(preds)[::-1]
            top_label = LABELS[top_idx[0]]
            top_conf = preds[top_idx[0]] * 100

        st.success(f"**Prediction:** {top_label}")
        st.write(f"**Confidence:** {top_conf:.2f}%")

        st.subheader("Top Predictions")
        for i in top_idx[:3]:
            st.write(f"- {LABELS[i]} : {preds[i]*100:.2f}%")
