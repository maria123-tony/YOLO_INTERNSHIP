import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Load model
model = YOLO("yolov8n.pt")

st.title("YOLO Object Detection")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image")

    if st.button("Run Detection"):

        img = np.array(image)

        results = model(img)

        result_img = results[0].plot()

        st.image(result_img, caption="Detection Result")