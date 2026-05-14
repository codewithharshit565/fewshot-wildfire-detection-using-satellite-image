import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

model = tf.keras.models.load_model("model.h5")

classes = ['fire', 'no_fire', 'smoke']

st.title("🔥 Advanced Wildfire & Smoke Detection")

uploaded_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    img = cv2.resize(image, (128,128)) / 255.0
    img = np.reshape(img, (1,128,128,3))

    prediction = model.predict(img)
    result = classes[np.argmax(prediction)]

    st.image(image, caption="Uploaded Image", use_column_width=True)

    if result == "fire":
        st.error("🔥 Fire Detected")
    elif result == "smoke":
        st.warning("🌫 Smoke Detected")
    else:
        st.success("✅ No Fire")