import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import tensorflow_datasets as tfds

# Load model
model = tf.keras.models.load_model("models/final_model.keras")

# Load class names
ds_info = tfds.builder('food101').info
class_names = ds_info.features['label'].names

st.title("🍔 FoodVision - Food Classification")
st.write("Upload a food image to get its predicted class.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    pred_class = np.argmax(pred[0])

    st.image(img, caption="Uploaded Image", use_column_width=True)
    st.write(f"**Predicted Food Class:** {class_names[pred_class]}")
