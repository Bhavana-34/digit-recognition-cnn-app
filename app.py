import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

# Load your trained model
model = tf.keras.models.load_model('mnist_cnn_model.keras')

st.title("Handwritten Digit Recognition with CNN")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=10,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas"
)

if st.button("Predict"):
    if canvas_result.image_data is not None:
        img = Image.fromarray(canvas_result.image_data.astype('uint8'), 'RGBA').convert('L')
        img = img.resize((28, 28))                          # resize to MNIST size
        img_array = np.array(img) / 255.0                   # normalize
        img_array = (img_array > 0.4).astype(float)         # binarize for crisper edges
        img_array = img_array.reshape(1, 28, 28, 1)
        prediction = model.predict(img_array)
        predicted_digit = np.argmax(prediction)
        st.write(f"Predicted Digit: {predicted_digit}")
    else:
        st.write("Please draw a digit in the canvas above.")
