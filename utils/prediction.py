
import os
import numpy as np
import tensorflow as tf

from utils.preprocessing import preprocess_retinal_image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "efficientnet_b0_cbam_app.keras"
)

CLASS_NAMES = [
    "No Diabetic Retinopathy",
    "Mild Diabetic Retinopathy",
    "Moderate Diabetic Retinopathy",
    "Severe Diabetic Retinopathy",
    "Proliferative Diabetic Retinopathy"
]

# Load the trained model
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False, safe_mode=False
)


# Restore TensorFlow reference for saved CBAM Lambda layers
for layer in model.layers:
    if isinstance(layer, tf.keras.layers.Lambda):
        layer.function.__globals__["tf"] = tf


def predict_dr(image):
    """
    Preprocess a retinal image and predict its DR class.
    """

    processed_image = preprocess_retinal_image(image)

    image_array = np.expand_dims(
        processed_image.astype(np.float32),
        axis=0
    )

    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index]) * 100,
        "probabilities": probabilities,
        "processed_image": processed_image
    }
