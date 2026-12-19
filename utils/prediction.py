
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import joblib
from PIL import Image


# ================= DENSENET =================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/thorax_densenet121.keras"
    )


@st.cache_data
def load_classes():
    with open("assets/densenet_classes.json", "r") as f:
        class_indices = json.load(f)

    return {
        int(index): name
        for name, index in class_indices.items()
    }


# ================= CUSTOM CNN =================

@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(
        "models/thorax_scratch.keras"
    )


@st.cache_data
def load_cnn_classes():
    with open("assets/scratch_classes.json", "r") as f:
        class_indices = json.load(f)

    return {
        int(index): name
        for name, index in class_indices.items()
    }


# ================= STACKING MODEL =================

@st.cache_resource
def load_stacking_model():
    return joblib.load(
        "models/thoraxai_stacking.pkl"
    )


# ================= IMAGE PREPROCESSING =================

def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize((256, 256))

    image_array = np.array(image, dtype=np.float32)

    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# ================= DENSENET PREDICTION =================

def predict(image):

    model = load_model()
    classes = load_classes()

    image_array = preprocess_image(image)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = classes[predicted_index]
    confidence = float(predictions[predicted_index])

    probabilities = {
        classes[i]: float(predictions[i])
        for i in range(len(predictions))
    }

    return predicted_class, confidence, probabilities


# ================= CUSTOM CNN PREDICTION =================

def predict_cnn(image):

    model = load_cnn_model()
    classes = load_cnn_classes()

    image_array = preprocess_image(image)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = classes[predicted_index]
    confidence = float(predictions[predicted_index])

    probabilities = {
        classes[i]: float(predictions[i])
        for i in range(len(predictions))
    }

    return predicted_class, confidence, probabilities


# ================= STACKING PREDICTION =================

def predict_stacking(image):

    stacking_model = load_stacking_model()

    # Get predictions from both base models
    _, _, cnn_probabilities = predict_cnn(image)
    _, _, densenet_probabilities = predict(image)

    # Maintain consistent class ordering
    classes = load_cnn_classes()

    class_names = [
        classes[i]
        for i in range(len(classes))
    ]

    # Combine both model probabilities
    meta_features = []

    for class_name in class_names:
        meta_features.append(cnn_probabilities[class_name])

    for class_name in class_names:
        meta_features.append(densenet_probabilities[class_name])

    meta_features = np.array(
        meta_features,
        dtype=np.float32
    ).reshape(1, -1)

    # Meta-model prediction
    predictions = stacking_model.predict_proba(meta_features)[0]

    # Map numerical labels to actual class names
    stacking_classes = stacking_model.classes_

    probabilities = {
        class_names[int(class_index)]: float(probability)
        for class_index, probability in zip(
            stacking_classes,
            predictions
        )
    }

    predicted_class = max(
        probabilities,
        key=probabilities.get
    )

    confidence = probabilities[predicted_class]

    return predicted_class, confidence, probabilities



def get_gradcam_data(image, model_type):

    image_array = preprocess_image(image)

    if model_type == "Custom CNN":

        model = load_cnn_model()

    elif model_type == "DenseNet121":

        model = load_model()

    else:
        raise ValueError("Invalid model type")

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))

    return model, image_array, predicted_index