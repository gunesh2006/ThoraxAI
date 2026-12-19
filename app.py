import numpy as np
import streamlit as st
from PIL import Image
import json
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.gradcam import generate_gradcam
import tensorflow as tf
from utils.prediction import (
    predict,
    predict_cnn,
    predict_stacking,
    preprocess_image,
    load_classes,
    load_cnn_classes
)
from utils.gradcam import generate_gradcam

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="ThoraxAI",
    page_icon="🫁",
    layout="wide"
)

@st.cache_resource
def load_custom_model():
    return tf.keras.models.load_model(
        "models/thorax_scratch.keras"
    )


@st.cache_resource
def load_dense_model():
    return tf.keras.models.load_model(
        "models/thorax_densenet121.keras"
    )


custom_model = load_custom_model()
dense_model = load_dense_model()

# ================= MODEL PERFORMANCE =================

def show_model_performance(title, history_path):

    with open(history_path, "r") as f:
        history = json.load(f)

    epochs = list(range(1, len(history["accuracy"]) + 1))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Accuracy", "Loss")
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["accuracy"],
            name="Training Accuracy",
            mode="lines+markers"
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["val_accuracy"],
            name="Validation Accuracy",
            mode="lines+markers"
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["loss"],
            name="Training Loss",
            mode="lines+markers"
        ),
        row=1, col=2
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["val_loss"],
            name="Validation Loss",
            mode="lines+markers"
        ),
        row=1, col=2
    )

    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=400,
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.25)
    )

    fig.update_xaxes(title_text="Epochs")
    fig.update_yaxes(title_text="Accuracy", row=1, col=1)
    fig.update_yaxes(title_text="Loss", row=1, col=2)

    st.plotly_chart(fig, use_container_width=True)


# ================= CUSTOM CSS =================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

.main-title {
    font-size: 55px;
    font-weight: 800;
    text-align: center;
    color: #38BDF8;
    margin-bottom: 0px;
}

.subtitle {
    text-align: center;
    color: #94A3B8;
    font-size: 18px;
    margin-bottom: 35px;
}

.section-title {
    font-size: 24px;
    font-weight: 700;
    color: #38BDF8;
}

.disclaimer {
    background-color: #1E293B;
    padding: 15px;
    border-radius: 10px;
    color: #CBD5E1;
    font-size: 13px;
    margin-bottom: 15px;
}

.probability-card {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 18px;
    padding: 18px 8px;
    text-align: center;
    min-height: 130px;
}

.probability-card.winner {
    border: 2px solid #38BDF8;
    background-color: #172D42;
}

.probability-name {
    color: #CBD5E1;
    font-size: 14px;
    font-weight: 600;
}

.probability-value {
    color: #F8FAFC;
    font-size: 23px;
    font-weight: 800;
    margin-top: 12px;
}

.final-prediction {
    background-color: #172D42;
    border: 1px solid #38BDF8;
    border-radius: 15px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ================= HERO SECTION =================

st.markdown(
    '<div class="main-title">🫁 ThoraxAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'See Beyond the Image. Understand Your Lungs.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ================= SESSION STATE =================

if "upload_version" not in st.session_state:
    st.session_state.upload_version = 0

if "prediction" not in st.session_state:
    st.session_state.prediction = None


# ================= MAIN LAYOUT =================

left, right = st.columns([1, 1], gap="large")


# ================= LEFT: IMAGE UPLOAD =================

with left:

    st.markdown(
        '<div class="section-title">Upload Chest X-ray</div>',
        unsafe_allow_html=True
    )

    st.write("Upload your chest X-ray image for AI analysis.")

    st.markdown("""
    <div class="disclaimer">
    ⚠️ Please upload chest X-ray images only.
    This model is not trained to verify whether an
    uploaded image is actually a chest X-ray.
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key=f"xray_upload_{st.session_state.upload_version}"
    )

    image = None

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Chest X-ray",
            width=350
        )

        if st.button("Remove Image", use_container_width=True):

            st.session_state.upload_version += 1
            st.session_state.prediction = None

            st.rerun()


# ================= RIGHT: MODEL SELECTION =================

with right:

    st.subheader("AI Analysis")

    st.write("Choose a model to analyze the uploaded X-ray.")

    # MODEL 1
    st.markdown("### Model 1 — Custom CNN")

    if st.button(
        "Analyze using CNN",
        key="cnn_button",
        use_container_width=True
    ):

        if image is None:
            st.warning("Please upload a chest X-ray first.")

        else:
            with st.spinner("Custom CNN is analyzing..."):

                try:

                    predicted_class, confidence, probabilities = predict_cnn(image)

                    st.session_state.prediction = {
                        "model": "Custom CNN",
                        "class": predicted_class,
                        "confidence": confidence,
                        "probabilities": probabilities
                    }

                except Exception as e:
                    st.error(f"CNN prediction failed: {e}")

    st.divider()

    # MODEL 2
    st.markdown("### Model 2 — DenseNet121")

    if st.button(
        "Analyze using DenseNet121",
        key="densenet_button",
        use_container_width=True
    ):

        if image is None:
            st.warning("Please upload a chest X-ray first.")

        else:
            with st.spinner("DenseNet121 is analyzing..."):

                try:

                    predicted_class, confidence, probabilities = predict(image)

                    st.session_state.prediction = {
                        "model": "DenseNet121",
                        "class": predicted_class,
                        "confidence": confidence,
                        "probabilities": probabilities
                    }

                except Exception as e:
                    st.error(f"DenseNet prediction failed: {e}")

    st.divider()

    # MODEL 3
    st.markdown("### Model 3 — Stacking Ensemble")

    if st.button(
        "Analyze using Stacking Model",
        key="stacking_button",
        use_container_width=True
    ):

        if image is None:
            st.warning("Please upload a chest X-ray first.")

        else:
            with st.spinner("Stacking Ensemble is analyzing..."):

                try:

                    predicted_class, confidence, probabilities = predict_stacking(image)

                    st.session_state.prediction = {
                        "model": "Stacking Ensemble",
                        "class": predicted_class,
                        "confidence": confidence,
                        "probabilities": probabilities
                    }

                except Exception as e:
                    st.error(f"Stacking prediction failed: {e}")


# ================= FULL WIDTH PREDICTION DASHBOARD =================

st.divider()

st.header("Prediction Analysis")

if st.session_state.prediction is not None:

    result = st.session_state.prediction

    probabilities = result["probabilities"]

    # Determine highest probability
    final_class = max(probabilities, key=probabilities.get)
    final_confidence = probabilities[final_class]

    st.caption(f"Analysis performed using: {result['model']}")

    # FINAL PREDICTION
    st.markdown("### Final Prediction")

    st.markdown(
        f"""
        <div class="final-prediction">
            <div style="color:#94A3B8;font-size:14px;">
                Highest Probability Class
            </div>
            <div style="color:#38BDF8;font-size:32px;font-weight:800;">
                {final_class}
            </div>
            <div style="color:#F8FAFC;font-size:18px;">
                Confidence: {final_confidence * 100:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # CLASS PROBABILITIES
    st.markdown("### Class-wise Probability Distribution")

    # Five equal columns
    cols = st.columns(5)

    for col, (class_name, probability) in zip(
        cols, probabilities.items()
    ):

        with col:

            is_winner = class_name == final_class

            card_class = "probability-card winner" if is_winner else "probability-card"

            st.markdown(
                f"""
                <div class="{card_class}">
                    <div class="probability-name">
                        {class_name}
                    </div>
                    <div class="probability-value">
                        {probability * 100:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(float(probability))

            if is_winner:
                st.caption("🏆 Highest probability")

    st.caption(
        "The displayed probabilities are model outputs and "
        "should not be interpreted as clinically validated certainty."
    )

else:

    st.info(
        "Upload a chest X-ray and select any one of the three "
        "models to view its prediction and class-wise probabilities."
    )


# ================= GRAD-CAM VISUALIZATION =================

st.divider()

st.header("Grad-CAM Visualization")

st.write(
    "Visualize the regions of the chest X-ray "
    "that influenced the model's prediction."
)

if image is not None:

    gradcam_model = st.selectbox(
        "Select model for Grad-CAM",
        ["Custom CNN", "DenseNet121"],
        key="gradcam_model"
    )

    
if st.button(
    "Generate Grad-CAM",
    use_container_width=True
):

    with st.spinner("Generating 5 Grad-CAM visualizations..."):

        try:

            image_array = preprocess_image(image)

            if gradcam_model == "Custom CNN":

                model = custom_model
                layer_name = "conv2d_3"
                nested_model_name = None
                classes = load_cnn_classes()

            else:

                model = dense_model
                layer_name = "conv5_block16_2_conv"
                nested_model_name = "densenet121"
                classes = load_classes()

            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            gradcam_images = []

            # Generate Grad-CAM for every class
            for class_index in range(len(predictions)):

                heatmap = generate_gradcam(
                    model,
                    tf.convert_to_tensor(image_array),
                    class_index,
                    layer_name,
                    nested_model_name
                )

                gradcam_images.append({
                    "class_name": classes[class_index],
                    "probability": float(predictions[class_index]),
                    "heatmap": heatmap
                })

            st.session_state.gradcam_result = {
                "images": gradcam_images,
                "model": gradcam_model
            }

        except Exception as e:

            st.error(f"Grad-CAM failed: {e}")

    
if "gradcam_result" in st.session_state:

    result = st.session_state.gradcam_result

    st.subheader(f"Grad-CAM — {result['model']}")

    st.markdown("### Original X-ray")

    st.image(
        image,
        width=500
    )

    st.divider()

    st.markdown("### Class-wise Grad-CAM Visualizations")

    cols = st.columns(5, gap="small")

    for col, item in zip(cols, result["images"]):

        with col:

            st.image(
                item["heatmap"],
                use_container_width=True
            )

            st.markdown(
                f"**{item['class_name']}**"
            )

            st.caption(
                f"Probability: {item['probability'] * 100:.2f}%"
            )



# ================= MODEL PERFORMANCE =================

st.divider()

st.header("Model Performance")

with st.expander("Model 1 — Custom CNN Performance"):

    try:
        show_model_performance(
            "Custom CNN Training Performance",
            "assets/scratch_history.json"
        )

    except Exception as e:
        st.warning(f"CNN history unavailable: {e}")


with st.expander("Model 2 — DenseNet121 Performance"):

    try:
        show_model_performance(
            "DenseNet121 Training Performance",
            "assets/densenet_history.json"
        )

    except Exception as e:
        st.warning(f"DenseNet history unavailable: {e}")


# ================= FOOTER =================

st.divider()

st.markdown("""
<center style="color:#64748B; font-size:13px;">
ThoraxAI | AI-assisted Chest X-ray Analysis<br>
For educational and research purposes only.
Not a substitute for professional medical diagnosis.
</center>
""", unsafe_allow_html=True)
