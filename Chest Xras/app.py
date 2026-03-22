"""
Chest X-Ray Pneumonia Classifier — Streamlit Web App
=====================================================
Interactive web demo: upload a chest X-ray image and get a
pneumonia prediction with Grad-CAM heatmap visualization.

Usage:
    streamlit run app.py
"""

import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Configuration ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'pneumonia_model.keras')
IMAGE_SIZE = 224
CLASS_LABELS = {0: 'NORMAL', 1: 'PNEUMONIA'}


# ── Model Loading (cached) ────────────────────────────────
@st.cache_resource
def load_model():
    """Load the trained model (cached to avoid reloading)."""
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


# ── Grad-CAM ──────────────────────────────────────────────
def generate_gradcam(model, img_array):
    """Generate a Grad-CAM heatmap for model interpretability."""
    base_model_layer = model.layers[0]

    # Find the last Conv2D layer
    last_conv_layer_name = None
    for layer in reversed(base_model_layer.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer_name = layer.name
            break

    if last_conv_layer_name is None:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE))

    grad_model = tf.keras.Model(
        inputs=base_model_layer.input,
        outputs=[
            base_model_layer.get_layer(last_conv_layer_name).output,
            base_model_layer.output,
        ]
    )

    classifier_input = tf.keras.Input(shape=base_model_layer.output.shape[1:])
    x = classifier_input
    for layer in model.layers[1:]:
        x = layer(x)
    classifier_model = tf.keras.Model(inputs=classifier_input, outputs=x)

    with tf.GradientTape() as tape:
        conv_outputs, base_output = grad_model(img_array)
        pooled = tf.keras.layers.GlobalAveragePooling2D()(base_output)
        predictions = classifier_model(
            pooled[tf.newaxis, ...] if len(pooled.shape) == 1 else pooled
        )
        loss = predictions[0][0]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE))

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis], (IMAGE_SIZE, IMAGE_SIZE)
    ).numpy().squeeze()

    return heatmap


def create_gradcam_overlay(img_array, heatmap):
    """Create a figure with original image and Grad-CAM overlay side by side."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    # Original
    ax1.imshow(img_array)
    ax1.set_title('Original X-Ray', fontsize=13, fontweight='bold')
    ax1.axis('off')

    # Heatmap
    ax2.imshow(heatmap, cmap='jet')
    ax2.set_title('Grad-CAM Heatmap', fontsize=13, fontweight='bold')
    ax2.axis('off')

    # Overlay
    ax3.imshow(img_array)
    ax3.imshow(heatmap, cmap='jet', alpha=0.4)
    ax3.set_title('Overlay', fontsize=13, fontweight='bold')
    ax3.axis('off')

    plt.tight_layout()
    return fig


# ── Streamlit UI ──────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Chest X-Ray Pneumonia Classifier",
        page_icon="🫁",
        layout="wide",
    )

    # Custom CSS
    st.markdown("""
    <style>
        .main-header {
            text-align: center;
            padding: 1rem 0;
        }
        .result-box {
            padding: 1.5rem;
            border-radius: 12px;
            text-align: center;
            margin: 1rem 0;
        }
        .normal-box {
            background: linear-gradient(135deg, #d4edda, #c3e6cb);
            border: 2px solid #28a745;
        }
        .pneumonia-box {
            background: linear-gradient(135deg, #f8d7da, #f5c6cb);
            border: 2px solid #dc3545;
        }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown("<div class='main-header'>", unsafe_allow_html=True)
    st.title("🫁 Chest X-Ray Pneumonia Classifier")
    st.markdown(
        "*Powered by MobileNetV2 Transfer Learning with Grad-CAM Visualization*"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Load model
    model = load_model()
    if model is None:
        st.error(
            "⚠️ **No trained model found!**\n\n"
            "Please train the model first by running:\n"
            "```\npython pneumonia_classifier.py\n```"
        )
        return

    st.success("✅ Model loaded successfully!")

    # Sidebar info
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This app uses a **MobileNetV2** deep learning model
        to classify chest X-ray images as either:
        - 🟢 **NORMAL** — no pneumonia detected
        - 🔴 **PNEUMONIA** — pneumonia detected

        **How it works:**
        1. Upload a chest X-ray image
        2. The model analyzes the image
        3. Get prediction with confidence score
        4. View Grad-CAM heatmap showing which
           regions influenced the prediction

        ---
        **Model Details:**
        - Architecture: MobileNetV2 + Custom Head
        - Input Size: 224×224 pixels
        - Training: Two-phase (extraction + fine-tuning)
        - Dataset: Kaggle Chest X-Ray Images
        """)

        st.header("⚠️ Disclaimer")
        st.warning(
            "This is a **demonstration model** for educational purposes. "
            "It should NOT be used for actual medical diagnosis. "
            "Always consult a qualified healthcare professional."
        )

    # File uploader
    st.markdown("---")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📤 Upload Chest X-Ray")
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a chest X-ray image (JPEG or PNG format)"
        )

    if uploaded_file is not None:
        # Load and preprocess image
        image = Image.open(uploaded_file).convert('RGB')
        img_resized = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        img_array = np.array(img_resized) / 255.0

        with col1:
            st.image(image, caption='Uploaded X-Ray', use_container_width=True)

        with col2:
            st.subheader("🔍 Analysis Results")

            with st.spinner("Analyzing image..."):
                # Predict
                pred_prob = model.predict(
                    img_array[np.newaxis, ...], verbose=0
                )[0][0]

                is_pneumonia = pred_prob > 0.5
                confidence = pred_prob if is_pneumonia else 1 - pred_prob
                label = 'PNEUMONIA' if is_pneumonia else 'NORMAL'

                # Display result
                if is_pneumonia:
                    st.markdown(
                        f"<div class='result-box pneumonia-box'>"
                        f"<h2>🔴 {label}</h2>"
                        f"<h3>Confidence: {confidence:.1%}</h3>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"<div class='result-box normal-box'>"
                        f"<h2>🟢 {label}</h2>"
                        f"<h3>Confidence: {confidence:.1%}</h3>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                # Confidence bar
                st.markdown("**Prediction Probability:**")
                prob_col1, prob_col2 = st.columns(2)
                with prob_col1:
                    st.metric("NORMAL", f"{(1 - pred_prob):.1%}")
                with prob_col2:
                    st.metric("PNEUMONIA", f"{pred_prob:.1%}")

        # Grad-CAM visualization
        st.markdown("---")
        st.subheader("🔬 Grad-CAM Visualization")
        st.markdown(
            "*Highlighting the regions of the X-ray that influenced "
            "the model's prediction*"
        )

        with st.spinner("Generating Grad-CAM heatmap..."):
            try:
                heatmap = generate_gradcam(model, img_array[np.newaxis, ...])
                fig = create_gradcam_overlay(img_array, heatmap)
                st.pyplot(fig)
                plt.close(fig)
            except Exception as e:
                st.warning(f"Could not generate Grad-CAM visualization: {e}")

    else:
        with col2:
            st.info("👈 Upload a chest X-ray image to get started!")


if __name__ == '__main__':
    main()
