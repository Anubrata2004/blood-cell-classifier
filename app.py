import streamlit as st
import tensorflow as tf
import numpy as np
import json
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Blood Cell Classifier",
    page_icon="🩸",
    layout="wide"
)

# ── Load model + class names ─────────────────────────────
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('blood_cell_classifier.keras')
    with open('class_names.json') as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_model()

# ── Image Quality Checker + Auto Corrector ───────────────
def analyse_and_correct(img_array):
    report = []
    corrected = img_array.copy().astype(np.float32)

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    mean_brightness = gray.mean()
    std_contrast    = gray.std()

    report.append(f"📊 Mean brightness: {mean_brightness:.1f}/255")
    report.append(f"📊 Contrast (std): {std_contrast:.1f}")

    correction_applied = False

    if mean_brightness < 60:
        report.append("⚠️ Image too dark — auto brightening...")
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4,4))
        lab[:,:,0] = clahe.apply(lab[:,:,0])
        corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)
        report.append("✅ Brightness corrected")
        correction_applied = True

    elif mean_brightness > 200:
        report.append("⚠️ Image too bright/overexposed — auto correcting...")
        gamma = 0.4
        corrected = np.power(img_array / 255.0, gamma) * 255.0
        report.append("✅ Overexposure corrected")
        correction_applied = True

    if std_contrast < 20:
        report.append("⚠️ Low contrast detected — enhancing...")
        corrected_uint8 = np.clip(corrected, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(corrected_uint8, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
        lab[:,:,0] = clahe.apply(lab[:,:,0])
        corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)
        report.append("✅ Contrast enhanced")
        correction_applied = True

    blurred = cv2.GaussianBlur(gray, (3,3), 0)
    noise_level = np.std(gray.astype(np.float32) - blurred.astype(np.float32))
    report.append(f"📊 Noise level: {noise_level:.1f}")

    if noise_level > 15:
        report.append("⚠️ High noise detected — applying smoothing...")
        corrected_uint8 = np.clip(corrected, 0, 255).astype(np.uint8)
        corrected = cv2.bilateralFilter(
            corrected_uint8, d=5,
            sigmaColor=30, sigmaSpace=30
        ).astype(np.float32)
        report.append("✅ Noise reduced")
        correction_applied = True

    if not correction_applied:
        report.append("✅ Image quality is good — no correction needed")

    corrected = np.clip(corrected, 0, 255).astype(np.uint8)
    return corrected, report, correction_applied

# ── Predictions (clean, isolated) ────────────────────────
def get_predictions(img_array, model):
    img_tensor = tf.cast(img_array, tf.float32)
    predictions = model(img_tensor, training=False)
    return predictions.numpy()

# ── Grad-CAM (heatmap only, predictions come from above) ─
def make_gradcam(img_array, model):
    # Find last conv layer
    last_conv_layer = None
    last_conv_idx = None
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            last_conv_idx = i

    if last_conv_layer is None:
        return np.zeros((7, 7))

    # Forward pass up to (but not including) last conv layer
    x = tf.cast(img_array, tf.float32)
    for i in range(last_conv_idx):
        x = model.layers[i](x, training=False)

    # Store conv output as Variable so tape can watch it
    conv_var = tf.Variable(
        model.layers[last_conv_idx](x, training=False),
        trainable=True
    )

    # Gradient tape from conv layer onward
    with tf.GradientTape() as tape:
        x2 = conv_var
        for i in range(last_conv_idx + 1, len(model.layers)):
            x2 = model.layers[i](x2, training=False)
        # Use clean predictions for pred_index
        pred_index = np.argmax(get_predictions(img_array, model)[0])
        score = x2[:, pred_index]

    grads = tape.gradient(score, conv_var)

    if grads is None:
        return np.zeros((7, 7))

    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    weighted = conv_var[0] * pooled
    heatmap = tf.reduce_mean(weighted, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_gradcam(img, heatmap):
    heatmap_resized = cv2.resize(heatmap, (28, 28))
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    img_uint8 = np.uint8(255 * img)
    overlay = cv2.addWeighted(img_uint8, 0.6, heatmap_colored, 0.4, 0)
    return overlay

# ── UI ───────────────────────────────────────────────────
st.title("🩸 Blood Cell Type Classifier")
st.markdown("""
**CNN-powered medical imaging tool** — classifies 8 blood cell types instantly.
> India has only ~15,000 pathologists for 1.4 billion people.
> This tool enables rural diagnostics at near-zero cost.
""")
st.divider()

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **Model:** Custom CNN + Data Augmentation  
    **Accuracy:** 95.09% on BloodMNIST test set

    **Classes:**
    - Basophil
    - Eosinophil
    - Erythroblast
    - Immature Granulocyte
    - Lymphocyte
    - Monocyte
    - Neutrophil
    - Platelet

    **Dataset:** BloodMNIST (MedMNIST v2)  
    Nature Scientific Data, 2023

    **Smart Preprocessing:**
    - Auto brightness correction
    - Auto contrast enhancement
    - Auto noise reduction
    """)
    st.divider()
    st.markdown("Built by **Your Name**")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Microscope Image")
    uploaded_file = st.file_uploader(
        "Upload a blood cell image",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a microscope image of a blood cell"
    )

    st.markdown("**Or try a demo sample:**")
    demo_class = st.selectbox("Select cell type", class_names)
    if st.button("Load Demo Sample"):
        from medmnist import BloodMNIST
        test_data = BloodMNIST(split='test', download=True, size=28)
        target = class_names.index(demo_class)
        for img, label in test_data:
            if int(np.array(label).flatten()[0]) == target:
                st.session_state['demo_img'] = np.array(img)
                break
        st.success(f"Loaded demo: {demo_class}")

with col2:
    st.subheader("🔬 Classification Result")

    img_to_classify = None

    if uploaded_file:
        pil_img = Image.open(uploaded_file).convert('RGB').resize((28, 28))
        img_to_classify = np.array(pil_img)
    elif 'demo_img' in st.session_state:
        img_to_classify = st.session_state['demo_img']

    if img_to_classify is not None:

        corrected_img, report, was_corrected = analyse_and_correct(img_to_classify)

        if was_corrected:
            st.warning("🔧 Image quality issue detected — auto corrected before prediction")
            c1, c2 = st.columns(2)
            with c1:
                st.image(img_to_classify, caption="Original", width=120)
            with c2:
                st.image(corrected_img, caption="Auto Corrected ✅", width=120)
        else:
            st.image(img_to_classify, caption="Image (good quality)", width=150)

        with st.expander("📋 Image Quality Report"):
            for line in report:
                st.write(line)

        # Normalize
        img_norm = corrected_img.astype(np.float32) / 255.0
        img_array = np.expand_dims(img_norm, axis=0)

        with st.spinner("Analysing..."):
            raw_norm = img_to_classify.astype(np.float32) / 255.0
            raw_array = np.expand_dims(raw_norm, axis=0)
            raw_predictions = get_predictions(raw_array, model)
            st.write("RAW pred:", class_names[np.argmax(raw_predictions[0])], f"{raw_predictions[0][np.argmax(raw_predictions[0])]*100:.1f}%")
            predictions = get_predictions(img_array, model)
            st.write("CORRECTED pred:", class_names[np.argmax(predictions[0])], f"{predictions[0][np.argmax(predictions[0])]*100:.1f}%")
            heatmap = make_gradcam(img_array, model)
           
        pred_class = np.argmax(predictions[0])
        confidence  = predictions[0][pred_class] * 100

        st.success(f"**{class_names[pred_class]}**")
        st.metric("Confidence", f"{confidence:.1f}%")

        if confidence < 60:
            st.warning("⚠️ Low confidence — image may be unclear or atypical")
        elif confidence < 80:
            st.info("ℹ️ Moderate confidence — recommend expert verification")
        else:
            st.success("✅ High confidence prediction")

        st.markdown("**Confidence per class:**")
        fig, ax = plt.subplots(figsize=(6, 3))
        colors = ['#e74c3c' if i == pred_class else '#3498db'
                  for i in range(8)]
        ax.barh(class_names, predictions[0] * 100, color=colors)
        ax.set_xlabel('Confidence (%)')
        ax.set_xlim(0, 100)
        ax.axvline(x=50, color='gray', linestyle='--', alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ── Grad-CAM display ─────────────────────────────────────
st.divider()
if img_to_classify is not None:
    st.subheader("🔥 Grad-CAM — What the Model Focused On")
    st.markdown("Red/warm = regions that most influenced the prediction")

    overlay = overlay_gradcam(img_norm, heatmap)
    gc1, gc2, gc3 = st.columns(3)
    with gc1:
        st.image(corrected_img, caption="Corrected Input", width=150)
    with gc2:
        fig2, ax2 = plt.subplots()
        ax2.imshow(heatmap, cmap='jet')
        ax2.axis('off')
        ax2.set_title('Heatmap')
        st.pyplot(fig2)
        plt.close()
    with gc3:
        st.image(overlay, caption="Overlay", width=150)

    st.info("""
    💡 The model focuses on morphological features like nucleus shape,
    cell size, and granularity — the same features a pathologist uses.
    """)

    st.divider()
    with st.expander("⚠️ Model Limitations & Disclaimer"):
        st.markdown("""
        - Best results with properly stained Giemsa microscope images
        - Auto-correction handles brightness/contrast/noise issues
        - Not a substitute for professional pathologist diagnosis
        - Designed for screening assistance in resource-limited settings
        - If confidence < 80%, always verify with an expert
        """)