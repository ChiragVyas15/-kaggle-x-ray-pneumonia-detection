import os
import io
import json
import numpy as np
import pandas as pd
from PIL import Image
import scipy.ndimage
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model, Model

# Set page config
st.set_page_config(
    page_title="PneumoniaAI - DenseNet & Grad-CAM Diagnostics",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetic medical theme
st.markdown("""
<style>
    /* Main Background & Fonts */
    .stApp {
        background-color: #0e1117;
        color: #e0e6ed;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header Card */
    .main-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }
    .main-header h1 {
        color: #38bdf8;
        font-weight: 700;
        margin: 0 0 8px 0;
        font-size: 2.2rem;
    }
    .main-header p {
        color: #94a3b8;
        margin: 0;
        font-size: 1.05rem;
    }
    
    /* Result Badges */
    .badge-normal {
        background-color: rgba(34, 197, 94, 0.15);
        border: 2px solid #22c55e;
        color: #4ade80;
        padding: 16px 24px;
        border-radius: 12px;
        font-size: 1.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 16px;
    }
    .badge-pneumonia {
        background-color: rgba(239, 68, 68, 0.15);
        border: 2px solid #ef4444;
        color: #f87171;
        padding: 16px 24px;
        border-radius: 12px;
        font-size: 1.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 16px;
    }
    
    /* Metric Cards */
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Section Subheaders */
    h3 {
        color: #f8fafc;
        border-bottom: 2px solid #334155;
        padding-bottom: 8px;
        margin-top: 24px;
    }
</style>
""", unsafe_allow_html=True)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "densenet_pneumonia_model.keras")

@st.cache_resource
def load_dense_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at: {MODEL_PATH}")
        return None
    try:
        # compile=False avoids custom metric deserialization errors in Keras 3 for inference
        model = load_model(MODEL_PATH, compile=False)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_dense_model()

# Multi-angle Projection Helper
def generate_multi_views(img_pil):
    frontal = img_pil.convert('RGB').resize((224, 224), Image.BILINEAR)
    
    img_arr = np.array(frontal)
    # Apply 12 degree angle perspective shear & width compression for simulated lateral view
    rotated = scipy.ndimage.rotate(img_arr, 12, reshape=False, mode='nearest')
    lateral_arr = scipy.ndimage.zoom(rotated, (1.0, 0.85, 1.0), order=1)
    
    pad_w = 224 - lateral_arr.shape[1]
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    lateral_padded = np.pad(lateral_arr, ((0, 0), (pad_left, pad_right), (0, 0)), mode='edge')
    lateral = Image.fromarray(np.uint8(lateral_padded)).resize((224, 224))
    
    return frontal, lateral

# Grad-CAM Heatmap Helper
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="conv5_block16_concat"):
    base_model = model.get_layer('densenet121')
    last_conv_layer = base_model.get_layer(last_conv_layer_name)
    grad_base = Model(inputs=base_model.input, outputs=[last_conv_layer.output, base_model.output])

    with tf.GradientTape() as tape:
        conv_outputs, base_features = grad_base(img_array)
        x = base_features
        for layer in model.layers[2:]:
            x = layer(x)
        preds = x
        loss = preds[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()

def overlay_gradcam(img_pil, heatmap, alpha=0.45, cmap_name='jet'):
    orig_w, orig_h = img_pil.size
    heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize((orig_w, orig_h), Image.BILINEAR)
    heatmap_arr = np.array(heatmap_img) / 255.0
    
    cmap = plt.get_cmap(cmap_name)
    colored_heatmap = cmap(heatmap_arr)[:, :, :3]
    
    img_arr = np.array(img_pil) / 255.0
    overlay = (1 - alpha) * img_arr + alpha * colored_heatmap
    return np.clip(overlay, 0, 1), colored_heatmap

# ----------------- SIDEBAR -----------------
st.sidebar.title("🫁 Control Panel")
st.sidebar.markdown("---")

st.sidebar.subheader("🎯 Grad-CAM Settings")
alpha_val = st.sidebar.slider("Heatmap Transparency (α)", min_value=0.1, max_value=0.9, value=0.45, step=0.05)
cmap_val = st.sidebar.selectbox("Heatmap Colormap", options=['jet', 'magma', 'plasma', 'viridis', 'inferno', 'hot'], index=0)

st.sidebar.markdown("---")
st.sidebar.subheader("ℹ️ System Architecture")
st.sidebar.info("""
- **Backbone**: Pre-trained DenseNet121
- **Target Resolution**: 224 x 224 x 3
- **Diagnostic Classes**: NORMAL vs PNEUMONIA
- **Explainability**: Grad-CAM Feature Map Activation
""")

st.sidebar.markdown("---")
st.sidebar.caption("Pneumonia Diagnostic System | Stage 3 Release")

# ----------------- MAIN UI -----------------

st.markdown("""
<div class="main-header">
    <h1>🫁 Chest X-Ray Pneumonia Diagnostic System</h1>
    <p>Powered by Transfer Learning (DenseNet121) & Grad-CAM Explainable AI (XAI)</p>
</div>
""", unsafe_allow_html=True)

# Tabs
tab1, tab2 = st.tabs(["🔍 Live Image Diagnosis", "📊 Model Performance & Dataset Info"])

with tab1:
    col_left, col_right = st.columns([1, 2])
    
    uploaded_file = None
    with col_left:
        st.subheader("1. Upload Chest X-Ray")
        uploaded_file = st.file_uploader("Choose a Chest X-Ray Image (.jpg, .png)", type=['jpg', 'jpeg', 'png'])
        
        st.markdown("**Or Test Sample Demo Images:**")
        demo_cols = st.columns(2)
        sample_normal_btn = demo_cols[0].button("📄 Sample Normal")
        sample_pneumonia_btn = demo_cols[1].button("⚠️ Sample Pneumonia")
        
        demo_img_path = None
        if sample_normal_btn:
            # Pick a sample normal image
            test_csv = os.path.join(PROJECT_ROOT, "test_cleaned.csv")
            if os.path.exists(test_csv):
                df_test = pd.read_csv(test_csv)
                n_sample = df_test[df_test['label'] == 'NORMAL'].iloc[0]['relative_path']
                demo_img_path = os.path.join(PROJECT_ROOT, n_sample)
        elif sample_pneumonia_btn:
            test_csv = os.path.join(PROJECT_ROOT, "test_cleaned.csv")
            if os.path.exists(test_csv):
                df_test = pd.read_csv(test_csv)
                p_sample = df_test[df_test['label'] == 'PNEUMONIA'].iloc[0]['relative_path']
                demo_img_path = os.path.join(PROJECT_ROOT, p_sample)
    
    input_pil = None
    if uploaded_file is not None:
        input_pil = Image.open(uploaded_file).convert('RGB')
    elif demo_img_path and os.path.exists(demo_img_path):
        input_pil = Image.open(demo_img_path).convert('RGB')

    with col_right:
        if input_pil is not None:
            st.subheader("2. AI Diagnosis & Analysis")
            
            # Prepare image tensor
            frontal_pil, lateral_pil = generate_multi_views(input_pil)
            img_tensor = np.expand_dims(np.array(frontal_pil) / 255.0, axis=0)
            
            if model is not None:
                prob = model.predict(img_tensor, verbose=0)[0][0]
                is_pneumonia = prob >= 0.5
                conf_pct = prob if is_pneumonia else (1.0 - prob)
                
                # Display Badge Result
                if is_pneumonia:
                    st.markdown(f'<div class="badge-pneumonia">⚠️ POSITIVE: PNEUMONIA DETECTED ({prob:.1%} Probability)</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="badge-normal">✅ NEGATIVE: NORMAL / HEALTHY LUNGS ({1.0 - prob:.1%} Probability)</div>', unsafe_allow_html=True)
                
                # Metric Cards
                m_col1, m_col2, m_col3 = st.columns(3)
                m_col1.markdown(f'<div class="metric-card"><div class="metric-value">{"PNEUMONIA" if is_pneumonia else "NORMAL"}</div><div class="metric-label">Predicted Class</div></div>', unsafe_allow_html=True)
                m_col2.markdown(f'<div class="metric-card"><div class="metric-value">{conf_pct:.1%}</div><div class="metric-label">Confidence Score</div></div>', unsafe_allow_html=True)
                m_col3.markdown(f'<div class="metric-card"><div class="metric-value">{"HIGH" if prob > 0.75 else ("MODERATE" if prob > 0.4 else "LOW")}</div><div class="metric-label">Infection Risk</div></div>', unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Multi-angle Views
                st.subheader("3. Multi-Angle Projection Views (Frontal vs. Lateral)")
                view_cols = st.columns(2)
                view_cols[0].image(frontal_pil, caption="Frontal Projection (AP/PA View)", use_container_width=True)
                view_cols[1].image(lateral_pil, caption="Simulated Lateral Projection View", use_container_width=True)
                
                st.markdown("---")
                
                # Grad-CAM Heatmap Section
                st.subheader("4. Grad-CAM Explainable AI (Region of Interest)")
                st.write("Grad-CAM highlights the exact anatomical regions and lung opacities influencing the model's diagnostic decision.")
                
                heatmap = make_gradcam_heatmap(img_tensor, model)
                overlay_arr, colored_hm = overlay_gradcam(frontal_pil, heatmap, alpha=alpha_val, cmap_name=cmap_val)
                
                gcam_cols = st.columns(3)
                gcam_cols[0].image(frontal_pil, caption="Input Chest X-Ray", use_container_width=True)
                gcam_cols[1].image(colored_hm, caption=f"Grad-CAM Heatmap ({cmap_val})", use_container_width=True)
                gcam_cols[2].image(overlay_arr, caption="Influential Focus ROI Overlay", use_container_width=True)

        else:
            st.info("👈 Upload a Chest X-Ray image or click a demo sample button on the left to view predictions, multi-angle views, and Grad-CAM heatmaps.")

with tab2:
    st.subheader("📊 Dataset & Model Statistics")
    
    summary_path = os.path.join(PROJECT_ROOT, "preprocessing_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary_info = json.load(f)
            
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)
        s_col1.metric("Total Scanned Images", summary_info.get('total_images', 5856))
        s_col2.metric("Training Set Size", summary_info.get('train_count', 5216))
        s_col3.metric("Validation Set Size", summary_info.get('val_count', 16))
        s_col4.metric("Test Set Size", summary_info.get('test_count', 624))
        
    st.markdown("---")
    st.subheader("📈 DenseNet121 Architecture Summary")
    st.markdown("""
    - **Convolutional Base**: DenseNet-121 pre-trained on ImageNet.
    - **Classification Head**: Global Average Pooling $\\rightarrow$ Batch Normalization $\\rightarrow$ Dropout (0.4) $\\rightarrow$ Dense (256, ReLU) $\\rightarrow$ Dropout (0.3) $\\rightarrow$ Output (1, Sigmoid).
    - **Multi-Angle Augmentation**: Rotations (15°), Shear (0.1), Zoom (0.1), Shift (10%), Horizontal Flip.
    - **Saved Checkpoint**: `densenet_pneumonia_model.keras`
    """)
