import numpy as np
from PIL import Image
import streamlit as st
from tensorflow.keras.models import load_model

# Page Setup
st.set_page_config(
    page_title="NeuroScan AI | Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Professional Styling
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f766e 100%);
            padding: 2rem 2.2rem;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 1.5rem;
        }
        .main-header h1 {
            color: #ffffff;
            font-size: 2.1rem;
            margin-bottom: 0.4rem;
        }
        .main-header p {
            color: #cbd5e1;
            font-size: 1.02rem;
            margin-bottom: 1rem;
            max-width: 780px;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .badge {
            background: rgba(255, 255, 255, 0.1);
            color: #e2e8f0;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.82rem;
            border: 1px solid rgba(255, 255, 255, 0.14);
        }
        .info-card {
            background: rgba(30, 41, 59, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 1.2rem 1.3rem;
            margin-bottom: 1rem;
        }
        .result-card {
            background: linear-gradient(145deg, rgba(15, 118, 110, 0.22), rgba(15, 23, 42, 0.9));
            border: 1px solid rgba(45, 212, 191, 0.35);
            border-radius: 14px;
            padding: 1.3rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar Details
with st.sidebar:
  st.markdown("### 🧠 Model Architecture")
  st.write("**Backbone:** MobileNetV2 (Transfer Learning)")
  st.write("**Input Resolution:** 150 × 150 RGB")
  st.write("**Target Classes:** 4 Categories")
  st.divider()
  st.markdown("### 🩺 Detectable Categories")
  st.markdown(
      """
        - **Glioma Tumor**
        - **Meningioma Tumor**
        - **Pituitary Tumor**
        - **No Tumor**
        """
  )
  st.divider()
  st.caption(
      "⚠️ Educational & research demo only. Not a substitute for clinical"
      " diagnosis."
  )

# Hero Banner
st.markdown(
    """
    <div class="main-header">
        <h1>🧠 Brain Tumor Detection & Classification</h1>
        <p>
            Deep Learning web application powered by <strong>MobileNetV2 Transfer Learning</strong>
            to analyze brain MRI scans and classify four distinct neurological conditions.
        </p>
        <div class="badge-row">
            <span class="badge">MobileNetV2 Backbone</span>
            <span class="badge">4-Class MRI Classifier</span>
            <span class="badge">Real-Time Inference</span>
            <span class="badge">TensorFlow & Streamlit</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_tumor_model():
  return load_model("brain_tumor_model.keras", compile=False)


model = load_tumor_model()
class_names = [
    "Glioma Tumor",
    "Meningioma Tumor",
    "No Tumor",
    "Pituitary Tumor",
]

# Main Two-Column Layout
left_col, right_col = st.columns([1.05, 1], gap="large")

with left_col:
  st.markdown('<div class="info-card">', unsafe_allow_html=True)
  st.subheader("1. Upload Brain MRI Scan")
  uploaded_file = st.file_uploader(
      "Choose an MRI scan image (JPG, JPEG, PNG)",
      type=["jpg", "jpeg", "png"],
      label_visibility="collapsed",
  )

  if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(
        image, caption="Uploaded MRI Scan", use_container_width=True
    )
    analyze_clicked = st.button(
        "🔍 Run AI Scan Analysis",
        type="primary",
        use_container_width=True,
    )
  else:
    st.info(
        "Upload a brain MRI scan on the left to preview the image and run"
        " classification."
    )
    analyze_clicked = False
  st.markdown("</div>", unsafe_allow_html=True)

with right_col:
  st.markdown('<div class="info-card">', unsafe_allow_html=True)
  st.subheader("2. Diagnostic Prediction")

  if uploaded_file is not None and analyze_clicked:
    with st.spinner("Analyzing MRI features with MobileNetV2..."):
      img_resized = image.resize((150, 150))
      img_array = np.array(img_resized, dtype=np.float32) / 255.0
      img_array = np.expand_dims(img_array, axis=0)

      preds = model.predict(img_array, verbose=0)[0]
      top_idx = int(np.argmax(preds))
      predicted_class = class_names[top_idx]
      confidence = float(preds[top_idx]) * 100

    st.markdown(
        f"""
            <div class="result-card">
                <div style="font-size: 0.85rem; color: #5eead4; text-transform: uppercase; letter-spacing: 0.06em;">
                    Primary Classification
                </div>
                <div style="font-size: 1.65rem; font-weight: 700; color: #ffffff; margin: 0.2rem 0;">
                    {predicted_class}
                </div>
                <div style="font-size: 0.98rem; color: #e2e8f0;">
                    Confidence Score: <strong>{confidence:.2f}%</strong>
                </div>
            </div>
            """,
        unsafe_allow_html=True,
    )

    st.markdown("**Class Probability Breakdown**")
    for label, prob in sorted(
        zip(class_names, preds), key=lambda x: x[1], reverse=True
    ):
      pct = float(prob) * 100
      st.write(f"**{label}** — `{pct:.2f}%`")
      st.progress(min(max(float(prob), 0.0), 1.0))
  else:
    st.markdown(
        """
            Results will appear here after you upload an MRI scan and click
            **Run AI Scan Analysis**.

            You will see:
            - Predicted tumor category or **No Tumor**
            - Model confidence percentage
            - Probability breakdown across all 4 classes
            """
    )

  st.markdown("</div>", unsafe_allow_html=True)
