import base64
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="NeuroScan AI | Brain Tumor Classification",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_base64_image(image_path: str):
  path = Path(image_path)
  if path.exists():
    return base64.b64encode(path.read_bytes()).decode("utf-8")
  return None


bg_b64 = get_base64_image("clinic.webp")
bg_layer = (
    f'url("data:image/webp;base64,{bg_b64}")'
    if bg_b64
    else "linear-gradient(135deg, #07111a 0%, #0f293a 100%)"
)

st.markdown(
    f"""
    <style>
        @keyframes clinicDrift {{
            0% {{
                transform: scale(1.03) translate3d(0px, 0px, 0px);
            }}
            50% {{
                transform: scale(1.07) translate3d(-1.2%, -0.8%, 0px);
            }}
            100% {{
                transform: scale(1.03) translate3d(0px, 0px, 0px);
            }}
        }}

        [data-testid="stAppViewContainer"] {{
            position: relative;
            background-color: #07111a;
            overflow-x: hidden;
        }}

        [data-testid="stAppViewContainer"]::before {{
            content: "";
            position: fixed;
            inset: -20px;
            background-image: {bg_layer};
            background-size: cover;
            background-position: center;
            filter: blur(1.2px) brightness(0.46) saturate(0.95);
            animation: clinicDrift 18s ease-in-out infinite;
            pointer-events: none;
            z-index: 0;
        }}

        [data-testid="stAppViewContainer"]::after {{
            content: "";
            position: fixed;
            inset: 0;
            background: linear-gradient(
                180deg,
                rgba(7, 17, 26, 0.50) 0%,
                rgba(7, 17, 26, 0.68) 55%,
                rgba(7, 17, 26, 0.82) 100%
            );
            pointer-events: none;
            z-index: 0;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        .block-container {{
            position: relative;
            z-index: 1;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }}

        h1 {{
            font-size: 2.15rem !important;
            line-height: 1.2 !important;
        }}

        [data-testid="stMetric"] {{
            background: rgba(10, 22, 34, 0.80);
            border: 1px solid rgba(94, 234, 212, 0.22);
            padding: 0.8rem 1rem;
            border-radius: 12px;
        }}

        [data-testid="stMetricValue"] {{
            font-size: 1.15rem !important;
            font-weight: 700;
            color: #f0fdfa;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 Brain Tumor Classification System")
st.caption(
    "Clinical MRI analysis powered by MobileNetV2 transfer learning across"
    " Glioma, Meningioma, Pituitary, and No Tumor scans"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Architecture", "MobileNetV2")
m2.metric("Target Classes", "4 Categories")
m3.metric("Input Size", "150 × 150 px")
m4.metric("Inference Mode", "Real-Time")

st.divider()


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

left, right = st.columns([1, 1.15], gap="large")

with left:
  st.subheader("MRI Scan Input")
  uploaded_file = st.file_uploader(
      "Select a brain MRI image",
      type=["jpg", "jpeg", "png"],
      label_visibility="collapsed",
  )

  if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI Scan", use_container_width=True)
    analyze = st.button(
        "Run Classification", type="primary", use_container_width=True
    )
  else:
    st.info(
        "Upload a JPG, JPEG, or PNG brain MRI scan to preview the image and"
        " run prediction."
    )
    analyze = False

with right:
  st.subheader("Prediction & Probabilities")

  if uploaded_file is not None and analyze:
    with st.spinner("Analyzing MRI scan..."):
      img_resized = image.resize((150, 150))
      img_array = np.array(img_resized, dtype=np.float32) / 255.0
      img_array = np.expand_dims(img_array, axis=0)

      preds = model.predict(img_array, verbose=0)[0]
      top_idx = int(np.argmax(preds))
      predicted_class = class_names[top_idx]
      confidence = float(preds[top_idx]) * 100

    st.success(
        f"**Predicted Class:** {predicted_class}  ·  **Confidence:**"
        f" {confidence:.2f}%"
    )

    chart_df = pd.DataFrame({
        "Class": class_names,
        "Probability (%)": [round(float(p) * 100, 2) for p in preds],
    }).set_index("Class")
    st.bar_chart(chart_df, height=250)

    with st.expander("View Class-by-Class Breakdown"):
      for label, prob in sorted(
          zip(class_names, preds), key=lambda item: item[1], reverse=True
      ):
        st.write(f"**{label}:** {float(prob) * 100:.2f}%")
  else:
    st.info(
        "Once you upload an MRI scan and click **Run Classification**, the"
        " predicted tumor category, confidence score, and probability chart"
        " will appear here."
    )

st.divider()
st.caption(
    "Research and educational demonstration only · Built with TensorFlow, Keras,"
    " and Streamlit"
)
