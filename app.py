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

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
            max-width: 1100px;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.5rem;
            font-weight: 700;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 Brain Tumor Classification System")
st.caption(
    "Automated MRI analysis using MobileNetV2 transfer learning across Glioma,"
    " Meningioma, Pituitary, and No Tumor scans"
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
    analyze = st.button("Run Classification", type="primary", use_container_width=True)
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

    st.success(f"**Predicted Class:** {predicted_class}  ·  **Confidence:** {confidence:.2f}%")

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
