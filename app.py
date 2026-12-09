import numpy as np
from PIL import Image
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Brain Tumor Detection AI",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 Brain Tumor Detection Using Deep Learning")
st.markdown(
    """
    **MobileNetV2 Transfer Learning** par mabni AI web app jo brain MRI scans ko
    **4 categories** mein classify karti hai:
    *Glioma Tumor*, *Meningioma Tumor*, *Pituitary Tumor*, aur *No Tumor*.
    """
)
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

uploaded_file = st.file_uploader(
    "Brain MRI scan image upload karein (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
  image = Image.open(uploaded_file).convert("RGB")
  st.image(image, caption="Uploaded MRI Scan", use_container_width=True)

  img_resized = image.resize((150, 150))
  img_array = np.array(img_resized, dtype=np.float32) / 255.0
  img_array = np.expand_dims(img_array, axis=0)

  if st.button("Detect Tumor", type="primary"):
    with st.spinner("MRI scan analyze ho raha hai..."):
      preds = model.predict(img_array, verbose=0)[0]
      top_idx = int(np.argmax(preds))
      predicted_class = class_names[top_idx]
      confidence = float(preds[top_idx]) * 100

    st.success(f"**Predicted Result:** {predicted_class}")
    st.info(f"**Confidence:** {confidence:.2f}%")

    st.subheader("Class Probabilities")
    for label, prob in zip(class_names, preds):
      st.write(f"**{label}:** {float(prob) * 100:.2f}%")
      st.progress(min(max(float(prob), 0.0), 1.0))

st.divider()
st.caption(
    "Note: Yeh project sirf educational/research demonstration ke liye hai aur"
    " medical diagnosis ka badal nahi hai."
)
