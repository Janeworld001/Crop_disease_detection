import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Crop Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');

html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #e8f5e9 0%, #ffffff 100%);
}

/* Title */
.title {
    text-align: center;
    color: #1b5e20;
    font-size: 42px;
    font-weight: 600;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #4e7d59;
    font-size: 17px;
    margin-bottom: 25px;
}

/* Upload section */
.upload-box {
    background: #ffffff;
    padding: 20px;
    border-radius: 14px;
    border: 2px dashed #81c784;
    text-align: center;
    color: #2e7d32;
    margin-bottom: 20px;
}

/* Card */
.card {
    background: #ffffff;
    padding: 18px;
    border-radius: 14px;
    box-shadow: 0px 4px 14px rgba(0,0,0,0.06);
    border: 1px solid #e0f2e9;
}

/* Section header */
.section {
    color: #1b5e20;
    font-weight: 600;
    margin-bottom: 10px;
}

/* Button */
.stButton > button {
    background-color: #2e7d32;
    color: white;
    border-radius: 10px;
    padding: 10px;
    font-size: 15px;
    border: none;
}

.stButton > button:hover {
    background-color: #1b5e20;
}

/* Progress bar */
div[data-testid="stProgress"] > div > div {
    background-color: #66bb6a;
}

</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.markdown('<div class="title">Crop Disease Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analyze crop images and detect diseases using AI</div>', unsafe_allow_html=True)

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    return YOLO("Crop_disease_model.pt")

model = load_model()

# ---------- UPLOAD UI ----------
st.markdown("""
<div class="upload-box">
Upload a crop image (JPG, PNG)
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"])

# ---------- MAIN ----------
if uploaded_file:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])

    # ---------- IMAGE ----------
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section">Input Image</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------- RESULTS ----------
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section">Analysis</div>', unsafe_allow_html=True)

        if st.button("Run Analysis", use_container_width=True):

            with st.spinner("Processing..."):
                results = model.predict(image)

                probs = results[0].probs
                names = results[0].names

                class_id = probs.top1
                confidence = probs.top1conf.item()
                label = names[class_id]

                # ---------- RESULT ----------
                st.markdown(f"""
                <div style="
                    background:#e8f5e9;
                    padding:12px;
                    border-radius:10px;
                    color:#1b5e20;
                    font-weight:600;
                    margin-bottom:10px;
                ">
                Result: {label}
                </div>
                """, unsafe_allow_html=True)

                # ---------- CONFIDENCE ----------
                st.markdown('<div class="section">Confidence</div>', unsafe_allow_html=True)
                st.progress(float(confidence))

                st.markdown(f"""
                <div style="color:#4e7d59; font-size:14px;">
                {confidence:.2%}
                </div>
                """, unsafe_allow_html=True)

                # ---------- TOP 3 ----------
                st.markdown('<div class="section">Top Predictions</div>', unsafe_allow_html=True)

                top_ids = np.argsort(probs.data.cpu().numpy())[::-1][:3]

                for i in top_ids:
                    st.markdown(f"""
                    <div style="
                        background:#f1f8f4;
                        padding:8px;
                        border-radius:8px;
                        margin-bottom:5px;
                        color:#2e7d32;
                    ">
                    {names[i]} — {probs.data[i]:.2%}
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

# ---------- EMPTY STATE ----------
else:
    st.markdown("""
    <div style="
        background:#e8f5e9;
        padding:25px;
        border-radius:14px;
        text-align:center;
        color:#2e7d32;
        font-size:17px;
        border:1px dashed #81c784;
    ">
    Upload a crop image to begin analysis
    </div>
    """, unsafe_allow_html=True)