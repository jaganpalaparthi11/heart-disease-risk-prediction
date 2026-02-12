import streamlit as st
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="AI Heart Risk Predictor",
    page_icon="❤️",
    layout="centered"
)

# Custom CSS for advanced UI
st.markdown("""
<style>
body {
    background-color: #0f172a;
}
.main {
    background-color: #0f172a;
}
.stButton>button {
    width: 100%;
    background-color: #ef4444;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
}
.stButton>button:hover {
    background-color: #dc2626;
}
.card {
    background-color: #1e293b;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.3);
}
.title-text {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    color: white;
}
.subtitle-text {
    text-align: center;
    color: #cbd5e1;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("heart_disease_rf_model.pkl")
scaler = joblib.load("scaler.pkl")

# Header
st.markdown('<p class="title-text">❤️ AI Heart Disease Risk Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Advanced ML Model • Random Forest • AUC 0.95</p>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# Card layout
st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 80, 50)
    sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
    cp = st.slider("Chest Pain Type (0-3)", 0, 3, 1)
    trestbps = st.slider("Resting BP", 80, 200, 120)
    chol = st.slider("Cholesterol", 100, 400, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 (1/0)", [0, 1])

with col2:
    restecg = st.slider("Resting ECG (0-2)", 0, 2, 1)
    thalach = st.slider("Max Heart Rate", 70, 210, 150)
    exang = st.selectbox("Exercise Induced Angina (1/0)", [0, 1])
    oldpeak = st.slider("ST Depression", 0.0, 6.0, 1.0)
    slope = st.slider("Slope (0-2)", 0, 2, 1)
    ca = st.slider("Major Vessels (0-3)", 0, 3, 0)
    thal = st.slider("Thal (1-3)", 1, 3, 2)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍 Predict Heart Risk"):

    input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                            restecg, thalach, exang, oldpeak,
                            slope, ca, thal]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("<br>", unsafe_allow_html=True)

    if prediction[0] == 1:
        st.error(f"⚠ HIGH RISK DETECTED\n\nProbability: {probability*100:.2f}%")
        st.progress(int(probability * 100))
    else:
        st.success(f"✅ LOW RISK\n\nConfidence: {(1-probability)*100:.2f}%")
        st.progress(int((1-probability) * 100))

st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("Developed by **Jay** | AI Healthcare ML System | Streamlit Deployment")
