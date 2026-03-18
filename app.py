import streamlit as st
import numpy as np
import pickle

# Page config
st.set_page_config(page_title="Titanic AI App", page_icon="🚢", layout="centered")

# Custom CSS 🔥
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

/* Title */
.title {
    text-align: center;
    font-size: 42px;
    color: #00f5d4;
    font-weight: bold;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #e2e8f0;
    margin-bottom: 20px;
}

/* Card */
.card {
    background: rgba(255, 255, 255, 0.08);
    padding: 25px;
    border-radius: 15px;
}

/* Labels */
label {
    color: #ffffff !important;
    font-weight: 500;
}

/* Slider text */
.css-1cpxqw2, .css-1v0mbdj {
    color: white !important;
}

/* Button */
.stButton>button {
    background-color: #00f5d4;
    color: black;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}

/* Result box */
.stAlert {
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)
  
# Load model
model = pickle.load(open("titanic_model.pkl", "rb"))

# Title
st.markdown('<div class="title">🚢 Titanic AI Predictor</div>', unsafe_allow_html=True)
st.markdown("""
<h3 style='text-align:center; color:#cbd5e1;'>
Enter passenger details below 👇
</h3>
""", unsafe_allow_html=True)

st.write("---")
st.markdown('<div class="card">', unsafe_allow_html=True)
# Inputs in columns
col1, col2 = st.columns(2)

with col1:
    age = st.slider("🎂 Age", 1, 80, 25)
    pclass = st.selectbox("🎟 Passenger Class", [1, 2, 3])
    sibsp = st.slider("👨‍👩‍👧 Siblings/Spouses", 0, 5, 0)

with col2:
    sex = st.selectbox("⚧ Sex", ["male", "female"])
    sex = 1 if sex == "male" else 0
    parch = st.slider("👶 Parents/Children", 0, 5, 0)
    fare = st.slider("💰 Fare", 0, 500, 50)
st.markdown('</div>', unsafe_allow_html=True)
# Feature engineering
family_size = sibsp + parch + 1

st.write("---")

# Prediction
if st.button("🚀 Predict Now"):
    
    input_data = np.array([[pclass, sex, age, sibsp, parch, fare, family_size]])
    
    prediction = model.predict(input_data)
    proba = model.predict_proba(input_data)

    confidence = proba[0][prediction[0]]

    if prediction[0] == 1:
        st.success("🎉 Passenger Survived!")
        st.write(f"Confidence: {confidence:.2f}")
        st.balloons()
    else:
        st.error("💀 Passenger Did Not Survive")
        st.write(f"Confidence: {confidence:.2f}")

st.write("---")
st.markdown("Made with ❤️ by Rafia | Future ML Engineer 🚀")