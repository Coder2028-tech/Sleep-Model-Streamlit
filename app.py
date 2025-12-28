import streamlit as st
import numpy as np
from sleep_model import rf, mapping

# Page setup
st.set_page_config(
    page_title="Sleep Recommendation AI",
    page_icon="🛌",
    layout="centered"
)

# Title
st.title("Sleep Recommendation AI 💤")
st.write(
    "This AI model predicts how much sleep you need based on lifestyle and mental factors."
)

st.divider()

# Inputs
age = st.number_input("Age", min_value=10, max_value=100, value=15)

activity = st.selectbox(
    "How active are you during the day?",
    ["low", "moderate", "high"],
    index=1
)

energy = st.selectbox(
    "Your energy level throughout the day",
    ["low", "moderate", "high"],
    index=1
)

anxiety = st.selectbox(
    "Your anxiety level",
    ["low", "moderate", "high"],
    index=1
)

brain = st.selectbox(
    "Your brain performance during the day",
    ["low", "moderate", "high"],
    index=1
)

# Prediction
if st.button("Predict Sleep 🛏️"):
    features = np.array([
        age,
        mapping.get(activity, 1),
        mapping.get(energy, 1),
        mapping.get(anxiety, 1),
        mapping.get(brain, 1)
    ]).reshape(1, -1)

    prediction = rf.predict(features)[0]
    hours = int(prediction)
    minutes = int((prediction - hours) * 60)

    st.success(f"Recommended Sleep: **{hours} hours {minutes} minutes**")

# About section
with st.expander("📘 About This Project"):
    st.write("""
**Why I created this project:**
Sleep deprivation is extremely common among students who prioritize academics and extracurriculars.
This project uses AI to estimate personalized sleep needs.

**How it works:**
A Random Forest Regression model was trained on sample data to predict sleep hours based on
age, activity, energy, anxiety, and brain performance.
""")
