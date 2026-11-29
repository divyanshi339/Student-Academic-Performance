
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Student Academic Performance",
    page_icon="🎓",
    layout="centered"
)

model = joblib.load("best_model.pkl")

st.title("🎓 Student Academic Performance Prediction")
st.write("Enter student details to predict academic performance.")

# Input section with border
with st.container(border=True):

    st.subheader("📋 Student Details")

    study_hours = st.slider(
        "Study Hours Per Day", 0.0, 12.0, 2.0
    )

    attendance = st.slider(
        "Attendance Percentage", 0.0, 100.0, 75.0
    )

    mental_health = st.slider(
        "Mental Health Score (1-10)", 1, 10, 5
    )

    sleep_hours = st.slider(
        "Sleep Hours Per Day", 0.0, 12.0, 7.0
    )

    part_time_job = st.selectbox(
        "Part-time Job (Yes/No)", ["Yes", "No"]
    )

    # Prediction button
    predict = st.button(
        "Predict Exam Performance",
        use_container_width=True
    )

# Prediction section
if predict:

    ptj_encoded = 1 if part_time_job == "Yes" else 0

    input_data = np.array([[
        study_hours,
        attendance,
        mental_health,
        sleep_hours,
        ptj_encoded
    ]])

    prediction = model.predict(input_data)[0]

    prediction = max(0, min(100, prediction))

    # Result with border
    with st.container(border=True):

        st.subheader("📊 Prediction Result")

        st.metric(
            "Predicted Academic Performance",
            f"{prediction:.2f}%"
        )

        st.progress(int(prediction))

        st.caption(
            "Prediction generated using your trained ML model."
        )
