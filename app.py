import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("model.keras")

st.title("Simple AI Prediction App")

age = st.number_input("Enter Age", min_value=18, max_value=80)
salary = st.number_input("Enter Salary", min_value=10000, max_value=200000)

if st.button("Predict"):
    input_data = np.array([[age, salary]])
    prediction = model.predict(input_data)

    if prediction[0][0] > 0.5:
        st.success("Customer is likely to buy.")
    else:
        st.error("Customer is unlikely to buy.")