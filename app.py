import joblib
import streamlit as st


@st.cache_resource
def load_model():
    return joblib.load("models/final_model.joblib")


model = load_model()

prediction = model.predict(input_data)
