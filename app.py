"""Streamlit interface for the committed predictive-maintenance model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_xgboost.joblib"
THRESHOLD_PATH = ROOT / "models" / "decision_threshold.json"

FEATURES = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
]


@st.cache_resource
def load_model_and_threshold():
    if not MODEL_PATH.exists() or not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            "The trained model is not available. Run the GitHub Actions pipeline first."
        )
    model = joblib.load(MODEL_PATH)
    threshold = json.loads(THRESHOLD_PATH.read_text())["threshold"]
    return model, float(threshold)


st.set_page_config(page_title="Predictive Maintenance", page_icon="🔧", layout="centered")
st.title("Engine Predictive Maintenance")
st.write(
    "Enter the six sensor readings to classify the recorded engine condition. "
    "The model uses the committed XGBoost artifact and its training-selected fault threshold."
)
st.caption("Dataset convention: 0 = fault/unhealthy; 1 = healthy/no failure.")

try:
    model, threshold = load_model_and_threshold()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.form("engine_sensor_form"):
    values = {
        "Engine rpm": st.number_input("Engine RPM", min_value=0.0, value=746.0, step=1.0),
        "Lub oil pressure": st.number_input("Lubricating-oil pressure", min_value=0.0, value=3.16, step=0.01),
        "Fuel pressure": st.number_input("Fuel pressure", min_value=0.0, value=6.20, step=0.01),
        "Coolant pressure": st.number_input("Coolant pressure", min_value=0.0, value=2.17, step=0.01),
        "lub oil temp": st.number_input("Lubricating-oil temperature", value=76.82, step=0.01),
        "Coolant temp": st.number_input("Coolant temperature", value=78.35, step=0.01),
    }
    submitted = st.form_submit_button("Assess engine condition")

if submitted:
    input_frame = pd.DataFrame([values], columns=FEATURES)
    fault_probability = float(model.predict_proba(input_frame)[0, 1])
    if fault_probability >= threshold:
        st.error("Potential fault condition detected")
        st.write("Recommended action: schedule inspection and review the sensor readings.")
    else:
        st.success("No fault condition detected by the model")
        st.write("Continue routine monitoring and maintenance checks.")
    st.metric("Estimated fault probability", f"{fault_probability:.1%}")
    st.caption(f"Decision threshold: {threshold:.3f}")
