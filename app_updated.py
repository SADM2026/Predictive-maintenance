import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.set_page_config(page_title="Railway Point Machine Predictive Maintenance", page_icon="🚆", layout="centered")

MODEL_PATH = Path(__file__).resolve().parent / "rf_model.sav"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Upload rf_model.sav to the same GitHub repository folder as this app."
        )
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)

st.title("Railway Point Machine Maintenance Prediction")
st.write("Enter the point machine operating and sensor parameters to estimate the maintenance requirement.")

try:
    model = load_model()
except Exception as exc:
    st.error("The trained model could not be loaded.")
    st.exception(exc)
    st.info(
        "Ensure rf_model.sav is in the same folder as this app and that "
        "requirements.txt pins scikit-learn to version 1.6.1."
    )
    st.stop()

# Inputs follow the exact 17-feature order/names used when training rf_model.sav.
st.subheader("Environmental parameters")
c1, c2 = st.columns(2)
with c1:
    ambient_temp = st.number_input("Ambient Temperature (°C)", value=20.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
with c2:
    season = st.selectbox("Season", ["Harsh Winter", "Monsoon", "Peak Summer", "Spring/Autumn"])

st.subheader("Electrical parameters")
c1, c2 = st.columns(2)
with c1:
    supply_voltage = st.number_input("Supply Voltage (V)", value=100.0)
    inrush_current = st.number_input("Inrush Current (A)", value=10.0)
    steady_state_current = st.number_input("Steady State Current (A)", value=3.0)
with c2:
    peak_current = st.number_input("Peak Current (A)", value=150.0)
    motor_temp = st.number_input("Motor Temperature (°C)", value=25.0)
    throw_energy = st.number_input("Throw Energy (Joules)", value=1500.0)

st.subheader("Mechanical and condition parameters")
c1, c2 = st.columns(2)
with c1:
    throw_time = st.number_input("Throw Time (ms)", value=100.0)
    throw_force = st.number_input("Throw Force (kN)", value=60.0)
    lock_displacement = st.number_input("Lock Displacement (mm)", value=0.0)
with c2:
    track_vibration = st.number_input("Track Vibration (Hz)", value=0.0)
    acoustic_noise = st.number_input("Acoustic Noise (dB)", value=0.0)
    operational_mode = st.selectbox("Operational Mode", ["Throwing", "Idle"])

if st.button("Predict maintenance requirement", type="primary", use_container_width=True):
    # The model was trained with 17 named columns. Harsh Winter is the
    # reference season, so all three season indicator columns are zero for it.
    input_features = {
        "Ambient_Temp_C": ambient_temp,
        "Humidity_Pct": humidity,
        "Supply_Voltage_V": supply_voltage,
        "Inrush_Current_A": inrush_current,
        "Steady_State_Current_A": steady_state_current,
        "Peak_Current_A": peak_current,
        "Throw_Time_ms": throw_time,
        "Throw_Force_kN": throw_force,
        "Lock_Displacement_mm": lock_displacement,
        "Track_Vibration_Hz": track_vibration,
        "Acoustic_Noise_dB": acoustic_noise,
        "Motor_Temp_C": motor_temp,
        "Throw_Energy_Joules": throw_energy,
        "Operational_Mode_Throwing": 1 if operational_mode == "Throwing" else 0,
        "Season_Monsoon": 1 if season == "Monsoon" else 0,
        "Season_Peak Summer": 1 if season == "Peak Summer" else 0,
        "Season_Spring/Autumn": 1 if season == "Spring/Autumn" else 0,
    }

    expected_features = list(getattr(model, "feature_names_in_", input_features.keys()))
    missing = [name for name in expected_features if name not in input_features]
    extra = [name for name in input_features if name not in expected_features]
    if missing or extra:
        st.error(f"Model input mismatch. Missing: {missing}; unexpected: {extra}")
        st.stop()

    model_input = pd.DataFrame([[input_features[name] for name in expected_features]],
                               columns=expected_features)

    try:
        raw_prediction = float(model.predict(model_input)[0])
        maintenance_score = max(0.0, min(1.0, raw_prediction))
        st.metric("Estimated maintenance score", f"{maintenance_score:.1%}")
        st.caption("This score is the RandomForestRegressor output scaled as a percentage; it is not a calibrated failure probability.")

        if raw_prediction >= 0.5:
            st.error("Maintenance inspection is indicated by the model.")
        else:
            st.success("The model does not currently indicate a maintenance requirement.")
    except Exception as exc:
        st.error("Prediction failed. Check that the deployed model and input feature schema match.")
        st.exception(exc)

st.warning(
    "Decision-support prototype only. Do not use this output as the sole basis for railway "
    "safety decisions or maintenance release. Validate against real operational and maintenance records."
)
