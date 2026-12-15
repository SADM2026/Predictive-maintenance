import pickle
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Railway Point Machine Predictive Maintenance",
    page_icon="🚆",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "rf_model.sav"

EXPECTED_FEATURES = [
    "Ambient_Temp_C",
    "Humidity_Pct",
    "Supply_Voltage_V",
    "Inrush_Current_A",
    "Steady_State_Current_A",
    "Peak_Current_A",
    "Throw_Time_ms",
    "Throw_Force_kN",
    "Lock_Displacement_mm",
    "Track_Vibration_Hz",
    "Acoustic_Noise_dB",
    "Motor_Temp_C",
    "Throw_Energy_Joules",
    "Operational_Mode_Throwing",
    "Season_Monsoon",
    "Season_Peak Summer",
    "Season_Spring/Autumn",
]


@st.cache_resource
def load_model(model_path: str):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot find {path.name}. Put rf_model.sav in the same GitHub "
            "repository folder as app.py."
        )
    # Only load pickle files that you created and trust.
    with path.open("rb") as model_file:
        return pickle.load(model_file)


st.title("🚆 Railway Point Machine Predictive Maintenance")
st.caption("Decision-support prototype using the trained Random Forest model.")

# Show environment diagnostics in an expandable panel.
with st.expander("Deployment diagnostics"):
    st.write("Python:", __import__("sys").version.split()[0])
    try:
        import sklearn
        st.write("scikit-learn:", sklearn.__version__)
    except ModuleNotFoundError:
        st.error(
            "scikit-learn is not installed in this deployment. "
            "Check that requirements.txt is in the repository root, "
            "then redeploy using Python 3.12."
        )
        st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error("The trained model could not be loaded.")
    st.exception(exc)
    st.info(
        "Check that rf_model.sav is committed to GitHub beside app.py and "
        "that the deployment uses scikit-learn 1.6.1 / Python 3.12."
    )
    st.stop()

model_features = list(getattr(model, "feature_names_in_", EXPECTED_FEATURES))
if model_features != EXPECTED_FEATURES:
    st.warning(
        "The model's stored feature order differs from the expected schema. "
        "The app will use the feature names stored in the model."
    )

st.write(
    "Enter the measured operating parameters. The model returns a maintenance "
    "score based on its training target."
)

with st.form("prediction_form"):
    st.subheader("Environmental parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        ambient_temp = st.number_input("Ambient temperature (°C)", value=20.0)
    with col2:
        humidity = st.number_input(
            "Humidity (%)", min_value=0.0, max_value=100.0, value=50.0
        )
    with col3:
        season = st.selectbox(
            "Season",
            ["Harsh Winter", "Monsoon", "Peak Summer", "Spring/Autumn"],
        )

    st.subheader("Electrical parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        supply_voltage = st.number_input("Supply voltage (V)", value=100.0)
    with col2:
        inrush_current = st.number_input("Inrush current (A)", value=10.0)
    with col3:
        steady_state_current = st.number_input(
            "Steady-state current (A)", value=3.0
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        peak_current = st.number_input("Peak current (A)", value=150.0)
    with col2:
        motor_temp = st.number_input("Motor temperature (°C)", value=25.0)
    with col3:
        throw_energy = st.number_input("Throw energy (J)", value=1500.0)

    st.subheader("Mechanical and operational parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        throw_time = st.number_input("Throw time (ms)", value=100.0)
    with col2:
        throw_force = st.number_input("Throw force (kN)", value=60.0)
    with col3:
        lock_displacement = st.number_input(
            "Lock displacement (mm)", value=0.0
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        track_vibration = st.number_input("Track vibration (Hz)", value=0.0)
    with col2:
        acoustic_noise = st.number_input("Acoustic noise (dB)", value=0.0)
    with col3:
        operational_mode = st.selectbox("Operational mode", ["Throwing", "Idle"])

    submitted = st.form_submit_button(
        "Predict maintenance requirement", type="primary", use_container_width=True
    )

if submitted:
    feature_values = {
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
        # Harsh Winter is the reference category (all season indicators = 0).
        "Season_Monsoon": 1 if season == "Monsoon" else 0,
        "Season_Peak Summer": 1 if season == "Peak Summer" else 0,
        "Season_Spring/Autumn": 1 if season == "Spring/Autumn" else 0,
    }

    missing = [name for name in model_features if name not in feature_values]
    if missing:
        st.error(f"Required model inputs are missing: {missing}")
        st.stop()

    input_df = pd.DataFrame(
        [[feature_values[name] for name in model_features]],
        columns=model_features,
    )

    try:
        prediction_value = float(model.predict(input_df)[0])
    except Exception as exc:
        st.error("Prediction failed. Check model compatibility and feature schema.")
        st.exception(exc)
        st.stop()

    # The uploaded artifact is a RandomForestRegressor trained against a
    # binary target, so this is a regression score, not a calibrated probability.
    score = max(0.0, min(1.0, prediction_value))
    st.subheader("Prediction result")
    st.metric("Model maintenance score", f"{score:.1%}")
    st.caption(
        "This is the regressor's output clipped to the 0–100% display range. "
        "It is not a calibrated probability of failure."
    )

    if prediction_value >= 0.5:
        st.error("Model output indicates maintenance inspection is required.")
    else:
        st.success("Model output does not indicate a maintenance requirement.")

st.warning(
    "This application is a prototype decision-support tool. Do not use its output "
    "as the sole basis for railway safety, service release, or maintenance decisions. "
    "Validate predictions against real point-machine operating and maintenance records."
)
