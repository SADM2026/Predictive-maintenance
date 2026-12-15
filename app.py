import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Railway Point Machine Predictive Maintenance",
    page_icon="🚆",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "random_forest_regressor.sav"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model file not found. Keep random_forest_regressor.sav in the same GitHub folder as app.py.")
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("🚆 Railway Point Machine Predictive Maintenance")
st.caption("Decision-support prototype using the trained Random Forest model.")

with st.sidebar:
    st.header("Machine operating conditions")
    operational_mode = st.selectbox("Operational Mode", ["Throwing", "Idle"])
    season = st.selectbox("Season", ["Spring/Autumn", "Peak Summer", "Monsoon", "Harsh Winter"])

    st.divider()
    st.caption("Enter values from the point machine monitoring system.")

    ambient_temp = st.number_input("Ambient Temperature (°C)", value=25.0, step=0.5)
    humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=60)
    supply_voltage = st.number_input("Supply Voltage (V)", value=110.0, step=0.5)
    inrush_current = st.number_input("Inrush Current (A)", min_value=0.0, value=10.0, step=0.1)
    steady_current = st.number_input("Steady State Current (A)", min_value=0.0, value=3.0, step=0.1)
    peak_current = st.number_input("Peak Current (A)", min_value=0.0, value=10.0, step=0.1)
    throw_time = st.number_input("Throw Time (ms)", min_value=0, value=3500, step=50)
    throw_force = st.number_input("Throw Force (kN)", min_value=0.0, value=3.0, step=0.1)
    lock_displacement = st.number_input("Lock Displacement (mm)", min_value=0.0, value=152.0, step=0.1)
    track_vibration = st.number_input("Track Vibration (Hz)", min_value=0.0, value=80.0, step=1.0)
    acoustic_noise = st.number_input("Acoustic Noise (dB)", min_value=0.0, value=65.0, step=0.5)
    motor_temp = st.number_input("Motor Temperature (°C)", value=35.0, step=0.5)
    throw_energy = st.number_input("Throw Energy (Joules)", min_value=0, value=1200, step=10)

input_row = pd.DataFrame([{
    "Operational_Mode": operational_mode,
    "Season": season,
    "Ambient_Temp_C": ambient_temp,
    "Humidity_Pct": humidity,
    "Supply_Voltage_V": supply_voltage,
    "Inrush_Current_A": inrush_current,
    "Steady_State_Current_A": steady_current,
    "Peak_Current_A": peak_current,
    "Throw_Time_ms": throw_time,
    "Throw_Force_kN": throw_force,
    "Lock_Displacement_mm": lock_displacement,
    "Track_Vibration_Hz": track_vibration,
    "Acoustic_Noise_dB": acoustic_noise,
    "Motor_Temp_C": motor_temp,
    "Throw_Energy_Joules": throw_energy
}])

st.subheader("Entered machine parameters")
st.dataframe(input_row, use_container_width=True, hide_index=True)

def identify_inspection_areas(values):
    """Rule-based screening from dataset patterns; not a trained component-failure classifier."""
    findings = []

    electrical_signals = []
    if values["Supply_Voltage_V"] <= 101.4:
        electrical_signals.append("Supply voltage is on the low side (≤101.4 V).")
    if values["Inrush_Current_A"] >= 10.72:
        electrical_signals.append("Inrush current is elevated (≥10.72 A).")
    if values["Steady_State_Current_A"] >= 3.64:
        electrical_signals.append("Steady-state current is elevated (≥3.64 A).")
    if values["Peak_Current_A"] >= 10.84:
        electrical_signals.append("Peak current is elevated (≥10.84 A).")
    if values["Motor_Temp_C"] >= 44.65:
        electrical_signals.append("Motor temperature is elevated (≥44.65 °C).")
    if values["Throw_Energy_Joules"] >= 1250:
        electrical_signals.append("Throw energy is elevated (≥1250 J).")
    if electrical_signals:
        findings.append((
            "Motor / electrical drive circuit",
            "Check motor, power supply, wiring, terminals, relay/contactor interfaces and current-draw trend.",
            electrical_signals
        ))

    mechanical_signals = []
    if values["Throw_Time_ms"] >= 4500:
        mechanical_signals.append("Throw time is prolonged (≥4500 ms).")
    if values["Throw_Force_kN"] >= 4.0:
        mechanical_signals.append("Throw force is elevated (≥4.0 kN).")
    if values["Throw_Energy_Joules"] >= 2000:
        mechanical_signals.append("Throw energy is high (≥2000 J).")
    if mechanical_signals:
        findings.append((
            "Drive / transmission mechanism",
            "Inspect gearbox, clutch, linkages, lubrication, obstruction and mechanical resistance.",
            mechanical_signals
        ))

    locking_signals = []
    if values["Lock_Displacement_mm"] < 150.0:
        locking_signals.append("Lock displacement is below 150 mm.")
    if values["Throw_Time_ms"] >= 4500:
        locking_signals.append("Long throw time may be associated with locking or movement resistance.")
    if locking_signals:
        findings.append((
            "Locking and detection assembly",
            "Inspect lock/stretcher arrangement, detection contacts, adjustment, wear and correspondence.",
            locking_signals
        ))

    interface_signals = []
    if values["Track_Vibration_Hz"] >= 150:
        interface_signals.append("Track vibration is elevated (≥150 Hz).")
    if values["Acoustic_Noise_dB"] >= 70:
        interface_signals.append("Acoustic noise is elevated (≥70 dB).")
    if interface_signals:
        findings.append((
            "Mounting / track interface",
            "Inspect mounting bolts, base, foundation, fittings and nearby sources of vibration or noise.",
            interface_signals
        ))

    return findings

if st.button("Predict Maintenance Risk", type="primary", use_container_width=True):
    try:
        raw_prediction = float(model.predict(input_row)[0])
        risk = float(np.clip(raw_prediction, 0.0, 1.0))
        risk_pct = risk * 100

        st.subheader("Prediction result")
        c1, c2 = st.columns(2)
        c1.metric("Model maintenance score", f"{risk_pct:.1f}%")

        if risk >= 0.5:
            c2.error("Predictive maintenance is indicated for the point machine.")
        else:
            c2.success("Point machine doesn't require predictive maintenance.")

        st.progress(int(round(risk_pct)))

        st.subheader("Potential component / area for inspection")
        findings = identify_inspection_areas(input_row.iloc[0].to_dict())

        if findings:
            st.caption(
                "The following areas are suggested from input-parameter deviations and patterns in the training dataset. "
                "They are screening suggestions, not component-failure predictions."
            )
            for area, recommendation, signals in findings:
                with st.expander(area, expanded=True):
                    st.write(recommendation)
                    st.write("**Input indicators:**")
                    for signal in signals:
                        st.write(f"- {signal}")
        else:
            st.success(
                "No component-specific inspection indicator was triggered by the screening rules for the entered values."
            )

        st.caption(
            "Component-level labels were not present in the supplied dataset. "
            "Therefore, the application cannot identify a failed component with certainty; "
            "the inspection areas above are rule-based indications only."
        )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with st.expander("About this model"):
    st.write(
        "A RandomForestRegressor was trained on the supplied 3,000-row dataset. "
        "Serial_Number was excluded because it is an identifier. "
        "Categorical variables are one-hot encoded and numeric variables are passed through "
        "within the saved preprocessing-and-model pipeline."
    )
