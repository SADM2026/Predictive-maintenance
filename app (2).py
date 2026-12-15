import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load model
with open('rf_model.sav', 'rb') as f:
    model = pickle.load(f)

st.title("Railway Point Machine Maintenance Prediction")
st.write("Enter machine telemetry metrics to predict if maintenance is required.")

# Inputs matching original columns
ambient_temp = st.number_input("Ambient Temperature (°C)", value=20.0)
humidity = st.number_input("Humidity (%)", value=50.0)
supply_voltage = st.number_input("Supply Voltage (V)", value=100.0)
inrush_current = st.number_input("Inrush Current (A)", value=10.0)
steady_state_current = st.number_input("Steady State Current (A)", value=3.0)
peak_current = st.number_input("Peak Current (A)", value=150.0)
throw_time = st.number_input("Throw Time (ms)", value=100.0)
throw_force = st.number_input("Throw Force (kN)", value=60.0)
motor_temp = st.number_input("Motor Temp (°C)", value=25.0)
throw_energy = st.number_input("Throw Energy (Joules)", value=1500.0)

operational_mode = st.selectbox("Operational Mode", ["Throwing", "Idle"])
season = st.selectbox("Season", ["Harsh Winter", "Monsoon", "Peak Summer", "Spring/Autumn"])

if st.button("Predict"):
    input_features = {
        'Ambient_Temp_C': ambient_temp,
        'Humidity_Pct': humidity,
        'Supply_Voltage_V': supply_voltage,
        'Inrush_Current_A': inrush_current,
        'Steady_State_Current_A': steady_state_current,
        'Peak_Current_A': peak_current,
        'Throw_Time_ms': throw_time,
        'Throw_Force_kN': throw_force,
        'Motor_Temp_C': motor_temp,
        'Throw_Energy_Joules': throw_energy,
        'Operational_Mode_Throwing': 1 if operational_mode == 'Throwing' else 0,
        'Season_Harsh Winter': 1 if season == 'Harsh Winter' else 0,
        'Season_Monsoon': 1 if season == 'Monsoon' else 0,
        'Season_Peak Summer': 1 if season == 'Peak Summer' else 0,
        'Season_Spring/Autumn': 1 if season == 'Spring/Autumn' else 0
    }
    
    # Ensure dataframe matches encoder columns precisely
    df_input = pd.DataFrame([input_features])
    
    prediction = model.predict(df_input)[0]
    st.metric("Maintenance Requirement Score", f"{prediction:.2f}")
    
    if prediction >= 0.5:
        st.error("Maintenance is likely required.")
    else:
        st.success("Status is normal.")
