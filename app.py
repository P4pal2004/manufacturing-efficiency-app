import streamlit as st
import numpy as np
import joblib

# Page settings
st.set_page_config(page_title="Manufacturing Efficiency App", layout="centered")

# Title
st.title("🏭 Manufacturing Efficiency Prediction")
st.markdown("### Predict machine efficiency using ML model")

st.divider()

# Sidebar
st.sidebar.title("📌 About")
st.sidebar.write(
    "This app predicts manufacturing efficiency based on machine parameters "
    "using a trained Machine Learning model."
)

# Load model
model = joblib.load("model.pkl")

# -------- INPUT SECTION --------
st.subheader("🔧 Enter Machine Parameters")

col1, col2 = st.columns(2)

with col1:
    temperature = st.number_input("Temperature (°C)", value=50.0)
    vibration = st.number_input("Vibration (Hz)", value=20.0)
    power = st.number_input("Power Consumption (kW)", value=100.0)

with col2:
    latency = st.number_input("Network Latency (ms)", value=100.0)
    packet_loss = st.number_input("Packet Loss (%)", value=1.0)
    maintenance = st.number_input("Maintenance Score", value=0.5)

st.divider()

# -------- PREDICTION --------
if st.button("🚀 Predict Efficiency"):

    data = np.array([[temperature, vibration, power, latency, packet_loss, maintenance]])

    prediction = model.predict(data)

    # Mapping output
    if prediction[0] == 0:
        result = "🔴 Low Efficiency"
    elif prediction[0] == 1:
        result = "🟡 Medium Efficiency"
    else:
        result = "🟢 High Efficiency"

    # Output
    st.success(f"### Predicted Efficiency: {result}")

    # Show input summary
    st.subheader("📊 Input Summary")
    st.write({
        "Temperature": temperature,
        "Vibration": vibration,
        "Power": power,
        "Latency": latency,
        "Packet Loss": packet_loss,
        "Maintenance Score": maintenance
    })

st.divider()

# Footer
st.markdown("Built using Streamlit & Machine Learning 🚀")