import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import numpy as np

st.set_page_config(page_title="AI Traffic Management", layout="wide")

# ------------------------------
# Generate Demo Dataset (instead of Kaggle CSV)
# ------------------------------
@st.cache_data
def load_data():
    np.random.seed(42)
    hours = list(range(0, 200))  # 200 sample time steps
    vehicles = np.random.randint(10, 180, size=200)  # random vehicle counts
    avg_speed = np.random.randint(20, 70, size=200)  # km/h
    congestion_index = (vehicles / avg_speed) * np.random.uniform(0.8, 1.2, 200)
    data = pd.DataFrame({
        "hour": hours,
        "vehicles": vehicles,
        "avg_speed": avg_speed,
        "congestion_index": congestion_index
    })
    return data

# ------------------------------
# App UI
# ------------------------------
st.title("🚦 AI-Powered Traffic Management System")
st.markdown("### Smart Demo for **SIH Project** – Urban Congestion Control")

# Load Data
data = load_data()

# ------------------------------
# Show Data
# ------------------------------
st.subheader("📊 Sample Traffic Data")
st.write(data.head())

# ------------------------------
# Visualization
# ------------------------------
st.subheader("📈 Traffic Flow Overview")
col = st.selectbox("Select a column to visualize", ["vehicles", "avg_speed", "congestion_index"])
fig, ax = plt.subplots()
data[col].plot(ax=ax)
ax.set_ylabel(col)
ax.set_xlabel("Time (steps)")
st.pyplot(fig)

# ------------------------------
# AI Model: Predict Congestion
# ------------------------------
st.subheader("🤖 AI Model: Predict Congestion Level")

X = data[["vehicles", "avg_speed"]]
y = (data["congestion_index"] > data["congestion_index"].median()).astype(int)  # High/Low congestion

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
st.success(f"✅ Model trained with accuracy: {acc:.2f}")

# User input for prediction
veh_input = st.slider("Number of vehicles", 0, 200, 50)
speed_input = st.slider("Average speed (km/h)", 0, 100, 40)

pred = model.predict([[veh_input, speed_input]])[0]
st.write("🚦 Predicted Congestion Level:", "High" if pred == 1 else "Low")

# ------------------------------
# Traffic Signal Simulator
# ------------------------------
st.subheader("🕒 Traffic Signal Timing Simulator")

traffic_count = st.slider("Traffic count (vehicles/min)", 0, 200, 50)
if traffic_count < 50:
    green = 20
elif traffic_count < 120:
    green = 40
else:
    green = 60

st.info(f"🟢 Recommended green time: {green} seconds")
st.info(f"🔴 Recommended red time: {120-green} seconds")
