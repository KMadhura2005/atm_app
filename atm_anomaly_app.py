import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Sample Historical Data
# -----------------------------
data = {
    "Amount": [2000, 3000, 2500, 4000, 3500, 2200, 2800, 3100, 2600, 3300],
    "Location": ["Mumbai"] * 10,
    "Time": [10, 12, 14, 16, 18, 11, 13, 15, 17, 19]
}

df = pd.DataFrame(data)

# Encode Location
le = LabelEncoder()
df["Location"] = le.fit_transform(df["Location"])

# -----------------------------
# Train Isolation Forest Model
# -----------------------------
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(df)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🏧 ATM Transaction Anomaly Detector")

amount = st.number_input("Enter Withdrawal Amount (₹)")
location = st.selectbox("Select Location", ["Mumbai", "Delhi", "Pune"])
time = st.slider("Select Transaction Time (24-hour format)", 0, 23)

if st.button("Check Transaction"):

    # Encode location
    loc_encoded = le.transform(["Mumbai"])[0] if location == "Mumbai" else 1

    new_data = np.array([[amount, loc_encoded, time]])

    prediction = model.predict(new_data)

    if prediction[0] == -1:
        st.error("⚠️ Anomaly Detected! Suspicious Transaction!")
    else:
        st.success("✅ Normal Transaction")