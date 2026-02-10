# app.py
import streamlit as st
import numpy as np
import json
import os
from datetime import datetime

DATA_FILE = "weekly_data.json"
THRESHOLD = 0.15
CONSECUTIVE_DAYS_LIMIT = 3

st.set_page_config(page_title="Stress Monitor", layout="centered")

st.title("🧠 AI Stress Monitoring Prototype")
st.caption("Multimodal Behavioral Deviation Monitoring")

def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {}

data = load_data()

if not data:
    st.warning("No data available. Run run_pipeline.py first.")
    st.stop()

days = sorted(data.keys())
values = [data[d] for d in days]

st.subheader("📊 Weekly Stress Trend")
st.line_chart(values)

today = days[-1]
today_value = data[today]

st.subheader("📌 Today’s Status")
st.metric("Mean Deviation", f"{today_value:.4f}")

consecutive = 0
for d in days[-7:]:
    if data[d] > THRESHOLD:
        consecutive += 1
    else:
        consecutive = 0

if consecutive >= CONSECUTIVE_DAYS_LIMIT:
    st.error("⚠️ Persistent stress detected. Please consult a medical professional.")
else:
    st.success("✅ Stress levels within normal range.")

st.caption("This tool is not a medical diagnostic system.")
