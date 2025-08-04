import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt

st.title("📈 Stock Forecasting Dashboard")
st.markdown("Forecasting next 7 days for **GOOGL**")

df = pd.read_csv("data/GOOGL.csv")
st.line_chart(df["Close"], height=300)

if st.button("Predict"):
    with st.spinner("Fetching prediction..."):
        r = requests.get("http://localhost:8000/predict")
        forecast = r.json()["next_7_days"]
        st.success("Prediction complete!")
        st.line_chart(forecast, height=300)
