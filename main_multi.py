from fastapi import FastAPI
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
import uvicorn

app = FastAPI()

model_googl = tf.keras.models.load_model("model/stock_lstm_googl.h5", compile=False)
model_hsbc = tf.keras.models.load_model("model/stock_lstm_hsbc.h5", compile=False)
model_msft = tf.keras.models.load_model("model/stock_lstm_msft.h5", compile=False)

seq_len = 60

@app.get("/")
def home():
    return {
        "message": "✅ Stock Forecasting API is running!",
        "tickers": ["/predict_googl", "/predict_hsbc", "/predict_msft"],
        "docs": "/docs"
    }

def get_last_sequence(ticker):
    df = pd.read_csv(f"data/{ticker}.csv")
    data = df["Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)
    last_seq = scaled[-seq_len:]
    return np.expand_dims(last_seq, axis=0), scaler

@app.get("/predict_googl")
def predict_googl():
    x, scaler = get_last_sequence("GOOGL")
    y_pred = model_googl.predict(x)[0]
    result = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten().tolist()
    return {"ticker": "GOOGL", "next_7_days": result}

@app.get("/predict_hsbc")
def predict_hsbc():
    x, scaler = get_last_sequence("HSBC")
    y_pred = model_hsbc.predict(x)[0]
    result = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten().tolist()
    return {"ticker": "HSBC", "next_7_days": result}

@app.get("/predict_msft")
def predict_msft():
    x, scaler = get_last_sequence("MSFT")
    y_pred = model_msft.predict(x)[0]
    result = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten().tolist()
    return {"ticker": "MSFT", "next_7_days": result}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
