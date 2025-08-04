from fastapi import FastAPI
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
import uvicorn

app = FastAPI()
model = tf.keras.models.load_model("model/stock_lstm.h5", compile=False)
seq_len = 60

@app.get("/")
def home():
    return {
        "message": "✅ Stock Forecasting API is running!",
        "predict_endpoint": "/predict",
        "docs": "/docs"
    }

def preprocess_input():
    df = pd.read_csv("data/GOOGL.csv")
    data = df["Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)
    last_seq = scaled[-seq_len:]
    return np.expand_dims(last_seq, axis=0), scaler

@app.get("/predict")
def predict():
    x, scaler = preprocess_input()
    y_pred = model.predict(x)[0]
    result = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten().tolist()
    return {"next_7_days": result}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
