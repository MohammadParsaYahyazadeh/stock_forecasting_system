import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from sklearn.preprocessing import MinMaxScaler
import os

def load_data(filename, seq_len=60):
    df = pd.read_csv(filename)
    df.columns = df.columns.str.strip()
    if "Close" not in df.columns:
        raise ValueError("ستون Close در فایل یافت نشد!")
    data = df["Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    x, y = [], []
    for i in range(seq_len, len(scaled) - 7):
        x.append(scaled[i - seq_len:i])
        y.append(scaled[i:i + 7].flatten())

    return np.array(x), np.array(y), scaler

def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(128, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(64))
    model.add(Dense(7))
    model.compile(optimizer="adam", loss="mse")
    return model

if __name__ == "__main__":
    os.makedirs("model", exist_ok=True)
    X, y, scaler = load_data("data/GOOGL.csv")
    model = build_model((X.shape[1], X.shape[2]))
    model.fit(X, y, epochs=10, batch_size=32)
    model.save("model/stock_lstm_googl.h5")
