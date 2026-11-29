# Short-Term Weather Temperature Forecasting Using LSTM

An end-to-end time-series forecasting project built in Google Colab that predicts hourly ambient air temperature (`T (degC)`) 1 hour ahead using a 24-hour historical sequence of meteorological measurements.

## 1. Introduction

Sequential data such as weather measurements exhibits strong temporal dependencies across short intervals and recurring daily or seasonal cycles. Recurrent Neural Networks (RNNs) are designed to process ordered sequences by maintaining a hidden state across time steps. However, standard RNNs often struggle with long-range dependencies due to vanishing gradients during backpropagation through time.

Long Short-Term Memory (LSTM) networks address this limitation by introducing a cell state and gated mechanisms (`forget`, `input`, and `output` gates) that regulate how information is retained, updated, or discarded over time. This project demonstrates a practical LSTM implementation for multivariate-to-univariate time-series forecasting in Google Colab.

## 2. Case Description

Accurate short-term temperature forecasting supports energy load planning, agriculture, outdoor operations, and climate monitoring. In this case study, the objective is to forecast air temperature **1 hour into the future** (`shift = 1`) from a sliding window of the **past 24 hours** (`input_width = 24`) of hourly weather observations.

Key modeling design choices include:
- **Framing:** Multivariate input sequence (7 atmospheric variables over 24 hourly steps) predicting a single target value (next-hour temperature in `°C`).
- **Temporal integrity:** Data is split chronologically into training (`70%`), validation (`15%`), and test (`15%`) sets without shuffling to prevent look-ahead bias.
- **Scale normalization:** Features are standardized using z-score normalization computed strictly from the training split.

## 3. Data Description

This project uses the **Jena Climate Dataset**, recorded by the Max Planck Institute for Biogeochemistry in Jena, Germany, covering **2009 to 2016** with raw observations logged every 10 minutes.

- **Source:** `https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip`
- **Resampling & Cleaning:** Raw 10-minute rows are subsampled every 6th record (`[::6]`) to create an hourly series, and invalid sensor placeholders (`-9999.0` m/s in wind speed columns) are replaced with `0.0`.
- **Selected Features (7 variables):**
  - `T (degC)`: Air temperature in degrees Celsius (target variable and input feature)
  - `p (mbar)`: Atmospheric pressure in millibars
  - `rh (%)`: Relative humidity percentage
  - `VPdef (mbar)`: Vapor pressure deficit in millibars
  - `sh (g/kg)`: Specific humidity in grams per kilogram
  - `rho (g/m**3)`: Air density in grams per cubic meter
  - `wv (m/s)`: Wind velocity in meters per second

## 4. Performance Analysis

Model performance is evaluated on the held-out chronological test set after inverting z-score normalization back to degrees Celsius (`°C`):

- **Primary Metrics:** Mean Absolute Error (`MAE` in `°C`) measures average absolute prediction error in intuitive temperature units, while Root Mean Squared Error (`RMSE` in `°C`) penalizes larger deviations more heavily.
- **Training Stability:** A two-layer LSTM architecture (`LSTM(64, return_sequences=True)` -> `Dropout(0.2)` -> `LSTM(32)` -> `Dense(1)`) trained with Adam (`learning_rate=1e-3`), `MSE` loss, and `EarlyStopping` (`monitor="val_loss"`, `patience=3`, `restore_best_weights=True`) prevents overfitting across seasonal shifts.
- **Diagnostic Checks:**
  - Compare test `MAE` (`°C`) against a simple persistence baseline (predicting temperature equals the previous hour's reading) to verify genuine predictive gain.
  - Inspect actual versus predicted temperature curves over a 7-day (`168`-hour) test slice to check how well the model tracks daytime peaks, nighttime lows, and rapid weather transitions.
  - Note potential error sources such as abrupt frontal passages or unmodeled cyclical time features (hour-of-day and day-of-year sine/cosine encodings).

## 5. Coding

### Setup and Data Preparation

```python
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

url = "[https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip)"
zip_path = keras.utils.get_file(origin=url, fname="jena_climate_2009_2016.csv.zip")

with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall("jena_data")

df = pd.read_csv("jena_data/jena_climate_2009_2016.csv")
df = df[::6].reset_index(drop=True)

wv = df["wv (m/s)"]
df.loc[wv == -9999.0, "wv (m/s)"] = 0.0
max_wv = df["max. wv (m/s)"]
df.loc[max_wv == -9999.0, "max. wv (m/s)"] = 0.0

feature_cols = [
    "T (degC)", "p (mbar)", "rh (%)", "VPdef (mbar)",
    "sh (g/kg)", "rho (g/m**3)", "wv (m/s)"
]
data = df[feature_cols].astype(np.float32)
