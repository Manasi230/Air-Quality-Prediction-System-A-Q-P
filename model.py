import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "aqi_model.pkl"
model = joblib.load(MODEL_PATH)


def predict_aqi(pm25, pm10, co, no2, so2, o3, temp, hum):
    # Same column order/names used while training the Random Forest.
    input_data = pd.DataFrame(
        [[pm25, pm10, no2, so2, co, o3, temp, hum]],
        columns=[
            "PM2.5", "PM10", "NO2", "SO2", "CO",
            "Ozone", "Temperature", "Humidity"
        ],
    )

    prediction = float(model.predict(input_data)[0])

    if prediction <= 50:
        category = "Good"
    elif prediction <= 100:
        category = "Moderate"
    elif prediction <= 150:
        category = "Unhealthy for Sensitive Groups"
    elif prediction <= 200:
        category = "Unhealthy"
    elif prediction <= 300:
        category = "Very Unhealthy"
    else:
        category = "Hazardous"

    return prediction, category
