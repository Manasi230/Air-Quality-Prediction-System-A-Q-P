import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

# Load dataset
df = pd.read_csv('air_quality_data.csv')

# Select features and target
X = df[['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Ozone', 'Temperature', 'Humidity']]
y = df['AQI']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

# Save the model
joblib.dump(model, 'aqi_model.pkl')
