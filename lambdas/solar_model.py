import pandas as pd
import joblib

# Load the saved pipeline (replace filename if different)
pipeline = joblib.load(r'../models/solar_forecasting_pipeline.pkl')

# Prepare your test data (can include missing values)
test_data = pd.DataFrame({
    'ApparentTemperature':25.1,
    'AirTemperature': 24.5,
    'DewPointTemperature': 15.0,
    'RelativeHumidity': 58.0,
    'WindSpeed': 5.3,
    'WindDirection': 175,
})


# Use the pipeline to predict solar generation
predictions = pipeline.predict(test_data)

print("Predicted SolarGeneration:")
print(predictions)