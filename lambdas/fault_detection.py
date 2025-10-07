import  pandas as pd

# Your sample test_data DataFrame with a single row of features
test_data = pd.DataFrame([{
    'I1': 2.7977195472106464,
    'I1MAX': 1.9788931107555854,
    'I1MIN': 5.327028369363825,
    'I1VAR': -0.012997292469730713,
    'Vdcmean1': 516.7892163902993,
    'Vdcmax1': 511.15803631940963,
    'Vdcmin1': 513.8323107823962,
    'Pdcmean1': -26.978107749823657
}])

# List of feature columns used during pipeline training — replace this list with your actual training columns
train_columns = [
    'I1', 'I1MAX', 'I1MIN', 'I1VAR',
    'Vdcmean1', 'Vdcmax1', 'Vdcmin1', 'Pdcmean1'
    # Include all other columns your pipeline was trained on
]

# Ensure the test_data has the same columns in the right order
# If some columns are missing in test_data, add them with zeros or an appropriate default value
missing_cols = [col for col in train_columns if col not in test_data.columns]
for col in missing_cols:
    test_data[col] = 0  # or np.nan, or other imputation

# Reorder columns to match training data
test_data = test_data[train_columns]

# Load pipeline (make sure it's loaded before this point)
import joblib
pipeline_loaded = joblib.load(r'../models/xgb_pipeline.pkl')

# Make prediction
predictions = pipeline_loaded.predict(test_data)

print("Prediction for the test data:",predictions)