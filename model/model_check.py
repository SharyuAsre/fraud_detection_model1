import joblib
import pandas as pd
import numpy as np
from pathlib import Path

print("--- Checking Fraud Detection Model from model directory ---", flush=True)

# Define model path in model directory
model_path = Path("model") / "fraud_detection_model.pkl"

try:
    # Try loading the fraud detection model
    model = joblib.load(model_path)
    print(f"✅ Model loaded successfully from: {model_path}", flush=True)

    # Check model type
    print(f"Model type: {type(model)}", flush=True)

    # Test with sample data (adjust fields to match your model's training features)
    sample_data = pd.DataFrame({
        'step': [1],
        'type': ['TRANSFER'],
        'amount': [1000.0],
        'oldbalanceOrg': [5000.0],
        'newbalanceOrig': [4000.0],
        'oldbalanceDest': [0.0],
        'newbalanceDest': [1000.0],
        'isFlaggedFraud': [0]
    })

    # Make prediction
    prediction = model.predict(sample_data)
    label = "🚨 FRAUD" if prediction[0] == 1 else "✅ NOT FRAUD"
    print(f"✅ Sample prediction: {label}", flush=True)

except FileNotFoundError:
    print(f"❌ Model file not found at: {model_path}", flush=True)
    print("Available files in model directory:", flush=True)
    model_dir = Path("model")
    if model_dir.exists():
        for file in model_dir.iterdir():
            print(f"  - {file.name}", flush=True)
    else:
        print("❌ Model directory does not exist!", flush=True)

except Exception as e:
    print(f"❌ Error loading model: {e}", flush=True)

print("Model check completed.", flush=True)
