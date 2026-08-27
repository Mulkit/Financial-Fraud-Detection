import joblib

# Load the model into Python
model = joblib.load("models/fraud_model.pkl")

# Test making a prediction
print("Model loaded successfully:", type(model))