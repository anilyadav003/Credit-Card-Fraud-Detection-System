from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Create FastAPI app
app = FastAPI()

# ✅ CORS (VERY IMPORTANT)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model and scaler
model = load_model("ann_model.h5")
scaler = joblib.load("scaler.pkl")

# Transaction type mapping
type_mapping = {
    "CASH_IN": 0,
    "CASH_OUT": 1,
    "DEBIT": 2,
    "PAYMENT": 3,
    "TRANSFER": 4
}

# Root API
@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}

# Prediction API
@app.post("/predict")
def predict(data: dict):
    try:
        # Convert transaction type
        t = type_mapping[data["type"]]

        # ✅ FINAL CORRECT FEATURE SET (9 FEATURES)
        features = [
            data["step"], 
            t, 
            data["amount"],
            data["oldbalanceOrg"], 
            data["newbalanceOrig"],
            data["oldbalanceDest"], 
            data["newbalanceDest"],
            0,  # ✅ isFlaggedFraud (default = 0)
            data["step"] % 24  # transactionHour
        ]

        # Convert to numpy array
        features = np.array(features).reshape(1, -1)

        # Scale features
        features = scaler.transform(features)

        # Predict
        prob = model.predict(features)[0][0]

        return {
            "probability": float(prob),
            "result": "FRAUD" if prob > 0.5 else "NOT FRAUD"
        }

    except Exception as e:
        return {"error": str(e)}