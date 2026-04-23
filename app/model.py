import joblib
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "house_price_model.joblib"


model = joblib.load(MODEL_PATH)

def predict_price(features):
    
    input_data = pd.DataFrame([features.dict()])

    prediction = model.predict(input_data)

    return float(prediction[0])