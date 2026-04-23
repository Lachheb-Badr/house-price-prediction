from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import HouseFeatures
from app.model import predict_price
from fastapi.staticfiles import StaticFiles
from pathlib import Path

app = FastAPI(title="House Price Prediction API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


BASE_DIR = Path(__file__).resolve().parent.parent  
app.mount("/frontend", StaticFiles(directory=BASE_DIR / "frontend"), name="frontend")

@app.get("/")
def root():
    return {"message": "House Price Prediction API is running"}

@app.post("/predict")
def predict(features: HouseFeatures):
    predicted_price = predict_price(features)
    return {"predicted_price": predicted_price}