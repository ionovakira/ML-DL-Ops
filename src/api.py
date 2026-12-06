import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/models/model.pkl"))
ml_models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Файл модели не найден по пути: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as f:
        ml_models["pipeline"] = pickle.load(f)
    print(f"Модель успешно загружена из {MODEL_PATH}")
    yield
    ml_models.clear()


app = FastAPI(
    title="Inside Airbnb Price Prediction API",
    description="REST API для предсказания цены аренды жилья с помощью обученного sklearn Pipeline.",
    version="1.0.0",
    lifespan=lifespan,)


class ListingFeatures(BaseModel):
    latitude: float = Field(..., example=51.5111)
    longitude: float = Field(..., example=-0.19825)
    accommodates: int = Field(..., example=2)
    bathrooms: Optional[float] = Field(None, example=1.0)
    bedrooms: Optional[float] = Field(None, example=1.0)
    beds: Optional[float] = Field(None, example=1.0)
    minimum_nights: Optional[float] = Field(None, example=2.0)
    neighbourhood_cleansed: str = Field(..., example="Kensington and Chelsea")
    property_type: str = Field(..., example="Entire rental unit")
    room_type: str = Field(..., example="Entire home/apt")


class PredictionResponse(BaseModel):
    predicted_price: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "pipeline" in ml_models}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: ListingFeatures) -> PredictionResponse:
    pipeline = ml_models.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    input_df = pd.DataFrame([features.model_dump()])
    prediction = pipeline.predict(input_df)[0]
    return PredictionResponse(predicted_price=round(float(prediction), 2))
