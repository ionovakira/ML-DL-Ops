import io
import pickle
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api
from src.train import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_pipeline,
    load_data_from_s3,)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "listing_id": list(range(101, 105)),
            "snapshot_date": ["2026-03-10", "2026-03-15", "2026-06-10", "2026-09-10"],
            "latitude": [51.51, 51.52, 51.50, 51.49],
            "longitude": [-0.19, -0.18, -0.20, -0.21],
            "accommodates": list(range(2, 6)),
            "bathrooms": [1.0, 2.0, np.nan, 2.5],
            "bedrooms": [1.0, 2.0, 1.0, np.nan],
            "beds": [1.0, 2.0, 1.0, 3.0],
            "minimum_nights": [2.0, 3.0, 1.0, 5.0],
            "neighbourhood_cleansed": ["Chelsea", "Camden", "Chelsea", "Westminster"],
            "property_type": ["Entire rental unit", "Entire home", "Private room", "Entire home"],
            "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Entire home/apt"],
            "price": [150.0, 260.0, 80.0, 340.0],})


def test_load_data_from_s3_mock(sample_df: pd.DataFrame) -> None:
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")
    mock_client = MagicMock()
    mock_client.get_object.return_value = {"Body": io.BytesIO(csv_bytes)}

    with patch("src.train.boto3.client", return_value=mock_client):
        loaded_df = load_data_from_s3()

    assert len(loaded_df) == 4
    assert TARGET in loaded_df.columns
    mock_client.get_object.assert_called_once()


def test_pipeline_transform_and_predictions(sample_df: pd.DataFrame) -> None:
    X = sample_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = sample_df[TARGET]

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    transformed = pipeline.named_steps["preprocessor"].transform(X)
    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()

    preds = pipeline.predict(X)
    assert preds.shape == (len(X),)


def test_pipeline_pickle_roundtrip(sample_df: pd.DataFrame, tmp_path) -> None:
    X = sample_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = sample_df[TARGET]

    pipeline = build_pipeline()
    pipeline.fit(X, y)
    preds_before = pipeline.predict(X)

    model_file = tmp_path / "model.pkl"
    with model_file.open("wb") as f:
        pickle.dump(pipeline, f)

    with model_file.open("rb") as f:
        loaded_pipeline = pickle.load(f)

    preds_after = loaded_pipeline.predict(X)
    assert np.allclose(preds_before, preds_after)


def test_api_predict_endpoint(sample_df: pd.DataFrame, tmp_path, monkeypatch) -> None:
    X = sample_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = sample_df[TARGET]

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    model_file = tmp_path / "model.pkl"
    with model_file.open("wb") as f:
        pickle.dump(pipeline, f)

    monkeypatch.setattr(api, "MODEL_PATH", model_file)

    payload = {
        "latitude": 51.51,
        "longitude": -0.19,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2.0,
        "neighbourhood_cleansed": "Chelsea",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",}

    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert "predicted_price" in body
    assert isinstance(body["predicted_price"], float)
