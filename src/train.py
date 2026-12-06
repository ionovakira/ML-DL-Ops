import io
import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",]

TARGET = "price"


def load_data_from_s3() -> pd.DataFrame:
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    region = os.getenv("S3_REGION", "ru-central1")

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=region,)

    print(f"Чтение данных из s3://{bucket}/{key} ({endpoint_url})...")
    response = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(io.BytesIO(response["Body"].read()))
    print(f"Загружено строк: {len(df)}, колонок: {len(df.columns)}")
    return df


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),])
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),], remainder="drop",)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),])


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series, split_name: str) -> None:
    y_pred = model.predict(X)
    mae = mean_absolute_error(y, y_pred)
    rmse = root_mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    print(f"Метрики на {split_name} -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.4f}")


def main() -> None:
    load_dotenv()

    df = load_data_from_s3()
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    months = pd.to_datetime(df["snapshot_date"]).dt.month
    X_train, y_train = df.loc[months == 3, feature_cols].copy(), df.loc[months == 3, TARGET].copy()
    X_val, y_val = df.loc[months == 6, feature_cols].copy(), df.loc[months == 6, TARGET].copy()
    X_test, y_test = df.loc[months == 9, feature_cols].copy(), df.loc[months == 9, TARGET].copy()

    print(
        f"Разбиение по времени -> train (март): {len(X_train)}, "
        f"val (июнь): {len(X_val)}, test (сентябрь): {len(X_test)}")

    pipeline = build_pipeline()
    print("Обучение sklearn Pipeline...")
    pipeline.fit(X_train, y_train)

    if len(X_val) > 0:
        evaluate(pipeline, X_val, y_val, "validation (июнь)")
    evaluate(pipeline, X_test, y_test, "test (сентябрь)")

    model_path = Path(os.getenv("MODEL_PATH", "/app/models/model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump(pipeline, f)

    print(f"Модель успешно сохранена в {model_path} ({model_path.stat().st_size} байт)")


if __name__ == "__main__":
    main()
