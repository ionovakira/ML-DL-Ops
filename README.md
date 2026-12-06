# MLOps Project — Inside Airbnb

Индивидуальный ML-проект: чтение данных из S3, обучение и сериализация `sklearn.pipeline.Pipeline`, а также развёртывание обучения и REST API в Docker Compose.

## Структура проекта
- `notebooks/` — Jupyter-ноутбуки (`01_training.ipynb`, `02_pipeline.ipynb`)
- `src/` — скрипты обучения (`train.py`) и сервиса предсказаний (`api.py`)
- `docker/` — `Dockerfile.train` и `Dockerfile.api`
- `compose.yaml` — оркестрация контейнеров с общим Docker volume

## Переменные окружения (S3)
Для работы с бакетом Яндекс Облака задайте переменные окружения (по образцу `.env.example`):
- `AWS_ACCESS_KEY_ID` — идентификатор статического ключа доступа
- `AWS_SECRET_ACCESS_KEY` — секретный ключ доступа
- `S3_ENDPOINT_URL` — `https://yandexcloud.net`
- `S3_BUCKET` — `mlops26-course-bucket`
- `S3_KEY` — `prepared/listings.csv`
