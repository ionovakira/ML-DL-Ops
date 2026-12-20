# MLOps Project

Полный цикл ML-проекта: чтение данных из S3, обучение и сериализация воспроизводимого `sklearn.pipeline.Pipeline`, развёртывание пакетного обучения и REST API в Docker Compose с общим volume, трекинг экспериментов в MLflow, автотесты с CI, дашборд анализа предсказаний на Streamlit и статистическое сравнение моделей.

## Описание задачи и данных
- **Задача:** регрессия — предсказание стоимости аренды жилья (`price`) по характеристикам объекта.
- **Источник данных:** S3-совместимое хранилище Яндекс Облака (`s3://mlops26-course-bucket/prepared/listings.csv`).
- **Временное разбиение (`snapshot_date`):** март 2026 (`train`), июнь 2026 (`validation`), сентябрь 2026 (`test`).
- **Признаки:**
  - числовые: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`;
  - категориальные: `neighbourhood_cleansed`, `property_type`, `room_type`.

## Структура проекта
```text
├── notebooks/
│   ├── 01_training.ipynb          # Загрузка из S3, EDA, базовое обучение и оценка метрик
│   ├── 02_pipeline.ipynb          # ColumnTransformer + Pipeline, сохранение и проверка model.pkl
│   ├── 03_mlflow.ipynb            # Трекинг экспериментов в MLflow и сравнение через search_runs()
│   └── 04_stats_comparison.ipynb  # Статистическое сравнение моделей (Bootstrap 95% ДИ, Уилкоксон, t-тест)
├── src/
│   ├── train.py                   # Скрипт пакетного обучения модели для Docker Batch
│   └── api.py                     # FastAPI-сервис предсказаний (POST /predict)
├── docker/
│   ├── Dockerfile.train           # Образ для обучения модели
│   └── Dockerfile.api             # Образ для REST API
├── tests/
│   └── test_pipeline.py           # Модульные и интеграционные тесты (pytest)
├── .github/workflows/
│   └── tests.yml                  # CI-пайплайн GitHub Actions для запуска pytest
├── sample_data/
│   ├── baseline_predictions.csv   # Базовая выборка предсказаний (июнь 2026)
│   └── new_predictions.csv        # Новая выборка предсказаний (сентябрь 2026)
├── app.py                         # Streamlit-приложение для анализа предсказаний
├── compose.yaml                   # Оркестрация сервисов train и api с общим volume
├── requirements.txt               # Зависимости Python
├── .env.example                   # Шаблон переменных окружения
└── README.md                      # Документация проекта
```

## Настройка S3 и переменных окружения
Перед запуском создайте файл `.env` в корне проекта на основе `.env.example`:

```bash
cp .env.example .env
```

Необходимые переменные в `.env`:
- `AWS_ACCESS_KEY_ID` — идентификатор статического ключа доступа S3;
- `AWS_SECRET_ACCESS_KEY` — секретный ключ доступа S3;
- `S3_ENDPOINT_URL` — `https://storage.yandexcloud.net`;
- `S3_REGION` — `ru-central1`;
- `S3_BUCKET` — `mlops26-course-bucket`;
- `S3_KEY` — `prepared/listings.csv`;
- `MODEL_PATH` — путь к сериализованному пайплайну внутри контейнеров (`/app/models/model.pkl`).

## Запуск через Docker Compose (ДЗ1)

Сборка образов, обучение модели и запуск API выполняются одной командой:

```bash
docker compose up --build
```

Порядок работы:
1. Сервис `train` подключается к S3, обучает `sklearn` Pipeline, сохраняет `model.pkl` в общий volume `model_volume` и завершается с кодом `0`.
2. Сервис `api` дожидается успешного завершения `train` (`service_completed_successfully`), загружает готовый `model.pkl` из volume и запускает сервер на порту `8000`.

### Пример запроса к API
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 4.0,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Пример ответа:
```json
{
  "predicted_price": 218.72
}
```

Интерактивная документация Swagger UI доступна по адресу: `http://localhost:8000/docs`.

## Тестирование, CI и Streamlit (ДЗ2)

### Запуск тестов (`pytest`)
```bash
pip install -r requirements.txt
PYTHONPATH=. pytest -v
```
Автоматический запуск тестов настроен в `.github/workflows/tests.yml` при каждом `push` и `pull_request` в ветку `main`.

### Запуск Streamlit-приложения
```bash
streamlit run app.py
```
В интерфейсе доступны статистика по предсказаниям, графики распределений и загрузка любого нового CSV-файла для сравнения с базовой выборкой.
