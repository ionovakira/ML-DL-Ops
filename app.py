from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Inside Airbnb — Анализ предсказаний",
    page_icon="🏠",
    layout="wide",)

st.title("🏠 Анализ предсказаний модели")
st.markdown(
    "Локальный интерфейс для анализа распределения предсказаний и сравнения "
    "**базовой (reference)** и **новой (current)** выборок.")

DEFAULT_BASELINE = Path("sample_data/baseline_predictions.csv")
DEFAULT_NEW = Path("sample_data/new_predictions.csv")

def detect_pred_column(df: pd.DataFrame) -> str:
    candidates = ["predicted_price", "prediction", "predictions", "pred", "y_pred"]
    for col in candidates:
        if col in df.columns:
            return col
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return num_cols[-1] if num_cols else df.columns[-1]

def compute_stats(series: pd.Series) -> dict:
    clean = series.dropna()
    return {
        "Количество объектов": int(len(clean)),
        "Среднее (Mean)": round(float(clean.mean()), 2),
        "Медиана (Median)": round(float(clean.median()), 2),
        "Стд. отклонение (Std)": round(float(clean.std()), 2),
        "25% квантиль (Q25)": round(float(clean.quantile(0.25)), 2),
        "75% квантиль (Q75)": round(float(clean.quantile(0.75)), 2),
        "Минимум": round(float(clean.min()), 2),
        "Максимум": round(float(clean.max()), 2),}

st.sidebar.header("1. Загрузка выборок (CSV)")
baseline_file = st.sidebar.file_uploader(
    "Базовая выборка (CSV)", type=["csv"], key="baseline")
new_file = st.sidebar.file_uploader(
    "Новая выборка для проверки (CSV)", type=["csv"], key="new")

if baseline_file is not None:
    baseline_df = pd.read_csv(baseline_file)
    baseline_name = baseline_file.name
elif DEFAULT_BASELINE.exists():
    baseline_df = pd.read_csv(DEFAULT_BASELINE)
    baseline_name = "baseline_predictions.csv (июнь 2026)"
else:
    st.warning("Загрузите CSV-файл базовой выборки в боковой панели.")
    st.stop()

if new_file is not None:
    new_df = pd.read_csv(new_file)
    new_name = new_file.name
elif DEFAULT_NEW.exists():
    new_df = pd.read_csv(DEFAULT_NEW)
    new_name = "new_predictions.csv (сентябрь 2026)"
else:
    st.warning("Загрузите CSV-файл новой выборки в боковой панели.")
    st.stop()

st.sidebar.header("2. Настройка колонок и фильтров")
default_base_col = detect_pred_column(baseline_df)
base_pred_col = st.sidebar.selectbox(
    "Колонка предсказаний (базовая)",
    options=baseline_df.columns.tolist(),
    index=baseline_df.columns.get_loc(default_base_col),)

default_new_col = detect_pred_column(new_df)
new_pred_col = st.sidebar.selectbox(
    "Колонка предсказаний (новая)",
    options=new_df.columns.tolist(),
    index=new_df.columns.get_loc(default_new_col),)

clip_outliers = st.sidebar.checkbox(
    "Обрезать верхний 1% выбросов на графиках (99-й перцентиль)", value=True)

base_preds = pd.to_numeric(baseline_df[base_pred_col], errors="coerce").dropna()
new_preds = pd.to_numeric(new_df[new_pred_col], errors="coerce").dropna()

# --- Блок 1: Ключевые метрики и сдвиг ---
st.subheader("Сводка по выборкам и сдвиг распределений")
col1, col2, col3, col4 = st.columns(4)

mean_diff = float(new_preds.mean() - base_preds.mean())
median_diff = float(new_preds.median() - base_preds.median())

col1.metric("Объектов в базовой выборке", f"{len(base_preds):,}")
col2.metric("Объектов в новой выборке", f"{len(new_preds):,}")
col3.metric(
    "Среднее предсказание (новая)",
    f"{new_preds.mean():.2f}",
    delta=f"{mean_diff:+.2f} к базовой",)
col4.metric(
    "Медиана предсказаний (новая)",
    f"{new_preds.median():.2f}",
    delta=f"{median_diff:+.2f} к базовой",)

stats_df = pd.DataFrame(
    {
        f"Базовая ({baseline_name})": compute_stats(base_preds),
        f"Новая ({new_name})": compute_stats(new_preds),})
st.dataframe(stats_df, use_container_width=True)

# --- Блок 2: Визуализации ---
st.subheader("Визуальное сравнение распределений предсказаний")

if clip_outliers and len(base_preds) > 0 and len(new_preds) > 0:
    upper_bound = float(max(base_preds.quantile(0.99), new_preds.quantile(0.99)))
    base_plot = base_preds[base_preds <= upper_bound]
    new_plot = new_preds[new_preds <= upper_bound]
else:
    base_plot = base_preds
    new_plot = new_preds

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Histogram(
            x=base_plot,
            name="Базовая выборка",
            histnorm="probability density",
            opacity=0.6,
            nbinsx=40,))
    fig_hist.add_trace(
        go.Histogram(
            x=new_plot,
            name="Новая выборка",
            histnorm="probability density",
            opacity=0.6,
            nbinsx=40,))
    fig_hist.update_layout(
        title="1. Плотность распределения предсказаний (Histogram)",
        xaxis_title="Предсказанная цена",
        yaxis_title="Плотность вероятности",
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),)
    st.plotly_chart(fig_hist, use_container_width=True)

with chart_col2:
    box_df = pd.concat(
        [
            pd.DataFrame({"Выборка": "Базовая", "Предсказание": base_plot}),
            pd.DataFrame({"Выборка": "Новая", "Предсказание": new_plot}),],
        ignore_index=True,)
    fig_box = px.box(
        box_df,
        x="Выборка",
        y="Предсказание",
        color="Выборка",
        title="2. Сравнение квантилей и разброса (Boxplot)",)
    fig_box.update_layout(showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)

# Дополнительная визуализация по разрезу признаков
if "room_type" in new_df.columns and "room_type" in baseline_df.columns:
    st.subheader("3. Среднее предсказание по типам жилья (room_type)")
    base_grp = (
        baseline_df.groupby("room_type")[base_pred_col]
        .mean()
        .reset_index()
        .assign(Выборка="Базовая")
        .rename(columns={base_pred_col: "Среднее предсказание"}))
    new_grp = (
        new_df.groupby("room_type")[new_pred_col]
        .mean()
        .reset_index()
        .assign(Выборка="Новая")
        .rename(columns={new_pred_col: "Среднее предсказание"}))
    grp_df = pd.concat([base_grp, new_grp], ignore_index=True)
    fig_bar = px.bar(
        grp_df,
        x="room_type",
        y="Среднее предсказание",
        color="Выборка",
        barmode="group",
        title="Сравнение средних предсказаний по категориям room_type",)
    st.plotly_chart(fig_bar, use_container_width=True)

with st.expander("Предпросмотр первых строк новой выборки"):
    st.dataframe(new_df.head(10), use_container_width=True)
