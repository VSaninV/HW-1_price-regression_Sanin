import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="Цена автомобиля", layout="wide")


# ---------- загрузка модели и данных ----------

@st.cache_resource
def load_artifacts():
    with open(BASE_DIR / "model.pickle", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    return pd.read_csv(BASE_DIR / "cars_train_clean.csv")


art = load_artifacts()
df = load_train()

model = art["model"]
scaler = art["scaler"]
ohe = art["ohe"]
num_cols = art["num_cols"]
cat_cols = art["cat_cols"]
feature_names = art["feature_names"]
medians = art["medians"]

NEED_COLS = num_cols + cat_cols


# ---------- предобработка и прогноз ----------

def clean(X):
    """Те же шаги, что в ноутбуке: убрать единицы, заполнить пропуски медианами train."""
    X = X.copy()
    for col in ["mileage", "engine", "max_power"]:
        if X[col].dtype == object:
            X[col] = X[col].astype(str).str.extract(r"(\d+\.?\d*)", expand=False)
    for col in num_cols + ["seats"]:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(medians[col])
    X["engine"] = X["engine"].astype(int)
    X["seats"] = X["seats"].astype(int)
    return X


def predict(X):
    X = clean(X)
    num = scaler.transform(X[num_cols])
    cat = ohe.transform(X[cat_cols])
    X_ready = pd.DataFrame(np.hstack([num, cat]), columns=feature_names)
    return model.predict(X_ready)


# ---------- интерфейс ----------

st.title("Предсказание цены автомобиля")
st.write("Модель: Ridge-регрессия на числовых и категориальных признаках (R² на test = 0.646).")

tab_eda, tab_pred, tab_weights = st.tabs(["EDA", "Прогноз", "Веса модели"])

# ===== EDA =====
with tab_eda:
    st.header("Данные для обучения")
    c1, c2, c3 = st.columns(3)
    c1.metric("Машин в train", f"{len(df)}")
    c2.metric("Медианная цена", f"{df['selling_price'].median():,.0f}".replace(",", " "))
    c3.metric("Признаков", f"{len(NEED_COLS)}")

    with st.expander("Первые строки данных"):
        st.dataframe(df.head(20))

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Распределение цены")
        log_scale = st.checkbox("Логарифмическая шкала", value=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["selling_price"], bins=50, log_scale=log_scale, ax=ax)
        ax.set_xlabel("selling_price")
        st.pyplot(fig)
        st.caption("Цена сильно скошена вправо: большинство машин дешёвые, есть немного очень дорогих.")

    with col_right:
        st.subheader("Корреляции Пирсона")
        fig, ax = plt.subplots(figsize=(6, 4.6))
        sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f",
                    cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        st.pyplot(fig)
        st.caption("Сильнее всего с ценой связана мощность max_power (0.69).")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Цена и числовой признак")
        x_num = st.selectbox("Признак", num_cols, index=num_cols.index("max_power"))
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df, x=x_num, y="selling_price", alpha=0.3, s=12, ax=ax)
        st.pyplot(fig)

    with col_right:
        st.subheader("Цена по категориям")
        x_cat = st.selectbox("Категориальный признак", cat_cols)
        order = df.groupby(x_cat)["selling_price"].median().sort_values().index
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x=x_cat, y="selling_price", order=order, ax=ax)
        ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=20)
        st.pyplot(fig)

    st.subheader("Медианная цена по году выпуска")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    df.groupby("year")["selling_price"].median().plot(marker="o", ax=ax)
    ax.set_ylabel("медианная цена")
    st.pyplot(fig)

# ===== Прогноз =====
with tab_pred:
    st.header("Прогноз цены")
    mode = st.radio("Как ввести данные", ["Ввести вручную", "Загрузить CSV"], horizontal=True)

    if mode == "Ввести вручную":
        c1, c2, c3 = st.columns(3)
        with c1:
            year = st.number_input("Год выпуска", int(df["year"].min()), int(df["year"].max()), 2015)
            km_driven = st.number_input("Пробег, км", 0, 3_000_000, 60000, step=1000)
            mileage = st.number_input("Расход (mileage), kmpl", 0.0, 50.0, 19.4, step=0.1)
        with c2:
            engine = st.number_input("Объём двигателя, CC", 500, 7000, 1248, step=50)
            max_power = st.number_input("Мощность, bhp", 20.0, 500.0, 82.0, step=1.0)
            seats = st.selectbox("Мест", sorted(df["seats"].unique()), index=list(sorted(df["seats"].unique())).index(5))
        with c3:
            fuel = st.selectbox("Топливо", sorted(df["fuel"].unique()))
            seller_type = st.selectbox("Продавец", sorted(df["seller_type"].unique()))
            transmission = st.selectbox("Коробка", sorted(df["transmission"].unique()))
            owner = st.selectbox("Владелец", sorted(df["owner"].unique()))

        if st.button("Предсказать цену", type="primary"):
            one = pd.DataFrame([{
                "year": year, "km_driven": km_driven, "mileage": mileage, "engine": engine,
                "max_power": max_power, "seats": seats, "fuel": fuel, "seller_type": seller_type,
                "transmission": transmission, "owner": owner,
            }])
            price = predict(one)[0]
            st.success(f"Прогноз цены: {price:,.0f}".replace(",", " "))
            st.info("Прогноз ориентировочный: на test только около 25% прогнозов "
                    "попали в ±10% от реальной цены.")
            if price < 0:
                st.warning("Модель линейная, поэтому для очень старых или слабых машин прогноз может уйти ниже нуля.")

    else:
        st.write("Нужны столбцы: " + ", ".join(NEED_COLS) +
                 ". Можно загрузить файл в исходном формате (с kmpl, CC, bhp), лишние столбцы игнорируются.")
        file = st.file_uploader("CSV-файл с машинами", type="csv")
        if file is not None:
            data = pd.read_csv(file)
            missing = [c for c in NEED_COLS if c not in data.columns]
            if missing:
                st.error("В файле не хватает столбцов: " + ", ".join(missing))
            else:
                result = data.copy()
                result["predicted_price"] = predict(data).round(0)
                st.dataframe(result)
                st.download_button("Скачать результат", result.to_csv(index=False).encode("utf-8"),
                                   "predictions.csv", "text/csv")

# ===== Веса =====
with tab_weights:
    st.header("Веса (коэффициенты) модели")
    coefs = pd.Series(model.coef_, index=feature_names)
    top_n = st.slider("Сколько признаков показать", 5, len(coefs), len(coefs))
    coefs_top = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:top_n]

    fig, ax = plt.subplots(figsize=(8, 0.35 * top_n + 1))
    colors = ["tab:red" if v < 0 else "tab:blue" for v in coefs_top]
    ax.barh(coefs_top.index, coefs_top.values, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("вес")
    st.pyplot(fig)

    st.caption("Числовые признаки стандартизированы: вес показывает, на сколько меняется цена "
               "при росте признака на одно стандартное отклонение. Вес OneHot-признака показывает "
               "разницу в цене относительно базовой (удалённой) категории.")
    with st.expander("Таблица весов"):
        st.dataframe(coefs_top.round(0).to_frame("вес"))
