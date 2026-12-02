# -*- coding: utf-8 -*-
"""Streamlit app for car price regression."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model.pickle"
REF_YEAR = 2020

st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("Прогноз цены автомобиля")


@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year2"] = out["year"] ** 2
    out["power_per_cc"] = out["max_power"] / out["engine"].replace(0, np.nan)
    out["log_km"] = np.log1p(out["km_driven"])
    out["age"] = REF_YEAR - out["year"]
    out["torque_per_power"] = out["torque"] / out["max_power"].replace(0, np.nan)
    return out


try:
    artifact = load_artifact()
    pipe = artifact["pipeline"]
except Exception as e:
    st.error(f"Не загрузился model.pickle: {e}")
    st.stop()

st.sidebar.header("Навигация")
page = st.sidebar.radio("Раздел", ["EDA", "Инференс", "Веса модели"])

if page == "EDA":
    st.subheader("Быстрый EDA")
    st.write("Загрузите train csv или используйте демо-ссылку.")
    use_demo = st.checkbox("Взять cars_train с GitHub", value=True)
    if use_demo:
        df = pd.read_csv(
            "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
        )
    else:
        up = st.file_uploader("CSV", type=["csv"])
        df = pd.read_csv(up) if up else None

    if df is not None:
        st.write("Размер:", df.shape)
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots()
            ax.hist(df["selling_price"], bins=40, color="steelblue")
            ax.set_title("Распределение цены")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots()
            ax.scatter(df["year"], df["selling_price"], alpha=0.2, s=10)
            ax.set_title("Цена vs год")
            st.pyplot(fig)
        if "fuel" in df.columns:
            fig, ax = plt.subplots()
            df.boxplot(column="selling_price", by="fuel", ax=ax)
            plt.suptitle("")
            ax.set_title("Цена по топливу")
            st.pyplot(fig)

elif page == "Инференс":
    st.subheader("Предсказание")
    mode = st.radio("Режим", ["Ручной ввод", "CSV файл"])

    if mode == "Ручной ввод":
        brand = st.text_input("Brand / name first word", "Maruti")
        year = st.number_input("year", 1990, 2025, 2015)
        km_driven = st.number_input("km_driven", 0, 5000000, 50000)
        fuel = st.selectbox("fuel", ["Diesel", "Petrol", "CNG", "LPG"])
        seller_type = st.selectbox("seller_type", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("transmission", ["Manual", "Automatic"])
        owner = st.selectbox(
            "owner",
            ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
        )
        mileage = st.number_input("mileage", 0.0, 50.0, 20.0)
        engine = st.number_input("engine CC", 600, 5000, 1200)
        max_power = st.number_input("max_power bhp", 20.0, 400.0, 74.0)
        torque = st.number_input("torque Nm", 10.0, 1000.0, 190.0)
        max_torque_rpm = st.number_input("max_torque_rpm", 500.0, 10000.0, 2000.0)
        seats = st.selectbox("seats", ["2", "4", "5", "6", "7", "8", "9", "10", "14"], index=2)

        row = pd.DataFrame(
            [{
                "year": year,
                "km_driven": km_driven,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "torque": torque,
                "max_torque_rpm": max_torque_rpm,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "brand": brand,
                "seats": seats,
            }]
        )
        row = add_features(row)
        # pipeline expects same columns as training X_tr_fe
        if st.button("Предсказать"):
            try:
                pred = pipe.predict(row)[0]
                st.success(f"Оценка цены: {pred:,.0f}")
            except Exception as e:
                st.error(f"Не удалось предсказать: {e}")
                st.write("Ожидаемые колонки модели зависят от pickle. Для CSV режима проще.")
    else:
        up = st.file_uploader("CSV с признаками", type=["csv"])
        if up is not None:
            raw = pd.read_csv(up)
            st.write(raw.head())
            st.info(
                "CSV должен быть уже в том же формате, на котором учился FE pipeline "
                "(после парсинга чисел и с колонками brand/fuel/...)."
            )
            if st.button("Предсказать CSV"):
                try:
                    dfp = raw.copy()
                    if "name" in dfp.columns and "brand" not in dfp.columns:
                        dfp["brand"] = dfp["name"].astype(str).str.split().str[0]
                    dfp = add_features(dfp)
                    preds = pipe.predict(dfp)
                    out = dfp.copy()
                    out["predicted_price"] = preds
                    st.dataframe(out.head(20))
                    st.download_button(
                        "Скачать предсказания",
                        out.to_csv(index=False).encode("utf-8"),
                        "predictions.csv",
                    )
                except Exception as e:
                    st.error(str(e))

else:
    st.subheader("Веса модели")
    model = pipe.named_steps["model"]
    prep = pipe.named_steps["prep"]
    try:
        feature_names = prep.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(len(model.coef_))]
    coefs = pd.Series(model.coef_, index=feature_names).sort_values(key=np.abs, ascending=False)
    st.write("Топ коэффициентов по модулю")
    st.dataframe(coefs.head(30))
    fig, ax = plt.subplots(figsize=(8, 6))
    top = coefs.head(20)[::-1]
    ax.barh(top.index.astype(str), top.values)
    ax.set_title("Топ-20 весов Ridge")
    st.pyplot(fig)
    st.caption(f"R2 test из артефакта: {artifact.get('r2_test', 'n/a')}")
