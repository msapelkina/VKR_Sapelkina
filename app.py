from datetime import datetime, timezone
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
import tensorflow as tf
import os

# 1. Список и строгий порядок входных признаков
FEATURE_NAMES = [
    "Соотношение матрица-наполнитель",
    "Плотность, кг/м3",
    "модуль упругости, ГПа",
    "Количество отвердителя, м.%",
    "Содержание эпоксидных групп,%_2",
    "Температура вспышки, С_2",
    "Поверхностная плотность, г/м2",
    "Потребление смолы, г/м2",
    "Угол нашивки, град",
    "Шаг нашивки",
    "Плотность нашивки"
]

# Средние значения из X_train для удобного заполнения формы по умолчанию
DEFAULT_VALUES = {
    "Соотношение матрица-наполнитель": 2.93,
    "Плотность, кг/м3": 1975.74,
    "модуль упругости, ГПа": 739.92,
    "Количество отвердителя, м.%": 110.57,
    "Содержание эпоксидных групп,%_2": 22.24,
    "Температура вспышки, С_2": 285.88,
    "Поверхностная плотность, г/м2": 482.73,
    "Потребление смолы, г/м2": 218.42,
    "Угол нашивки, град": 0,
    "Шаг нашивки": 6.90,
    "Плотность нашивки": 57.15
}

# Допустимые физические диапазоны (min_val, max_val, step) для непрерывных признаков
FEATURE_LIMITS = { 
    "Соотношение матрица-наполнитель": (0.1, 10.0, 0.1), 
    "Плотность, кг/м3": (1500.0, 2500.0, 10.0), 
    "модуль упругости, ГПа": (0.0, 2000.0, 10.0), 
    "Количество отвердителя, м.%": (10.0, 250.0, 1.0), 
    "Содержание эпоксидных групп,%_2": (10.0, 40.0, 0.5),
    "Температура вспышки, С_2": (50.0, 450.0, 5.0), 
    "Поверхностная плотность, г/м2": (0.0, 1500.0, 10.0), 
    "Потребление смолы, г/м2": (10.0, 500.0, 5.0), 
    "Шаг нашивки": (0.0, 20.0, 0.5), 
    "Плотность нашивки": (0.0, 120.0, 1.0), 
}

@st.cache_resource
def load_models():
    """Загружает обученные модели и скейлер из папки app_assets."""
    scaler_ml = joblib.load("app_assets/scaler_ml.joblib")
    model_y1 = joblib.load("app_assets/model_y1_lr.joblib")
    model_y2 = joblib.load("app_assets/model_y2_lr.joblib")
    model_y3 = tf.keras.models.load_model("app_assets/model_y3_mlp.keras")
    return scaler_ml, model_y1, model_y2, model_y3

def get_metrics_data():
    """Загружает актуальные таблицы метрик из CSV-файлов в папке app_assets."""
    def _read_csv(path):
        if os.path.exists(path):
            return pd.read_csv(path)
        return pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2", "MAPE (%)"])

    df_y1 = _read_csv("app_assets/metrics_y1.csv")
    df_y2 = _read_csv("app_assets/metrics_y2.csv")
    df_y3 = _read_csv("app_assets/metrics_y3.csv")

    return df_y1, df_y2, df_y3

def render_engineer_view(scaler_ml, model_y1, model_y2, model_y3):
    """Интерфейс роли 1: Инженер-технолог (прогнозирование свойств композита)."""
    st.header("🧪 Прогнозирование свойств композиционных материалов")
    st.markdown(
        "Введите технологические параметры композита для расчёта **модуля упругости**, "
        "**прочности при растяжении** и рекомендованного **соотношения матрица-наполнитель**."
    )

    with st.form("composite_prediction_form"):
        st.subheader("Входные параметры материала")
        col1, col2 = st.columns(2)
        user_inputs = {}

        for idx, feature in enumerate(FEATURE_NAMES):
            target_col = col1 if idx < 5 else col2
            with target_col:
                if feature == "Угол нашивки, град":
                    # Дискретный выбор строго из допустимых в датасете значений: 0° или 90°
                    user_inputs[feature] = st.selectbox(
                        label=feature,
                        options=[0.0, 90.0],
                        index=0,  # По умолчанию 0.0° (вместо некорректного 45.25°)
                        help="Доступны только два дискретных направления: 0° и 90°."
                    )
                else:
                    min_v, max_v, step_v = FEATURE_LIMITS.get(feature, (0.0, 10000.0, 0.1))
                    # Гарантируем, что значение по умолчанию попадает в заданный интервал
                    default_v = float(np.clip(DEFAULT_VALUES[feature], min_v, max_v))
                    user_inputs[feature] = st.number_input(
                        label=f"{feature} [{min_v} – {max_v}]",
                        min_value=min_v,
                        max_value=max_v,
                        value=default_v,
                        step=step_v,
                        format="%.2f",
                    )

        submitted = st.form_submit_button(
            "🚀 Рассчитать показатели композита", 
            type="primary", 
            use_container_width=True
        )
  
    if not submitted:
        return

    input_df = pd.DataFrame([user_inputs])[FEATURE_NAMES]
    input_scaled_ml = scaler_ml.transform(input_df)

    pred_y1 = float(model_y1.predict(input_scaled_ml)[0])
    pred_y2 = float(model_y2.predict(input_scaled_ml)[0])

    # Для нейросети (y3) убираем целевой признак "Соотношение матрица-наполнитель"
    input_y3 = input_df.drop(columns=["Соотношение матрица-наполнитель"])
    pred_y3 = float(model_y3.predict(input_y3.to_numpy(), verbose=0)[0][0])

    st.success("Расчёт успешно выполнен лучшими обученными моделями!")

    # Динамически берём названия лучших моделей из первых строк отсортированных CSV-таблиц (исключая константные Dummy)
    df_y1, df_y2, df_y3 = get_metrics_data()

    df_y1_ml = df_y1[~df_y1["Model"].str.startswith("Dummy")]
    df_y2_ml = df_y2[~df_y2["Model"].str.startswith("Dummy")]
    df_y3_nn = df_y3[~df_y3["Model"].str.startswith("Dummy")]

    best_y1_name = df_y1_ml.iloc[0]["Model"] if not df_y1_ml.empty else "LinearRegression"
    best_y2_name = df_y2_ml.iloc[0]["Model"] if not df_y2_ml.empty else "LinearRegression"
    best_y3_name = df_y3_nn.iloc[0]["Model"] if not df_y3_nn.empty else "Linear (однослойный персептрон)"

    cards_html = f"""
    <div style="display: flex; gap: 18px; margin: 15px 0 25px 0; flex-wrap: wrap;">
        <div style="flex: 1; min-width: 240px; background-color: #f0f8ff; border-left: 5px solid #1f77b4; padding: 18px 20px; border-radius: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.06);">
            <div style="font-size: 15px; font-weight: 600; color: #334155; line-height: 1.35;">Модуль упругости при растяжении</div>
            <div style="font-size: 30px; font-weight: 700; color: #1f77b4; margin: 10px 0 6px 0;">{pred_y1:.2f} ГПа</div>
            <div style="font-size: 12px; color: #64748b;">Алгоритм: {best_y1_name}</div>
        </div>
        <div style="flex: 1; min-width: 240px; background-color: #f3faf5; border-left: 5px solid #2ca02c; padding: 18px 20px; border-radius: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.06);">
            <div style="font-size: 15px; font-weight: 600; color: #334155; line-height: 1.35;">Прочность при растяжении</div>
            <div style="font-size: 30px; font-weight: 700; color: #2ca02c; margin: 10px 0 6px 0;">{pred_y2:.2f} МПа</div>
            <div style="font-size: 12px; color: #64748b;">Алгоритм: {best_y2_name}</div>
        </div>
        <div style="flex: 1; min-width: 240px; background-color: #faf5ff; border-left: 5px solid #9467bd; padding: 18px 20px; border-radius: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.06);">
            <div style="font-size: 15px; font-weight: 600; color: #334155; line-height: 1.35;">Соотношение матрица-наполнитель</div>
            <div style="font-size: 30px; font-weight: 700; color: #9467bd; margin: 10px 0 6px 0;">{pred_y3:.3f}</div>
            <div style="font-size: 12px; color: #64748b;">Нейросеть: {best_y3_name}</div>
        </div>
    </div>
    """
    
    st.markdown(cards_html, unsafe_allow_html=True)

    report_df = input_df.copy()
    report_df.insert(0, "Дата_расчёта_UTC", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))
    report_df["Прогноз_Модуль_упругости_ГПа"] = round(pred_y1, 3)
    report_df["Прогноз_Прочность_МПа"] = round(pred_y2, 3)
    report_df["Рекомендация_Матрица_наполнитель"] = round(pred_y3, 4)

    st.download_button(
        label="📥 Скачать протокол расчёта (CSV)",
        data=report_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="composite_prediction_report.csv",
        mime="text/csv",
    )

def render_admin_view(model_y1, model_y2):
    """Интерфейс роли 2: Панель администратора (сравнение всех исследованных моделей)."""
    st.header("📊 Панель администратора: мониторинг и метрики моделей")
    df_y1, df_y2, df_y3 = get_metrics_data()

    fmt_dict = {"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}", "MAPE (%)": "{:.3f}"}
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "1️⃣ Модуль упругости (y1)",
        "2️⃣ Прочность при растяжении (y2)",
        "3️⃣ Нейросеть: Матрица-наполнитель (y3)",
        "📈 Влияние признаков (Коэффициенты)",
    ])

    with tab1:
        st.subheader("Сравнение алгоритмов ML для прогноза модуля упругости")
        if df_y1.empty:
            st.warning("⚠️ Файл `app_assets/metrics_y1.csv` не найден. Запустите ноутбук обучения ML.")
        else:
            df_y1_ml = df_y1[~df_y1["Model"].str.startswith("Dummy")]
            best_y1 = df_y1_ml.iloc[0] if not df_y1_ml.empty else df_y1.iloc[0]
            st.info(
                f"🏆 **Лучшая модель (по 10-Fold CV):** `{best_y1['Model']}` "
                f"(Test MAE = {best_y1['MAE']:.3f}, Test RMSE = {best_y1['RMSE']:.3f}, R² = {best_y1['R2']:.3f})"
            )
            st.markdown(df_y1.style.format(fmt_dict).hide(axis="index").to_html(), unsafe_allow_html=True)

        fig_y1 = px.bar(
            df_y1.sort_values("RMSE", ascending=False),
            x="RMSE",
            y="Model",
            orientation="h",
            text="RMSE",
            color="RMSE",
            color_continuous_scale="Teal_r",
            title="Сравнение ошибки RMSE по моделям (чем меньше, тем лучше)",
        )
        fig_y1.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(fig_y1, use_container_width=True)

    with tab2:
        st.subheader("Сравнение алгоритмов ML для прогноза прочности при растяжении")
        if df_y2.empty:
            st.warning("⚠️ Файл `app_assets/metrics_y2.csv` не найден. Запустите ноутбук обучения ML.")
        else:
            df_y2_ml = df_y2[~df_y2["Model"].str.startswith("Dummy")]
            best_y2 = df_y2_ml.iloc[0] if not df_y2_ml.empty else df_y2.iloc[0]
            st.info(
                f"🏆 **Лучшая модель (по 10-Fold CV):** `{best_y2['Model']}` "
                f"(Test MAE = {best_y2['MAE']:.3f}, Test RMSE = {best_y2['RMSE']:.3f}, R² = {best_y2['R2']:.3f})"
            )
            st.markdown(df_y2.style.format(fmt_dict).hide(axis="index").to_html(), unsafe_allow_html=True)

        fig_y2 = px.bar(
            df_y2.sort_values("RMSE", ascending=False),
            x="RMSE",
            y="Model",
            orientation="h",
            text="RMSE",
            color="RMSE",
            color_continuous_scale="Blues_r",
            title="Сравнение ошибки RMSE по моделям (чем меньше, тем лучше)",
        )
        fig_y2.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        st.plotly_chart(fig_y2, use_container_width=True)

    with tab3:
        st.subheader("Сравнение архитектур искусственных нейронных сетей (Keras / TensorFlow)")
        if df_y3.empty:
            st.warning("⚠️ Файл `app_assets/metrics_y3.csv` не найден. Запустите ноутбук обучения нейросетей.")
        else:
            df_y3_nn = df_y3[~df_y3["Model"].str.startswith("Dummy")]
            best_y3 = df_y3_nn.loc[df_y3_nn["MAE"].idxmin()] if not df_y3_nn.empty else df_y3.loc[df_y3["MAE"].idxmin()]
            st.info(
                f"🏆 **Лучшая архитектура:** `{best_y3['Model']}` "
                f"(Test MAE = {best_y3['MAE']:.3f}, Test RMSE = {best_y3['RMSE']:.3f}, R² = {best_y3['R2']:.3f})"
            )
            st.markdown(df_y3.style.format(fmt_dict).hide(axis="index").to_html(), unsafe_allow_html=True)

        fig_y3 = px.bar(
            df_y3.sort_values("MAE", ascending=False),
            x="MAE",
            y="Model",
            orientation="h",
            text="MAE",
            color="MAE",
            color_continuous_scale="Purples_r",
            title="Сравнение средней абсолютной ошибки MAE по архитектурам нейросети",
        )
        fig_y3.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(fig_y3, use_container_width=True)

    with tab4:
        st.subheader("Важность признаков лучших моделей (по итогам 10-Fold CV)")
        col_c1, col_c2 = st.columns(2)

        def render_model_importance(model, title_str, container, csv_fallback_path=None):
            with container:
                if csv_fallback_path and os.path.exists(csv_fallback_path):
                    df_imp = pd.read_csv(csv_fallback_path)
                    x_label = "Permutation Importance"
                    df_imp = df_imp.rename(columns={"Важность": x_label}).sort_values(by=x_label, ascending=True)
                elif hasattr(model, "coef_"):
                    vals = model.coef_.ravel()
                    x_label = "Коэффициент регрессии"
                    df_imp = pd.DataFrame({"Признак": FEATURE_NAMES, x_label: vals}).sort_values(by=x_label, ascending=True)
                elif hasattr(model, "feature_importances_"):
                    vals = model.feature_importances_
                    x_label = "Важность признака (Gini)"
                    df_imp = pd.DataFrame({"Признак": FEATURE_NAMES, x_label: vals}).sort_values(by=x_label, ascending=True)
                else:
                    st.info(
                        f"Файл `{csv_fallback_path}` не найден. Запустите ячейку сохранения важности признаков в ноутбуке ML."
                    )
                    return

                fig_imp = px.bar(
                    df_imp,
                    x=x_label,
                    y="Признак",
                    orientation="h",
                    color=x_label,
                    color_continuous_scale="Teal",
                    title=title_str,
                )
                fig_imp.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_imp, use_container_width=True)

        render_model_importance(
            model_y1,
            f"Модуль упругости (y1) — {type(model_y1).__name__}",
            col_c1,
            csv_fallback_path="app_assets/feature_importance_y1.csv",
        )
        render_model_importance(
            model_y2,
            f"Прочность при растяжении (y2) — {type(model_y2).__name__}",
            col_c2,
        )
        
def main():
    st.set_page_config(
        page_title="ВКР Data Science — Прогнозирование свойств композитов",
        page_icon="🧪",
        layout="wide",
    )

    # Подгружаем актуальные названия лучших моделей из таблиц метрик (исключая константные Dummy)
    df_y1, df_y2, df_y3 = get_metrics_data()

    df_y1_ml = df_y1[~df_y1["Model"].str.startswith("Dummy")]
    df_y2_ml = df_y2[~df_y2["Model"].str.startswith("Dummy")]
    df_y3_nn = df_y3[~df_y3["Model"].str.startswith("Dummy")]
    
    best_y1_name = df_y1_ml.iloc[0]["Model"] if not df_y1_ml.empty else "LinearRegression"
    best_y2_name = df_y2_ml.iloc[0]["Model"] if not df_y2_ml.empty else "LinearRegression"
    best_y3_name = df_y3_nn.iloc[0]["Model"] if not df_y3_nn.empty else "Linear (однослойный персептрон)"

    st.sidebar.title("🧭 Навигация")
    role = st.sidebar.radio(
        "Выберите режим работы:",
        options=["Инженер-технолог (Прогноз)", "Администратор (Метрики моделей)"],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Стек моделей ВКР (лучшие):**\n"
        f"- `y1`: {best_y1_name}\n"
        f"- `y2`: {best_y2_name}\n"
        f"- `y3`: {best_y3_name}"
    )

    try:
        scaler_ml, model_y1, model_y2, model_y3 = load_models()
    except Exception as e:
        st.error(
            f"Не удалось загрузить модели из папки `app_assets/`. "
            f"Убедитесь, что все 4 файла сохранены рядом с `app.py`.\n\nОшибка: {e}"
        )
        return

    if role == "Инженер-технолог (Прогноз)":
        render_engineer_view(scaler_ml, model_y1, model_y2, model_y3)
    else:
        render_admin_view(model_y1, model_y2)

if __name__ == "__main__":
    main()