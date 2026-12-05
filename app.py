import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


st.set_page_config(
    page_title="Deserción Escolar Perú",
    page_icon="🎓",
    layout="wide"
)

BASE = Path(__file__).resolve().parent


st.markdown("""
<style>
    .stApp {
        background-color: #f1f5f9;
        color: #172b4d;
    }

    [data-testid="stSidebar"] {
        background-color: #e2e8f0;
    }

    h1, h2, h3, p, label {
        color: #172b4d;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 10px;
        border: 1px solid #cbd5e1;
    }

    [data-testid="stMetricValue"] {
        color: #174b78;
    }

    .encabezado {
        background-color: #142b43;
        padding: 30px;
        border-radius: 12px;
        margin-bottom: 25px;
    }

    .encabezado h1,
    .encabezado p {
        color: white;
    }
</style>
""", unsafe_allow_html=True)



@st.cache_data
def cargar_datos():
    return pd.read_csv(
        BASE / "dataset/desercion_escolar_peru.csv",
        dtype={"ubigeo": str},
        encoding="utf-8"
    )


@st.cache_resource
def cargar_modelos():
    clasificador = joblib.load(
        BASE / "modelos/regresion_logistica.pkl"
    )

    regresor = joblib.load(
        BASE / "modelos/random_forest_regresion.pkl"
    )

    return clasificador, regresor


df = cargar_datos()

clasificador, regresor = cargar_modelos()



st.markdown("""
<div class="encabezado">
    <p>PERÚ | EDUCACIÓN | MACHINE LEARNING</p>
    <h1>Sistema de predicción de deserción escolar</h1>
    <p>Educación secundaria 2023-2024 |
    Proyecto Final de Inteligencia Artificial</p>
</div>
""", unsafe_allow_html=True)



st.sidebar.title("🎓 Proyecto Final")

st.sidebar.markdown("**SENATI**")

st.sidebar.write(
    "Ingeniería de Software e Inteligencia Artificial"
)

pagina = st.sidebar.radio(
    "Menú de navegación",
    [
        "Inicio",
        "Realizar predicción",
        "Análisis de datos",
        "Evaluación de modelos",
        "Acerca del proyecto"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Fuente de datos: MINEDU")

st.sidebar.caption(
    "Desarrollado con Python y Streamlit"
)



if pagina == "Inicio":

    st.header("Descripción del sistema")

    st.write(
        "Esta aplicación utiliza algoritmos de "
        "Machine Learning para estimar la tasa "
        "de deserción escolar y clasificar el "
        "riesgo de deserción en los distritos "
        "del Perú."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Registros", len(df))

    col2.metric(
        "Departamentos",
        df["Departamento"].nunique()
    )

    col3.metric(
        "Desertores registrados",
        f'{df["desertor"].sum():,.0f}'
    )

    col4.metric("Modelos desarrollados", 4)

    st.subheader("Modelos seleccionados")

    c1, c2 = st.columns(2)

    with c1:
        st.info("Clasificación: Regresión Logística")
        st.write(
            "Identifica distritos con riesgo "
            "elevado de deserción escolar."
        )

    with c2:
        st.info("Regresión: Random Forest Regressor")
        st.write(
            "Estima el porcentaje de "
            "deserción escolar."
        )

    st.subheader("Objetivo del proyecto")

    st.write(
        "Aplicar técnicas de aprendizaje "
        "supervisado sobre datos reales del "
        "Perú, comparando modelos de clasificación "
        "y regresión mediante métricas de evaluación."
    )



elif pagina == "Realizar predicción":

    st.header("Predicción de deserción escolar")

    izquierda, derecha = st.columns(2)

    with izquierda:

        st.subheader("Ingresar información")

        departamento = st.selectbox(
            "Departamento",
            sorted(df["Departamento"].unique())
        )

        provincias = df.loc[
            df["Departamento"] == departamento,
            "Provincia"
        ].unique()

        provincia = st.selectbox(
            "Provincia",
            sorted(provincias)
        )

        poblacion = st.number_input(
            "Población estudiantil de referencia",
            min_value=1,
            max_value=1000000,
            value=1500,
            step=1
        )

        generar = st.button(
            "Generar predicción",
            type="primary",
            use_container_width=True
        )

    with derecha:

        st.subheader("Resultados de la predicción")

        if generar:

            entrada = pd.DataFrame({
                "Departamento": [departamento],
                "Provincia": [provincia],
                "denominador": [poblacion]
            })

            riesgo = clasificador.predict(entrada)[0]

            tasa = float(np.clip(
                regresor.predict(entrada)[0],
                0,
                100
            ))

            desertores = round(
                poblacion * tasa / 100
            )

            if riesgo == 1:
                st.warning(
                    "Clasificación: Riesgo elevado"
                )
            else:
                st.success(
                    "Clasificación: Riesgo no elevado"
                )

            st.metric(
                "Tasa de deserción estimada",
                f"{tasa:.2f}%"
            )

            st.metric(
                "Número estimado de desertores",
                desertores
            )

            st.caption(
                "El umbral experimental de riesgo "
                "elevado es del 3%."
            )

            st.info(
                "La clasificación y la regresión "
                "son modelos independientes y sus "
                "resultados pueden diferir."
            )

        else:
            st.info(
                "Ingresa los datos y presiona "
                "Generar predicción."
            )

    st.caption(
        "Estimaciones experimentales basadas en "
        "datos distritales del periodo 2023-2024. "
        "No representan un pronóstico garantizado "
        "de años futuros."
    )



elif pagina == "Análisis de datos":

    st.header("Análisis exploratorio")

    st.subheader("Dataset original")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.subheader("Estadísticas descriptivas")

    st.dataframe(
        df[
            ["desertor", "denominador", "Tasa"]
        ].describe(),
        use_container_width=True
    )

    st.subheader("Deserción por departamento")

    departamentos = (
        df.groupby("Departamento")[
            ["desertor", "denominador"]
        ].sum()
    )

    departamentos["Tasa"] = (
        departamentos["desertor"]
        / departamentos["denominador"]
    ) * 100

    st.bar_chart(
        departamentos["Tasa"].sort_values(
            ascending=False
        )
    )

    st.subheader("Distribución de la deserción")

    st.image(
        str(BASE / "resultados/distribucion_desercion.png")
    )



elif pagina == "Evaluación de modelos":

    st.header("Evaluación de Machine Learning")

    metricas_clasificacion = pd.read_csv(
        BASE / "resultados/metricas_clasificacion.csv"
    )

    metricas_regresion = pd.read_csv(
        BASE / "resultados/metricas_regresion.csv"
    )

    st.subheader("Modelos de clasificación")

    st.caption("Resultados de validación")

    st.dataframe(
        metricas_clasificacion.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.success(
        "Modelo seleccionado: Regresión Logística, "
        "por obtener el mayor F1-score."
    )

    st.image(
        str(BASE / "resultados/matrices_confusion.png")
    )

    st.subheader("Modelos de regresión")

    st.caption("Resultados de validación")

    st.dataframe(
        metricas_regresion.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.success(
        "Modelo seleccionado: Random Forest Regressor, "
        "por obtener el menor RMSE."
    )

    st.image(
        str(BASE / "resultados/comparacion_regresion.png")
    )

    st.subheader("Evaluación con datos de prueba")

    st.write("Clasificación")

    st.dataframe(
        pd.read_csv(
            BASE / "resultados/evaluacion_final_clasificacion.csv"
        ).round(4),
        hide_index=True
    )

    st.write("Regresión")

    st.dataframe(
        pd.read_csv(
            BASE / "resultados/evaluacion_final_regresion.csv"
        ).round(4),
        hide_index=True
    )



elif pagina == "Acerca del proyecto":

    st.header("Información del proyecto")

    st.markdown("""
    **Institución:** SENATI

    **Carrera:** Ingeniería de Software e Inteligencia Artificial

    **Estudiante:** Jesús Naupari Salazar

    **Tema:** Predicción de la deserción escolar
    en la educación secundaria del Perú.

    **Fuente de datos:** Ministerio de Educación del Perú.

    **Periodo analizado:** 2023-2024.

    **Tecnologías utilizadas:**

    - Python
    - Pandas y NumPy
    - Scikit-learn
    - Matplotlib y Seaborn
    - Jupyter Notebook
    - Streamlit
    - GitHub

    **Limitaciones:**

    Los modelos utilizan información geográfica
    y población estudiantil de referencia.
    No incluyen factores económicos, familiares
    o socioeducativos individuales.
    """)



st.divider()

st.caption(
    "Proyecto Final de Machine Learning | SENATI | 2026"
)
