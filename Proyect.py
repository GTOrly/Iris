from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(
    page_title="Iris Species Classification",
    page_icon="🌸",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Iris.csv"
MODEL_PATH = ROOT / "iris_model.joblib"
METRICS_PATH = ROOT / "metrics.json"

FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
LABEL_MAP = {
    "Iris-setosa": "Iris setosa",
    "Iris-versicolor": "Iris versicolor",
    "Iris-virginica": "Iris virginica",
}


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["Id"], errors="ignore")
    return df


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    # Fallback: train on the fly if the artifact is missing.
    df = load_data()
    X = df[FEATURES]
    y = df["Species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", probability=True, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    return model


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def human_label(label: str) -> str:
    return LABEL_MAP.get(label, label.replace("-", " "))


def main():
    df = load_data()
    model = load_model()
    metrics = load_metrics()

    st.title("Iris Species Classification")
    st.write(
        "Clasificación de especies de iris con cuatro medidas florales y un dashboard interactivo."
    )

    st.sidebar.header("Navegación")
    section = st.sidebar.radio(
        "Ir a",
        ["Resumen", "Predicción", "Visualizaciones"],
        index=0,
    )

    if section == "Resumen":
        st.subheader("Métricas del modelo")

        if metrics:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
            c2.metric("Precision", f"{metrics['precision_macro']:.3f}")
            c3.metric("Recall", f"{metrics['recall_macro']:.3f}")
            c4.metric("F1-score", f"{metrics['f1_macro']:.3f}")

            st.caption(
                f"Entrenamiento: {metrics['train_size']} registros | Prueba: {metrics['test_size']} registros"
            )
        else:
            st.info("No se encontró el archivo de métricas. Ejecuta `train_model.py` primero.")

        st.subheader("Descripción del dataset")
        st.write(
            "El dataset contiene 150 registros, 4 variables numéricas y 3 clases balanceadas."
        )
        
        # Mostrar muestra balanceada de cada especie
        balanced_sample = df.groupby("Species").head(5)
        st.dataframe(balanced_sample, use_container_width=True)
        
        # Botón para descargar el dataset completo
        col1, col2 = st.columns([3, 1])
        with col2:
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Descargar Dataset",
                data=csv,
                file_name="Iris_complete.csv",
                mime="text/csv"
            )

        st.subheader("Distribución de clases")
        class_counts = df["Species"].value_counts().reset_index()
        class_counts.columns = ["Species", "Count"]
        fig = px.bar(class_counts, x="Species", y="Count", text="Count")
        st.plotly_chart(fig, use_container_width=True)

    elif section == "Predicción":
        st.subheader("Ingresa las medidas de la flor")

        col1, col2 = st.columns(2)
        with col1:
            sepal_length = st.number_input("Sepal length (cm)", 0.0, 10.0, 5.8, 0.1)
            sepal_width = st.number_input("Sepal width (cm)", 0.0, 10.0, 3.0, 0.1)
        with col2:
            petal_length = st.number_input("Petal length (cm)", 0.0, 10.0, 4.0, 0.1)
            petal_width = st.number_input("Petal width (cm)", 0.0, 10.0, 1.2, 0.1)

        sample = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=FEATURES,
        )

        if st.button("Predecir especie"):
            pred = model.predict(sample)[0]
            proba = model.predict_proba(sample)[0]
            classes = model.classes_
            top_idx = proba.argmax()

            st.success(f"Especie predicha: {human_label(pred)}")
            st.write("Probabilidades del modelo")
            prob_df = pd.DataFrame(
                {"Species": [human_label(c) for c in classes], "Probability": proba}
            ).sort_values("Probability", ascending=False)
            st.dataframe(prob_df, use_container_width=True)

            st.info(
                f"Clase con mayor confianza: {human_label(classes[top_idx])} ({proba[top_idx]:.2%})"
            )

            st.subheader("Posición de la nueva muestra en 3D")
            fig3d = go.Figure()

            colors = {
                "Iris-setosa": "#1f77b4",
                "Iris-versicolor": "#ff7f0e",
                "Iris-virginica": "#2ca02c",
            }

            for species, group in df.groupby("Species"):
                fig3d.add_trace(
                    go.Scatter3d(
                        x=group["SepalLengthCm"],
                        y=group["SepalWidthCm"],
                        z=group["PetalLengthCm"],
                        mode="markers",
                        marker=dict(size=5, color=colors.get(species, "gray")),
                        name=human_label(species),
                        text=group["Species"],
                    )
                )

            fig3d.add_trace(
                go.Scatter3d(
                    x=[sepal_length],
                    y=[sepal_width],
                    z=[petal_length],
                    mode="markers",
                    marker=dict(size=10, color="red", symbol="diamond"),
                    name="Nueva muestra",
                )
            )

            fig3d.update_layout(
                scene=dict(
                    xaxis_title="Sepal length",
                    yaxis_title="Sepal width",
                    zaxis_title="Petal length",
                ),
                margin=dict(l=0, r=0, b=0, t=40),
                title="Dataset + nueva muestra",
            )
            st.plotly_chart(fig3d, use_container_width=True)

    else:
        st.subheader("Visualizaciones del dataset")

        col1, col2 = st.columns(2)
        with col1:
            feature = st.selectbox("Variable para histograma", FEATURES, index=0)
            fig_hist = px.histogram(df, x=feature, color="Species", barmode="overlay", nbins=20)
            st.plotly_chart(fig_hist, use_container_width=True)

        with col2:
            corr = df[FEATURES].corr()
            fig_corr = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale="Blues",
                title="Matriz de correlación",
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        st.subheader("Matriz de dispersión")
        scatter_matrix = px.scatter_matrix(
            df,
            dimensions=FEATURES,
            color="Species",
            title="Relación entre variables",
        )
        scatter_matrix.update_traces(diagonal_visible=False)
        st.plotly_chart(scatter_matrix, use_container_width=True)

        st.subheader("Resumen estadístico")
        st.dataframe(df[FEATURES].describe().T, use_container_width=True)


if __name__ == "__main__":
    main()
