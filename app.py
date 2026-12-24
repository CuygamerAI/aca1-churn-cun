# -*- coding: utf-8 -*-
"""
Proyecto Integrador ACA N.° 1 - Aprendizaje Automático (CUN)
App interactiva en Streamlit: Predicción de abandono de clientes (Churn).

Cómo ejecutar (desde la carpeta que contiene este archivo y la carpeta 'modelos/'):
    pip install -r requirements.txt
    streamlit run app.py
"""

import json
import pandas as pd
import streamlit as st
import joblib
from xgboost import XGBClassifier

# ----------------------------------------------------------------------------
# 1. Configuración de la página
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Predicción de Churn - CUN", page_icon="📉", layout="wide")

# ----------------------------------------------------------------------------
# 2. Cargar los modelos entrenados (del Paso 2). Se cachea para que sea rápido.
# ----------------------------------------------------------------------------
@st.cache_resource
def cargar_artefactos():
    # XGBoost se carga desde su formato nativo .json (portable entre versiones)
    xgb = XGBClassifier()
    xgb.load_model("modelos/xgboost_model.json")
    modelos = {
        "Random Forest": joblib.load("modelos/random_forest.joblib"),
        "XGBoost": xgb,
        "Red Neuronal (MLP)": joblib.load("modelos/red_neuronal.joblib"),
    }
    scaler = joblib.load("modelos/scaler.joblib")
    columnas = joblib.load("modelos/columnas.joblib")
    with open("modelos/esquema_entrada.json", encoding="utf-8") as f:
        esquema = json.load(f)
    return modelos, scaler, columnas, esquema

try:
    MODELOS, SCALER, COLUMNAS, ESQUEMA = cargar_artefactos()
except FileNotFoundError:
    st.error("No encontré la carpeta 'modelos/'. Corre primero el notebook del Paso 2 "
             "y deja la carpeta 'modelos/' junto a este app.py.")
    st.stop()

MODELO_RECOMENDADO = "XGBoost"  # el mejor según la evaluación del Paso 2

# Etiquetas amigables en español para el formulario
ETIQUETAS = {
    "gender": "Género", "SeniorCitizen": "¿Es adulto mayor?", "Partner": "¿Tiene pareja?",
    "Dependents": "¿Tiene personas a cargo?", "tenure": "Meses como cliente (antigüedad)",
    "PhoneService": "¿Servicio telefónico?", "MultipleLines": "¿Varias líneas?",
    "InternetService": "Tipo de internet", "OnlineSecurity": "¿Seguridad en línea?",
    "OnlineBackup": "¿Copia de seguridad?", "DeviceProtection": "¿Protección de equipo?",
    "TechSupport": "¿Soporte técnico?", "StreamingTV": "¿Streaming de TV?",
    "StreamingMovies": "¿Streaming de películas?", "Contract": "Tipo de contrato",
    "PaperlessBilling": "¿Factura electrónica?", "PaymentMethod": "Método de pago",
    "MonthlyCharges": "Pago mensual ($)", "TotalCharges": "Pago total acumulado ($)",
}

def etiqueta(col):
    return ETIQUETAS.get(col, col)

# ----------------------------------------------------------------------------
# 3. Encabezado
# ----------------------------------------------------------------------------
st.title("📉 Predicción de Abandono de Clientes (Churn)")
st.markdown(
    "Proyecto Integrador **ACA N.° 1** — Aprendizaje Automático · CUN  \n"
    "Ingresa los datos de un cliente y los **3 modelos** estimarán la probabilidad de que **se vaya**."
)
st.divider()

# ----------------------------------------------------------------------------
# 4. Formulario: construido automáticamente desde el esquema del dataset
# ----------------------------------------------------------------------------
st.subheader("🧾 Datos del cliente")
entrada = {}

with st.form("formulario_cliente"):
    cols = st.columns(3)
    campos = list(ESQUEMA["numericas"].keys()) + list(ESQUEMA["categoricas"].keys())
    for i, campo in enumerate(campos):
        c = cols[i % 3]
        if campo in ESQUEMA["numericas"]:
            info = ESQUEMA["numericas"][campo]
            # Si es una variable 0/1 (como SeniorCitizen), mostrar un selector Sí/No
            if info["min"] == 0 and info["max"] == 1:
                val = c.selectbox(etiqueta(campo), ["No", "Sí"],
                                  index=int(info["mediana"]), key=campo)
                entrada[campo] = 1 if val == "Sí" else 0
            else:
                entrada[campo] = c.number_input(
                    etiqueta(campo), min_value=float(info["min"]),
                    max_value=float(info["max"]), value=float(info["mediana"]), key=campo
                )
        else:
            opciones = ESQUEMA["categoricas"][campo]
            entrada[campo] = c.selectbox(etiqueta(campo), opciones, key=campo)

    enviar = st.form_submit_button("🔮 Predecir si el cliente se va", use_container_width=True)

# ----------------------------------------------------------------------------
# 5. Preprocesar igual que en el entrenamiento y predecir
# ----------------------------------------------------------------------------
def preparar(dic):
    """Convierte los datos del cliente al formato exacto que esperan los modelos."""
    fila = pd.DataFrame([dic])
    # One-hot SIN drop_first; luego alineamos a las columnas del entrenamiento.
    fila = pd.get_dummies(fila)
    fila = fila.reindex(columns=COLUMNAS, fill_value=0).astype(float)
    return SCALER.transform(fila)

if enviar:
    X = preparar(entrada)
    st.divider()
    st.subheader("📊 Resultado")

    resultados = {}
    for nombre, modelo in MODELOS.items():
        prob = float(modelo.predict_proba(X)[0, 1])  # probabilidad de que se vaya
        resultados[nombre] = prob

    # Tarjetas con la probabilidad de cada modelo
    cols_res = st.columns(3)
    for c, (nombre, prob) in zip(cols_res, resultados.items()):
        riesgo = "🔴 Alto riesgo" if prob >= 0.5 else "🟢 Bajo riesgo"
        extra = " ⭐ (recomendado)" if nombre == MODELO_RECOMENDADO else ""
        c.metric(f"{nombre}{extra}", f"{prob*100:.1f}%", riesgo)

    # Veredicto principal según el modelo recomendado
    prob_rec = resultados[MODELO_RECOMENDADO]
    st.divider()
    if prob_rec >= 0.5:
        st.error(f"⚠️ Según **{MODELO_RECOMENDADO}** (el mejor modelo), este cliente tiene "
                 f"**{prob_rec*100:.1f}%** de probabilidad de **irse**. "
                 "Se recomienda una acción de retención (descuento, mejor plan, contacto proactivo).")
    else:
        st.success(f"✅ Según **{MODELO_RECOMENDADO}** (el mejor modelo), este cliente tiene "
                   f"baja probabilidad de irse (**{prob_rec*100:.1f}%**). Cliente estable.")

    st.caption("Umbral de decisión: 50%. El modelo recomendado (XGBoost) fue el mejor en "
               "recall y F1 durante la evaluación del Paso 2.")

# ----------------------------------------------------------------------------
# 6. Nota al pie
# ----------------------------------------------------------------------------
st.divider()
st.caption("ACA N.° 1 · Aprendizaje Automático · Especialización en Inteligencia Artificial · CUN")
