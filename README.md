# ACA 1 — Predicción de abandono de clientes (Churn)

Aplicación de demostración con Random Forest, XGBoost y MLP previamente entrenados.

## Publicación en Streamlit Community Cloud
1. Extrae este ZIP. Sube sus archivos y la carpeta `modelos/` (sin cambiar su estructura) a la raíz de un repositorio GitHub. No subas el ZIP como único archivo.
2. En https://share.streamlit.io crea una aplicación desde ese repositorio.
3. Selecciona la rama `main` y el archivo principal `app.py`. En Advanced settings selecciona Python 3.12.
4. Define un subdominio disponible y pulsa Deploy.

## Notas
El archivo `modelos/random_forest.joblib` está comprimido con gzip sin pérdida; joblib reconoce el formato automáticamente. No se han modificado los parámetros de los modelos. El conjunto original de datos y los notebooks no se necesitan para ejecutar esta aplicación y se han omitido.

## Ejecución local (Python 3.12)
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
