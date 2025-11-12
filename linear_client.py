import streamlit as st
import requests
import numpy as np

# URL de la API en Render (asegúrate de que coincida exactamente con tu dominio)
URL = 'https://linear-model-serving-ylc7.onrender.com/v1/models/linear-model:predict'

# Función para enviar los datos y obtener predicciones
def predict(values):
    # Convertir los valores a float y darles forma de matriz 2D (n,1)
    try:
        x = np.array(values, dtype=np.float32).reshape(-1, 1)
    except:
        st.error("Por favor ingresa solo números separados por comas.")
        return None

    # Crear el cuerpo JSON para la petición
    payload = {'instances': x.tolist()}

    try:
        response = requests.post(URL, json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            return result.get('predictions', [])
        else:
            st.error(f"Error {response.status_code}: {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"No se pudo conectar con el servidor: {e}")
        return None


# ---- INTERFAZ DE STREAMLIT ----
st.title("🔢 Linear Model Client (CakeIturbe)")

st.write("Conecta con el modelo desplegado en Render y calcula predicciones.")

# Entrada del usuario
data = st.text_input("Introduce valores separados por coma (ejemplo: 0, 1, 2, 3, 4)")

# Botón de predicción
if st.button("Predict"):
    if data.strip() == "":
        st.warning("Por favor ingresa al menos un número.")
    else:
        # Convertir string -> lista de floats
        try:
            values = [float(x.strip()) for x in data.split(",")]
            predictions = predict(values)
            if predictions is not None:
                st.subheader("📈 Resultados:")
                for i, (x_val, pred) in enumerate(zip(values, predictions)):
                    st.write(f"{i+1}. x = {x_val} → ŷ = {pred[0]:.4f}")
        except ValueError:
            st.error("Formato inválido. Usa solo números separados por comas.")
