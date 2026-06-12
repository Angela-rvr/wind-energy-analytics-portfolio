# dashboard/app.py

import streamlit as st
from pathlib import Path


st.set_page_config(
    page_title="Panel Eólico",
    page_icon="⛅",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
    <style>
    /* Fondo principal de la aplicación */
    .stApp {
        background-color: #FAF4F5;
    }

    /* Fondo de la barra lateral (Sidebar) */
    [data-testid="stSidebar"] {
        background-color: #E5E4E2;
    }

    /* Estilo de los títulos principales */
    h1 {
        color: #294936 !important;
        font-weight: 700;
    }

    /* Estilo de los subtítulos y párrafos descriptivos */
    .main-description {
        color: #8E94E2;
        font-size: 1.1rem;
        font-weight: 500;
    }

    /* Personalización de los links/menú en la barra lateral */
    [data-testid="stSidebarNav"] span {
        color: #294936 !important;
        font-weight: 500;
    }

    /* Divisor decorativo */
    hr {
        border-top: 2px solid #8E9BF2;
    }
    </style>
    """, unsafe_allow_html=True)


BASE_PATH = Path(__file__).parent


st.markdown(
    """
    <div style="text-align:center; margin-bottom: 30px;">
        <h1>⛅ Panel Eólico</h1>
        <p class="main-description">
        Visualización y predicción del comportamiento del viento mediante Machine Learning<br>
        <span style="color:#666; font-size:0.9rem;"> Juchitán de Zaragoza, Oaxaca</span>
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


st.markdown(
    f"""
    <div style="background-color: #FFFFFF; padding: 25px; border-radius: 10px; border-left: 5px solid #8E9BF2; box-shadow: 2px 2px 10px rgba(0,0,0,0.05);">
        <h3 style="color: #294936; margin-top: 0;">Bienvenido al Sistema de Análisis</h3>
        <p style="color: #555;">Navega a través de las secciones para explorar el recurso eólico y la eficiencia de los modelos:</p>
        <ul style="color: #555;">
            <li><b>⌯⌲ Resumen:</b> Resultados clave e impacto financiero.</li>
            <li><b>⌯⌲ Contexto Eólico:</b> Análisis de la torre AT60 y distribución Weibull.</li>
            <li><b>⌯⌲ Comportamiento Temporal:</b> .</li>
            <li><b>⌯⌲ Desempeño ML:</b> Comparativa entre Ridge, Random Forest y Persistencia.</li>
            <li><b>⌯⌲ Impacto Energético:</b> </li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True
)


st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown(
    """
    <div style="text-align:center; font-size:0.85rem; color:#8E94E2; padding-bottom: 20px;">
    📍 Elaborado para el Dr. Juan Omar Lopez Marcial
    </div>
    """,
    unsafe_allow_html=True
)

st.info("Utiliza el menú lateral izquierdo para navegar por las páginas del proyecto.")


if __name__ == "__main__":
    # Esto permite ejecutar 'streamlit run app.py' directamente
    pass