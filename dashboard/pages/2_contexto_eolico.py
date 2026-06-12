import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# ============ CONFIGURACIÓN DE CONSTANTES ============
DATA_ROOT = Path(__file__).parent.parent.parent / "data"

def load_data():
    """Carga y procesa los datos necesarios para la página"""
    data = {
        "df_velocidad": pd.DataFrame(),
        "df_weibull": pd.DataFrame(),
        "histograma_path": DATA_ROOT / "gold/eda/capitulo_1_report/1_3_histogramas_mensuales_T4.png",
        "rosa_path": DATA_ROOT / "gold_intermediate/eda/capitulo_3_report/graficos/05_rosa_vientos_climatologica.png",
        "ml_exists": (DATA_ROOT / "gold/ml_ready/ws80m_ml_2010-01-01_2011-12-31.parquet").exists()
    }

    try:
        vel_path = DATA_ROOT / "gold/eda/capitulo_1_report/1_1_velocidad_media_mensual_T4.csv"
        wei_path = DATA_ROOT / "gold/eda/capitulo_1_report/1_4_parametros_weibull_T4.csv"
        
        if vel_path.exists(): data["df_velocidad"] = pd.read_csv(vel_path)
        if wei_path.exists(): data["df_weibull"] = pd.read_csv(wei_path)
    except Exception as e:
        st.error(f"Error técnico al cargar CSVs: {e}")
        
    return data

def apply_custom_css():
    """Inyecta el diseño visual con la nueva paleta"""
    st.markdown("""
    <style>
    /* Paleta: #FAF4F5 (Fondo), #E5E4E2 (Bordes/Sidebar), #8E9BF2 (Azul), #294936 (Verde), #8E94E2 (Azul Suave) */
    :root {
        --color-bg: #FAF4F5;
        --color-sidebar: #E5E4E2;
        --color-accent: #8E9BF2;
        --color-text-main: #294936;
        --color-secondary: #8E94E2;
    }
    
    .stApp {
        background-color: var(--color-bg);
    }
    
    .page-title { 
        font-size: 2.5rem; 
        font-weight: 700; 
        color: var(--color-text-main); 
        text-align: center;
        margin-bottom: 0.2rem; 
    }
    
    .page-subtitle { 
        font-size: 1.2rem; 
        color: var(--color-secondary); 
        text-align: center;
        margin-bottom: 2.5rem; 
        font-weight: 400; 
    }
    
    .chart-container { 
        background: white; 
        border-radius: 15px; 
        padding: 25px; 
        border: 1px solid var(--color-sidebar); 
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.03);
    }
    
    .chart-title { 
        font-size: 1.2rem; 
        font-weight: 600; 
        color: var(--color-text-main); 
        margin-bottom: 18px; 
        text-align: center; 
    }
    
    .metrics-section { 
        background: white; 
        border-radius: 15px; 
        padding: 30px; 
        border: 1px solid var(--color-sidebar); 
        border-top: 6px solid var(--color-accent);
        box-shadow: 0 4px 6px rgba(0,0,0,0.03);
    }
    
    .metric-item { 
        padding: 12px 0; 
        border-bottom: 1px solid #F0F0F0; 
    }
    
    .metric-item:last-child { border-bottom: none; }
    
    .metric-label { 
        font-size: 0.95rem; 
        color: #666; 
        font-weight: 500; 
    }
    
    .metric-value { 
        font-size: 1.3rem; 
        color: var(--color-text-main); 
        font-weight: 700; 
    }
    
    .metric-highlight { 
        color: var(--color-accent) !important; 
    }

    hr {
        border: 0;
        border-top: 2px solid var(--color-sidebar);
        margin: 2rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

def render_header():
    st.markdown('<h1 class="page-title">Contexto del Recurso Eólico</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Caracterización física y estadística del viento a 80 metros de altura</p>', unsafe_allow_html=True)

def render_charts(data):
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="chart-container"><div class="chart-title">Distribución de Velocidad (80m)</div>', unsafe_allow_html=True)
        if data["histograma_path"].exists():
            st.image(str(data["histograma_path"]), use_container_width=True)
        else:
            st.warning("📊 Histograma no disponible")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="chart-container"><div class="chart-title">Rosa de Vientos Climatológica</div>', unsafe_allow_html=True)
        if data["rosa_path"].exists():
            st.image(str(data["rosa_path"]), use_container_width=True)
            st.caption("Análisis intermedio validado (gold_intermediate)")
        else:
            st.warning("🧭 Rosa de vientos no disponible")
        st.markdown('</div>', unsafe_allow_html=True)

def render_metrics_panel(data):
    st.markdown('<div class="metrics-section">', unsafe_allow_html=True)
    st.markdown('<h3 style="text-align:center; font-size:1.5rem; color:#294936; margin-bottom:25px;">Métricas Clave del Sitio</h3>', unsafe_allow_html=True)
    
    v_med = data["df_velocidad"]['WS_80m_NRG_Avg'].mean() if not data["df_velocidad"].empty else 0
    
    if not data["df_weibull"].empty:
        total_n = data["df_weibull"]['n'].sum()
        k_glob = (data["df_weibull"]['k'] * data["df_weibull"]['n']).sum() / total_n
        c_glob = (data["df_weibull"]['c'] * data["df_weibull"]['n']).sum() / total_n
    else:
        k_glob, c_glob = 0, 0

    col1, col2 = st.columns(2)
    with col1:
        display_metric("Velocidad media a 80 m", f"{v_med:.2f} m/s" if v_med > 0 else "N/D")
        display_metric("Parámetros Weibull", f"k = {k_glob:.2f}, c = {c_glob:.2f} m/s" if k_glob > 0 else "N/D", True)
        display_metric("Régimen de viento", "Moderado" if 7 <= v_med < 9 else "Evaluando...")

    with col2:
        display_metric("Altura de referencia", "80 m")
        display_metric("Periodo analizado", "2010 – 2011" if data["ml_exists"] else "2011")
        display_metric("Resolución temporal", "10 minutos")
    
    st.markdown('</div>', unsafe_allow_html=True)

def display_metric(label, value, highlight=False):
    h_class = "metric-highlight" if highlight else ""
    st.markdown(f"""
        <div class="metric-item">
            <div class="metric-label">{label}</div>
            <div class="metric-value {h_class}">{value}</div>
        </div>
    """, unsafe_allow_html=True)

def render():
    """Función principal para renderizar la página"""
    apply_custom_css()
    
    with st.spinner("Sincronizando recurso eólico..."):
        data = load_data()
        
    render_header()
    render_charts(data)

    render_metrics_panel(data)
    
    st.markdown("<hr>", unsafe_allow_html=True)
    st.info("**Nota Técnica:** Los datos presentados han sido sometidos a procesos de limpieza y validación (QA/QC), asegurando que las métricas de viento reflejen fielmente el potencial energético del sitio analizado.")

if __name__ == "__main__":
    # st.set_page_config se llama normalmente en app.py, pero se mantiene para debug
    render()