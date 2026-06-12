# dashboard/pages/3_comportamiento_temporal.py

import streamlit as st
import pandas as pd
from pathlib import Path
from PIL import Image

def render():
    """Renderizar página completa del Comportamiento Temporal del Viento"""
    
    # ============ CONFIGURACIÓN DE RUTAS ============
    BASE_PATH = Path(__file__).parent.parent.parent
    CAP4_PATH = BASE_PATH / "data" / "gold" / "eda" / "capitulo_4_report"
    
    # ============ FUNCIONES DE CARGA (Lógica Intacta) ============
    @st.cache_data
    def load_persistence_stats():
        """Cargar estadísticas de persistencia si existen"""
        stats_file = CAP4_PATH / "tablas" / "4.1_persistencia.csv"
        if stats_file.exists():
            try:
                df = pd.read_csv(stats_file)
                return df
            except Exception as e:
                st.warning(f"Error cargando estadísticas de persistencia: {e}")
        return None
    
    def load_image(image_path, caption=""):
        """Cargar y mostrar imagen con manejo de errores"""
        if image_path.exists():
            try:
                image = Image.open(image_path)
                st.image(image, caption=caption, use_container_width=True)
                return True
            except Exception as e:
                st.warning(f"Error cargando imagen {image_path.name}: {e}")
                return False
        else:
            st.warning(f"Imagen no encontrada: {image_path}")
            return False

    # ============ APLICAR CSS (PALETA NUEVA) ============
    st.markdown("""
    <style>
    :root {
        --bg-color: #FAF4F5;
        --sidebar-color: #E5E4E2;
        --accent-blue: #8E9BF2;
        --dark-green: #294936;
        --white: #FFFFFF;
    }
    
    .stApp {
        background-color: var(--bg-color);
    }
    
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--dark-green);
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .main-subtitle {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .info-box {
        background-color: var(--white);
        padding: 25px;
        border-radius: 15px;
        border: 1px solid var(--sidebar-color);
        border-top: 6px solid var(--accent-blue);
        margin-bottom: 30px;
    }
    
    .section-header {
        color: var(--dark-green);
        border-bottom: 2px solid var(--sidebar-color);
        padding-bottom: 10px;
        margin-top: 2rem;
    }

    .implication-card {
        background-color: var(--sidebar-color);
        padding: 15px;
        border-radius: 10px;
        color: var(--dark-green);
        font-size: 0.95rem;
        margin-top: 15px;
    }
    
    .conclusion-container {
        background-color: var(--dark-green);
        color: white;
        padding: 30px;
        border-radius: 15px;
        margin-top: 40px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # ============ SECCIÓN 1: ENCABEZADO ============
    st.markdown('<h1 class="main-title">Comportamiento Temporal del Viento</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Análisis de patrones temporales para justificación de modelos predictivos</p>', unsafe_allow_html=True)

    st.markdown(f"""
        <div class="info-box">
            <p style='color: #333; font-size: 1.1rem; margin-bottom:10px;'>
                <strong>¿El viento muestra patrones temporales que justifican el uso de modelos predictivos?</strong>
            </p>
            <p style='color: #666; margin:0;'>
                Analizamos la autocorrelación y los ciclos horarios para fundamentar si el Machine Learning 
                puede superar a una predicción simple basada en el estado actual.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Cargar datos
    persistence_stats = load_persistence_stats()
    

    st.markdown('<h3 class="section-header">📊 Persistencia Temporal</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Autocorrelación Lag-1")
        image1_path = CAP4_PATH / "graficos" / "4.1_persistencia_lag1.png"
        load_image(image1_path, "Relación entre velocidad actual y velocidad a +1h")
        
        if persistence_stats is not None:
            try:
                if 'persistence_score' in persistence_stats.columns:
                    val = persistence_stats['persistence_score'].iloc[0]
                    st.metric("Score de Persistencia", f"{val:.3f}")
                elif 'correlation' in persistence_stats.columns:
                    val = persistence_stats['correlation'].iloc[0]
                    st.metric("Correlación Lag-1", f"{val:.3f}")
            except: pass
    
    with col2:
        st.markdown("#### Función de Autocorrelación")
        image2_path = CAP4_PATH / "graficos" / "4.1_autocorrelacion.png"
        load_image(image2_path, "Autocorrelación para diferentes lags temporales")
        
        st.markdown("""
            <div class="implication-card">
                <strong>Implicación técnica:</strong> La autocorrelación significativa a cortos horizontes (1-6 horas) 
                indica que el viento tiene "memoria", permitiendo predicciones basadas en estados recientes.
            </div>
        """, unsafe_allow_html=True)

    # ============ SECCIÓN 3: CICLO HORARIO ============
    st.markdown('<h3 class="section-header">⏰ Ciclo Horario</h3>', unsafe_allow_html=True)
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("#### Ciclo Diario Promedio (Anual)")
        image3_path = CAP4_PATH / "graficos" / "4.2_ciclo_horario_anual.png"
        load_image(image3_path, "Comportamiento promedio por hora del día")
        st.caption("Patrón típico: Máximos diurnos (12-18h) y mínimos nocturnos.")
    
    with col4:
        image4_path = CAP4_PATH / "graficos" / "4.2_ciclo_horario_mensual.png"
        if image4_path.exists():
            st.markdown("#### Ciclo Diario por Mes")
            load_image(image4_path, "Variación estacional del ciclo diario")
        else:
            st.markdown("#### Estructura de Predictibilidad")
            st.markdown("""
                <div style='background-color: white; padding: 20px; border-radius: 12px; border: 1px solid var(--sidebar-color);'>
                    <ul style='color: #444;'>
                        <li><b>Horas pico:</b> Mayor velocidad y estabilidad</li>
                        <li><b>Transiciones:</b> Mayores desafíos de pronóstico</li>
                        <li><b>Recurrencia:</b> Los modelos pueden aprender el "reloj" del viento</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

    # ============ SECCIÓN 4: VARIABILIDAD ============
    st.markdown('<h3 class="section-header">📈 Variabilidad Intradiaria</h3>', unsafe_allow_html=True)
    
    col5, col6 = st.columns([3, 2])
    
    with col5:
        image5_path = CAP4_PATH / "graficos" / "4.3_variabilidad_intradiaria.png"
        if image5_path.exists():
            load_image(image5_path, "Variabilidad de velocidad dentro de cada día")
        else:
            st.info("Gráfico de variabilidad intradiaria no disponible")
    
    with col6:
        st.markdown(f"""
            <div style='background-color: #FFF3CD; padding: 20px; border-radius: 12px; border: 1px solid #FFE69C;'>
                <h5 style='color: #856404; margin-top:0;'>Análisis de Variabilidad</h5>
                <p style='color: #666; font-size: 0.95rem;'>
                    La variabilidad no es aleatoria; presenta una estructura dependiente del régimen horario y estacional.
                </p>
                <hr style='border: 0.5px solid #FFE69C;'>
                <p style='color: #2E2E2E; font-size: 0.9rem; margin:0;'>
                    <b>Impacto en ML:</b> Al detectar que el viento no es "ruido blanco", validamos que un modelo supervisado 
                    puede extraer valor de los datos históricos.
                </p>
            </div>
        """, unsafe_allow_html=True)

    # ============ SECCIÓN 5: CONCLUSIÓN FINAL ============
    st.markdown(f"""
        <div class="conclusion-container">
            <h3 style='margin-top:0; color: white;'>✅ Conclusión del Análisis Temporal</h3>
            <p style='font-size: 1.15rem; line-height: 1.6; opacity: 0.9;'>
                La presencia confirmada de <b>persistencia</b>, <b>ciclos horarios</b> y <b>variabilidad estructurada</b> 
                indica que el viento en este sitio no es un proceso puramente aleatorio. 
                Esto justifica plenamente la implementación de modelos de Machine Learning (como Ridge o Random Forest).
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Metadatos técnicos
    with st.expander("📋 Especificaciones Técnicas del Análisis", expanded=False):
        st.markdown("""
            - **Resolución:** 10 minutos | **Horizonte:** 1 hora.
            - **Dataset:** `wind_master_10min.parquet` (Capítulo 4).
            - **Localización:** Torre meteorológica AT60 a 80m,.
        """)

if __name__ == "__main__":
    render()