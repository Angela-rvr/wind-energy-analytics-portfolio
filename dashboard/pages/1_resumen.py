# dashboard/pages/_0_resumen_ejecutivo.py
import streamlit as st
import json
import plotly.graph_objects as go
from pathlib import Path

def render():
    """Renderizar página completa del Resumen Ejecutivo"""
    
    # ============ CONFIGURACIÓN DE RUTAS ============
    DATA_ROOT = Path(__file__).parent.parent.parent / "data"
    
    # ============ CARGA DE DATOS ============
    with st.spinner("Cargando métricas clave..."):
        try:
            # 1. Cargar JSON de métricas clave
            kpi_path = DATA_ROOT / "gold/impacto_energetico/tablas/7.5_metricas_clave.json"
            if not kpi_path.exists():
                st.error(f"❌ Archivo no encontrado: {kpi_path}")
                return
            
            with open(kpi_path, 'r', encoding='utf-8') as f:
                metrics_data = json.load(f)
            
            # Extraer datos específicos
            persistence_data = metrics_data.get('persistence', {})
            ridge_data = metrics_data.get('ridge', {})
            
            # 2. Verificar imagen existente
            img_path = DATA_ROOT / "gold/impacto_energetico/graficos/7.5_metricas_clave.png"
            img_exists = img_path.exists()
            
        except Exception as e:
            st.error(f"Error al cargar datos: {str(e)}")
            return
    
    # ============ APLICAR CSS (SOLO DISEÑO) ============
    st.markdown("""
    <style>
    :root {
        --color-bg: #FAF4F5;
        --color-sidebar: #E5E4E2;
        --color-accent: #8E9BF2;
        --color-text: #294936;
        --color-secondary: #8E94E2;
    }
    
    .stApp {
        background-color: var(--color-bg);
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        color: var(--color-text);
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        font-size: 1.4rem;
        color: var(--color-secondary);
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .kpi-card {
        background-color: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border: 1px solid var(--color-sidebar);
        border-top: 5px solid var(--color-accent);
        height: 100%;
    }
    
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: var(--color-text);
        margin: 0.5rem 0;
    }
    
    .kpi-label {
        font-size: 0.95rem;
        color: #666;
        font-weight: 500;
    }
    
    .conclusion-box {
        background-color: var(--color-sidebar);
        border-radius: 12px;
        padding: 2rem;
        margin: 2rem 0;
        border-left: 6px solid var(--color-text);
    }
    
    .conclusion-text {
        font-size: 1.1rem;
        color: var(--color-text);
        line-height: 1.6;
        text-align: center;
        margin: 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # ============ SECCIÓN 1: TÍTULO ============
    st.markdown('<h1 class="main-title">Pronóstico de Viento y su Impacto Energético</h1>', unsafe_allow_html=True)
    st.markdown('<h3 class="subtitle">Evaluación del valor añadido del Machine Learning frente a persistencia</h3>', unsafe_allow_html=True)
    
    # ============ SECCIÓN 2: KPIs ============
    skill_score = ridge_data.get('skill_score_energetico_porc', 36.9)
    error_aep = ridge_data.get('delta_aep_porc', 0.09)
    mejora_vs_persistencia = ridge_data.get('mejora_vs_persistencia_porc', 84.0)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color: var(--color-accent);">Regresión Ridge</div><div class="kpi-label">Modelo Seleccionado</div></div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">+{skill_score:.1f} %</div><div class="kpi-label">Skill Score Energético</div></div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color: #B23A48;">{error_aep:.2f} %</div><div class="kpi-label">Error Energético Anual</div></div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">+{mejora_vs_persistencia:.0f} %</div><div class="kpi-label">Mejora vs Persistencia</div></div>', unsafe_allow_html=True)
    
    # ============ SECCIÓN 3: GRÁFICO / IMAGEN (Lógica Intacta) ============
    st.markdown('<div style="text-align: center; font-size: 1.3rem; font-weight: 600; color: var(--color-text); margin: 2rem 0 1.5rem 0;">Comparación de Producción Anual de Energía (AEP)</div>', unsafe_allow_html=True)
    
    if img_exists:
        st.image(str(img_path), use_container_width=True)
    else:
        # Gráfico con colores de la nueva paleta
        aep_real = persistence_data.get('aep_real_mwh', 4438.46)
        aep_persistence = persistence_data.get('aep_pred_mwh', 4463.34)
        aep_ridge = ridge_data.get('aep_pred_mwh', 4442.43)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=['Real', 'Persistencia', 'ML – Ridge'],
            y=[aep_real, aep_persistence, aep_ridge],
            marker_color=['#294936', '#E5E4E2', '#8E9BF2'],
            text=[f'{aep_real:,.0f}', f'{aep_persistence:,.0f}', f'{aep_ridge:,.0f}'],
            textposition='outside'
        ))
        
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            yaxis=dict(title='Energía [MWh/año]', gridcolor='#E5E4E2'),
            margin=dict(t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # ============ SECCIÓN 4: CONCLUSIÓN (Lógica Intacta) ============
    st.markdown('<div class="conclusion-box">', unsafe_allow_html=True)
    st.markdown("""
    <p class="conclusion-text">
    El modelo de Machine Learning basado en Regresión Ridge reduce de forma significativa
    el error energético anual frente a persistencia (+84 % de mejora), manteniendo estabilidad
    y bajo sesgo. 
    </p>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    render()