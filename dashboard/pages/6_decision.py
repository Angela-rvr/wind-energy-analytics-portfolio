# dashboard/pages/6_decision.py

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import sys
import plotly.graph_objects as go

# Añadir el directorio raíz al path
sys.path.append(str(Path(__file__).parent.parent.parent))

def render():
    """Renderizar página de Decisión Técnica con diseño unificado"""
    
    # ============ CONFIGURACIÓN VISUAL (CSS) ============
    st.markdown("""
    <style>
    :root {
        --bg-color: #FAF4F5;
        --accent-blue: #8E9BF2;
        --dark-green: #294936;
        --white: #FFFFFF;
        --soft-gray: #E5E4E2;
        --success-bg: #d4edda;
        --danger-bg: #f8d7da;
        --baseline-bg: #e9ecef;
    }
    .stApp { background-color: var(--bg-color); }
    .main-title { font-size: 2.2rem; font-weight: 700; color: var(--dark-green); text-align: center; margin-bottom: 0.5rem; }
    .main-subtitle { font-size: 1.1rem; color: #666; text-align: center; margin-bottom: 2rem; }
    
    .decision-card {
        background-color: var(--white);
        padding: 25px;
        border-radius: 15px;
        border: 1px solid var(--soft-gray);
        margin-bottom: 20px;
    }
    .recommendation-box {
        background-color: #e6f3ff;
        padding: 25px;
        border-radius: 12px;
        border-left: 6px solid var(--accent-blue);
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<h1 class="main-title">Decisión Técnica: Selección del Modelo</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Integración de resultados predictivos </p>', unsafe_allow_html=True)

    BASE_PATH = Path(__file__).parent.parent.parent

    # ============ CARGA DE DATOS (Lógica Intacta) ============
    @st.cache_data
    def load_ml_metrics():
        metrics_path = BASE_PATH / "data" / "gold" / "ml_results" / "metrics"
        models_data = {}
        model_files = {
            'Persistence': metrics_path / "persistence_metrics.csv",
            'Ridge': metrics_path / "ridge_metrics.csv",
            'Random Forest': metrics_path / "random_forest_metrics.csv"
        }
        for model_name, file_path in model_files.items():
            if file_path.exists():
                df = pd.read_csv(file_path)
                test_data = df[df['set'] == 'test'].iloc[0].to_dict()
                train_data = df[df['set'] == 'train'].iloc[0].to_dict()
                overfitting = train_data['r2'] - test_data['r2']
                skill = test_data.get('skill_score', 0.0)
                models_data[model_name] = {
                    'rmse_test': test_data['rmse'], 'r2_test': test_data['r2'],
                    'skill_score': skill if not pd.isna(skill) else 0.0,
                    'overfitting_r2': overfitting, 'mae_test': test_data['mae']
                }
        return models_data

    @st.cache_data
    def load_energy_metrics():
        metrics_file = BASE_PATH / "data" / "gold" / "impacto_energetico" / "tablas" / "7.5_metricas_clave.json"
        if not metrics_file.exists(): return None
        with open(metrics_file, 'r') as f:
            return json.load(f)

    ml_metrics = load_ml_metrics()
    energy_metrics = load_energy_metrics()

    if not ml_metrics or not energy_metrics:
        st.error("Error al cargar las métricas necesarias.")
        return

    # ============ 1. TABLA DE DECISIÓN TÉCNICA ============
    st.markdown("### 📊 Matriz de Comparación Final")
    
    table_data = []
    for model_name in ['Persistence', 'Ridge', 'Random Forest']:
        if model_name not in ml_metrics: continue
        ml_d = ml_metrics[model_name]
        m_key = model_name.lower().replace(" ", "_")
        
        # Lógica de extracción de energía (intacta)
        if m_key in energy_metrics:
            en_d = energy_metrics[m_key]
            err_aep = en_d.get('delta_aep_porc', 0)
            mejora = en_d.get('mejora_vs_persistencia_porc', 0)
        elif model_name == 'Persistence':
            en_d = energy_metrics.get('persistence', {})
            err_aep = en_d.get('delta_aep_porc', 0)
            mejora = 0
        else:
            err_aep = 0; mejora = 0

        decision = 'Baseline' if model_name == 'Persistence' else ('Recomendado' if model_name == 'Ridge' else 'No recomendado')
        
        table_data.append({
            'Modelo': model_name,
            'RMSE (m/s)': f"{ml_d['rmse_test']:.3f}",
            'R² Test': f"{ml_d['r2_test']:.3f}",
            'Skill Score': f"{ml_d['skill_score']:.3f}" if ml_d['skill_score'] != 0 else 'Baseline',
            'Overfitting': f"{ml_d['overfitting_r2']:.3f}",
            'Error AEP': f"{err_aep:.2f}%",
            'Estatus': decision
        })

    df_decision = pd.DataFrame(table_data)
    
    def style_rows(row):
        if row['Estatus'] == 'Recomendado': return ['background-color: #d4edda'] * len(row)
        if row['Estatus'] == 'No recomendado': return ['background-color: #f8d7da'] * len(row)
        return [''] * len(row)

    st.dataframe(df_decision.style.apply(style_rows, axis=1), use_container_width=True, hide_index=True)

    st.markdown("---")

    # ============ 2. COMPARATIVA POR RÉGIMEN Y RESUMEN ============
    c1, c2 = st.columns([3, 2])

    with c1:
        st.markdown("### 📈 Error Energético vs Baseline")
        ridge_reg = energy_metrics['ridge'].get('eficiencia_regimen', {})
        pers_reg = energy_metrics['persistence'].get('eficiencia_regimen', {})
        
        if ridge_reg:
            names = [n.capitalize() for n in ridge_reg.keys()]
            r_err = [d['error_porcentaje'] for d in ridge_reg.values()]
            p_err = [pers_reg[n]['error_porcentaje'] for n in ridge_reg.keys()]

            fig = go.Figure()
            fig.add_trace(go.Bar(name='Persistencia', x=names, y=p_err, marker_color='#6c757d'))
            fig.add_trace(go.Bar(name='Ridge ML', x=names, y=r_err, marker_color='#8E9BF2'))
            fig.update_layout(barmode='group', plot_bgcolor='white', height=350, margin=dict(t=10))
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("### 📋 Resumen Energético")
        en_rows = []
        for k in ['persistence', 'ridge']:
            d = energy_metrics[k]
            name = 'Persistencia' if k == 'persistence' else 'Ridge'
            en_rows.append({
                'Modelo': name,
                'AEP Real (MWh)': f"{d.get('aep_real_mwh', 0):,.0f}",
                'AEP Pred (MWh)': f"{d.get('aep_pred_mwh', 0):,.0f}",
                'Pérdidas (MWh)': f"{d.get('perdidas_mwh', 0):.1f}"
            })
        st.table(pd.DataFrame(en_rows))

    # ============ 3. RECOMENDACIÓN TÉCNICA FINAL ============
    st.markdown("---")
    st.markdown(f"""
    <div class="recommendation-box">
        <h3 style='color: var(--dark-green); margin-top: 0;'>🎯 Modelo Seleccionado: Ridge Regression</h3>
        <p style='font-size: 1.1rem; color: #333;'>
            Tras la evaluación cruzada de métricas de Machine Learning e impacto en generación, se determina que 
            <b>Ridge Regression</b> es la solución óptima.
        </p>
        <div style='display: flex; gap: 20px; margin-top: 15px;'>
            <div style='flex: 1; background: rgba(255,255,255,0.5); padding: 15px; border-radius: 8px;'>
                <h4 style='margin-top:0; color: var(--dark-green);'>✅ Fortalezas</h4>
                <ul style='font-size: 0.95rem; margin-bottom:0;'>
                    <li><b>Generalización:</b> Mínimo overfitting (ΔR²: 0.054).</li>
                    <li><b>Eficiencia:</b> Mejora del error AEP en +84%.</li>
                    <li><b>Robustez:</b> Mejor desempeño en vientos altos (>12 m/s).</li>
                </ul>
            </div>
            <div style='flex: 1; background: rgba(255,255,255,0.5); padding: 15px; border-radius: 8px;'>
                <h4 style='margin-top:0; color: #856404;'>⚠️ Descartados</h4>
                <ul style='font-size: 0.95rem; margin-bottom:0;'>
                    <li><b>Persistencia:</b> Elevado error energético acumulado.</li>
                    <li><b>Random Forest:</b> Alta varianza y riesgo de sobreajuste operativo.</li>
                </ul>
            </div>
        </div>
        <div style="background-color: var(--success-bg); padding: 15px; border-radius: 8px; margin-top: 20px; border: 1px solid #c3e6cb;">
            <p style="color: #155724; margin: 0; font-weight: 600; text-align: center;">
                APROBADO PARA IMPLEMENTACIÓN OPERATIVA (HORIZONTE +1H)
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📋 Criterios de Evaluación Utilizados"):
        st.markdown("""
        1. **Validez Predictiva:** Skill score > 30% y RMSE consistente.
        2. **Impacto Energético:** Reducción de error en el cálculo de AEP.
        3. **Robustez Técnica:** Estabilidad del modelo ante diferentes regímenes de viento.
        4. **Operatividad:** Simplicidad del modelo (Navaja de Ockham) frente a beneficio obtenido.
        """)

if __name__ == "__main__":
    render()