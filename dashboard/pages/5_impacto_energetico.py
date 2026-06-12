# dashboard/pages/_5_impacto_energetico.py

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def render():
    """Renderizar página completa del Impacto Energético"""
    
    st.set_page_config(
        page_title="Impacto Energético ",
        page_icon="⚡",
        layout="wide"
    )
    
    # Título y contexto
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h2 style='color: #2E2E2E; font-weight: 600;'>Impacto Energético en la Predicción del Viento</h2>
            <p style='color: #666; font-size: 1.1rem;'>
                Conversión de error de viento a energía 
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Ruta base del proyecto
    BASE_PATH = Path(__file__).parent.parent.parent
    IMPACTO_PATH = BASE_PATH / "data" / "gold" / "impacto_energetico"
    
    @st.cache_data
    def load_energy_metrics():
        """Cargar métricas energéticas clave"""
        metrics_file = IMPACTO_PATH / "tablas" / "7.5_metricas_clave.json"
        
        if not metrics_file.exists():
            st.error(f"Archivo no encontrado: {metrics_file}")
            return None
        
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        
        return metrics
    
    @st.cache_data
    def load_energy_data():
        """Cargar datos de energía acumulada"""
        energy_file = IMPACTO_PATH / "datos_intermedios" / "7.2_energia_diaria_ridge.csv"
        
        if not energy_file.exists():

            energy_file = IMPACTO_PATH / "datos_intermedios" / "7.2_energia_diaria_persistence.csv"
        
        if energy_file.exists():
            df = pd.read_csv(energy_file)
            return df
        else:
            st.warning("No se encontraron datos de energía diaria")
            return None
    
    def create_kpi_cards(metrics):
        """Crear tarjetas de KPIs energéticos"""
        if not metrics:
            return
        
        ridge_metrics = metrics['ridge']
        
        # Crear 4 columnas para los KPIs
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
                <div style='background-color: #f8f9fa; padding: 20px; border-radius: 10px; border-left: 4px solid #28a745;'>
                    <h3 style='color: #2E2E2E; font-size: 1.8rem; margin: 0;'>{ridge_metrics['aep_real_mwh']:,.0f}</h3>
                    <p style='color: #666; font-size: 0.9rem; margin: 5px 0 0 0;'>AEP Real (MWh)</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div style='background-color: #e6f3ff; padding: 20px; border-radius: 10px; border-left: 4px solid #1f77b4;'>
                    <h3 style='color: #2E2E2E; font-size: 1.8rem; margin: 0;'>{ridge_metrics['aep_pred_mwh']:,.0f}</h3>
                    <p style='color: #666; font-size: 0.9rem; margin: 5px 0 0 0;'>AEP Predicho ML (MWh)</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col3:
            color = "red" if ridge_metrics['delta_aep_porc'] > 0 else "green"
            st.markdown(f"""
                <div style='background-color: #fff5f5; padding: 20px; border-radius: 10px; border-left: 4px solid {color};'>
                    <h3 style='color: #2E2E2E; font-size: 1.8rem; margin: 0;'>{ridge_metrics['delta_aep_porc']:.2f}%</h3>
                    <p style='color: #666; font-size: 0.9rem; margin: 5px 0 0 0;'>Error AEP (%)</p>
                </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <div style='background-color: #f0f8ff; padding: 20px; border-radius: 10px; border-left: 4px solid #20c997;'>
                    <h3 style='color: #2E2E2E; font-size: 1.8rem; margin: 0;'>{ridge_metrics['mejora_vs_persistencia_porc']:.1f}%</h3>
                    <p style='color: #666; font-size: 0.9rem; margin: 5px 0 0 0;'>Mejora vs Persistencia</p>
                </div>
            """, unsafe_allow_html=True)
        
        # Contexto adicional
        st.markdown(f"""
            <div style='text-align: center; color: #666; font-size: 0.9rem; margin-top: 10px;'>
                <i>Periodo evaluado: 2010–2011 • Horas analizadas: {ridge_metrics['horas_analizadas']:.0f} • Factor de anualización: {ridge_metrics['factor_anualizacion']:.1f}x</i>
            </div>
        """, unsafe_allow_html=True)
    
    def plot_accumulated_energy(energy_data):
        """Gráfico 1: Energía acumulada"""
        if energy_data is None:
            return None
        
        # Verificar estructura del DataFrame
        if 'fecha' not in energy_data.columns:
            st.warning("El archivo de energía no tiene columna 'fecha'")
            return None
        
        # Preparar datos
        energy_data['fecha'] = pd.to_datetime(energy_data['fecha'])
        
        fig = go.Figure()
        
        # Asumir columnas basadas en estructura típica
        col_names = list(energy_data.columns)
        real_col = next((c for c in col_names if 'real' in c.lower()), None)
        pred_col = next((c for c in col_names if 'pred' in c.lower() or 'ridge' in c.lower()), None)
        
        if real_col and pred_col:
            # Energía real
            fig.add_trace(go.Scatter(
                x=energy_data['fecha'],
                y=energy_data[real_col],
                mode='lines',
                name='Energía Real',
                line=dict(color='black', width=3),
                opacity=0.8
            ))
            
            # Energía predicha Ridge
            fig.add_trace(go.Scatter(
                x=energy_data['fecha'],
                y=energy_data[pred_col],
                mode='lines',
                name='Energía Ridge',
                line=dict(color='#1f77b4', width=2, dash='dash'),
                opacity=0.8
            ))
        else:
            # Usar primeras dos columnas numéricas como fallback
            numeric_cols = energy_data.select_dtypes(include=['number']).columns.tolist()
            if len(numeric_cols) >= 2:
                fig.add_trace(go.Scatter(
                    x=energy_data['fecha'],
                    y=energy_data[numeric_cols[0]],
                    mode='lines',
                    name='Energía Real',
                    line=dict(color='black', width=3),
                    opacity=0.8
                ))
                
                fig.add_trace(go.Scatter(
                    x=energy_data['fecha'],
                    y=energy_data[numeric_cols[1]],
                    mode='lines',
                    name='Energía Ridge',
                    line=dict(color='#1f77b4', width=2, dash='dash'),
                    opacity=0.8
                ))
        
        fig.update_layout(
            title=dict(
                text='Energía Acumulada – Real vs Pronosticada',
                font=dict(size=16, color='#2E2E2E')
            ),
            xaxis_title='Fecha',
            yaxis_title='Energía (kWh)',
            hovermode='x unified',
            plot_bgcolor='white',
            paper_bgcolor='white',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        return fig
    
    def plot_error_by_regimen(metrics):
        """Gráfico 2: Error por régimen de viento"""
        if not metrics:
            return None
        
        ridge_metrics = metrics['ridge']
        regimes = ridge_metrics['eficiencia_regimen']
        
        # Preparar datos
        regimes_data = []
        for regime_name, regime_data in regimes.items():
            regimes_data.append({
                'Regimen': regime_name.capitalize(),
                'Error (%)': regime_data['error_porcentaje'],
                'Contribución (%)': regime_data['contribucion_energetica'] * 100
            })
        
        df = pd.DataFrame(regimes_data)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Error Porcentual por Régimen', 'Contribución Energética'),
            column_widths=[0.5, 0.5]
        )
        
        # Barras de error
        fig.add_trace(
            go.Bar(
                x=df['Regimen'],
                y=df['Error (%)'],
                name='Error (%)',
                marker_color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#96a6a6'],
                text=df['Error (%)'].apply(lambda x: f'{x:.1f}%'),
                textposition='auto',
            ),
            row=1, col=1
        )
        
        # Barras de contribución
        fig.add_trace(
            go.Bar(
                x=df['Regimen'],
                y=df['Contribución (%)'],
                name='Contribución (%)',
                marker_color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#96a6a6'],
                text=df['Contribución (%)'].apply(lambda x: f'{x:.1f}%'),
                textposition='auto',
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title=dict(
                text='Error Energético por Régimen de Viento',
                font=dict(size=16, color='#2E2E2E')
            ),
            plot_bgcolor='white',
            paper_bgcolor='white',
            showlegend=False,
            height=400
        )
        
        fig.update_yaxes(title_text="Error (%)", row=1, col=1)
        fig.update_yaxes(title_text="Contribución (%)", row=1, col=2)
        
        return fig
    
    def create_regimen_comparison_table(metrics):
        """Tabla comparativa de eficiencia por régimen"""
        if not metrics:
            return None
        
        ridge_metrics = metrics['ridge']
        persistence_metrics = metrics['persistence']
        
        regimes_data = []
        regimes = ['bajo', 'medio', 'alto', 'cortado']
        
        for regime in regimes:
            ridge_error = ridge_metrics['eficiencia_regimen'][regime]['error_porcentaje']
            pers_error = persistence_metrics['eficiencia_regimen'][regime]['error_porcentaje']
            
            # Calcular mejora
            if pers_error != 0:
                mejora = ((pers_error - ridge_error) / pers_error) * 100
            else:
                mejora = 0
            
            regimes_data.append({
                'Régimen': regime.capitalize(),
                'Error Persistencia (%)': f"{pers_error:.1f}",
                'Error Ridge (%)': f"{ridge_error:.1f}",
                'Mejora (%)': f"{mejora:.1f}"
            })
        
        df = pd.DataFrame(regimes_data)
        return df
    
    # Cargar métricas energéticas
    metrics = load_energy_metrics()
    
    if not metrics:
        st.error("No se pudieron cargar las métricas energéticas.")
        return
    
    # Cargar datos de energía
    energy_data = load_energy_data()
    
    # 1. KPIs ENERGÉTICOS
    st.markdown("### 🔢 KPIs Energéticos Clave")
    create_kpi_cards(metrics)
    
    st.markdown("---")
    
    # 2. GRÁFICO 1 - Energía acumulada
    st.markdown("### 📈 Energía Acumulada")
    
    if energy_data is not None:
        fig1 = plot_accumulated_energy(energy_data)
        if fig1:
            st.plotly_chart(fig1, use_container_width=True)
    else:
        # Intentar cargar imagen si existe
        img_path = IMPACTO_PATH / "graficos" / "7.2_energia_acumulada.png"
        if img_path.exists():
            st.image(str(img_path), use_column_width=True)
        else:
            st.warning("No se encontró el gráfico de energía acumulada")
    
    # 3. GRÁFICOS 2 y 3 en columnas
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Error por Régimen")
        fig2 = plot_error_by_regimen(metrics)
        if fig2:
            st.plotly_chart(fig2, use_container_width=True, height=400)
    
    with col2:
        st.markdown("### 📋 Comparativa por Régimen")
        table = create_regimen_comparison_table(metrics)
        if table is not None:
            # Aplicar estilo a la tabla
            def highlight_improvement(row):
                """Resaltar mejoras significativas"""
                try:
                    mejora = float(row['Mejora (%)'].replace('%', ''))
                    if mejora > 30:
                        return ['background-color: #d4edda'] * len(row)
                    elif mejora < 0:
                        return ['background-color: #f8d7da'] * len(row)
                except:
                    pass
                return [''] * len(row)
            
            styled_table = table.style.apply(highlight_improvement, axis=1)
            st.dataframe(styled_table, use_container_width=True, hide_index=True)
    
    # 4. CONCLUSIÓN ENERGÉTICA
    st.markdown("---")
    st.markdown("""

            
        <div style='background-color: #f8f9fa; padding: 20px; border-radius: 10px; border-left: 4px solid #28a745;'>
            <p style='color: #2E2E2E; font-size: 1.05rem;'>
            El uso del pronóstico ML reduce significativamente el error energético anual frente a la persistencia, manteniendo estabilidad por régimen de viento y evitando sesgos acumulativos. Esto demuestra que la mejora predictiva tiene impacto energético real.
            </p>
            <p style='color: #666; font-size: 0.95rem; margin-top: 10px;'>
            <strong>Nota :</strong> La mejora del 84.1% en error AEP.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Información adicional
    with st.expander("📋 Detalles de Cálculo", expanded=False):
        ridge_metrics = metrics['ridge']
        persistence_metrics = metrics['persistence']
        
        st.markdown(f"""
            #### Parámetros del Análisis:
            
            - **Turbina:** IEC II - 2 MW
            - **Período evaluado:** {ridge_metrics['dias_analizados']} días
            - **Horas analizadas:** {ridge_metrics['horas_analizadas']:.0f} horas
            - **Factor de anualización:** {ridge_metrics['factor_anualizacion']:.1f}x
            - **Factor de planta real:** {ridge_metrics['factor_planta_real']:.3f}
            - **Factor de planta predicho:** {ridge_metrics['factor_planta_pred']:.3f}
            
            #### Métricas Energéticas:
            
            | Métrica | Persistencia | Ridge | Mejora |
            |---------|-------------|-------|--------|
            | Error AEP (%) | {persistence_metrics['delta_aep_porc']:.2f} | {ridge_metrics['delta_aep_porc']:.2f} | {ridge_metrics['mejora_vs_persistencia_porc']:.1f}% |
            | Pérdidas (MWh) | {persistence_metrics['perdidas_mwh']:.2f} | {ridge_metrics['perdidas_mwh']:.2f} | {ridge_metrics['mejora_vs_persistencia_porc']:.1f}% |
        """)

# Para ejecución directa (debug)
if __name__ == "__main__":
    render()