# dashboard/pages/_4_ml_performance.py

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

def render():
    """Renderizar página completa del Desempeño ML"""
    
    st.set_page_config(
        page_title="Desempeño ML ",
        page_icon="📈",
        layout="wide"
    )
    
    # Título y contexto
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h2 style='color: #2E2E2E; font-weight: 600;'>Desempeño de la Predicción - Velocidad de Viento</h2>
            <p style='color: #666; font-size: 1.1rem;'>
                Evaluación en conjunto de prueba – Horizonte +1h
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Ruta base del proyecto
    BASE_PATH = Path(__file__).parent.parent.parent
    DATA_PATH = BASE_PATH / "data" / "gold" / "ml_results"
    
    @st.cache_data
    def load_metrics():
        """Cargar métricas de los tres modelos"""
        metrics_files = {
            'Persistence': DATA_PATH / "metrics" / "persistence_metrics.csv",
            'Ridge': DATA_PATH / "metrics" / "ridge_metrics.csv",
            'Random Forest': DATA_PATH / "metrics" / "random_forest_metrics.csv"
        }
        
        metrics_data = {}
        for model_name, file_path in metrics_files.items():
            if file_path.exists():
                df = pd.read_csv(file_path)
                # Filtrar solo test set
                test_metrics = df[df['set'] == 'test'].iloc[0].to_dict()
                metrics_data[model_name] = test_metrics
            else:
                st.warning(f"Archivo no encontrado: {file_path}")
        
        return metrics_data
    
    @st.cache_data
    def load_predictions():
        """Cargar predicciones de persistencia y ridge"""
        pred_files = {
            'Persistence': DATA_PATH / "predictions" / "persistence_predictions.parquet",
            'Ridge': DATA_PATH / "predictions" / "ridge_predictions.parquet"
        }
        
        predictions = {}
        for model_name, file_path in pred_files.items():
            if file_path.exists():
                df = pd.read_parquet(file_path)
                predictions[model_name] = df
            else:
                st.warning(f"Archivo no encontrado: {file_path}")
        
        return predictions
    
    def create_metrics_table(metrics_data):
        """Crear tabla comparativa de métricas"""
        if not metrics_data:
            return None
        
        table_data = []
        for model, metrics in metrics_data.items():
            # Calcular skill score vs persistencia
            if model == 'Persistence':
                skill_pct = 0.0
            else:
                # Usar el skill_score del archivo si existe, si no calcular
                if 'skill_score' in metrics and pd.notna(metrics['skill_score']):
                    skill_pct = metrics['skill_score'] * 100
                else:
                    # Calcular improvement vs persistence en RMSE
                    pers_rmse = metrics_data['Persistence']['rmse']
                    model_rmse = metrics['rmse']
                    skill_pct = ((pers_rmse - model_rmse) / pers_rmse) * 100
            
            row = {
                'Modelo': model,
                'MAE (m/s)': f"{metrics['mae']:.3f}",
                'RMSE (m/s)': f"{metrics['rmse']:.3f}",
                'R²': f"{metrics['r2']:.3f}",
                'Skill vs Persistencia (%)': f"{skill_pct:.1f}"
            }
            table_data.append(row)
        
        df_table = pd.DataFrame(table_data)
        return df_table
    
    def plot_temporal_comparison(predictions):
        """Gráfico 1: Serie temporal de predicciones"""
        if 'Ridge' not in predictions or 'Persistence' not in predictions:
            return None
        
        # Unificar datos (asumiendo misma estructura temporal)
        ridge_df = predictions['Ridge'].copy()
        pers_df = predictions['Persistence'].copy()
        
        # Tomar una ventana de 7 días (168 horas)
        if len(ridge_df) > 168:
            start_idx = 500  # Un punto representativo
            end_idx = start_idx + 168
            ridge_plot = ridge_df.iloc[start_idx:end_idx]
            pers_plot = pers_df.iloc[start_idx:end_idx]
        else:
            ridge_plot = ridge_df
            pers_plot = pers_df
        
        fig = go.Figure()
        
        # Observado (negro)
        fig.add_trace(go.Scatter(
            x=ridge_plot.index if 'timestamp' not in ridge_plot.columns else ridge_plot['timestamp'],
            y=ridge_plot['ws_real'] if 'ws_real' in ridge_plot.columns else ridge_plot.iloc[:, 0],
            mode='lines',
            name='Observado',
            line=dict(color='black', width=2),
            opacity=0.8
        ))
        
        # Persistencia (gris)
        fig.add_trace(go.Scatter(
            x=pers_plot.index if 'timestamp' not in pers_plot.columns else pers_plot['timestamp'],
            y=pers_plot['ws_pred'] if 'ws_pred' in pers_plot.columns else pers_plot.iloc[:, 1],
            mode='lines',
            name='Persistencia',
            line=dict(color='gray', width=1.5, dash='dash'),
            opacity=0.6
        ))
        
        # Ridge (azul)
        fig.add_trace(go.Scatter(
            x=ridge_plot.index if 'timestamp' not in ridge_plot.columns else ridge_plot['timestamp'],
            y=ridge_plot['ws_pred'] if 'ws_pred' in ridge_plot.columns else ridge_plot.iloc[:, 1],
            mode='lines',
            name='Ridge',
            line=dict(color='#1f77b4', width=2),
            opacity=0.8
        ))
        
        fig.update_layout(
            title=dict(
                text='Predicción vs Observación – Ventana Representativa (7 días)',
                font=dict(size=16, color='#2E2E2E')
            ),
            xaxis_title='Fecha',
            yaxis_title='Velocidad (m/s)',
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
    
    def plot_error_distribution(predictions):
        """Gráfico 2: Distribución del error"""
        if 'Ridge' not in predictions or 'Persistence' not in predictions:
            return None
        
        ridge_df = predictions['Ridge'].copy()
        pers_df = predictions['Persistence'].copy()
        
        # Calcular errores
        ridge_error = (ridge_df['ws_pred'] if 'ws_pred' in ridge_df.columns else ridge_df.iloc[:, 1]) - \
                      (ridge_df['ws_real'] if 'ws_real' in ridge_df.columns else ridge_df.iloc[:, 0])
        
        pers_error = (pers_df['ws_pred'] if 'ws_pred' in pers_df.columns else pers_df.iloc[:, 1]) - \
                     (pers_df['ws_real'] if 'ws_real' in pers_df.columns else pers_df.iloc[:, 0])
        
        fig = go.Figure()
        
        # Histograma Persistencia
        fig.add_trace(go.Histogram(
            x=pers_error,
            name='Persistencia',
            marker_color='gray',
            opacity=0.6,
            nbinsx=50,
            histnorm='probability'
        ))
        
        # Histograma Ridge
        fig.add_trace(go.Histogram(
            x=ridge_error,
            name='Ridge',
            marker_color='#1f77b4',
            opacity=0.6,
            nbinsx=50,
            histnorm='probability'
        ))
        
        fig.update_layout(
            title=dict(
                text='Distribución del Error de Pronóstico',
                font=dict(size=16, color='#2E2E2E')
            ),
            xaxis_title='Error (m/s)',
            yaxis_title='Densidad',
            barmode='overlay',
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
    
    def plot_error_vs_windspeed(predictions):
        """Gráfico 3: Error vs Velocidad del viento"""
        if 'Ridge' not in predictions:
            return None
        
        ridge_df = predictions['Ridge'].copy()
        
        # Calcular error
        ws_real = ridge_df['ws_real'] if 'ws_real' in ridge_df.columns else ridge_df.iloc[:, 0]
        ws_pred = ridge_df['ws_pred'] if 'ws_pred' in ridge_df.columns else ridge_df.iloc[:, 1]
        errors = ws_pred - ws_real
        
        # Crear scatter plot con bins
        df_plot = pd.DataFrame({
            'ws_real': ws_real,
            'error': errors
        })
        
        # Agrupar por bins de velocidad
        df_plot['ws_bin'] = pd.cut(df_plot['ws_real'], bins=20)
        bin_stats = df_plot.groupby('ws_bin')['error'].agg(['mean', 'std']).reset_index()
        bin_stats['ws_center'] = bin_stats['ws_bin'].apply(lambda x: x.mid)
        
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.7, 0.3],
            vertical_spacing=0.05,
            subplot_titles=('', '')
        )
        
        # Scatter plot (transparente)
        fig.add_trace(
            go.Scatter(
                x=df_plot['ws_real'],
                y=df_plot['error'],
                mode='markers',
                name='Error',
                marker=dict(
                    color='rgba(31, 119, 180, 0.1)',
                    size=3
                ),
                showlegend=False
            ),
            row=1, col=1
        )
        
        # Línea de media por bin
        fig.add_trace(
            go.Scatter(
                x=bin_stats['ws_center'],
                y=bin_stats['mean'],
                mode='lines+markers',
                name='Media por bin',
                line=dict(color='red', width=2),
                marker=dict(size=8)
            ),
            row=1, col=1
        )
        
        # Banda de ±1 std
        fig.add_trace(
            go.Scatter(
                x=bin_stats['ws_center'].tolist() + bin_stats['ws_center'].tolist()[::-1],
                y=(bin_stats['mean'] + bin_stats['std']).tolist() + 
                  (bin_stats['mean'] - bin_stats['std']).tolist()[::-1],
                fill='toself',
                fillcolor='rgba(255, 0, 0, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                name='±1 std',
                showlegend=False
            ),
            row=1, col=1
        )
        
        # Histograma de velocidad en la parte inferior
        fig.add_trace(
            go.Histogram(
                x=df_plot['ws_real'],
                nbinsx=30,
                marker_color='lightgray',
                name='Distribución WS',
                showlegend=False
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            title=dict(
                text='Error del Modelo vs Velocidad del Viento',
                font=dict(size=16, color='#2E2E2E')
            ),
            plot_bgcolor='white',
            paper_bgcolor='white',
            height=600
        )
        
        fig.update_xaxes(title_text="Velocidad Observada (m/s)", row=1, col=1)
        fig.update_yaxes(title_text="Error (m/s)", row=1, col=1)
        fig.update_xaxes(title_text="Velocidad (m/s)", row=2, col=1)
        fig.update_yaxes(title_text="Frecuencia", row=2, col=1)
        
        return fig
    
    # Cargar datos
    metrics_data = load_metrics()
    predictions = load_predictions()
    
    if not metrics_data:
        st.error("No se pudieron cargar las métricas de los modelos.")
        return
    
    # 1. TABLA DE MÉTRICAS
    st.markdown("### 📊 Comparación de Modelos (Conjunto de Prueba)")
    
    df_table = create_metrics_table(metrics_data)
    if df_table is not None:
        # Aplicar estilo a la tabla
        def highlight_best(row):
            """Resaltar el mejor modelo (Ridge según métricas)"""
            if row['Modelo'] == 'Ridge':
                return ['background-color: #e6f3ff'] * len(row)
            return [''] * len(row)
        
        styled_table = df_table.style.apply(highlight_best, axis=1)
        st.dataframe(styled_table, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # 2. GRÁFICOS
    if predictions:
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = plot_temporal_comparison(predictions)
            if fig1:
                st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = plot_error_distribution(predictions)
            if fig2:
                st.plotly_chart(fig2, use_container_width=True)
        
        fig3 = plot_error_vs_windspeed(predictions)
        if fig3:
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("No se pudieron cargar las predicciones para visualización.")
    
    # 3. CONCLUSIÓN TÉCNICA
    st.markdown("---")
    st.markdown("""
        
            
        <div style='background-color: #f8f9fa; padding: 20px; border-radius: 10px; border-left: 4px solid #1f77b4;'>
            <p style='color: #2E2E2E; font-size: 1.05rem;'>
            El modelo Ridge reduce de forma consistente el error respecto a la persistencia, con menor dispersión y sesgo cercano a cero, especialmente en regímenes de viento medio y alto. Esto indica un pronóstico más estable y confiable para aplicaciones energéticas.
            </p>
            <p style='color: #666; font-size: 0.95rem; margin-top: 10px;'>
            <strong>Nota:</strong> El Random Forest muestra sobreajuste significativo (R² train: 0.995 vs test: 0.859) y por esta razón no se incluye en los gráficos temporales, mientras que Ridge mantiene mejor generalización con skill score del 42.3% sobre persistencia.
            </p>
        </div>
    """, unsafe_allow_html=True)
    

    with st.expander("📋 Información del Dataset", expanded=False):
        total_samples = sum([m.get('n_samples', 0) for m in metrics_data.values() if m])
        st.markdown(f"""
        - **Total muestras prueba:** {total_samples:,}
        - **Horizonte de pronóstico:** +1 hora
        - **Ventana temporal:** {predictions.get('Ridge', pd.DataFrame()).shape[0] if 'Ridge' in predictions else 'N/A'} puntos
        - **Fuente:** Capítulo 6 - Modelado Predictivo
        """)


if __name__ == "__main__":
    render()