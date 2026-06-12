"""
06_analisis_errores.py
6.5 Comparación de modelos y análisis de errores
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap6

class ComparacionModelos:
    """6.5 Comparación de modelos y análisis de errores"""
    
    def __init__(self):
        self.config = ConfigCap6
        self.metrics_all = {}
        
    def cargar_metricas(self):
        """Cargar métricas de todos los modelos"""
        print("\n" + "="*70)
        print("6.5 COMPARACIÓN DE MODELOS Y ANÁLISIS DE ERRORES")
        print("="*70)
        
        print("\n📂 Cargando métricas de modelos...")
        
        # Métricas esperadas
        model_files = {
            'persistence': self.config.OUTPUT_DIR / "metrics" / "persistence_metrics.csv",
            'ridge': self.config.OUTPUT_DIR / "metrics" / "ridge_metrics.csv",
            'random_forest': self.config.OUTPUT_DIR / "metrics" / "random_forest_metrics.csv"
        }
        
        for model_name, file_path in model_files.items():
            if file_path.exists():
                df_metrics = pd.read_csv(file_path)
                # Filtrar solo test
                test_metrics = df_metrics[df_metrics['set'] == 'test'].iloc[0].to_dict()
                self.metrics_all[model_name] = test_metrics
                print(f"   • {model_name}: {file_path}")
            else:
                print(f"   ⚠️  {model_name}: Archivo no encontrado")
        
        if not self.metrics_all:
            print("   ❌ No se encontraron métricas para comparar")
            return None
        
        print(f"\n📊 Modelos cargados: {list(self.metrics_all.keys())}")
        
        return self.metrics_all
    
    def crear_tabla_comparativa(self):
        """Crear tabla comparativa de modelos"""
        print("\n📋 Creando tabla comparativa...")
        
        if not self.metrics_all:
            print("   ❌ No hay métricas para comparar")
            return None
        
        # Crear DataFrame comparativo
        rows = []
        for model_name, metrics in self.metrics_all.items():
            row = {
                'Modelo': model_name.upper(),
                'MAE': metrics.get('mae', np.nan),
                'RMSE': metrics.get('rmse', np.nan),
                'Bias': metrics.get('bias', np.nan),
                'R²': metrics.get('r2', np.nan),
                'Skill Score': metrics.get('skill_score', np.nan),
                'N muestras': metrics.get('n_samples', 0)
            }
            rows.append(row)
        
        df_comparativo = pd.DataFrame(rows)
        
        # Ordenar por RMSE (mejor modelo primero)
        if 'RMSE' in df_comparativo.columns:
            df_comparativo = df_comparativo.sort_values('RMSE')
        
        print("\n🏆 TABLA COMPARATIVA DE MODELOS (Test):")
        print("-" * 80)
        print(df_comparativo.to_string(index=False))
        print("-" * 80)
        
        # Determinar mejor modelo
        if len(df_comparativo) > 0:
            mejor_modelo = df_comparativo.iloc[0]
            print(f"\n🎯 MEJOR MODELO: {mejor_modelo['Modelo']}")
            print(f"   • RMSE: {mejor_modelo['RMSE']:.4f} m/s")
            print(f"   • Skill Score vs Persistencia: {mejor_modelo.get('Skill Score', 'N/A'):.4f}")
            
            # Comparación con persistencia
            if 'PERSISTENCE' in df_comparativo['Modelo'].values:
                pers_metrics = df_comparativo[df_comparativo['Modelo'] == 'PERSISTENCE'].iloc[0]
                mejora_rmse = (pers_metrics['RMSE'] - mejor_modelo['RMSE']) / pers_metrics['RMSE'] * 100
                print(f"   • Mejora vs Persistencia: {mejora_rmse:.1f}% en RMSE")
        
        return df_comparativo
    
    def cargar_predicciones(self):
        """Cargar predicciones de todos los modelos"""
        print("\n📂 Cargando predicciones...")
        
        pred_files = {
            'persistence': self.config.OUTPUT_DIR / "predictions" / "persistence_predictions.parquet",
            'ridge': self.config.OUTPUT_DIR / "predictions" / "ridge_predictions.parquet",
            'random_forest': self.config.OUTPUT_DIR / "predictions" / "random_forest_predictions.parquet"
        }
        
        predicciones = {}
        for model_name, file_path in pred_files.items():
            if file_path.exists():
                df_pred = pd.read_parquet(file_path)
                # Buscar columna de predicción
                pred_col = [col for col in df_pred.columns if 'pred' in col.lower()]
                if pred_col:
                    predicciones[model_name] = df_pred[pred_col[0]]
                else:
                    print(f"   ⚠️  {model_name}: No se encontró columna de predicción")
            else:
                print(f"   ⚠️  {model_name}: Archivo no encontrado")
        
        # También cargar y_test (de cualquier archivo)
        if pred_files['persistence'].exists():
            df_test = pd.read_parquet(pred_files['persistence'])
            if 'y_test' in df_test.columns:
                predicciones['y_test'] = df_test['y_test']
        
        return predicciones
    
    def grafico_comparacion_modelos(self):
        """Gráfico de comparación de modelos"""
        print("\n📈 Generando gráficos de comparación...")
        
        # Cargar métricas y predicciones
        metrics_df = self.crear_tabla_comparativa()
        predicciones = self.cargar_predicciones()
        
        if metrics_df is None or not predicciones:
            print("   ❌ No hay datos suficientes para gráficos")
            return None
        
        # Crear figura
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. Comparación de métricas (barras)
        ax1 = axes[0, 0]
        
        if 'MAE' in metrics_df.columns and 'RMSE' in metrics_df.columns:
            x_pos = np.arange(len(metrics_df))
            width = 0.35
            
            # Normalizar para mejor visualización
            mae_norm = metrics_df['MAE'] / metrics_df['MAE'].max()
            rmse_norm = metrics_df['RMSE'] / metrics_df['RMSE'].max()
            
            bars1 = ax1.bar(x_pos - width/2, mae_norm, width, 
                           label='MAE (norm)', alpha=0.7)
            bars2 = ax1.bar(x_pos + width/2, rmse_norm, width,
                           label='RMSE (norm)', alpha=0.7)
            
            ax1.set_xlabel('Modelo', fontweight='bold')
            ax1.set_ylabel('Métrica Normalizada', fontweight='bold')
            ax1.set_title('a) Comparación MAE y RMSE (Normalizado)', fontweight='bold')
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(metrics_df['Modelo'], rotation=45)
            ax1.legend()
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Añadir valores reales
            for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
                ax1.text(bar1.get_x() + bar1.get_width()/2, bar1.get_height() + 0.01,
                        f'{metrics_df.iloc[i]["MAE"]:.3f}', ha='center', va='bottom', fontsize=8)
                ax1.text(bar2.get_x() + bar2.get_width()/2, bar2.get_height() + 0.01,
                        f'{metrics_df.iloc[i]["RMSE"]:.3f}', ha='center', va='bottom', fontsize=8)
        
        # 2. Skill Score vs Persistencia
        ax2 = axes[0, 1]
        
        if 'Skill Score' in metrics_df.columns:
            skill_scores = metrics_df['Skill Score'].dropna()
            if len(skill_scores) > 0:
                # Excluir persistencia (skill=0)
                skill_no_pers = skill_scores[skill_scores.index != 
                                           metrics_df[metrics_df['Modelo'] == 'PERSISTENCE'].index[0]]
                
                colors = ['green' if s > 0 else 'red' for s in skill_no_pers]
                bars = ax2.bar(range(len(skill_no_pers)), skill_no_pers, color=colors, alpha=0.7)
                
                ax2.set_xlabel('Modelo', fontweight='bold')
                ax2.set_ylabel('Skill Score', fontweight='bold')
                ax2.set_title('b) Skill Score vs Persistencia', fontweight='bold')
                ax2.set_xticks(range(len(skill_no_pers)))
                ax2.set_xticklabels(metrics_df.iloc[skill_no_pers.index]['Modelo'], rotation=45)
                ax2.axhline(y=0, color='black', linewidth=0.8)
                ax2.grid(True, alpha=0.3, axis='y')
                
                # Añadir valores
                for i, bar in enumerate(bars):
                    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                            f'{skill_no_pers.iloc[i]:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 3. Comparación de predicciones (scatter matrix)
        ax3 = axes[0, 2]
        
        if 'y_test' in predicciones and len(predicciones) > 2:
            # Tomar muestra
            sample_size = min(500, len(predicciones['y_test']))
            sample_idx = np.random.choice(len(predicciones['y_test']), sample_size, replace=False)
            
            # Preparar datos
            plot_data = {}
            for model, pred_series in predicciones.items():
                if model != 'y_test' and len(pred_series) > sample_idx.max():
                    plot_data[model] = pred_series.iloc[sample_idx].values
            
            if plot_data:
                # Crear scatter matrix simplificada
                models = list(plot_data.keys())
                n_models = len(models)
                
                # Para 2-3 modelos, podemos hacer scatter
                if n_models == 2:
                    ax3.scatter(plot_data[models[0]], plot_data[models[1]], alpha=0.5)
                    ax3.set_xlabel(models[0], fontweight='bold')
                    ax3.set_ylabel(models[1], fontweight='bold')
                elif n_models >= 3:
                    for i, model in enumerate(models[:3]):
                        ax3.scatter(predicciones['y_test'].iloc[sample_idx], 
                                   plot_data[model], alpha=0.3, s=10, label=model)
                    
                    # Línea 1:1
                    lim_min = predicciones['y_test'].min()
                    lim_max = predicciones['y_test'].max()
                    ax3.plot([lim_min, lim_max], [lim_min, lim_max], 
                            'k--', alpha=0.5, linewidth=1)
                
                ax3.set_title('c) Comparación de Predicciones', fontweight='bold')
                ax3.legend()
                ax3.grid(True, alpha=0.3)
        
        # 4. Error por rango de velocidad (comparativo)
        ax4 = axes[1, 0]
        
        if 'y_test' in predicciones:
            y_test = predicciones['y_test']
            ws_bins = self.config.WS_BINS
            ws_labels = self.config.WS_BIN_LABELS
            
            # Calcular errores por modelo
            error_data = {}
            for model, pred_series in predicciones.items():
                if model != 'y_test':
                    errors = pred_series - y_test
                    y_test_binned = pd.cut(y_test, bins=ws_bins, labels=ws_labels)
                    errors_binned = errors.groupby(y_test_binned).mean()
                    error_data[model] = errors_binned
            
            if error_data:
                x_pos = np.arange(len(ws_labels))
                width = 0.8 / len(error_data)
                
                for i, (model, errors) in enumerate(error_data.items()):
                    offset = (i - len(error_data)/2 + 0.5) * width
                    ax4.bar(x_pos + offset, errors.values, width, label=model, alpha=0.7)
                
                ax4.set_xlabel('Velocidad del viento [m/s]', fontweight='bold')
                ax4.set_ylabel('Error medio [m/s]', fontweight='bold')
                ax4.set_title('d) Error por Rango de Velocidad', fontweight='bold')
                ax4.set_xticks(x_pos)
                ax4.set_xticklabels(ws_labels, rotation=45)
                ax4.axhline(y=0, color='black', linewidth=0.8)
                ax4.legend()
                ax4.grid(True, alpha=0.3, axis='y')
        
        # 5. Error por hora del día
        ax5 = axes[1, 1]
        
        if 'y_test' in predicciones and len(predicciones) > 1:
            # Extraer hora del índice
            if isinstance(predicciones['y_test'].index, pd.DatetimeIndex):
                horas = predicciones['y_test'].index.hour
                
                error_data_hora = {}
                for model, pred_series in predicciones.items():
                    if model != 'y_test':
                        errors = pred_series - predicciones['y_test']
                        errors_por_hora = errors.groupby(horas).mean()
                        error_data_hora[model] = errors_por_hora
                
                if error_data_hora:
                    for model, errors in error_data_hora.items():
                        ax5.plot(errors.index, errors.values, 'o-', label=model, alpha=0.7)
                    
                    ax5.set_xlabel('Hora del día', fontweight='bold')
                    ax5.set_ylabel('Error medio [m/s]', fontweight='bold')
                    ax5.set_title('e) Error por Hora del Día', fontweight='bold')
                    ax5.set_xticks(range(0, 24, 3))
                    ax5.axhline(y=0, color='black', linewidth=0.8)
                    ax5.legend()
                    ax5.grid(True, alpha=0.3)
        
        # 6. Resumen de conclusiones
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        # Crear texto con conclusiones
        conclusiones = []
        
        if metrics_df is not None and len(metrics_df) > 0:
            mejor_modelo = metrics_df.iloc[0]
            
            conclusiones.append("🏆 CONCLUSIÓN TÉCNICA")
            conclusiones.append(f"Mejor modelo: {mejor_modelo['Modelo']}")
            conclusiones.append(f"RMSE: {mejor_modelo['RMSE']:.3f} m/s")
            
            if 'PERSISTENCE' in metrics_df['Modelo'].values:
                pers_row = metrics_df[metrics_df['Modelo'] == 'PERSISTENCE'].iloc[0]
                mejora = (pers_row['RMSE'] - mejor_modelo['RMSE']) / pers_row['RMSE'] * 100
                conclusiones.append(f"Mejora vs Persistencia: {mejora:.1f}%")
            
            # Evaluar si ML supera persistencia
            if 'Skill Score' in mejor_modelo:
                if mejor_modelo['Skill Score'] > 0:
                    conclusiones.append("✅ ML SUPERÓ PERSISTENCIA")
                else:
                    conclusiones.append("❌ ML NO SUPERÓ PERSISTENCIA")
            
            # Interpretación física del error
            rmse_val = mejor_modelo['RMSE']
            if rmse_val < 1.0:
                conclusiones.append("🎯 Error aceptable (< 1.0 m/s)")
            elif rmse_val < 2.0:
                conclusiones.append("⚠️  Error moderado (1.0-2.0 m/s)")
            else:
                conclusiones.append("❌ Error alto (> 2.0 m/s)")
        
        conclusiones.append("\n📌 RECOMENDACIONES:")
        conclusiones.append("1. Validar con más datos temporales")
        conclusiones.append("2. Probar modelos más complejos (LSTM)")
        conclusiones.append("3. Optimizar hiperparámetros")
        conclusiones.append("4. Incluir más variables exógenas")
        
        # Mostrar texto
        ax6.text(0.1, 0.5, '\n'.join(conclusiones), 
                transform=ax6.transAxes, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        ax6.set_title('f) Conclusiones y Recomendaciones', fontweight='bold')
        
        plt.suptitle('6.5 Comparación de Modelos - Análisis Final', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "6.5_comparacion_modelos.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def generar_reporte_comparativo(self):
        """Generar reporte comparativo detallado"""
        print("\n📄 Generando reporte comparativo...")
        
        metrics_df = self.crear_tabla_comparativa()
        
        if metrics_df is None:
            print("   ❌ No hay datos para reporte")
            return None
        
        # Crear reporte markdown
        reporte_lines = [
            "# 📊 REPORTE COMPARATIVO - CAPÍTULO 6",
            f"Fecha: {self.config.get_timestamp()}",
            "",
            "## 🏆 RESUMEN EJECUTIVO",
            ""
        ]
        
        # Mejor modelo
        if len(metrics_df) > 0:
            mejor_modelo = metrics_df.iloc[0]
            reporte_lines.append(f"**Mejor modelo:** {mejor_modelo['Modelo']}")
            reporte_lines.append(f"**RMSE:** {mejor_modelo['RMSE']:.3f} m/s")
            reporte_lines.append(f"**MAE:** {mejor_modelo['MAE']:.3f} m/s")
            reporte_lines.append(f"**R²:** {mejor_modelo['R²']:.3f}")
            
            if 'Skill Score' in mejor_modelo:
                skill = mejor_modelo['Skill Score']
                if not pd.isna(skill):
                    reporte_lines.append(f"**Skill Score vs Persistencia:** {skill:.3f}")
        
        reporte_lines.extend([
            "",
            "## 📈 TABLA COMPARATIVA",
            ""
        ])
        
        # Añadir tabla en markdown
        reporte_lines.append("| Modelo | MAE | RMSE | Bias | R² | Skill Score |")
        reporte_lines.append("|--------|-----|------|------|----|-------------|")
        
        for _, row in metrics_df.iterrows():
            reporte_lines.append(
                f"| {row['Modelo']} | {row['MAE']:.3f} | {row['RMSE']:.3f} | "
                f"{row['Bias']:.3f} | {row['R²']:.3f} | "
                f"{row.get('Skill Score', 'N/A')} |"
            )
        
        reporte_lines.extend([
            "",
            "## 🔍 ANÁLISIS DE ERRORES",
            "",
            "### Interpretación física del error:",
            f"- RMSE promedio: {metrics_df['RMSE'].mean():.3f} m/s",
            ""
        ])
        
        # Interpretación por rangos
        rmse_promedio = metrics_df['RMSE'].mean()
        if rmse_promedio < 1.0:
            reporte_lines.append("✅ **ERROR ACEPTABLE** (< 1.0 m/s)")
            reporte_lines.append("   - Suficiente para aplicaciones energéticas básicas")
        elif rmse_promedio < 2.0:
            reporte_lines.append("⚠️  **ERROR MODERADO** (1.0-2.0 m/s)")
            reporte_lines.append("   - Aceptable para pronóstico operativo")
        else:
            reporte_lines.append("❌ **ERROR ALTO** (> 2.0 m/s)")
            reporte_lines.append("   - Limitado para aplicaciones prácticas")
        
        reporte_lines.extend([
            "",
            "## 🎯 ¿SUPERÓ ML A LA PERSISTENCIA?",
            ""
        ])
        
        # Verificar si algún modelo supera persistencia
        if 'PERSISTENCE' in metrics_df['Modelo'].values:
            pers_row = metrics_df[metrics_df['Modelo'] == 'PERSISTENCE'].iloc[0]
            modelos_ml = metrics_df[metrics_df['Modelo'] != 'PERSISTENCE']
            
            mejor_ml = modelos_ml.iloc[0]
            mejora_rmse = (pers_row['RMSE'] - mejor_ml['RMSE']) / pers_row['RMSE'] * 100
            
            if mejora_rmse > 0:
                reporte_lines.append(f"✅ **SÍ, ML SUPERÓ A PERSISTENCIA**")
                reporte_lines.append(f"   - Mejora: {mejora_rmse:.1f}% en RMSE")
                reporte_lines.append(f"   - Modelo: {mejor_ml['Modelo']}")
            else:
                reporte_lines.append(f"❌ **NO, ML NO SUPERÓ A PERSISTENCIA**")
                reporte_lines.append(f"   - Mejora: {mejora_rmse:.1f}% en RMSE")
                reporte_lines.append("   - Persistencia sigue siendo el mejor baseline")
        
        reporte_lines.extend([
            "",
            "## 📋 RECOMENDACIONES TÉCNICAS",
            "",
            "### Para siguientes pasos:",
            "1. **Optimizar hiperparámetros** de los modelos ML",
            "2. **Probar modelos más complejos**: LSTM, XGBoost, Gradient Boosting",
            "3. **Aumentar horizonte de predicción**: 3h, 6h, 12h",
            "4. **Incluir más features**: predicciones meteorológicas, índices de turbulencia",
            "5. **Validar con más datos**: extender periodo de test",
            "",
            "### Limitaciones actuales:",
            "1. Solo horizonte 1h analizado",
            "2. Hiperparámetros por defecto (no optimizados)",
            "3. Datos limitados a 2010-2011",
            "4. No se incluyeron todos los features posibles",
            "",
            "## 🚀 PRÓXIMOS PASOS RECOMENDADOS",
            "",
            "**Capítulo 7 (si procede):**",
            "- Optimización de hiperparámetros",
            "- Modelos avanzados (LSTM para series temporales)",
            "- Análisis de múltiples horizontes",
            "- Validación cruzada temporal robusta",
            ""
        ])
        
        # Guardar reporte
        ruta_reporte = self.config.OUTPUT_DIR / "REPORTE_COMPARATIVO_CAP6.md"
        with open(ruta_reporte, 'w', encoding='utf-8') as f:
            f.write('\n'.join(reporte_lines))
        
        print(f"  ✓ Reporte guardado: {ruta_reporte}")
        
        return ruta_reporte
    
    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo de comparación"""
        self.cargar_metricas()
        self.crear_tabla_comparativa()
        self.grafico_comparacion_modelos()
        self.generar_reporte_comparativo()
        
        return {
            'metrics_df': self.crear_tabla_comparativa(),
            'reporte_path': self.config.OUTPUT_DIR / "REPORTE_COMPARATIVO_CAP6.md"
        }