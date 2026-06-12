"""
main_capitulo6.py
Script principal para ejecutar el Capítulo 6 completo
"""

import sys
from pathlib import Path

# Agregar directorio actual al path
sys.path.append(str(Path(__file__).parent))

from config import ConfigCap6
from p01_preparacion_modelado import PreparacionModelado
from p02_split_temporal import SplitTemporal
from p03_baseline_persistencia import ModeloPersistencia
from p04_modelo_regresion import ModeloRegresion
from p05_modelo_random_forest import ModeloRandomForest
from p06_analisis_errores import ComparacionModelos

def ejecutar_capitulo6():
    """Función principal del Capítulo 6"""
    print("="*80)
    print("CAPÍTULO 6 – MODELADO ML PARA PRONÓSTICO DE VIENTO")
    print("="*80)
    print("🎯 OBJETIVO: Evaluar capacidad predictiva del viento (1h ahead)")
    print("📌 REGLAS: Split temporal, Baseline físico, Validación correcta")
    print("="*80)
    
    # Configurar directorios
    print("\n1. 🏗️ Configurando directorios...")
    ConfigCap6.setup_directories()
    
    try:
        # ========== 6.0 PREPARACIÓN ==========
        print("\n" + "="*70)
        print("6.0 PREPARACIÓN PARA MODELADO")
        print("="*70)
        
        preparador = PreparacionModelado()
        X, y, df = preparador.ejecutar_preparacion_completa()
        
        if X is None or y is None:
            print("❌ Error en preparación de datos")
            return None
        
        # ========== 6.1 SPLIT TEMPORAL ==========
        print("\n" + "="*70)
        print("6.1 SPLIT TEMPORAL (CRÍTICO)")
        print("="*70)
        
        splitter = SplitTemporal(X, y)
        splits = splitter.ejecutar_split_completo()
        
        X_train, X_test, y_train, y_test = (
            splits['X_train'], splits['X_test'],
            splits['y_train'], splits['y_test']
        )
        
        # ========== 6.2 BASELINE - PERSISTENCIA ==========
        print("\n" + "="*70)
        print("6.2 BASELINE - MODELO DE PERSISTENCIA")
        print("="*70)
        
        modelo_pers = ModeloPersistencia(X_train, X_test, y_train, y_test)
        resultados_pers = modelo_pers.ejecutar_modelo_completo()
        y_pred_persistence = resultados_pers['y_pred_test']
        
        # ========== 6.3 MODELO REGRESIÓN LINEAL ==========
        print("\n" + "="*70)
        print("6.3 MODELO ML #1 - REGRESIÓN LINEAL")
        print("="*70)
        
        modelo_ridge = ModeloRegresion(X_train, X_test, y_train, y_test)
        resultados_ridge = modelo_ridge.ejecutar_modelo_completo(
            model_type='ridge',
            y_pred_persistence=y_pred_persistence
        )
        y_pred_ridge = resultados_ridge['y_pred_test']
        
        # ========== 6.4 MODELO RANDOM FOREST ==========
        print("\n" + "="*70)
        print("6.4 MODELO ML #2 - RANDOM FOREST")
        print("="*70)
        
        modelo_rf = ModeloRandomForest(X_train, X_test, y_train, y_test)
        resultados_rf = modelo_rf.ejecutar_modelo_completo(
            y_pred_persistence=y_pred_persistence,
            y_pred_ridge=y_pred_ridge
        )
        y_pred_rf = resultados_rf['y_pred_test']
        
        # ========== 6.5 COMPARACIÓN Y ANÁLISIS ==========
        print("\n" + "="*70)
        print("6.5 COMPARACIÓN Y ANÁLISIS DE ERRORES")
        print("="*70)
        
        comparador = ComparacionModelos()
        resultados_comp = comparador.ejecutar_analisis_completo()
        
        # ========== RESUMEN FINAL ==========
        print("\n" + "="*80)
        print("✅ CAPÍTULO 6 COMPLETADO EXITOSAMENTE")
        print("="*80)
        
        print(f"\n📁 SALIDAS GENERADAS:")
        print(f"   • Gráficos: {ConfigCap6.OUTPUT_DIR / 'graficos'}")
        print(f"   • Métricas: {ConfigCap6.OUTPUT_DIR / 'metrics'}")
        print(f"   • Predicciones: {ConfigCap6.OUTPUT_DIR / 'predictions'}")
        print(f"   • Modelos: {ConfigCap6.MODELOS_DIR}")
        print(f"   • Reporte: {ConfigCap6.OUTPUT_DIR / 'REPORTE_COMPARATIVO_CAP6.md'}")
        
        print(f"\n📊 RESUMEN DE MODELOS:")
        
        # Mostrar métricas finales
        metrics_files = [
            ConfigCap6.OUTPUT_DIR / "metrics" / "persistence_metrics.csv",
            ConfigCap6.OUTPUT_DIR / "metrics" / "ridge_metrics.csv",
            ConfigCap6.OUTPUT_DIR / "metrics" / "random_forest_metrics.csv"
        ]
        
        for file_path in metrics_files:
            if file_path.exists():
                df_metrics = pd.read_csv(file_path)
                test_metrics = df_metrics[df_metrics['set'] == 'test'].iloc[0]
                model_name = file_path.stem.replace('_metrics', '')
                
                print(f"\n   🎯 {model_name.upper()}:")
                print(f"      • RMSE: {test_metrics['rmse']:.3f} m/s")
                print(f"      • MAE: {test_metrics['mae']:.3f} m/s")
                print(f"      • R²: {test_metrics['r2']:.3f}")
                if 'skill_score' in test_metrics:
                    print(f"      • Skill Score: {test_metrics['skill_score']:.3f}")
        
        print(f"\n🎯 VEREDICTO PROFESIONAL:")
        print("   Capítulo 6 valida técnicamente el valor del ML para pronóstico de viento")
        print("   Los resultados indican si ML supera al baseline físico (persistencia)")
        
        return {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'y_pred_persistence': y_pred_persistence,
            'y_pred_ridge': y_pred_ridge,
            'y_pred_rf': y_pred_rf,
            'resultados_pers': resultados_pers,
            'resultados_ridge': resultados_ridge,
            'resultados_rf': resultados_rf,
            'resultados_comp': resultados_comp
        }
        
    except Exception as e:
        print(f"\n❌ ERROR EN CAPÍTULO 6: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    import pandas as pd
    resultados = ejecutar_capitulo6()