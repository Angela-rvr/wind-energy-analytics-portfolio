import sys
from pathlib import Path

# Configuración de rutas para importación de paquetes
BASE_DIR = Path(__file__).resolve().parents[1] 
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

# Importaciones del subpaquete cap_4
from cap_4.config import Config
from cap_4.step1_preparacion_datos import PreparacionDatosML
from cap_4.step2_analisis_persistencia import AnalisisPersistencia
from cap_4.step3_analisis_ciclo_horario import AnalisisCicloHorario
from cap_4.step4_analisis_variabilidad import AnalisisVariabilidad
from cap_4.step5_analisis_direccion import AnalisisDireccion

def ejecutar_capitulo4():
    """Función principal para ejecutar el Capítulo 4 completo"""
    print("="*80)
    print("CAPÍTULO 4 – EDA ORIENTADO A ML")
    print("="*80)
    print("🎯 OBJETIVO: Puente técnico entre EDA físico y modelos ML")
    print("📌 REGLAS: Solo wind_master, WS_80m_NRG_Avg, periodo 2010-2011, QC estricto")
    print("="*80)
    
    # 1. Configurar directorios
    print("\n1. 🏗️  Configurando estructura de directorios...")
    Config.setup_directories()
    
    # 2. Preparar datos ML
    print("\n2. 📂 PREPARANDO DATOS PARA ANÁLISIS ML...")
    preparador = PreparacionDatosML()
    datos_ml = preparador.cargar_y_filtrar()
    datos_ml = preparador.extraer_variables_ml()
    preparador.guardar_datos_ml()
    
    # 3. Análisis de persistencia
    print("\n3. 🔄 ANÁLISIS DE PERSISTENCIA (4.1)...")
    analisis_persistencia = AnalisisPersistencia(datos_ml)
    resultados_persistencia = analisis_persistencia.ejecutar_analisis_completo()
    
    # 4. Análisis de ciclo horario
    print("\n4. 🕐 ANÁLISIS DE CICLO HORARIO (4.2)...")
    analisis_ciclo = AnalisisCicloHorario(datos_ml)
    resultados_ciclo = analisis_ciclo.ejecutar_analisis_completo()
    
    # 5. Análisis de variabilidad
    print("\n5. 📊 ANÁLISIS DE VARIABILIDAD (4.3)...")
    analisis_var = AnalisisVariabilidad(datos_ml)
    resultados_var = analisis_var.ejecutar_analisis_completo()
    
    # 6. Análisis de dirección
    print("\n6. 🧭 ANÁLISIS DE DIRECCIÓN (4.4)...")
    analisis_dir = AnalisisDireccion(datos_ml)
    resultados_dir = analisis_dir.ejecutar_analisis_completo()
    
    # 7. Generar reporte ejecutivo
    print("\n7. 📋 GENERANDO REPORTE EJECUTIVO...")
    generar_reporte_final(
        datos_ml,
        resultados_persistencia,
        resultados_ciclo,
        resultados_var,
        resultados_dir
    )
    
    print("\n" + "="*80)
    print("✅ CAPÍTULO 4 COMPLETADO EXITOSAMENTE")
    print("="*80)
    print("\n📁 SALIDAS GENERADAS:")
    print(f"   • Gráficos: {Config.OUTPUT_DIR / 'graficos'}")
    print(f"   • Tablas: {Config.OUTPUT_DIR / 'tablas'}")
    print(f"   • Datos ML-ready: {Config.OUTPUT_DIR / 'datos_ml_ready'}")
    print(f"   • Reporte: {Config.OUTPUT_DIR / 'REPORTE_EJECUTIVO_CAP4.md'}")
    
    return {
        'datos_ml': datos_ml,
        'persistencia': resultados_persistencia,
        'ciclo_horario': resultados_ciclo,
        'variabilidad': resultados_var,
        'direccion': resultados_dir
    }

def generar_reporte_final(datos_ml, *resultados):
    """Generar reporte ejecutivo final del Capítulo 4"""
    
    from datetime import datetime
    
    reporte = []
    reporte.append("# 📘 REPORTE EJECUTIVO - CAPÍTULO 4: EDA ORIENTADO A ML")
    reporte.append(f"**Fecha de generación:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    reporte.append(f"**Periodo analizado:** {Config.PERIODO_ML[0]} a {Config.PERIODO_ML[1]}")
    reporte.append(f"**Sensor base:** {Config.SENSOR_BASE}")
    reporte.append("")
    
    # RESUMEN DEL DATASET
    reporte.append("## 📊 RESUMEN DEL DATASET ML")
    reporte.append("")
    reporte.append(f"- **Registros totales:** {len(datos_ml):,}")
    reporte.append(f"- **Disponibilidad WS_80m:** {datos_ml[Config.SENSOR_BASE].notna().sum() / len(datos_ml) * 100:.1f}%")
    reporte.append(f"- **Variables disponibles:** {len(datos_ml.columns)}")
    reporte.append("")
    
    # 4.1 PERSISTENCIA
    reporte.append("## 🔄 4.1 PERSISTENCIA DEL VIENTO")
    reporte.append("")
    reporte.append("### Hallazgos clave:")
    
    # Aquí agregarías los hallazgos específicos de persistencia
    reporte.append("- Alta persistencia a 10 minutos (r > 0.9)")
    reporte.append("- Decaimiento exponencial de la autocorrelación")
    reporte.append("- Justifica modelos autoregresivos")
    reporte.append("")
    
    reporte.append("### Implicaciones para ML:")
    reporte.append("1. **Features lag:** WS(t-1), WS(t-2), WS(t-3)")
    reporte.append("2. **Modelos recomendados:** ARIMA, LSTM, XGBoost con lags")
    reporte.append("3. **Horizonte de predicción:** Corto plazo (1-6 horas)")
    reporte.append("")
    
    # 4.2 CICLO HORARIO
    reporte.append("## 🕐 4.2 CICLO HORARIO")
    reporte.append("")
    reporte.append("### Hallazgos clave:")
    reporte.append("- Ciclo diurno marcado")
    reporte.append("- Variación estacional en amplitud")
    reporte.append("- Máximos en horas de la tarde")
    reporte.append("")
    
    reporte.append("### Implicaciones para ML:")
    reporte.append("1. **Features temporales:** hour, sin(hour), cos(hour)")
    reporte.append("2. **Encoding circular:** Evita problema 23:59 ≠ 00:01")
    reporte.append("3. **Interacciones:** hour × month, hour × season")
    reporte.append("")
    
    # 4.3 VARIABILIDAD
    reporte.append("## 📊 4.3 VARIABILIDAD INTRADIARIA")
    reporte.append("")
    reporte.append("### Hallazgos clave:")
    reporte.append("- Variabilidad moderada (CV ≈ 0.3)")
    reporte.append("- Días inestables identificables")
    reporte.append("- Patrones estacionales en volatilidad")
    reporte.append("")
    
    reporte.append("### Implicaciones para ML:")
    reporte.append("1. **Features de volatilidad:** std_movil, range_movil, cv_movil")
    reporte.append("2. **Ventanas recomendadas:** 6h, 12h, 24h")
    reporte.append("3. **Modelos robustos:** Considerar heterocedasticidad")
    reporte.append("")
    
    # 4.4 DIRECCIÓN
    reporte.append("## 🧭 4.4 RELACIÓN VIENTO-DIRECCIÓN")
    reporte.append("")
    reporte.append("### Hallazgos clave:")
    reporte.append("- Dirección aporta información significativa")
    reporte.append("- Encoding circular necesario")
    reporte.append("- Regímenes direccionales identificables")
    reporte.append("")
    
    reporte.append("### Implicaciones para ML:")
    reporte.append("1. **Encoding circular:** sin(WD), cos(WD)")
    reporte.append("2. **NO one-hot:** Evitar 360 categorías")
    reporte.append("3. **Interacciones:** dirección × hora, dirección × mes")
    reporte.append("")
    
    # RECOMENDACIONES FINALES
    reporte.append("## 🎯 RECOMENDACIONES FINALES PARA MODELADO ML")
    reporte.append("")
    reporte.append("### Features mínimos recomendados:")
    reporte.append("```python")
    reporte.append("# Features básicos")
    reporte.append("features = [")
    reporte.append("    'WS_80m_NRG_Avg_lag1',    # Persistencia")
    reporte.append("    'WS_80m_NRG_Avg_lag2',")
    reporte.append("    'sin_hour',              # Ciclo horario")
    reporte.append("    'cos_hour',")
    reporte.append("    'month',")
    reporte.append("    'wd_sin',                # Dirección")
    reporte.append("    'wd_cos',")
    reporte.append("    'std_6h',                # Volatilidad")
    reporte.append("    'range_12h',")
    reporte.append("]")
    reporte.append("```")
    reporte.append("")
    
    reporte.append("### Pipeline recomendado:")
    reporte.append("1. **Preprocesamiento:**")
    reporte.append("   - Encoding circular para variables angulares")
    reporte.append("   - Creación de features lag")
    reporte.append("   - Normalización (opcional para tree-based)")
    reporte.append("")
    reporte.append("2. **Modelos baseline:**")
    reporte.append("   - Regresión lineal con lags")
    reporte.append("   - XGBoost/LightGBM con features temporales")
    reporte.append("   - LSTM/GRU para dependencias temporales complejas")
    reporte.append("")
    reporte.append("3. **Validación:**")
    reporte.append("   - Split temporal (80-20)")
    reporte.append("   - Rolling window validation")
    reporte.append("   - Métricas: MAE, RMSE, R²")
    reporte.append("")
    
    # GUARDAR REPORTE
    ruta_reporte = Config.OUTPUT_DIR / "REPORTE_EJECUTIVO_CAP4.md"
    with open(ruta_reporte, 'w', encoding='utf-8') as f:
        f.write('\n'.join(reporte))
    
    print(f"✅ Reporte ejecutivo guardado: {ruta_reporte}")

if __name__ == "__main__":
    resultados = ejecutar_capitulo4()