import sys
from pathlib import Path

# Añadimos 'src' al path para que reconozca el paquete 'eda'
BASE_DIR = Path(__file__).resolve().parents[1] 
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

# AJUSTE DE NOMBRES DE ARCHIVOS SEGÚN TU CARPETA:
from cap_3.config import Config
from cap_3.step1_calidad_filtrado import FiltroCalidadDAVIS  # Coincide con tu archivo
from cap_3.step2_analisis_climatologico import AnalisisClimatologico # Coincide con tu archivo
from cap_3.step3_graficos_climatologia import GraficosClimatologia # Coincide con tu archivo

def generar_resumen_markdown(resultados, ruta_salida):
    """Genera un archivo de texto con el resumen de los hallazgos"""
    print("Generando resumen ejecutivo...")
    ruta_txt = ruta_salida / "resumen_capitulo3.md"
    
    with open(ruta_txt, 'w', encoding='utf-8') as f:
        f.write("# 📊 RESUMEN EJECUTIVO - CAPÍTULO 3: CLIMATOLOGÍA\n\n")
        f.write(f"**Fecha de generación:** {Config.get_timestamp()}\n\n")
        
        # Resumen de Disponibilidad
        if 'disponibilidad_anual' in resultados:
            f.write("## 1. DISPONIBILIDAD DE DATOS\n")
            f.write(resultados['disponibilidad_anual'].to_markdown())
            f.write("\n\n")
            
        # Resumen de Temperatura
        if 'ciclo_temperatura' in resultados:
            temp = resultados['ciclo_temperatura']
            f.write("## 2. COMPORTAMIENTO TÉRMICO\n")
            f.write(f"- **Temperatura Media Anual:** {temp['temp_promedio_C'].mean():.1f} °C\n")
            f.write(f"- **Mes más cálido:** {temp['temp_max_promedio_C'].idxmax()} \n")
            f.write(f"- **Mes más frío:** {temp['temp_min_promedio_C'].idxmin()} \n\n")

        f.write("## ⚠️ NOTAS TÉCNICAS\n")
        f.write("- Datos provenientes de estación meteorológica DAVIS (10m).\n")
        f.write("- Los filtros de calidad aplicados incluyen rangos físicos y consistencia temporal.\n")
        
    print(f"✓ Resumen guardado en: {ruta_txt}")

def ejecutar_capitulo3():
    """Función principal que ejecuta el pipeline completo"""
    print("=" * 70)
    print("INICIANDO PROCESAMIENTO: CAPÍTULO 3 - CLIMATOLOGÍA")
    print("=" * 70)
    
    # 0. Preparar entorno
    Config.setup_directories()
    
    # --- PASO 1: CALIDAD Y FILTRADO ---
    print("\n[PASO 1] Aplicando filtros de calidad...")
    filtrador = FiltroCalidadDAVIS(Config.DAVIS_DATA_FILE)
    filtrador.cargar_datos()
    df_filtrado = filtrador.aplicar_filtros_calidad()
    filtrador.guardar_datos_filtrados(Config.RUTA_DATOS_FILTRADOS)
    
    # --- PASO 2: ANÁLISIS ESTADÍSTICO ---
    print("\n[PASO 2] Ejecutando análisis climatológico...")
    analizador = AnalisisClimatologico(df_filtrado)
    resultados = analizador.ejecutar_analisis_completo()
    analizador.guardar_resultados(Config.OUTPUTS_REPORT_DIR / "tablas")
    
    # --- PASO 3: VISUALIZACIÓN ---
    print("\n[PASO 3] Generando visualizaciones...")
    generador = GraficosClimatologia(resultados, Config.OUTPUTS_REPORT_DIR / "graficos")
    generador.generar_todos_graficos()
    
    # --- PASO 4: REPORTE ---
    generar_resumen_markdown(resultados, Config.OUTPUTS_REPORT_DIR)
    
    print("\n" + "=" * 70)
    print(f"PROCESO COMPLETADO EXITOSAMENTE")
    print(f"Localización de resultados: {Config.OUTPUTS_REPORT_DIR}")
    print("=" * 70)

if __name__ == "__main__":
    try:
        ejecutar_capitulo3()
    except Exception as e:
        print(f"\n❌ ERROR CRÍTICO DURANTE LA EJECUCIÓN: {e}")
        import traceback
        traceback.print_exc()