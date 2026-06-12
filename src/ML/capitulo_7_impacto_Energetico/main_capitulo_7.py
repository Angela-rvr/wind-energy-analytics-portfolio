"""
main_capitulo7.py
Script principal para ejecutar el Capítulo 7 completo
"""

import sys
from pathlib import Path

# Agregar directorio actual al path
sys.path.append(str(Path(__file__).parent))

from config import ConfigCap7
from p01_conversion_potencia import ConversionPotencia
from p02_energia_acumulada import EnergiaAcumulada
from p03_metricas_energeticas import MetricasEnergeticas
from p04_analisis_regimenes import AnalisisRegimenes
from p05_metricas_clave import MetricasClave

def ejecutar_capitulo7():
    """Función principal del Capítulo 7"""
    print("="*80)
    print("CAPÍTULO 7 – IMPACTO ENERGÉTICO DEL PRONÓSTICO")
    print("="*80)
    print("🎯 OBJETIVO: Traducir error de ML a error energético")
    print("⚙️  MODO: Ingeniero de energía")
    print("📌 CONDICIONES: Solo test set, turbina IEC Class II, unidades coherentes")
    print("="*80)
    
    # Configurar directorios
    print("\n1. 🏗️ Configurando directorios...")
    ConfigCap7.setup_directories()
    
    try:
        # ========== 7.1 CONVERSIÓN VIENTO → POTENCIA ==========
        print("\n" + "="*70)
        print("7.1 CONVERSIÓN VIENTO → POTENCIA")
        print("="*70)
        
        converter = ConversionPotencia()
        resultados_potencia = converter.ejecutar_conversion_completa()
        
        if not resultados_potencia:
            print("❌ Error en conversión de potencia")
            return None
        
        # ========== 7.2 ENERGÍA ACUMULADA ==========
        print("\n" + "="*70)
        print("7.2 ENERGÍA ACUMULADA")
        print("="*70)
        
        energia = EnergiaAcumulada(resultados_potencia)
        resultados_energia = energia.ejecutar_analisis_completo()
        
        if not resultados_energia:
            print("❌ Error en cálculo de energía")
            return None
        
        # ========== 7.3 MÉTRICAS ENERGÉTICAS ==========
        print("\n" + "="*70)
        print("7.3 MÉTRICAS ENERGÉTICAS")
        print("="*70)
        
        metricas = MetricasEnergeticas(resultados_energia)
        metricas_energeticas = metricas.ejecutar_analisis_completo()
        
        # ========== 7.4 ANÁLISIS POR REGÍMENES ==========
        print("\n" + "="*70)
        print("7.4 ANÁLISIS POR REGÍMENES DE VIENTO")
        print("="*70)
        
        regimenes = AnalisisRegimenes(resultados_energia)
        resultados_regimenes = regimenes.ejecutar_analisis_completo()
        
        # ========== 7.5 MÉTRICAS ENERGÉTICAS CLAVE ==========
        print("\n" + "="*70)
        print("7.5 MÉTRICAS ENERGÉTICAS CLAVE")
        print("="*70)
        
        clave = MetricasClave(resultados_energia, metricas_energeticas, resultados_regimenes)
        metricas_clave = clave.ejecutar_analisis_completo()
        
        # ========== RESUMEN FINAL ==========
        print("\n" + "="*80)
        print("✅ CAPÍTULO 7 COMPLETADO EXITOSAMENTE")
        print("="*80)
        
        print(f"\n📁 SALIDAS GENERADAS:")
        print(f"   • Datos intermedios: {ConfigCap7.OUTPUT_DIR / 'datos_intermedios'}")
        print(f"   • Gráficos: {ConfigCap7.OUTPUT_DIR / 'graficos'}")
        print(f"   • Tablas: {ConfigCap7.OUTPUT_DIR / 'tablas'}")
        print(f"   • Reportes: {ConfigCap7.OUTPUT_DIR / 'reportes'}")
        
        print(f"\n📊 RESUMEN TÉCNICO:")
        
        # Mostrar métricas clave del mejor modelo (excluyendo persistencia)
        if metricas_clave:
            mejor_modelo = None
            mejor_skill = -np.inf
            
            for model_name, metricas in metricas_clave.items():
                if model_name != 'persistence':
                    skill = metricas.get('skill_score_energetico_porc', 0)
                    if skill is not None and skill > mejor_skill:
                        mejor_skill = skill
                        mejor_modelo = model_name
            
            if mejor_modelo:
                mejor_metricas = metricas_clave[mejor_modelo]
                mejor_nombre = ConfigCap7.MODEL_NAMES.get(mejor_modelo, mejor_modelo)
                
                print(f"   🏆 MEJOR MODELO: {mejor_nombre}")
                print(f"   • Skill Score Energético: {mejor_skill:.1f}%")
                print(f"   • Mejora vs Persistencia: {mejor_metricas['mejora_vs_persistencia_porc']:.1f}%")
                print(f"   • Error Energético: {mejor_metricas['perdidas_porc']:.2f}%")
                print(f"   • AEP Predicho: {mejor_metricas['aep_pred_mwh']:,.0f} MWh/año")
                print(f"   • Factor de Planta: {mejor_metricas['factor_planta_pred']:.3f}")
                
                # Interpretación
                if mejor_skill > 10:
                    print(f"   ✅ ALTO VALOR AÑADIDO: ML aporta mejoras significativas")
                elif mejor_skill > 0:
                    print(f"   ⚠️  VALOR MODERADO: Mejora marginal sobre persistencia")
                else:
                    print(f"   ❌ VALOR LIMITADO: Persistencia sigue siendo mejor")
        
        print(f"\n🎯 VEREDICTO INGENIERIL:")
        print("   El análisis energético cuantifica el impacto real del error de pronóstico")
        print("   en términos de producción eléctrica, factor de planta y valor económico.")
        
        return {
            'resultados_potencia': resultados_potencia,
            'resultados_energia': resultados_energia,
            'metricas_energeticas': metricas_energeticas,
            'resultados_regimenes': resultados_regimenes,
            'metricas_clave': metricas_clave
        }
        
    except Exception as e:
        print(f"\n❌ ERROR EN CAPÍTULO 7: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    
    resultados = ejecutar_capitulo7()