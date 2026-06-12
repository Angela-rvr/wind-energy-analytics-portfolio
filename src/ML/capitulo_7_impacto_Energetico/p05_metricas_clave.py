"""
05_metricas_clave.py
7.5 Métricas energéticas clave
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap7

class MetricasClave:
    """7.5 Métricas energéticas clave para decisión ejecutiva"""
    
    def __init__(self, resultados_energia, metricas_energeticas, regimenes):
        self.resultados_energia = resultados_energia
        self.metricas_energeticas = metricas_energeticas
        self.regimenes = regimenes
        self.config = ConfigCap7
        self.metricas_clave = {}
        
    def calcular_metricas_clave(self):
        """Calcular métricas energéticas clave"""
        print("\n" + "="*70)
        print("7.5 MÉTRICAS ENERGÉTICAS CLAVE")
        print("="*70)
        
        print("\n🎯 Calculando métricas clave para decisión ejecutiva...")
        
        metricas_clave_modelos = {}
        
        for model_name, datos_energia in self.resultados_energia.items():
            print(f"\n   📊 {model_name}...")
            
            # Obtener estadísticas básicas
            stats = datos_energia['estadisticas']
            
            # 1. AEP (Annual Energy Production) - Anualizar periodo de test
            horas_test = stats['horas_analizadas']
            dias_test = stats['dias_analizados']
            
            # Factor de anualización (asumiendo periodo representativo)
            factor_anualizacion = 365 / dias_test if dias_test > 0 else 1
            
            aep_real = stats['total_energia_real_kwh'] * factor_anualizacion / 1000  # MWh
            aep_pred = stats['total_energia_pred_kwh'] * factor_anualizacion / 1000  # MWh
            delta_aep = aep_pred - aep_real
            delta_aep_porc = (delta_aep / aep_real * 100) if aep_real > 0 else np.nan
            
            # 2. Factor de Planta
            factor_planta_real = stats['factor_planta_real']
            factor_planta_pred = stats['factor_planta_pred']
            delta_fp = factor_planta_pred - factor_planta_real
            
            # 3. Pérdidas por error de pronóstico
            # Energía perdida o sobreestimada en el periodo
            perdidas_kwh = abs(stats['error_total_kwh'])
            perdidas_mwh = perdidas_kwh / 1000
            perdidas_porc = abs(stats['error_porcentaje'])
            
            # 4. Valor económico (estimado)
            # Asumiendo precio de energía típico
            precio_mwh = 50  # USD/MWh (valor típico mercado eléctrico)
            valor_perdidas_usd = perdidas_mwh * precio_mwh * factor_anualizacion
            
            # 5. Mejora vs persistencia
            mejora_vs_persistencia = None
            if model_name != 'persistence' and 'persistence' in self.metricas_energeticas:
                error_modelo = self.metricas_energeticas[model_name]['error_porcentual']
                error_pers = self.metricas_energeticas['persistence']['error_porcentual']
                
                if error_pers != 0:
                    mejora_vs_persistencia = ((abs(error_pers) - abs(error_modelo)) / abs(error_pers)) * 100
                else:
                    mejora_vs_persistencia = 0
            
            # 6. Eficiencia por régimen (donde aporta más el ML)
            eficiencia_regimen = {}
            if model_name in self.regimenes:
                for regimen, metricas in self.regimenes[model_name]['metricas_regimen'].items():
                    error_regimen = metricas['e_error_porcentaje']
                    if not pd.isna(error_regimen):
                        eficiencia_regimen[regimen] = {
                            'error_porcentaje': error_regimen,
                            'contribucion_energetica': metricas['e_real_kwh'] / stats['total_energia_real_kwh'] * 100
                        }
            
            # 7. Skill Score energético
            skill_score = None
            if model_name != 'persistence' and 'persistence' in self.metricas_energeticas:
                mse_modelo = self.metricas_energeticas[model_name]['rmse_e_kwh'] ** 2
                mse_pers = self.metricas_energeticas['persistence']['rmse_e_kwh'] ** 2
                
                if mse_pers > 0:
                    skill_score = (1 - (mse_modelo / mse_pers)) * 100
            
            metricas_clave_modelos[model_name] = {
                'aep_real_mwh': aep_real,
                'aep_pred_mwh': aep_pred,
                'delta_aep_mwh': delta_aep,
                'delta_aep_porc': delta_aep_porc,
                'factor_planta_real': factor_planta_real,
                'factor_planta_pred': factor_planta_pred,
                'delta_fp': delta_fp,
                'perdidas_mwh': perdidas_mwh,
                'perdidas_porc': perdidas_porc,
                'valor_perdidas_usd': valor_perdidas_usd,
                'mejora_vs_persistencia_porc': mejora_vs_persistencia,
                'eficiencia_regimen': eficiencia_regimen,
                'skill_score_energetico_porc': skill_score,
                'horas_analizadas': horas_test,
                'dias_analizados': dias_test,
                'factor_anualizacion': factor_anualizacion
            }
            
            print(f"     • AEP Real: {aep_real:,.0f} MWh/año")
            print(f"     • AEP Predicho: {aep_pred:,.0f} MWh/año")
            print(f"     • Delta AEP: {delta_aep:,.0f} MWh/año ({delta_aep_porc:.2f}%)")
            print(f"     • Factor de Planta: {factor_planta_real:.3f} → {factor_planta_pred:.3f}")
            if mejora_vs_persistencia is not None:
                print(f"     • Mejora vs Persistencia: {mejora_vs_persistencia:.1f}%")
            if skill_score is not None:
                print(f"     • Skill Score Energético: {skill_score:.1f}%")
        
        self.metricas_clave = metricas_clave_modelos
        return metricas_clave_modelos
    
    def grafico_aep_comparativo(self):
        """Gráfico comparativo de AEP por modelo"""
        print("\n📈 Generando gráfico comparativo de AEP...")
        
        if not self.metricas_clave:
            print("  ❌ No hay métricas clave calculadas")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Preparar datos
        modelos = list(self.metricas_clave.keys())
        model_labels = [self.config.MODEL_NAMES.get(m, m) for m in modelos]
        
        # 1. AEP Real vs Predicho
        ax1 = axes[0, 0]
        
        aep_real = [self.metricas_clave[m]['aep_real_mwh'] for m in modelos]
        aep_pred = [self.metricas_clave[m]['aep_pred_mwh'] for m in modelos]
        
        x_pos = np.arange(len(modelos))
        width = 0.35
        
        bars_real = ax1.bar(x_pos - width/2, aep_real, width, 
                           label='AEP Real', color='blue', alpha=0.7)
        bars_pred = ax1.bar(x_pos + width/2, aep_pred, width,
                           label='AEP Predicho', color='orange', alpha=0.7)
        
        ax1.set_xlabel('Modelo', fontweight='bold')
        ax1.set_ylabel('AEP [MWh/año]', fontweight='bold')
        ax1.set_title('a) Producción Anual de Energía (AEP)', fontweight='bold')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(model_labels, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Formatear eje Y
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))
        
        # 2. Factor de Planta
        ax2 = axes[0, 1]
        
        fp_real = [self.metricas_clave[m]['factor_planta_real'] for m in modelos]
        fp_pred = [self.metricas_clave[m]['factor_planta_pred'] for m in modelos]
        
        bars_fp_real = ax2.bar(x_pos - width/2, fp_real, width,
                              label='FP Real', color='green', alpha=0.7)
        bars_fp_pred = ax2.bar(x_pos + width/2, fp_pred, width,
                              label='FP Predicho', color='lightgreen', alpha=0.7)
        
        ax2.set_xlabel('Modelo', fontweight='bold')
        ax2.set_ylabel('Factor de Planta', fontweight='bold')
        ax2.set_title('b) Factor de Planta', fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(model_labels, rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. Mejora vs Persistencia
        ax3 = axes[1, 0]
        
        mejoras = []
        labels_mejora = []
        for m in modelos:
            if m != 'persistence':
                mejora = self.metricas_clave[m]['mejora_vs_persistencia_porc']
                if mejora is not None:
                    mejoras.append(mejora)
                    labels_mejora.append(self.config.MODEL_NAMES.get(m, m))
        
        if mejoras:
            colors_mejora = ['green' if m > 0 else 'red' for m in mejoras]
            bars_mejora = ax3.bar(range(len(mejoras)), mejoras, color=colors_mejora, alpha=0.7)
            
            ax3.set_xlabel('Modelo', fontweight='bold')
            ax3.set_ylabel('Mejora vs Persistencia [%]', fontweight='bold')
            ax3.set_title('c) Mejora vs Modelo de Persistencia', fontweight='bold')
            ax3.set_xticks(range(len(mejoras)))
            ax3.set_xticklabels(labels_mejora, rotation=45)
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax3.grid(True, alpha=0.3, axis='y')
            
            # Añadir valores en barras
            for bar, mejora in zip(bars_mejora, mejoras):
                ax3.text(bar.get_x() + bar.get_width()/2, 
                        bar.get_height() + (0.5 if mejora > 0 else -10),
                        f'{mejora:.1f}%', ha='center', va='bottom' if mejora > 0 else 'top',
                        fontsize=9)
        
        # 4. Pérdidas económicas
        ax4 = axes[1, 1]
        
        perdidas = []
        for m in modelos:
            if m != 'persistence':
                perdida = self.metricas_clave[m]['perdidas_mwh'] * self.metricas_clave[m]['factor_anualizacion']
                perdidas.append(perdida)
        
        if perdidas:
            colors_perdidas = ['red' if p > 0 else 'blue' for p in perdidas]
            bars_perdidas = ax4.bar(range(len(perdidas)), perdidas, 
                                   color=colors_perdidas, alpha=0.7)
            
            ax4.set_xlabel('Modelo', fontweight='bold')
            ax4.set_ylabel('Pérdidas Anualizadas [MWh]', fontweight='bold')
            ax4.set_title('d) Pérdidas Energéticas Anualizadas', fontweight='bold')
            ax4.set_xticks(range(len(perdidas)))
            ax4.set_xticklabels([self.config.MODEL_NAMES.get(m, m) 
                               for m in modelos if m != 'persistence'], rotation=45)
            ax4.grid(True, alpha=0.3, axis='y')
            
            # Añadir valor económico
            for i, (bar, perdida) in enumerate(zip(bars_perdidas, perdidas)):
                valor_usd = perdida * 50  # 50 USD/MWh
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                        f'${valor_usd:,.0f}', ha='center', va='bottom', fontsize=9)
        
        plt.suptitle('7.5 Métricas Energéticas Clave - Análisis Ejecutivo', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.5_metricas_clave.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def generar_reporte_ejecutivo(self):
        """Generar reporte ejecutivo con conclusiones"""
        print("\n📄 Generando reporte ejecutivo...")
        
        if not self.metricas_clave:
            print("  ❌ No hay métricas clave para reporte")
            return
        
        # Encontrar mejor modelo (excluyendo persistencia)
        mejor_modelo = None
        mejor_skill = -np.inf
        
        for model_name, metricas in self.metricas_clave.items():
            if model_name != 'persistence':
                skill = metricas.get('skill_score_energetico_porc', 0)
                if skill is not None and skill > mejor_skill:
                    mejor_skill = skill
                    mejor_modelo = model_name
        
        # Obtener métricas de persistencia para comparación
        if 'persistence' in self.metricas_clave:
            pers_metrics = self.metricas_clave['persistence']
        else:
            pers_metrics = None
        
        # Crear reporte en markdown
        reporte_lines = [
            "# 📊 REPORTE EJECUTIVO - CAPÍTULO 7",
            "## IMPACTO ENERGÉTICO DEL PRONÓSTICO",
            f"Fecha: {self.config.get_timestamp()}",
            "",
            "## 🎯 RESUMEN EJECUTIVO",
            ""
        ]
        
        if mejor_modelo and pers_metrics:
            mejor_metrics = self.metricas_clave[mejor_modelo]
            mejor_nombre = self.config.MODEL_NAMES.get(mejor_modelo, mejor_modelo)
            
            # Conclusiones clave
            reporte_lines.append(f"**🔹 MODELO ÓPTIMO:** {mejor_nombre}")
            reporte_lines.append(f"**🔹 SKILL SCORE ENERGÉTICO:** {mejor_skill:.1f}%")
            reporte_lines.append(f"**🔹 MEJORA VS PERSISTENCIA:** {mejor_metrics['mejora_vs_persistencia_porc']:.1f}%")
            reporte_lines.append(f"**🔹 ERROR ENERGÉTICO:** {mejor_metrics['perdidas_porc']:.2f}%")
            reporte_lines.append(f"**🔹 FACTOR DE PLANTA PREDICHO:** {mejor_metrics['factor_planta_pred']:.3f}")
            reporte_lines.append("")
            
            # Interpretación
            reporte_lines.append("## 📈 INTERPRETACIÓN TÉCNICA")
            reporte_lines.append("")
            
            if mejor_skill > 10:
                reporte_lines.append("✅ **ALTO VALOR AÑADIDO:** El modelo ML aporta mejoras significativas")
            elif mejor_skill > 0:
                reporte_lines.append("⚠️  **VALOR MODERADO:** Mejora marginal sobre persistencia")
            else:
                reporte_lines.append("❌ **VALOR LIMITADO:** Persistencia sigue siendo mejor referencia")
            
            reporte_lines.append("")
            
            # Impacto por régimen
            reporte_lines.append("## 🌬️ IMPACTO POR REGÍMEN DE VIENTO")
            reporte_lines.append("")
            
            if 'eficiencia_regimen' in mejor_metrics:
                for regimen, datos in mejor_metrics['eficiencia_regimen'].items():
                    if regimen != 'cortado':
                        regimen_label = regimen.upper()
                        error = datos['error_porcentaje']
                        contrib = datos['contribucion_energetica']
                        
                        if abs(error) < 5:
                            reporte_lines.append(f"• **{regimen_label}:** Error bajo ({error:.1f}%), Contribución: {contrib:.1f}%")
                        elif abs(error) < 15:
                            reporte_lines.append(f"• **{regimen_label}:** Error moderado ({error:.1f}%), Contribución: {contrib:.1f}%")
                        else:
                            reporte_lines.append(f"• **{regimen_label}:** Error alto ({error:.1f}%), Contribución: {contrib:.1f}%")
            
            reporte_lines.append("")
            
            # Recomendaciones operativas
            reporte_lines.append("## 🚀 RECOMENDACIONES OPERATIVAS")
            reporte_lines.append("")
            
            if mejor_skill > 10:
                reporte_lines.append("1. **IMPLEMENTAR PRONÓSTICO ML** en operaciones")
                reporte_lines.append("2. **ENFOCAR EN REGÍMENES MEDIO-ALTOS** donde el modelo es más preciso")
                reporte_lines.append("3. **MONITOREAR ERROR EN REGÍMENES BAJOS** para ajustes")
            elif mejor_skill > 0:
                reporte_lines.append("1. **VALIDAR CON MÁS DATOS** antes de implementación")
                reporte_lines.append("2. **OPTIMIZAR HIPERPARÁMETROS** para mejorar skill score")
                reporte_lines.append("3. **COMBINAR CON OTROS MODELOS** (ensamble)")
            else:
                reporte_lines.append("1. **MANTENER PERSISTENCIA** como baseline operativo")
                reporte_lines.append("2. **INVESTIGAR CAUSAS** de bajo desempeño ML")
                reporte_lines.append("3. **EXPLORAR OTROS ALGORITMOS** (LSTM, XGBoost)")
            
            reporte_lines.append("")
            
            # Implicaciones económicas
            reporte_lines.append("## 💰 IMPLICACIONES ECONÓMICAS")
            reporte_lines.append("")
            
            valor_perdidas = mejor_metrics['valor_perdidas_usd']
            aep_real = mejor_metrics['aep_real_mwh']
            precio_mwh = 50  # USD/MWh
            
            reporte_lines.append(f"**Producción anual estimada (AEP):** {aep_real:,.0f} MWh/año")
            reporte_lines.append(f"**Valor de producción:** ${aep_real * precio_mwh:,.0f} USD/año")
            reporte_lines.append(f"**Pérdidas por error de pronóstico:** ${valor_perdidas:,.0f} USD/año")
            reporte_lines.append("")
            
            if valor_perdidas < aep_real * precio_mwh * 0.01:  # Menos del 1%
                reporte_lines.append("✅ **ERROR ECONÓMICAMENTE ACEPTABLE**")
            elif valor_perdidas < aep_real * precio_mwh * 0.05:  # Menos del 5%
                reporte_lines.append("⚠️  **ERROR ECONÓMICAMENTE MODERADO**")
            else:
                reporte_lines.append("❌ **ERROR ECONÓMICAMENTE SIGNIFICATIVO**")
            
            reporte_lines.append("")
            
            # Veredicto final
            reporte_lines.append("## 🎯 VEREDICTO INGENIERIL")
            reporte_lines.append("")
            
            if mejor_skill > 10:
                reporte_lines.append("> **\"El uso de ML reduce el error energético en X%, " +
                                   "con mayor impacto en regímenes de viento medio–alto, " +
                                   "mejorando la estimación de energía disponible y la toma de decisiones operativas.\"**")
            elif mejor_skill > 0:
                reporte_lines.append("> **\"El ML muestra potencial pero requiere optimización. " +
                                   "La persistencia sigue siendo referencia sólida, " +
                                   "pero ML podría aportar valor en condiciones específicas.\"**")
            else:
                reporte_lines.append("> **\"La predictibilidad del recurso es limitada con modelos actuales. " +
                                   "Se recomienda enfocar en mejorar mediciones y features " +
                                   "antes de implementar pronósticos ML complejos.\"**")
        
        # Guardar reporte
        ruta_reporte = self.config.OUTPUT_DIR / "reportes" / "REPORTE_EJECUTIVO_CAP7.md"
        with open(ruta_reporte, 'w', encoding='utf-8') as f:
            f.write('\n'.join(reporte_lines))
        
        print(f"  ✓ Reporte ejecutivo: {ruta_reporte}")
        
        # También guardar en formato más estructurado
        import json
        ruta_json = self.config.OUTPUT_DIR / "reportes" / "resumen_ejecutivo.json"
        
        resumen_json = {
            'mejor_modelo': mejor_modelo,
            'mejor_modelo_nombre': self.config.MODEL_NAMES.get(mejor_modelo, mejor_modelo) if mejor_modelo else None,
            'skill_score': mejor_skill if mejor_modelo else None,
            'metricas_clave': self.metricas_clave,
            'timestamp': self.config.get_timestamp(),
            'conclusion': 'alto_valor' if mejor_skill and mejor_skill > 10 else 
                         'valor_moderado' if mejor_skill and mejor_skill > 0 else 
                         'valor_limitativo'
        }
        
        with open(ruta_json, 'w', encoding='utf-8') as f:
            json.dump(resumen_json, f, indent=2, default=str)
        
        print(f"  ✓ Resumen JSON: {ruta_json}")
        
        return ruta_reporte
    
    def generar_tabla_resumen(self):
        """Generar tabla resumen de métricas clave"""
        print("\n📋 Generando tabla resumen de métricas clave...")
        
        if not self.metricas_clave:
            print("  ❌ No hay métricas clave")
            return None
        
        # Crear DataFrame
        filas = []
        for model_name, metricas in self.metricas_clave.items():
            fila = {
                'Modelo': self.config.MODEL_NAMES.get(model_name, model_name),
                'AEP Real [MWh/año]': f"{metricas['aep_real_mwh']:,.0f}",
                'AEP Pred [MWh/año]': f"{metricas['aep_pred_mwh']:,.0f}",
                'ΔAEP [%]': f"{metricas['delta_aep_porc']:.2f}",
                'Factor Planta Real': f"{metricas['factor_planta_real']:.3f}",
                'Factor Planta Pred': f"{metricas['factor_planta_pred']:.3f}",
                'Pérdidas [MWh/año]': f"{metricas['perdidas_mwh'] * metricas['factor_anualizacion']:,.0f}",
                'Pérdidas [%]': f"{metricas['perdidas_porc']:.2f}",
                'Valor Pérdidas [USD/año]': f"${metricas['valor_perdidas_usd']:,.0f}",
                'Skill Score [%]': f"{metricas.get('skill_score_energetico_porc', 'N/A')}",
                'Mejora vs Persistencia [%]': f"{metricas.get('mejora_vs_persistencia_porc', 'N/A')}"
            }
            filas.append(fila)
        
        df_resumen = pd.DataFrame(filas)
        
        # Guardar
        ruta_tabla = self.config.OUTPUT_DIR / "tablas" / "7.5_resumen_metricas_clave.csv"
        df_resumen.to_csv(ruta_tabla, index=False, encoding='utf-8')
        
        print(f"  ✓ Tabla resumen: {ruta_tabla}")
        
        # Mostrar en consola
        print("\n" + "="*120)
        print("TABLA 7.5 - MÉTRICAS ENERGÉTICAS CLAVE")
        print("="*120)
        print(df_resumen.to_string(index=False))
        print("="*120)
        
        return df_resumen
    
    def guardar_resultados(self):
        """Guardar resultados de métricas clave"""
        print("\n💾 Guardando métricas clave...")
        
        # Guardar métricas clave en JSON
        import json
        
        ruta_metricas = self.config.OUTPUT_DIR / "tablas" / "7.5_metricas_clave.json"
        with open(ruta_metricas, 'w', encoding='utf-8') as f:
            json.dump(self.metricas_clave, f, indent=2, default=str)
        
        print(f"  ✓ Métricas clave JSON: {ruta_metricas}")
        
        # Generar tabla resumen
        tabla = self.generar_tabla_resumen()
        
        # Generar reporte ejecutivo
        reporte = self.generar_reporte_ejecutivo()
        
        return ruta_metricas
    
    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo de métricas clave"""
        self.calcular_metricas_clave()
        self.grafico_aep_comparativo()
        self.guardar_resultados()
        
        return self.metricas_clave