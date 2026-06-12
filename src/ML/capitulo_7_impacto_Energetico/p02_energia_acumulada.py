"""
02_energia_acumulada.py
7.2 Energía pronosticada vs real
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap7

class EnergiaAcumulada:
    """7.2 Cálculo de energía acumulada"""
    
    def __init__(self, resultados_potencia):
        self.resultados_potencia = resultados_potencia
        self.config = ConfigCap7
        self.resultados_energia = {}
        
    def calcular_energia_acumulada(self):
        """Calcular energía acumulada para cada modelo"""
        print("\n" + "="*70)
        print("7.2 ENERGÍA ACUMULADA")
        print("="*70)
        
        print("\n🔋 Calculando energía acumulada...")
        print(f"   • Paso temporal: {self.config.TIME_STEP_HOURS:.3f} horas (10 min)")
        print(f"   • Conversión: Energía [kWh] = Potencia [kW] × {self.config.TIME_STEP_HOURS:.3f} h")
        
        resultados_energia = {}
        
        for model_name, datos in self.resultados_potencia.items():
            print(f"\n   📊 Procesando {model_name}...")
            
            df = datos['df'].copy()
            
            # Calcular energía instantánea
            df['e_real_kwh'] = self.config.power_to_energy(df['p_real_kw'])
            df['e_pred_kwh'] = self.config.power_to_energy(df['p_pred_kw'])
            df['e_error_kwh'] = df['e_pred_kwh'] - df['e_real_kwh']
            
            # Calcular energía acumulada
            df['e_real_cum_kwh'] = df['e_real_kwh'].cumsum()
            df['e_pred_cum_kwh'] = df['e_pred_kwh'].cumsum()
            df['e_error_cum_kwh'] = df['e_error_kwh'].cumsum()
            
            # Calcular energía diaria
            df['fecha'] = df.index.date
            energia_diaria = df.groupby('fecha').agg({
                'e_real_kwh': 'sum',
                'e_pred_kwh': 'sum'
            }).reset_index()
            
            energia_diaria['e_error_kwh'] = energia_diaria['e_pred_kwh'] - energia_diaria['e_real_kwh']
            energia_diaria['e_error_porcentaje'] = (
                energia_diaria['e_error_kwh'] / energia_diaria['e_real_kwh'] * 100
            ).replace([np.inf, -np.inf], np.nan)
            
            # Estadísticas
            total_energia_real = df['e_real_kwh'].sum()
            total_energia_pred = df['e_pred_kwh'].sum()
            error_total = total_energia_pred - total_energia_real
            error_porcentaje = (error_total / total_energia_real * 100) if total_energia_real > 0 else np.nan
            
            # Calcular factor de planta
            horas_totales = len(df) * self.config.TIME_STEP_HOURS
            factor_planta_real = total_energia_real / (self.config.P_RATED * horas_totales)
            factor_planta_pred = total_energia_pred / (self.config.P_RATED * horas_totales)
            
            resultados_energia[model_name] = {
                'df': df,
                'energia_diaria': energia_diaria,
                'estadisticas': {
                    'total_energia_real_kwh': total_energia_real,
                    'total_energia_pred_kwh': total_energia_pred,
                    'error_total_kwh': error_total,
                    'error_porcentaje': error_porcentaje,
                    'horas_analizadas': horas_totales,
                    'factor_planta_real': factor_planta_real,
                    'factor_planta_pred': factor_planta_pred,
                    'dias_analizados': len(energia_diaria),
                    'energia_diaria_promedio_kwh': energia_diaria['e_real_kwh'].mean()
                }
            }
            
            print(f"     • Energía total real: {total_energia_real/1000:,.1f} MWh")
            print(f"     • Energía total predicha: {total_energia_pred/1000:,.1f} MWh")
            print(f"     • Error energético: {error_total/1000:,.1f} MWh ({error_porcentaje:.2f}%)")
            print(f"     • Factor de planta real: {factor_planta_real:.3f}")
            print(f"     • Factor de planta predicho: {factor_planta_pred:.3f}")
        
        self.resultados_energia = resultados_energia
        return resultados_energia
    
    def grafico_energia_acumulada(self):
        """Gráfico de energía acumulada por modelo"""
        print("\n📈 Generando gráfico de energía acumulada...")
        
        if not self.resultados_energia:
            print("  ❌ No hay resultados de energía")
            return
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Gráfico 1: Energía acumulada por modelo
        ax1 = axes[0]
        
        for model_name, datos in self.resultados_energia.items():
            df = datos['df']
            color = self.config.MODEL_COLORS.get(model_name, 'gray')
            label = self.config.MODEL_NAMES.get(model_name, model_name)
            
            # Solo mostrar cada 100 puntos para mejorar rendimiento
            step = max(1, len(df) // 1000)
            ax1.plot(df.index[::step], df['e_real_cum_kwh'][::step] / 1000,
                    color=color, linestyle='-', linewidth=2, 
                    label=f'{label} - Real', alpha=0.8)
            
            ax1.plot(df.index[::step], df['e_pred_cum_kwh'][::step] / 1000,
                    color=color, linestyle='--', linewidth=1.5,
                    label=f'{label} - Predicho', alpha=0.6)
        
        ax1.set_xlabel('Fecha', fontweight='bold')
        ax1.set_ylabel('Energía Acumulada [MWh]', fontweight='bold')
        ax1.set_title('7.2 Energía Acumulada - Real vs Predicho por Modelo', 
                     fontsize=14, fontweight='bold', pad=20)
        ax1.legend(ncol=2, loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Formatear eje Y
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))
        
        # Gráfico 2: Error acumulado por modelo
        ax2 = axes[1]
        
        for model_name, datos in self.resultados_energia.items():
            df = datos['df']
            color = self.config.MODEL_COLORS.get(model_name, 'gray')
            label = self.config.MODEL_NAMES.get(model_name, model_name)
            
            step = max(1, len(df) // 1000)
            ax2.plot(df.index[::step], df['e_error_cum_kwh'][::step] / 1000,
                    color=color, linewidth=2, label=label, alpha=0.8)
        
        ax2.set_xlabel('Fecha', fontweight='bold')
        ax2.set_ylabel('Error Acumulado [MWh]', fontweight='bold')
        ax2.set_title('Error Energético Acumulado por Modelo', fontweight='bold')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Formatear eje Y
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))
        
        # Añadir estadísticas generales
        total_real = 0
        total_pred = 0
        
        for model_name, datos in self.resultados_energia.items():
            stats = datos['estadisticas']
            total_real = stats['total_energia_real_kwh']
            total_pred = stats['total_energia_pred_kwh']
            break  # Todos deberían tener el mismo total real
        
        error_total = total_pred - total_real
        error_porcentaje = (error_total / total_real * 100) if total_real > 0 else 0
        
        stats_text = f"""Resumen Energético (Test Set):
        • Energía real total: {total_real/1000:,.0f} MWh
        • Periodo analizado: {self.resultados_energia[list(self.resultados_energia.keys())[0]]['estadisticas']['horas_analizadas']:.0f} horas
        • Error energético total: {error_total/1000:,.0f} MWh ({error_porcentaje:.2f}%)
        • Factor de planta promedio: {self.resultados_energia[list(self.resultados_energia.keys())[0]]['estadisticas']['factor_planta_real']:.3f}"""
        
        plt.figtext(0.02, 0.02, stats_text, fontsize=9,
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.2_energia_acumulada.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def grafico_energia_diaria(self):
        """Gráfico de energía diaria real vs predicha"""
        print("\n📊 Generando gráfico de energía diaria...")
        
        if not self.resultados_energia:
            print("  ❌ No hay resultados de energía")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Obtener datos de persistencia como referencia
        if 'persistence' in self.resultados_energia:
            datos_pers = self.resultados_energia['persistence']['energia_diaria']
        else:
            datos_pers = None
        
        for idx, (model_name, datos) in enumerate(self.resultados_energia.items()):
            if idx >= 4:  # Máximo 4 subplots
                break
                
            ax = axes[idx // 2, idx % 2]
            energia_diaria = datos['energia_diaria']
            
            # Gráfico de barras diarias
            x_pos = np.arange(len(energia_diaria))
            width = 0.35
            
            # Mostrar solo cada 5 días para legibilidad
            step = max(1, len(energia_diaria) // 30)
            x_pos_subset = x_pos[::step]
            real_subset = energia_diaria['e_real_kwh'].iloc[::step] / 1000  # Convertir a MWh
            pred_subset = energia_diaria['e_pred_kwh'].iloc[::step] / 1000
            
            ax.bar(x_pos_subset - width/2, real_subset, width, 
                  label='Real', alpha=0.7, color='blue')
            ax.bar(x_pos_subset + width/2, pred_subset, width,
                  label='Predicho', alpha=0.7, color='red')
            
            # Configurar
            model_label = self.config.MODEL_NAMES.get(model_name, model_name)
            ax.set_xlabel('Días', fontweight='bold')
            ax.set_ylabel('Energía Diaria [MWh]', fontweight='bold')
            ax.set_title(f'Energía Diaria - {model_label}', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
            
            # Rotar etiquetas de fecha
            if len(energia_diaria) > 0:
                dates = pd.to_datetime(energia_diaria['fecha'].iloc[::step])
                ax.set_xticks(x_pos_subset)
                ax.set_xticklabels([d.strftime('%d/%m') for d in dates], rotation=45)
        
        plt.suptitle('7.2 Energía Diaria Real vs Predicha por Modelo', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.2_energia_diaria.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def guardar_resultados(self):
        """Guardar resultados de energía acumulada"""
        print("\n💾 Guardando resultados de energía...")
        
        for model_name, datos in self.resultados_energia.items():
            # Guardar DataFrame con energía
            ruta_datos = self.config.OUTPUT_DIR / "datos_intermedios" / f"7.2_energia_{model_name}.parquet"
            datos['df'].to_parquet(ruta_datos)
            
            # Guardar energía diaria
            ruta_diaria = self.config.OUTPUT_DIR / "datos_intermedios" / f"7.2_energia_diaria_{model_name}.csv"
            datos['energia_diaria'].to_csv(ruta_diaria, index=False, encoding='utf-8')
            
            print(f"  • {model_name}: {ruta_datos}")
            print(f"     Diaria: {ruta_diaria}")
        
        # Guardar estadísticas resumen
        resumen = {}
        for model_name, datos in self.resultados_energia.items():
            resumen[model_name] = datos['estadisticas']
        
        import json
        ruta_resumen = self.config.OUTPUT_DIR / "tablas" / "7.2_resumen_energia.json"
        with open(ruta_resumen, 'w', encoding='utf-8') as f:
            json.dump(resumen, f, indent=2, default=str)
        
        print(f"  ✓ Resumen: {ruta_resumen}")
        
        return ruta_resumen
    
    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo de energía"""
        self.calcular_energia_acumulada()
        self.grafico_energia_acumulada()
        self.grafico_energia_diaria()
        self.guardar_resultados()
        
        return self.resultados_energia