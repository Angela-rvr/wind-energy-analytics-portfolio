"""
step3_analisis_ciclo_horario.py
4.2 Ciclo horario del viento (features temporales)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Importación consistente con el sistema
from .config import Config

class AnalisisCicloHorario:
    """4.2 Ciclo horario del viento"""
    
    def __init__(self, df_ml):
        self.df = df_ml
        self.config = Config
        self.resultados = {}
        
    def calcular_ciclo_horario(self):
        """Calcular ciclo horario por mes y anual"""
        print("\n" + "="*60)
        print("4.2 ANÁLISIS DEL CICLO HORARIO")
        print("="*60)
        
        # Asegurar que tenemos las columnas temporales
        if 'hour' not in self.df.columns:
            self.df['hour'] = self.df.index.hour
        if 'month' not in self.df.columns:
            self.df['month'] = self.df.index.month
        
        # Ciclo horario anual
        ciclo_anual = self.df.groupby('hour')[self.config.SENSOR_BASE].agg([
            'mean', 'std', 'count', 'min', 'max'
        ]).reset_index()
        
        ciclo_anual['coef_variacion'] = ciclo_anual['std'] / ciclo_anual['mean']
        
        # Ciclo horario por mes
        ciclo_mensual = self.df.groupby(['month', 'hour'])[self.config.SENSOR_BASE].agg([
            'mean', 'std', 'count'
        ]).reset_index()
        
        # Calcular amplitud
        amplitud_anual = ciclo_anual['mean'].max() - ciclo_anual['mean'].min()
        amplitud_por_mes = []
        
        for mes in range(1, 13):
            datos_mes = ciclo_mensual[ciclo_mensual['month'] == mes]
            if len(datos_mes) > 0:
                amplitud = datos_mes['mean'].max() - datos_mes['mean'].min()
                amplitud_por_mes.append({
                    'month': mes,
                    'amplitud': amplitud,
                    'hora_max': datos_mes.loc[datos_mes['mean'].idxmax(), 'hour'],
                    'hora_min': datos_mes.loc[datos_mes['mean'].idxmin(), 'hour']
                })
        
        self.resultados['ciclo_anual'] = ciclo_anual
        self.resultados['ciclo_mensual'] = ciclo_mensual
        self.resultados['amplitudes'] = pd.DataFrame(amplitud_por_mes)
        
        print(f"📏 Amplitud del ciclo horario anual: {amplitud_anual:.3f} m/s")
        print(f"🕐 Hora de máximo anual: {ciclo_anual.loc[ciclo_anual['mean'].idxmax(), 'hour']}:00")
        print(f"🕐 Hora de mínimo anual: {ciclo_anual.loc[ciclo_anual['mean'].idxmin(), 'hour']}:00")
        
        return self.resultados
    
    def grafico_ciclo_horario_anual(self):
        """Gráfico del ciclo horario anual"""
        print("\n📈 Generando gráfico de ciclo horario anual...")
        
        ciclo_anual = self.resultados['ciclo_anual']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Línea principal con banda de desviación estándar
        ax.plot(ciclo_anual['hour'], ciclo_anual['mean'], 
               'o-', linewidth=3, markersize=8, label='Media')
        
        ax.fill_between(ciclo_anual['hour'],
                       ciclo_anual['mean'] - ciclo_anual['std'],
                       ciclo_anual['mean'] + ciclo_anual['std'],
                       alpha=0.3, label='± 1σ')
        
        # Configurar gráfico
        ax.set_xlabel('Hora del día', fontsize=12, fontweight='bold')
        ax.set_ylabel('Velocidad del viento [m/s]', fontsize=12, fontweight='bold')
        
        titulo = f'4.2 Ciclo Horario Anual del Viento a 80m\nPeriodo {self.config.get_periodo_str()}'
        ax.set_title(titulo, fontsize=14, fontweight='bold', pad=20)
        
        ax.set_xticks(range(0, 24, 2))
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left')
        
        # Añadir estadísticas
        max_hora = ciclo_anual.loc[ciclo_anual['mean'].idxmax(), 'hour']
        min_hora = ciclo_anual.loc[ciclo_anual['mean'].idxmin(), 'hour']
        amplitud = ciclo_anual['mean'].max() - ciclo_anual['mean'].min()
        
        stats_text = f"""Estadísticas ciclo anual:
        Hora de máximo: {max_hora}:00
        Hora de mínimo: {min_hora}:00  
        Amplitud: {amplitud:.3f} m/s
        Variabilidad (σ/μ): {ciclo_anual['coef_variacion'].mean():.3f}
        """
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "4.2_ciclo_horario_anual.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def grafico_ciclo_horario_mensual(self):
        """Gráfico del ciclo horario por mes"""
        print("\n📊 Generando gráfico de ciclo horario mensual...")
        
        ciclo_mensual = self.resultados['ciclo_mensual']
        
        fig, axes = plt.subplots(3, 4, figsize=(16, 12), sharex=True, sharey=True)
        axes = axes.flatten()
        
        meses_nombre = ['Enero', 'Febrero', 'Marzo', 'Abril',
                       'Mayo', 'Junio', 'Julio', 'Agosto',
                       'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']
        
        for i, mes in enumerate(range(1, 13)):
            ax = axes[i]
            datos_mes = ciclo_mensual[ciclo_mensual['month'] == mes]
            
            if len(datos_mes) > 0:
                ax.plot(datos_mes['hour'], datos_mes['mean'], 
                       'o-', linewidth=2, markersize=4)
                
                # Banda de desviación estándar
                ax.fill_between(datos_mes['hour'],
                               datos_mes['mean'] - datos_mes['std'],
                               datos_mes['mean'] + datos_mes['std'],
                               alpha=0.2)
            
            ax.set_title(meses_nombre[i], fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Solo poner etiquetas en los bordes
            if i >= 8:
                ax.set_xlabel('Hora')
            if i % 4 == 0:
                ax.set_ylabel('WS [m/s]')
        
        plt.suptitle('4.2 Ciclo Horario Mensual del Viento a 80m\nImplicaciones para Features Temporales', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "4.2_ciclo_horario_mensual.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def grafico_encoding_circular(self):
        """Gráfico de encoding circular para hora"""
        print("\n🌀 Generando gráfico de encoding circular...")
        
        # Crear figura con proyección polar
        fig = plt.figure(figsize=(12, 10))
        
        # Subplot 1: Representación polar
        ax1 = plt.subplot(2, 2, 1, projection='polar')
        
        horas = np.arange(0, 24)
        valores = np.sin(2 * np.pi * horas / 24)
        
        ax1.plot(2 * np.pi * horas / 24, valores, 'o-', linewidth=2)
        ax1.set_title('Encoding: sin(2π * hora/24)', fontweight='bold')
        ax1.grid(True)
        
        # Subplot 2: Representación polar cos
        ax2 = plt.subplot(2, 2, 2, projection='polar')
        
        valores = np.cos(2 * np.pi * horas / 24)
        ax2.plot(2 * np.pi * horas / 24, valores, 'o-', linewidth=2)
        ax2.set_title('Encoding: cos(2π * hora/24)', fontweight='bold')
        ax2.grid(True)
        
        # Subplot 3: Scatter en espacio circular
        ax3 = plt.subplot(2, 2, 3)
        
        # Simular datos
        horas_continuas = np.linspace(0, 24, 1000)
        sin_h = np.sin(2 * np.pi * horas_continuas / 24)
        cos_h = np.cos(2 * np.pi * horas_continuas / 24)
        
        ax3.scatter(sin_h, cos_h, c=horas_continuas, cmap='hsv', s=20, alpha=0.6)
        ax3.set_xlabel('sin(hora)')
        ax3.set_ylabel('cos(hora)')
        ax3.set_title('Espacio de Features Circulares', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Añadir círculo unitario
        circle = plt.Circle((0, 0), 1, fill=False, linestyle='--', alpha=0.5)
        ax3.add_patch(circle)
        ax3.set_aspect('equal')
        
        # Subplot 4: Comparación con encoding lineal
        ax4 = plt.subplot(2, 2, 4)
        
        # Problema del encoding lineal: 23:59 ≠ 00:01
        horas_lineal = list(range(24)) + [0]
        ax4.plot(horas_lineal, [0]*25, 'r-', label='Encoding lineal (problema)')
        ax4.plot(horas, np.sin(2 * np.pi * horas / 24), 'b-', label='Encoding circular')
        ax4.set_xlabel('Hora')
        ax4.set_title('Comparación: Lineal vs Circular', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle('4.2 Encoding Circular para Variables Temporales (BEST PRACTICE ML)', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "4.2_encoding_circular.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def generar_tabla_resultados(self):
        """Generar tabla con resultados del ciclo horario"""
        print("\n💾 Guardando tablas de resultados...")
        
        # Guardar ciclo anual
        ruta_tabla_anual = self.config.OUTPUT_DIR / "tablas" / "4.2_ciclo_horario_anual.csv"
        self.resultados['ciclo_anual'].to_csv(ruta_tabla_anual, index=False, encoding='utf-8')
        print(f"  ✓ Ciclo anual: {ruta_tabla_anual}")
        
        # Guardar ciclo mensual
        ruta_tabla_mensual = self.config.OUTPUT_DIR / "tablas" / "4.2_ciclo_horario_mensual.csv"
        self.resultados['ciclo_mensual'].to_csv(ruta_tabla_mensual, index=False, encoding='utf-8')
        print(f"  ✓ Ciclo mensual: {ruta_tabla_mensual}")
        
        # Guardar amplitudes
        ruta_tabla_amplitudes = self.config.OUTPUT_DIR / "tablas" / "4.2_amplitudes_mensuales.csv"
        self.resultados['amplitudes'].to_csv(ruta_tabla_amplitudes, index=False, encoding='utf-8')
        print(f"  ✓ Amplitudes: {ruta_tabla_amplitudes}")
        
        # Generar recomendaciones
        print("\n📋 RECOMENDACIONES PARA FEATURES TEMPORALES:")
        
        amplitud = self.resultados['ciclo_anual']['mean'].max() - \
                  self.resultados['ciclo_anual']['mean'].min()
        
        if amplitud > 1.0:
            print("  ✅ CICLO HORARIO FUERTE (amplitud > 1.0 m/s)")
            print("     • Incluir features: hour, sin_hour, cos_hour")
            print("     • Considerar interacciones: hour × month")
            print("     • Modelos: tree-based (XGBoost, LightGBM) con splits por hora")
        elif amplitud > 0.5:
            print("  ⚠️  CICLO HORARIO MODERADO (0.5 < amplitud < 1.0 m/s)")
            print("     • Incluir features: sin_hour, cos_hour")
            print("     • Evaluar importancia en feature selection")
        else:
            print("  ℹ️  CICLO HORARIO DÉBIL (amplitud < 0.5 m/s)")
            print("     • Feature secundario")
            print("     • Combinar con otras variables temporales")
        
        return self.resultados
    
    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo de ciclo horario"""
        self.calcular_ciclo_horario()
        self.grafico_ciclo_horario_anual()
        self.grafico_ciclo_horario_mensual()
        self.grafico_encoding_circular()
        self.generar_tabla_resultados()
        
        return self.resultados