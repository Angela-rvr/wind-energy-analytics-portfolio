"""
step2_analisis_persistencia.py
Análisis de persistencia del viento (autocorrelación 1-lag)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Importación consistente con la estructura de paquetes
from .config import Config

class AnalisisPersistencia:
    """4.1 Persistencia del viento (autocorrelación 1-lag)"""
    
    def __init__(self, df_ml):
        self.df = df_ml
        self.config = Config
        self.resultados = {}
        
    def calcular_persistencia(self, lags=None):
        """Calcular persistencia para diferentes lags"""
        print("\n" + "="*60)
        print("4.1 ANÁLISIS DE PERSISTENCIA DEL VIENTO")
        print("="*60)
        
        if lags is None:
            lags = self.config.LAGS_PERSISTENCIA
        
        ws_series = self.df[self.config.SENSOR_BASE].dropna()
        
        resultados = {}
        for lag in lags:
            # Crear series desplazadas
            ws_t = ws_series.iloc[:-lag] if lag > 0 else ws_series
            ws_tplus = ws_series.shift(-lag).dropna()
            
            # Alinear series
            min_len = min(len(ws_t), len(ws_tplus))
            ws_t = ws_t.iloc[:min_len]
            ws_tplus = ws_tplus.iloc[:min_len]
            
            # Calcular correlación
            if len(ws_t) > 10:
                correlacion = ws_t.corr(ws_tplus)
                
                # Calcular R² de regresión lineal
                slope, intercept, r_value, p_value, std_err = stats.linregress(ws_t, ws_tplus)
                r2 = r_value ** 2
                
                resultados[lag] = {
                    'lag_minutos': lag * 10,
                    'correlacion': correlacion,
                    'r2': r2,
                    'pendiente': slope,
                    'intercepto': intercept,
                    'p_value': p_value,
                    'n_muestras': len(ws_t)
                }
                
                print(f"Lag {lag:2d} ({lag*10:3d} min): "
                      f"r = {correlacion:.4f}, R² = {r2:.4f}, "
                      f"N = {len(ws_t):,}")
        
        self.resultados['persistencia'] = resultados
        return resultados
    
    def grafico_scatter_persistencia(self, lag=1):
        """Gráfico scatter WS(t) vs WS(t+lag)"""
        print(f"\n📈 Generando gráfico de persistencia (lag={lag})...")
        
        ws_series = self.df[self.config.SENSOR_BASE].dropna()
        ws_t = ws_series.iloc[:-lag]
        ws_tplus = ws_series.shift(-lag).dropna()
        
        # Alinear
        min_len = min(len(ws_t), len(ws_tplus))
        ws_t = ws_t.iloc[:min_len]
        ws_tplus = ws_tplus.iloc[:min_len]
        
        # Crear figura
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Scatter con densidad (hexbin para muchos puntos)
        hb = ax.hexbin(ws_t, ws_tplus, gridsize=50, cmap='Blues', 
                      mincnt=1, alpha=0.8)
        
        # Línea 1:1 (referencia)
        lim_min = min(ws_t.min(), ws_tplus.min())
        lim_max = max(ws_t.max(), ws_tplus.max())
        ax.plot([lim_min, lim_max], [lim_min, lim_max], 
               'r--', alpha=0.7, linewidth=2, label='Línea 1:1')
        
        # Línea de regresión
        if len(ws_t) > 10:
            slope, intercept, r_value, p_value, std_err = stats.linregress(ws_t, ws_tplus)
            x_range = np.linspace(lim_min, lim_max, 100)
            y_pred = slope * x_range + intercept
            
            ax.plot(x_range, y_pred, 'g-', linewidth=3, 
                   label=f'Regresión (R² = {r_value**2:.3f})')
        
        # Configurar gráfico
        ax.set_xlabel(f'WS(t) [m/s]', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'WS(t+{lag*10}min) [m/s]', fontsize=12, fontweight='bold')
        
        titulo = f'4.1 Persistencia del Viento a 80m\nWS(t) vs WS(t+{lag*10}min) - Periodo {self.config.get_periodo_str()}'
        ax.set_title(titulo, fontsize=14, fontweight='bold', pad=20)
        
        # Barra de color
        cbar = plt.colorbar(hb, ax=ax)
        cbar.set_label('Densidad de puntos', fontsize=10)
        
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Texto con estadísticas
        if len(ws_t) > 10:
            stats_text = f"""Estadísticas (lag={lag*10} min):
            N = {len(ws_t):,} pares
            Correlación = {ws_t.corr(ws_tplus):.3f}
            R² = {r_value**2:.3f}
            Pendiente = {slope:.3f}
            """
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', 
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / f"4.1_persistencia_lag{lag}.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def grafico_autocorrelacion(self):
        """Gráfico de autocorrelación para múltiples lags"""
        print("\n📊 Generando gráfico de autocorrelación...")
        
        if 'persistencia' not in self.resultados:
            print("  ❌ Error: Primero calcular persistencia")
            return
        
        resultados = self.resultados['persistencia']
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Gráfico 1: Correlación vs lag
        lags = list(resultados.keys())
        correlaciones = [resultados[lag]['correlacion'] for lag in lags]
        minutos = [resultados[lag]['lag_minutos'] for lag in lags]
        
        bars = ax1.bar(range(len(lags)), correlaciones, color='steelblue', alpha=0.7)
        ax1.axhline(y=0, color='black', linewidth=0.8)
        
        ax1.set_xlabel('Lag (minutos)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Coeficiente de autocorrelación', fontsize=12, fontweight='bold')
        ax1.set_title('Autocorrelación del Viento a 80m', fontsize=14, fontweight='bold')
        
        ax1.set_xticks(range(len(lags)))
        ax1.set_xticklabels(minutos)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Añadir valores en barras
        for bar, corr in zip(bars, correlaciones):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{corr:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Gráfico 2: Decaimiento exponencial
        ax2.plot(minutos, correlaciones, 'o-', linewidth=2, markersize=8)
        
        # Ajustar curva exponencial (opcional)
        try:
            from scipy.optimize import curve_fit
            
            def exp_decay(x, a, b, c):
                return a * np.exp(-b * np.array(x)) + c
            
            popt, pcov = curve_fit(exp_decay, minutos, correlaciones, 
                                  p0=[1, 0.001, 0])
            minutos_fit = np.linspace(min(minutos), max(minutos), 100)
            correlaciones_fit = exp_decay(minutos_fit, *popt)
            
            ax2.plot(minutos_fit, correlaciones_fit, 'r--', 
                    label=f'Decaimiento exponencial\nτ = {1/popt[1]:.0f} min')
            ax2.legend()
        except:
            pass
        
        ax2.set_xlabel('Lag (minutos)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Correlación', fontsize=12, fontweight='bold')
        ax2.set_title('Decaimiento de la Persistencia', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='black', linewidth=0.8)
        
        plt.suptitle('4.1 Análisis de Persistencia - Implicaciones para ML', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "4.1_autocorrelacion.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def generar_tabla_resultados(self):
        """Generar tabla con resultados de persistencia"""
        if 'persistencia' not in self.resultados:
            print("  ❌ Error: Primero calcular persistencia")
            return
        
        resultados = self.resultados['persistencia']
        
        # Crear DataFrame
        datos = []
        for lag, vals in resultados.items():
            datos.append({
                'lag_pasos': lag,
                'lag_minutos': vals['lag_minutos'],
                'correlacion': vals['correlacion'],
                'r2': vals['r2'],
                'pendiente': vals['pendiente'],
                'intercepto': vals['intercepto'],
                'p_value': vals['p_value'],
                'n_muestras': vals['n_muestras']
            })
        
        df_resultados = pd.DataFrame(datos)
        
        # Guardar
        ruta_tabla = self.config.OUTPUT_DIR / "tablas" / "4.1_persistencia.csv"
        df_resultados.to_csv(ruta_tabla, index=False, encoding='utf-8')
        
        print(f"  ✓ Tabla guardada: {ruta_tabla}")
        
        # Imprimir interpretación
        print("\n📋 INTERPRETACIÓN PARA ML:")
        if len(df_resultados) > 0:
            lag1 = df_resultados[df_resultados['lag_pasos'] == 1]
            if len(lag1) > 0:
                r2 = lag1.iloc[0]['r2']
                if r2 > 0.8:
                    print("  → ALTA PERSISTENCIA: Excelente para modelos autoregresivos")
                    print("    • Incluir lags: WS(t-1), WS(t-2), WS(t-3)")
                    print("    • Modelos recomendados: ARIMA, LSTM, XGBoost con lags")
                elif r2 > 0.6:
                    print("  → PERSISTENCIA MODERADA: Bueno para modelos autoregresivos")
                    print("    • Incluir lags: WS(t-1), WS(t-2)")
                    print("    • Combinar con otras features")
                else:
                    print("  → BAJA PERSISTENCIA: Considerar features adicionales")
                    print("    • No depender solo de lags")
                    print("    • Incluir variables exógenas: hora, dirección, etc.")
        
        return df_resultados
    
    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo de persistencia"""
        self.calcular_persistencia()
        self.grafico_scatter_persistencia(lag=1)
        self.grafico_autocorrelacion()
        self.generar_tabla_resultados()
        
        return self.resultados