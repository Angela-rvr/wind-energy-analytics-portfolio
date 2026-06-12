"""
step4_analisis_variabilidad.py
4.3 Variabilidad intradiaria y Volatilidad para ML
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Importación consistente
from .config import Config

class AnalisisVariabilidad:
    """4.3 Variabilidad intradiaria"""
    
    def __init__(self, df_ml):
        self.df = df_ml
        self.config = Config
        self.resultados = {}
        
    def calcular_variabilidad_diaria(self):
        """Calcular estadísticas de variabilidad diaria"""
        print("\n" + "="*60)
        print("4.3 ANÁLISIS DE VARIABILIDAD INTRADIARIA")
        print("="*60)
        
        # Agrupar por día
        self.df['fecha'] = self.df.index.date
        
        estadisticas_diarias = self.df.groupby('fecha')[self.config.SENSOR_BASE].agg([
            'mean', 'std', 'min', 'max', 'count', 
            lambda x: np.percentile(x, 25),  # Q1
            lambda x: np.percentile(x, 75)   # Q3
        ]).reset_index()
        
        # Renombrar columnas
        estadisticas_diarias.columns = [
            'fecha', 'mean', 'std', 'min', 'max', 'count', 'q1', 'q3'
        ]
        
        # Calcular métricas adicionales
        estadisticas_diarias['rango'] = estadisticas_diarias['max'] - estadisticas_diarias['min']
        estadisticas_diarias['iqr'] = estadisticas_diarias['q3'] - estadisticas_diarias['q1']
        estadisticas_diarias['coef_variacion'] = estadisticas_diarias['std'] / estadisticas_diarias['mean']
        
        # Filtrar días con suficiente datos (> 100 registros ~ 16.7 horas)
        estadisticas_diarias = estadisticas_diarias[estadisticas_diarias['count'] >= 100]
        
        print(f"📅 Días analizados: {len(estadisticas_diarias)}")
        print(f"📊 Coeficiente de variación promedio: {estadisticas_diarias['coef_variacion'].mean():.3f}")
        print(f"📈 Desviación estándar promedio: {estadisticas_diarias['std'].mean():.3f} m/s")
        
        self.resultados['variabilidad_diaria'] = estadisticas_diarias
        return estadisticas_diarias
    
    def grafico_variabilidad_diaria(self):
        """Gráficos de variabilidad intradiaria"""
        print("\n📈 Generando gráficos de variabilidad...")
        
        datos = self.resultados['variabilidad_diaria']
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. Media vs Desviación estándar
        ax = axes[0, 0]
        scatter = ax.scatter(datos['mean'], datos['std'], alpha=0.6, s=20)
        ax.set_xlabel('Velocidad media diaria [m/s]', fontweight='bold')
        ax.set_ylabel('Desviación estándar diaria [m/s]', fontweight='bold')
        ax.set_title('a) Media vs Variabilidad', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Añadir línea de regresión
        if len(datos) > 10:
            slope, intercept, r_value, p_value, std_err = stats.linregress(datos['mean'], datos['std'])
            x_range = np.linspace(datos['mean'].min(), datos['mean'].max(), 100)
            ax.plot(x_range, slope * x_range + intercept, 'r-', 
                   label=f'R² = {r_value**2:.3f}')
            ax.legend()
        
        # 2. Histograma coeficiente de variación
        ax = axes[0, 1]
        ax.hist(datos['coef_variacion'].dropna(), bins=30, 
               edgecolor='black', alpha=0.7)
        ax.set_xlabel('Coeficiente de variación (σ/μ)', fontweight='bold')
        ax.set_ylabel('Frecuencia', fontweight='bold')
        ax.set_title('b) Distribución variabilidad relativa', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 3. Serie temporal rango diario
        ax = axes[0, 2]
        fechas = pd.to_datetime(datos['fecha'])
        ax.plot(fechas, datos['rango'], alpha=0.7, linewidth=1)
        ax.set_xlabel('Fecha', fontweight='bold')
        ax.set_ylabel('Rango diario (max-min) [m/s]', fontweight='bold')
        ax.set_title('c) Evolución del rango diario', fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Boxplot por mes
        ax = axes[1, 0]
        datos_box = datos.copy()
        datos_box['mes'] = pd.to_datetime(datos_box['fecha']).dt.month
        
        meses_nombre = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
                       'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        box_data = [datos_box[datos_box['mes'] == m]['std'].dropna() 
                   for m in range(1, 13)]
        
        bp = ax.boxplot(box_data, labels=meses_nombre)
        ax.set_xlabel('Mes', fontweight='bold')
        ax.set_ylabel('Desviación estándar diaria [m/s]', fontweight='bold')
        ax.set_title('d) Variabilidad por mes', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 5. Distribución conjunta media-std
        ax = axes[1, 1]
        hb = ax.hexbin(datos['mean'], datos['std'], gridsize=30, 
                      cmap='YlOrRd', mincnt=1)
        ax.set_xlabel('Media diaria [m/s]', fontweight='bold')
        ax.set_ylabel('Std diaria [m/s]', fontweight='bold')
        ax.set_title('e) Densidad Media-Std', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Barra de color
        plt.colorbar(hb, ax=ax)
        
        # 6. Variabilidad vs hora del día (promedio)
        ax = axes[1, 2]
        
        # Calcular std por hora
        if 'hour' not in self.df.columns:
            self.df['hour'] = self.df.index.hour
        
        std_por_hora = self.df.groupby('hour')[self.config.SENSOR_BASE].std()
        mean_por_hora = self.df.groupby('hour')[self.config.SENSOR_BASE].mean()
        
        ax.bar(std_por_hora.index, std_por_hora.values, alpha=0.7)
        ax.set_xlabel('Hora del día', fontweight='bold')
        ax.set_ylabel('Desviación estándar [m/s]', fontweight='bold')
        ax.set_title('f) Variabilidad por hora', fontweight='bold')
        ax.set_xticks(range(0, 24, 2))
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('4.3 Análisis de Variabilidad Intradiaria - Features de Volatilidad para ML', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "4.3_variabilidad_intradiaria.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def calcular_features_volatilidad(self, ventanas=[6, 12, 24]):
        """Calcular features de volatilidad para ML"""
        print("\n🔧 Calculando features de volatilidad...")
        
        # Crear copia de datos ordenados
        df_sorted = self.df.sort_index()
        ws_series = df_sorted[self.config.SENSOR_BASE]
        
        features_volatilidad = pd.DataFrame(index=ws_series.index)
        
        for ventana in ventanas:
            # Std móvil
            features_volatilidad[f'std_{ventana}h'] = ws_series.rolling(
                window=ventana * 6,  # 6 registros por hora
                min_periods=max(1, ventana * 3)  # al menos mitad de la ventana
            ).std()
            
            # Rango móvil
            features_volatilidad[f'range_{ventana}h'] = ws_series.rolling(
                window=ventana * 6,
                min_periods=max(1, ventana * 3)
            ).apply(lambda x: x.max() - x.min() if len(x) > 1 else np.nan)
            
            # Coeficiente de variación móvil
            features_volatilidad[f'cv_{ventana}h'] = (
                features_volatilidad[f'std_{ventana}h'] / 
                ws_series.rolling(window=ventana * 6, 
                                 min_periods=max(1, ventana * 3)).mean()
            )
        
        print(f"  ✓ Features creados para ventanas: {ventanas} horas")
        print(f"  ✓ Total features: {len(features_volatilidad.columns)}")
        
        # Guardar features
        ruta_features = self.config.OUTPUT_DIR / "datos_ml_ready" / "features_volatilidad.parquet"
        features_volatilidad.to_parquet(ruta_features)
        
        print(f"  💾 Features guardados: {ruta_features}")
        
        self.resultados['features_volatilidad'] = features_volatilidad
        return features_volatilidad
    
    def generar_tabla_resultados(self):
        """Generar tabla con resultados de variabilidad"""
        print("\n💾 Guardando tablas de resultados...")
        
        datos = self.resultados['variabilidad_diaria']
        
        # Guardar estadísticas diarias
        ruta_tabla = self.config.OUTPUT_DIR / "tablas" / "4.3_variabilidad_diaria.csv"
        datos.to_csv(ruta_tabla, index=False, encoding='utf-8')
        print(f"  ✓ Variabilidad diaria: {ruta_tabla}")
        
        # Calcular estadísticas resumen
        resumen = {
            'coef_variacion_mean': datos['coef_variacion'].mean(),
            'coef_variacion_std': datos['coef_variacion'].std(),
            'std_diaria_mean': datos['std'].mean(),
            'std_diaria_std': datos['std'].std(),
            'rango_mean': datos['rango'].mean(),
            'rango_std': datos['rango'].std(),
            'dias_estables': len(datos[datos['coef_variacion'] < 0.3]),
            'dias_inestables': len(datos[datos['coef_variacion'] > 0.5]),
            'total_dias': len(datos)
        }
        
        # Guardar resumen
        import json
        ruta_resumen = self.config.OUTPUT_DIR / "tablas" / "4.3_resumen_variabilidad.json"
        with open(ruta_resumen, 'w') as f:
            json.dump(resumen, f, indent=2)
        
        print(f"  ✓ Resumen estadístico: {ruta_resumen}")
        
        # Generar recomendaciones
        print("\n📋 RECOMENDACIONES PARA FEATURES DE VOLATILIDAD:")
        
        cv_mean = resumen['coef_variacion_mean']
        
        if cv_mean > 0.4:
            print("  ✅ ALTA VARIABILIDAD (CV > 0.4)")
            print("     • Incluir features: std_movil, range_movil, cv_movil")
            print("     • Ventanas: 6h, 12h, 24h")
            print("     • Modelos robustos a heterocedasticidad")
            print("     • Considerar modelos que capturen incertidumbre")
        elif cv_mean > 0.25:
            print("  ⚠️  VARIABILIDAD MODERADA (0.25 < CV < 0.4)")
            print("     • Incluir features: std_movil")
            print("     • Ventana principal: 12h")
            print("     • Evaluar importancia en feature selection")
        else:
            print("  ℹ️  BAJA VARIABILIDAD (CV < 0.25)")
            print("     • Features secundarios")
            print("     • Focus en otras variables explicativas")
        
        return datos
    
    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo de variabilidad"""
        self.calcular_variabilidad_diaria()
        self.grafico_variabilidad_diaria()
        self.calcular_features_volatilidad()
        self.generar_tabla_resultados()
        
        return self.resultados