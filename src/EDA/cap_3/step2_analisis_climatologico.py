# src/EDA/cap_3/02_analisis_climatologico.py
"""
02_analisis_climatologico.py
Análisis climatológico completo según especificaciones Capítulo 3
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
from scipy import stats

# Ignorar advertencias
warnings.filterwarnings('ignore')

try:
    from .config import Config
except ImportError:
    import config
    Config = config.Config

class AnalisisClimatologico:
    """Clase para realizar todos los análisis climatológicos"""
    
    def __init__(self, datos_filtrados):
        self.datos = datos_filtrados
        self.resultados = {}
        
    def analizar_disponibilidad_anual(self):
        """3.1 Disponibilidad climatológica anual"""
        print("Calculando disponibilidad anual...")
        
        # Extraer año
        self.datos['año'] = self.datos.index.year
        
        # Calcular registros por año
        registros_por_año = self.datos.groupby('año').size()
        
        # Registros esperados (10-min intervals)
        # Asumimos año completo: 365 días * 24 horas * 6 registros/hora
        registros_esperados = 365 * 24 * 6
        
        # Calcular disponibilidad
        disponibilidad = (registros_por_año / registros_esperados * 100).round(2)
        
        # Crear tabla de resultados
        tabla_disponibilidad = pd.DataFrame({
            'año': registros_por_año.index,
            'registros_validos': registros_por_año.values,
            'registros_esperados': registros_esperados,
            'disponibilidad_%': disponibilidad.values
        })
        
        self.resultados['disponibilidad_anual'] = tabla_disponibilidad
        
        # Identificar años confiables (>80% disponibilidad)
        años_confiables = tabla_disponibilidad[
            tabla_disponibilidad['disponibilidad_%'] >= 80
        ]['año'].tolist()
        
        print(f"Años con disponibilidad ≥80%: {años_confiables}")
        print(f"Años totales analizados: {len(tabla_disponibilidad)}")
        
        return tabla_disponibilidad
    
    def analizar_ciclo_temperatura_mensual(self):
        """3.2 Ciclo anual de temperatura"""
        print("\nAnalizando ciclo de temperatura...")
        
        # Extraer mes
        self.datos['mes'] = self.datos.index.month
        
        # Filtrar datos válidos de temperatura
        datos_temp = self.datos.dropna(subset=['TEMP_10m_DAVIS_Avg', 
                                               'TEMP_10m_DAVIS_Min', 
                                               'TEMP_10m_DAVIS_Max'])
        
        # Calcular estadísticos mensuales multianuales
        ciclo_temp = datos_temp.groupby('mes').agg({
            'TEMP_10m_DAVIS_Avg': ['mean', 'std', 'count'],
            'TEMP_10m_DAVIS_Min': 'mean',
            'TEMP_10m_DAVIS_Max': 'mean'
        })
        
        # Aplanar columnas
        ciclo_temp.columns = [
            'temp_promedio_C', 'temp_std_C', 'temp_count',
            'temp_min_promedio_C', 'temp_max_promedio_C'
        ]
        
        # Calcular amplitud térmica
        ciclo_temp['amplitud_termica_C'] = (
            ciclo_temp['temp_max_promedio_C'] - ciclo_temp['temp_min_promedio_C']
        )
        
        self.resultados['ciclo_temperatura'] = ciclo_temp
        
        return ciclo_temp
    
    def analizar_ciclo_presion_mensual(self):
        """3.3 Ciclo anual de presión"""
        print("\nAnalizando ciclo de presión...")
        
        # Filtrar datos válidos de presión
        datos_pres = self.datos.dropna(subset=['PRES_10m_DAVIS_Avg'])
        datos_pres['mes'] = datos_pres.index.month
        
        # Calcular media mensual multianual
        ciclo_pres = datos_pres.groupby('mes')['PRES_10m_DAVIS_Avg'].agg(['mean', 'std', 'count'])
        ciclo_pres.columns = ['presion_promedio_hPa', 'presion_std_hPa', 'presion_count']
        
        self.resultados['ciclo_presion'] = ciclo_pres
        
        return ciclo_pres
    
    def analizar_ciclo_viento_mensual(self):
        """3.4 Ciclo anual de viento (contexto)"""
        print("\nAnalizando ciclo de viento...")
        
        # Filtrar datos válidos de viento
        datos_viento = self.datos.dropna(subset=['WS_10m_DAVIS_Avg'])
        datos_viento['mes'] = datos_viento.index.month
        
        # Calcular estadísticos mensuales
        ciclo_viento = datos_viento.groupby('mes')['WS_10m_DAVIS_Avg'].agg(['mean', 'std', 'count'])
        ciclo_viento.columns = ['ws_promedio_ms', 'ws_std_ms', 'ws_count']
        
        self.resultados['ciclo_viento'] = ciclo_viento
        
        return ciclo_viento
    
    def preparar_datos_rosa_vientos(self):
        """3.5 Preparar datos para rosa de vientos"""
        print("\nPreparando datos para rosa de vientos...")
        
        # Filtrar datos válidos de viento (velocidad y dirección)
        datos_viento_completo = self.datos.dropna(
            subset=['WS_10m_DAVIS_Avg', 'WD_10m_DAVIS_Avg']
        ).copy()
        
        # Asegurar que dirección está en rango 0-360
        datos_viento_completo['WD_10m_DAVIS_Avg'] = (
            datos_viento_completo['WD_10m_DAVIS_Avg'] % 360
        )
        
        # Agrupar en sectores (16 sectores = 22.5° cada uno)
        datos_viento_completo['sector'] = (
            datos_viento_completo['WD_10m_DAVIS_Avg'] // 22.5
        ).astype(int)
        
        # Crear tabla de frecuencias por sector
        frecuencias = datos_viento_completo['sector'].value_counts().sort_index()
        frecuencias_porcentaje = (frecuencias / len(datos_viento_completo) * 100).round(2)
        
        # Velocidad promedio por sector
        velocidad_por_sector = datos_viento_completo.groupby('sector')['WS_10m_DAVIS_Avg'].mean()
        
        tabla_rosa = pd.DataFrame({
            'sector_grados_inicio': frecuencias.index * 22.5,
            'frecuencia_absoluta': frecuencias.values,
            'frecuencia_porcentaje': frecuencias_porcentaje.values,
            'velocidad_promedio_ms': velocidad_por_sector.values
        })
        
        self.resultados['datos_rosa_vientos'] = datos_viento_completo
        self.resultados['tabla_rosa'] = tabla_rosa
        
        print(f"Datos para rosa de vientos: {len(datos_viento_completo)} registros")
        print(f"Dirección predominante: Sector {tabla_rosa['frecuencia_porcentaje'].idxmax()}")
        
        return datos_viento_completo, tabla_rosa
    
    def analizar_ciclo_lluvia_mensual(self):
        """3.6 Precipitación y estacionalidad"""
        print("\nAnalizando ciclo de lluvia...")
        
        # Filtrar datos válidos de lluvia
        datos_lluvia = self.datos.dropna(subset=['RAIN_10m_DAVIS_Sum'])
        datos_lluvia['mes'] = datos_lluvia.index.month
        
        # Calcular acumulado mensual multianual
        # Primero, suma diaria
        datos_lluvia['fecha'] = datos_lluvia.index.date
        lluvia_diaria = datos_lluvia.groupby('fecha')['RAIN_10m_DAVIS_Sum'].sum()
        
        # Convertir a DataFrame y extraer mes
        lluvia_diaria_df = pd.DataFrame(lluvia_diaria)
        lluvia_diaria_df['fecha'] = pd.to_datetime(lluvia_diaria_df.index)
        lluvia_diaria_df['mes'] = lluvia_diaria_df['fecha'].dt.month
        
        # Promedio mensual multianual
        ciclo_lluvia = lluvia_diaria_df.groupby('mes')['RAIN_10m_DAVIS_Sum'].agg(['mean', 'std', 'count'])
        ciclo_lluvia.columns = ['lluvia_promedio_mm', 'lluvia_std_mm', 'lluvia_count']
        
        # Identificar estación seca y lluviosa
        ciclo_lluvia['estacion'] = np.where(
            ciclo_lluvia['lluvia_promedio_mm'] > ciclo_lluvia['lluvia_promedio_mm'].median(),
            'Lluviosa', 'Seca'
        )
        
        self.resultados['ciclo_lluvia'] = ciclo_lluvia
        
        return ciclo_lluvia
    
    def analizar_relaciones_clima_viento(self):
        """3.7 Relaciones clima-viento"""
        print("\nAnalizando relaciones clima-viento...")
        
        # Filtrar datos con todas las variables necesarias
        datos_relaciones = self.datos.dropna(
            subset=['WS_10m_DAVIS_Avg', 'TEMP_10m_DAVIS_Avg', 'PRES_10m_DAVIS_Avg']
        ).copy()
        
        # Extraer mes para análisis estacional
        datos_relaciones['mes'] = datos_relaciones.index.month
        
        # 1. Correlaciones generales
        correlaciones = datos_relaciones[['WS_10m_DAVIS_Avg', 'TEMP_10m_DAVIS_Avg', 'PRES_10m_DAVIS_Avg']].corr()
        
        # 2. Regresión simple WS vs TEMP
        from scipy import stats
        
        # Filtrar outliers extremos (opcional)
        datos_ws_temp = datos_relaciones[['WS_10m_DAVIS_Avg', 'TEMP_10m_DAVIS_Avg']].dropna()
        
        if len(datos_ws_temp) > 10:
            slope_temp, intercept_temp, r_value_temp, p_value_temp, std_err_temp = stats.linregress(
                datos_ws_temp['TEMP_10m_DAVIS_Avg'], 
                datos_ws_temp['WS_10m_DAVIS_Avg']
            )
            
            regresion_temp = {
                'pendiente': slope_temp,
                'intercepto': intercept_temp,
                'r_cuadrado': r_value_temp**2,
                'p_valor': p_value_temp
            }
        else:
            regresion_temp = None
        
        # 3. Regresión simple WS vs PRES
        datos_ws_pres = datos_relaciones[['WS_10m_DAVIS_Avg', 'PRES_10m_DAVIS_Avg']].dropna()
        
        if len(datos_ws_pres) > 10:
            slope_pres, intercept_pres, r_value_pres, p_value_pres, std_err_pres = stats.linregress(
                datos_ws_pres['PRES_10m_DAVIS_Avg'], 
                datos_ws_pres['WS_10m_DAVIS_Avg']
            )
            
            regresion_pres = {
                'pendiente': slope_pres,
                'intercepto': intercept_pres,
                'r_cuadrado': r_value_pres**2,
                'p_valor': p_value_pres
            }
        else:
            regresion_pres = None
        
        # 4. Agrupar por mes para ver relaciones estacionales
        relaciones_mensuales = datos_relaciones.groupby('mes').agg({
            'WS_10m_DAVIS_Avg': 'mean',
            'TEMP_10m_DAVIS_Avg': 'mean',
            'PRES_10m_DAVIS_Avg': 'mean'
        })
        
        resultados = {
            'correlaciones': correlaciones,
            'regresion_temp': regresion_temp,
            'regresion_pres': regresion_pres,
            'datos_relaciones': datos_relaciones,
            'relaciones_mensuales': relaciones_mensuales
        }
        
        self.resultados['relaciones_clima_viento'] = resultados
        
        print(f"Correlación WS-TEMP: {correlaciones.loc['WS_10m_DAVIS_Avg', 'TEMP_10m_DAVIS_Avg']:.3f}")
        print(f"Correlación WS-PRES: {correlaciones.loc['WS_10m_DAVIS_Avg', 'PRES_10m_DAVIS_Avg']:.3f}")
        
        return resultados
    
    def generar_estadisticos_climaticos(self):
        """Generar tabla resumen de estadísticos climáticos"""
        print("\nGenerando estadísticos climáticos...")
        
        estadisticos = {}
        
        # Estadísticos anuales para cada variable
        variables = {
            'WS_10m_DAVIS_Avg': 'Velocidad_viento_10m_ms',
            'WD_10m_DAVIS_Avg': 'Direccion_viento_10m_grados',
            'TEMP_10m_DAVIS_Avg': 'Temperatura_promedio_C',
            'TEMP_10m_DAVIS_Min': 'Temperatura_minima_C',
            'TEMP_10m_DAVIS_Max': 'Temperatura_maxima_C',
            'PRES_10m_DAVIS_Avg': 'Presion_promedio_hPa',
            'RAIN_10m_DAVIS_Sum': 'Lluvia_acumulada_mm'
        }
        
        for col_db, col_nombre in variables.items():
            if col_db in self.datos.columns:
                datos_var = self.datos[col_db].dropna()
                
                if len(datos_var) > 0:
                    estadisticos[col_nombre] = {
                        'media': float(datos_var.mean()),
                        'desviacion': float(datos_var.std()),
                        'minimo': float(datos_var.min()),
                        'maximo': float(datos_var.max()),
                        'percentil_25': float(datos_var.quantile(0.25)),
                        'percentil_50': float(datos_var.quantile(0.50)),
                        'percentil_75': float(datos_var.quantile(0.75)),
                        'n_registros': int(len(datos_var)),
                        'completitud_%': float(len(datos_var) / len(self.datos) * 100)
                    }
        
        # Crear DataFrame
        df_estadisticos = pd.DataFrame(estadisticos).T
        
        self.resultados['estadisticos_climaticos'] = df_estadisticos
        
        return df_estadisticos
    
    def ejecutar_analisis_completo(self):
        """Ejecutar todos los análisis"""
        print("=" * 60)
        print("ANÁLISIS CLIMATOLÓGICO - CAPÍTULO 3")
        print("=" * 60)
        
        # Ejecutar cada análisis
        self.analizar_disponibilidad_anual()
        self.analizar_ciclo_temperatura_mensual()
        self.analizar_ciclo_presion_mensual()
        self.analizar_ciclo_viento_mensual()
        self.preparar_datos_rosa_vientos()
        self.analizar_ciclo_lluvia_mensual()
        self.analizar_relaciones_clima_viento()
        self.generar_estadisticos_climaticos()
        
        print("\n" + "=" * 60)
        print("ANÁLISIS COMPLETADO")
        print("=" * 60)
        
        return self.resultados
    
    def guardar_resultados(self, ruta_base):
        """Guardar todos los resultados en CSV"""
        ruta_base = Path(ruta_base)
        ruta_base.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGuardando resultados en: {ruta_base}")
        
        # Guardar cada tabla
        for nombre, datos in self.resultados.items():
            if isinstance(datos, pd.DataFrame):
                ruta_archivo = ruta_base / f"{nombre}.csv"
                datos.to_csv(ruta_archivo, encoding='utf-8')
                print(f"  ✓ {nombre}.csv")

if __name__ == "__main__":
    # 1. Asegurar directorios
    Config.setup_directories()
    
    # 2. Cargar datos filtrados desde la ruta de Config
    if not Config.RUTA_DATOS_FILTRADOS.exists():
        print(f"Error: No existe el archivo {Config.RUTA_DATOS_FILTRADOS}. Ejecuta primero el script 01.")
    else:
        print(f"Cargando datos filtrados desde: {Config.RUTA_DATOS_FILTRADOS}")
        df = pd.read_parquet(Config.RUTA_DATOS_FILTRADOS)
        
        # 3. Ejecutar y guardar en la carpeta de reportes de Config
        analizador = AnalisisClimatologico(df)
        analizador.ejecutar_analisis_completo()
        analizador.guardar_resultados(Config.OUTPUTS_REPORT_DIR)