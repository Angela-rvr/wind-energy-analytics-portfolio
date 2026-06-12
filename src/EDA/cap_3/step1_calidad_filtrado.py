# src/EDA/cap_3/step1_calidad_filtrado.py

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import sys

# Ignorar advertencias
warnings.filterwarnings('ignore')

try:
    from .config import Config  # Importación relativa para la nueva estructura
except ImportError:
    import config
    Config = config.Config

class FiltroCalidadDAVIS:
    """Clase para aplicar filtros de calidad a datos DAVIS"""
    
    def __init__(self, ruta_datos):
        self.ruta_datos = Path(ruta_datos)
        self.datos = None
        self.datos_filtrados = None
        
    def cargar_datos(self):
        """Cargar dataset DAVIS"""
        print("Cargando datos DAVIS...")
        self.datos = pd.read_parquet(self.ruta_datos)
        
        # Convertir timestamp a datetime y establecer como índice
        self.datos['timestamp'] = pd.to_datetime(self.datos['timestamp'])
        self.datos.set_index('timestamp', inplace=True)
        
        print(f"Datos cargados: {len(self.datos)} registros")
        print(f"Rango temporal: {self.datos.index.min()} a {self.datos.index.max()}")
        print(f"Columnas: {list(self.datos.columns)}")
        
        return self.datos
    
    def aplicar_filtros_calidad(self):
        """Aplicar filtros QC=1 y gap_flag=0"""
        print("\nAplicando filtros de calidad...")
        
        # Contar registros antes de filtrar
        registros_iniciales = len(self.datos)
        
        # 1. Filtrar QC para las variables principales
        condiciones_qc = []
        
        # QC para viento
        if 'QC_WS_10m_DAVIS' in self.datos.columns:
            condiciones_qc.append(self.datos['QC_WS_10m_DAVIS'] == 1)
        
        if 'QC_WD_10m_DAVIS' in self.datos.columns:
            condiciones_qc.append(self.datos['QC_WD_10m_DAVIS'] == 1)
        
        # QC para temperatura
        if 'QC_TEMP_10m_DAVIS' in self.datos.columns:
            condiciones_qc.append(self.datos['QC_TEMP_10m_DAVIS'] == 1)
        
        # 2. Filtrar gap_flag
        if 'gap_flag_DAVIS' in self.datos.columns:
            condiciones_qc.append(self.datos['gap_flag_DAVIS'] == 0)
        
        # Combinar todas las condiciones (AND lógico)
        if condiciones_qc:
            condicion_total = condiciones_qc[0]
            for cond in condiciones_qc[1:]:
                condicion_total = condicion_total & cond
            
            self.datos_filtrados = self.datos[condicion_total].copy()
        else:
            self.datos_filtrados = self.datos.copy()
        
        # Estadísticas de filtrado
        registros_filtrados = len(self.datos_filtrados)
        porcentaje_manteniendo = (registros_filtrados / registros_iniciales * 100)
        
        print(f"Registros iniciales: {registros_iniciales:,}")
        print(f"Registros después de QC: {registros_filtrados:,}")
        print(f"Porcentaje manteniendo: {porcentaje_manteniendo:.1f}%")
        
        # Completitud por variable
        print("\nCompletitud por variable (después de QC):")
        variables_interes = [
            'WS_10m_DAVIS_Avg', 'WD_10m_DAVIS_Avg',
            'TEMP_10m_DAVIS_Avg', 'TEMP_10m_DAVIS_Min', 'TEMP_10m_DAVIS_Max',
            'PRES_10m_DAVIS_Avg', 'RAIN_10m_DAVIS_Sum'
        ]
        
        for var in variables_interes:
            if var in self.datos_filtrados.columns:
                completitud = self.datos_filtrados[var].notna().sum() / len(self.datos_filtrados) * 100
                print(f"  {var}: {completitud:.1f}%")
        
        return self.datos_filtrados
    
    def guardar_datos_filtrados(self, ruta_salida):
        """Guardar datos filtrados para análisis posterior"""
        Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
        self.datos_filtrados.to_parquet(ruta_salida)
        print(f"\nDatos filtrados guardados en: {ruta_salida}")
        
        return ruta_salida

if __name__ == "__main__":
    # 1. Usar las rutas centralizadas de Config
    Config.setup_directories() # Crea carpetas si no existen
    
    filtrador = FiltroCalidadDAVIS(Config.DAVIS_DATA_FILE)
    
    try:
        filtrador.cargar_datos()
        filtrador.aplicar_filtros_calidad()
        filtrador.guardar_datos_filtrados(Config.RUTA_DATOS_FILTRADOS)
    except Exception as e:
        print(f"Error durante el proceso: {e}")