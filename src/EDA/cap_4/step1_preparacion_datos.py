import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import json
warnings.filterwarnings('ignore')

# Importación relativa estándar para la estructura de paquetes
from .config import Config

class PreparacionDatosML:
    """Prepara datos para análisis ML según reglas del Capítulo 4"""
    
    def __init__(self):
        self.config = Config
        self.df = None
        self.df_ml = None
        
    def cargar_y_filtrar(self):
        """Cargar y aplicar filtros según reglas Capítulo 4"""
        print("="*70)
        print("PASO 1: PREPARACIÓN DE DATOS PARA ML")
        print("="*70)
        
        # 1. Cargar único dataset permitido
        print(f"\n📂 Cargando dataset: {self.config.DATASET}")
        self.df = pd.read_parquet(self.config.DATOS_ORIGEN)
        
        # Convertir timestamp
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        self.df.set_index('timestamp', inplace=True)
        
        print(f"📊 Dataset cargado: {len(self.df):,} registros")
        print(f"📅 Rango temporal: {self.df.index.min()} a {self.df.index.max()}")
        
        # 2. Seleccionar periodo ML
        fecha_inicio, fecha_fin = self.config.PERIODO_ML
        mask_periodo = (self.df.index >= fecha_inicio) & (self.df.index <= fecha_fin)
        df_periodo = self.df.loc[mask_periodo].copy()
        
        print(f"\n🎯 Periodo ML seleccionado: {fecha_inicio} a {fecha_fin}")
        print(f"📈 Registros en periodo: {len(df_periodo):,}")
        
        # 3. Aplicar filtros de calidad
        print("\n🔍 Aplicando filtros de calidad...")
        
        # Filtrar por gap_flag
        if self.config.GAP_FLAG in df_periodo.columns:
            df_periodo = df_periodo[df_periodo[self.config.GAP_FLAG] == 0]
            print(f"  ✓ gap_flag_NRG == 0: {len(df_periodo):,} registros")
        
        # Filtrar por QC para viento (proxy)
        if self.config.QC_WS in df_periodo.columns:
            df_periodo = df_periodo[df_periodo[self.config.QC_WS] == 1]
            print(f"  ✓ QC_WS_20m_NRG_Avg == 1: {len(df_periodo):,} registros")
        
        # Filtrar nulos en sensor base
        df_periodo = df_periodo.dropna(subset=[self.config.SENSOR_BASE])
        print(f"  ✓ No nulos en {self.config.SENSOR_BASE}: {len(df_periodo):,} registros")
        
        # 4. Verificar continuidad
        self._verificar_continuidad(df_periodo)
        
        self.df_ml = df_periodo
        return self.df_ml
    
    def _verificar_continuidad(self, df):
        """Verificar continuidad del periodo"""
        print("\n📏 Verificando continuidad del periodo...")
        
        # Calcular frecuencia esperada
        freq_esperada = '10min'
        rango_completo = pd.date_range(
            start=df.index.min(), 
            end=df.index.max(), 
            freq=freq_esperada
        )
        
        disponibilidad = len(df) / len(rango_completo) * 100
        print(f"  • Disponibilidad: {disponibilidad:.2f}%")
        
        if disponibilidad < 80:
            print(f"  ⚠️  ADVERTENCIA: Disponibilidad < 80% ({disponibilidad:.1f}%)")
            print("    Puede afectar análisis de persistencia y modelos ML")
        
        # Identificar gaps mayores a 1 día
        df_sorted = df.sort_index()
        diferencias = df_sorted.index.to_series().diff()
        gaps_grandes = diferencias[diferencias > pd.Timedelta(days=1)]
        
        if len(gaps_grandes) > 0:
            print(f"  ⚠️  Se encontraron {len(gaps_grandes)} gaps > 1 día")
            print(f"    Gap más largo: {gaps_grandes.max()}")
        
        return disponibilidad
    
    def extraer_variables_ml(self):
        """Extraer variables necesarias para análisis ML"""
        print("\n🔧 Extrayendo variables para análisis ML...")
        
        df = self.df_ml.copy()
        
        # 1. Variables base
        variables = {
            'WS': self.config.SENSOR_BASE,
            'WD': self.config.SENSOR_DIRECCION,
            'WS_60m': 'WS_60m_NRG_Avg',
            'TEMP': 'TEMP_15m_Avg',
            'PRES': 'PRES_15m_Avg'
        }
        
        # 2. Crear features temporales
        df['hour'] = df.index.hour
        df['month'] = df.index.month
        df['day_of_year'] = df.index.dayofyear
        df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        print("  ✓ Features temporales creados:")
        print("    • hour, month, day_of_year")
        print("    • sin_hour, cos_hour (encoding circular)")
        
        # 3. Verificar disponibilidad de variables
        print("\n📊 Disponibilidad de variables:")
        for nombre, columna in variables.items():
            if columna in df.columns:
                completitud = df[columna].notna().sum() / len(df) * 100
                print(f"    • {nombre} ({columna}): {completitud:.1f}%")
            else:
                print(f"    • {nombre}: NO DISPONIBLE")
        
        self.df_ml = df
        return df
    
    def guardar_datos_ml(self):
        """Guardar datos preparados para ML"""
        if self.df_ml is None:
            print("❌ Error: No hay datos para guardar")
            return
        
        ruta_salida = self.config.OUTPUT_DIR / "datos_ml_ready" / "datos_ml_preparados.parquet"
        self.df_ml.to_parquet(ruta_salida)
        
        print(f"\n💾 Datos ML guardados en: {ruta_salida}")
        print(f"   • Registros: {len(self.df_ml):,}")
        print(f"   • Variables: {len(self.df_ml.columns)}")
        
        # Guardar también resumen
        resumen = {
            'periodo_inicio': str(self.df_ml.index.min()),
            'periodo_fin': str(self.df_ml.index.max()),
            'total_registros': len(self.df_ml),
            'variables_disponibles': list(self.df_ml.columns),
            'disponibilidad_ws': self.df_ml[self.config.SENSOR_BASE].notna().sum() / len(self.df_ml) * 100
        }
        
        import json
        ruta_resumen = ruta_salida.parent / "resumen_preparacion.json"
        with open(ruta_resumen, 'w') as f:
            json.dump(resumen, f, indent=2, default=str)
        
        return ruta_salida

if __name__ == "__main__":
    # Prueba local del módulo
    Config.setup_directories()
    preparador = PreparacionDatosML()
    preparador.cargar_y_filtrar()
    preparador.extraer_variables_ml()
    preparador.guardar_datos_ml()