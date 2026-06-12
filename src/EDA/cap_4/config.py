"""
config.py - Configuración del Capítulo 4
"""
from pathlib import Path

class Config:
    """Configuración centralizada para Capítulo 4 - EDA orientado a ML"""
    
    # ========== RUTAS DE DIRECTORIOS ==========
    # BASE_DIR: E:\17-avatar-mlv1 (sube 3 niveles desde src/EDA/cap_4/config.py)
    BASE_DIR = Path(__file__).resolve().parents[3]
    
    DATA_DIR = BASE_DIR / "data"
    GOLD_DIR = DATA_DIR / "gold"
    EDA_DIR = GOLD_DIR / "eda"

    # Archivos de entrada y salida
    DATOS_ORIGEN = GOLD_DIR / "wind_master_10min.parquet"
    OUTPUT_DIR = EDA_DIR / "capitulo_4_report"  # <--- Agregado para que setup_directories funcione
    
    # ========== REGLAS DE NEGOCIO ML ==========
    SENSOR_BASE = "WS_80m_NRG_Avg"      # Objetivo principal
    SENSOR_DIRECCION = "WD_77m_NRG_Avg" # Dirección para features
    PERIODO_ML = ("2010-01-01", "2011-12-31")
    
    # ========== PARÁMETROS TÉCNICOS ==========
    LAGS_PERSISTENCIA = [1, 6, 12, 24]
    SECTORES_DIRECCION = 16
    
    # ========== FLAGS DE CALIDAD (QC) ==========
    QC_WS = "QC_WS_20m_NRG_Avg"
    QC_WD = "QC_WD_30m_NRG_Avg"
    GAP_FLAG = "gap_flag_NRG"
    
    # Compatibilidad con nombres antiguos si fuera necesario
    DATASET = "dind_master_10min" 

    @classmethod
    def setup_directories(cls):
        """Crear estructura de directorios de salida"""
        directories = [
            cls.OUTPUT_DIR,
            cls.OUTPUT_DIR / "tablas",
            cls.OUTPUT_DIR / "graficos",
            cls.OUTPUT_DIR / "datos_ml_ready"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"✅ Directorio verificado: {directory}")

    @classmethod
    def get_periodo_str(cls):
        """Obtener string del periodo para nombres de archivos"""
        return f"{cls.PERIODO_ML[0]}_{cls.PERIODO_ML[1]}"