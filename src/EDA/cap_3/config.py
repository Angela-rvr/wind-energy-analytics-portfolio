# E:\17-avatar-mlv1\src\eda\cap_3\config.py
from pathlib import Path
from datetime import datetime

class Config:
    # Localiza la raíz (E:\17-avatar-mlv1) subiendo 3 niveles desde src/eda/cap_3/
    BASE_DIR = Path(__file__).resolve().parents[3]
    
    # Directorios de Datos
    DATA_DIR = BASE_DIR / "data"
    GOLD_DIR = DATA_DIR / "gold_intermediate"
    EDA_DIR = GOLD_DIR / "eda"
    
    # Archivos de Entrada y Salida
    DAVIS_DATA_FILE = GOLD_DIR / "davis_10min.parquet"
    RUTA_DATOS_FILTRADOS = EDA_DIR / "cap_3_datos_filtrados.parquet"
    
    # Reportes y Salidas
    OUTPUTS_REPORT_DIR = EDA_DIR / "capitulo_3_report"
    
    @classmethod
    def setup_directories(cls):
        """Crea las carpetas necesarias si no existen"""
        cls.OUTPUTS_REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (cls.OUTPUTS_REPORT_DIR / "tablas").mkdir(parents=True, exist_ok=True)
        (cls.OUTPUTS_REPORT_DIR / "graficos").mkdir(parents=True, exist_ok=True)

    @staticmethod
    def get_timestamp():
        """Retorna la fecha y hora actual formateada"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")