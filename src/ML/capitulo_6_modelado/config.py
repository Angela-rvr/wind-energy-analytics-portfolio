"""
config.py - Configuración del Capítulo 6: Modelado ML
"""

from pathlib import Path
from datetime import datetime
import numpy as np

class ConfigCap6:
    # Obtener la raíz del proyecto (subiendo 3 niveles desde src/ML/capitulo_6_modelado)
    BASE_DIR = Path(__file__).resolve().parents[3] 
    
    # ========== RUTAS ==========
    # Usar la base para construir la ruta absoluta
    DATASET_ML_PATH = BASE_DIR / "data" / "gold" / "ml_ready" / "ws80m_ml_2010-01-01_2011-12-31.parquet"
    OUTPUT_DIR = BASE_DIR / "data" / "gold" / "ml_results"
    MODELOS_DIR = BASE_DIR / "models"
    
    # ========== PARÁMETROS TEMPORALES ==========
    SPLIT_DATE = "2011-04-01"  # 70% train (hasta marzo 2011), 30% test (abril 2011 en adelante)
    
    # ========== VARIABLES ==========
    TARGET = "ws_80m_t+1h"  # Definido en Capítulo 5
    
    # ========== MODELOS ==========
    RANDOM_STATE = 42
    RIDGE_ALPHA = 1.0
    LASSO_ALPHA = 0.01
    
    # ========== MÉTRICAS ==========
    METRICS = ['mae', 'rmse', 'bias', 'r2', 'skill_score']
    
    # ========== BINS PARA ANÁLISIS ==========
    WS_BINS = [0, 2, 4, 6, 8, 10, 12, 15, 20, np.inf]
    WS_BIN_LABELS = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-12', '12-15', '15-20', '20+']
    
    @classmethod
    def setup_directories(cls):
        """Crear estructura de directorios"""
        directories = [
            cls.OUTPUT_DIR,
            cls.OUTPUT_DIR / "predictions",
            cls.OUTPUT_DIR / "metrics",
            cls.OUTPUT_DIR / "graficos",
            cls.OUTPUT_DIR / "residuales",
            cls.MODELOS_DIR
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_timestamp(cls):
        """Obtener timestamp para nombres de archivo"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")