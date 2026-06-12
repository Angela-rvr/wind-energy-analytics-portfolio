"""
config.py - Configuración técnica del Capítulo 7 (Modo Ingeniero de Energía)
"""

from pathlib import Path
from datetime import datetime
import numpy as np

class ConfigCap7:
    """Configuración centralizada para análisis energético"""
    
    # ========== RUTAS ==========
    BASE_DIR = Path(__file__).resolve().parents[3] 
    
    ML_RESULTS_DIR = BASE_DIR / "data" / "gold" / "ml_results"
    PREDICTIONS_DIR = ML_RESULTS_DIR / "predictions"
    OUTPUT_DIR = BASE_DIR / "data" / "gold" / "impacto_energetico"
    
    # ========== PARÁMETROS TURBINA IEC CLASS II ==========
    # Parámetros FIJOS - NO MODIFICAR
    WS_CUT_IN = 3.0      # m/s
    WS_RATED = 12.0      # m/s
    WS_CUT_OUT = 25.0    # m/s
    P_RATED = 2000       # kW (2 MW)
    ROTOR_DIAMETER = 82  # m (típico para 2 MW)
    HUB_HEIGHT = 80      # m (coincide con datos)
    
    # ========== PARÁMETROS TEMPORALES ==========
    TIME_STEP_HOURS = 10 / 60  # 10 minutos en horas
    HOURS_PER_YEAR = 8760
    
    # ========== REGÍMENES DE VIENTO ==========
    # Definidos según criterios IEC para Class II
    WS_REGIMES = {
        'bajo': (0, 5),      # < 5 m/s
        'medio': (5, 10),    # 5-10 m/s
        'alto': (10, 25),    # 10-25 m/s
        'cortado': (25, np.inf)  # > 25 m/s (turbina se para)
    }
    
    # ========== MODELOS A ANALIZAR ==========
    MODEL_NAMES = {
        'persistence': 'Persistencia',
        'ridge': 'Regresión Ridge',
        'random_forest': 'Random Forest'
    }
    
    MODEL_COLORS = {
        'persistence': '#FF6B6B',  # Rojo
        'ridge': '#4ECDC4',        # Turquesa
        'random_forest': '#45B7D1' # Azul
    }
    
    @classmethod
    def setup_directories(cls):
        """Crear estructura de directorios"""
        directories = [
            cls.OUTPUT_DIR,
            cls.OUTPUT_DIR / "datos_intermedios",
            cls.OUTPUT_DIR / "graficos",
            cls.OUTPUT_DIR / "tablas",
            cls.OUTPUT_DIR / "reportes"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_timestamp(cls):
        """Obtener timestamp para nombres de archivo"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    @classmethod
    def wind_to_power(cls, ws):
        """
        CONVERSIÓN VIENTO → POTENCIA
        Turbina genérica IEC Class II - Función técnica exacta
        
        Args:
            ws: Velocidad del viento (m/s)
            
        Returns:
            Potencia en kW
        """
        # Convertir a array numpy para operaciones vectorizadas
        ws_array = np.asarray(ws)
        p_array = np.zeros_like(ws_array)
        
        # 1. Velocidades entre cut-in y rated
        mask_1 = (ws_array >= cls.WS_CUT_IN) & (ws_array < cls.WS_RATED)
        if mask_1.any():
            # Curva cúbica normalizada
            numerator = ws_array[mask_1] - cls.WS_CUT_IN
            denominator = cls.WS_RATED - cls.WS_CUT_IN
            normalized = (numerator / denominator) ** 3
            p_array[mask_1] = cls.P_RATED * normalized
        
        # 2. Velocidades entre rated y cut-out
        mask_2 = (ws_array >= cls.WS_RATED) & (ws_array <= cls.WS_CUT_OUT)
        if mask_2.any():
            p_array[mask_2] = cls.P_RATED
        
        # 3. Por debajo de cut-in y por encima de cut-out ya son 0
        # Nota: ws < 0 se maneja automáticamente
        
        return p_array
    
    @classmethod
    def power_to_energy(cls, power_kw, delta_hours=None):
        """
        CONVERSIÓN POTENCIA → ENERGÍA
        
        Args:
            power_kw: Potencia instantánea (kW)
            delta_hours: Paso temporal en horas (default: 10 min)
            
        Returns:
            Energía en kWh
        """
        if delta_hours is None:
            delta_hours = cls.TIME_STEP_HOURS
        
        return power_kw * delta_hours
    
    @classmethod
    def get_ws_regime(cls, ws):
        """
        Clasificar velocidad en régimen de viento
        
        Args:
            ws: Velocidad del viento (m/s)
            
        Returns:
            Nombre del régimen
        """
        if ws < cls.WS_REGIMES['bajo'][1]:
            return 'bajo'
        elif ws < cls.WS_REGIMES['medio'][1]:
            return 'medio'
        elif ws < cls.WS_REGIMES['alto'][1]:
            return 'alto'
        else:
            return 'cortado'