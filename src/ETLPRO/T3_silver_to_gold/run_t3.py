# run_t3_corregido.py
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==================== CONFIGURACIÓN DE RUTAS ====================
# Usa rutas absolutas para evitar problemas
BASE_DIR = Path(r"E:\17-avatar-mlv1")

SILVER_DAVIS = BASE_DIR / "data" / "silver" / "davis" / "davis_clean_T2.parquet"
SILVER_NRG = BASE_DIR / "data" / "silver" / "nrg_thies" / "nrg_thies_clean_T2.parquet"
GOLD_INTERMEDIATE_DIR = BASE_DIR / "data" / "gold_intermediate"

# Verificar que los archivos existen
print(f"DAVIS T2 existe: {SILVER_DAVIS.exists()}")
print(f"NRG T2 existe: {SILVER_NRG.exists()}")

if not SILVER_DAVIS.exists():
    print("ERROR: No se encuentra DAVIS T2. Verifica la ruta.")
    exit(1)

if not SILVER_NRG.exists():
    print("ERROR: No se encuentra NRG T2. Verifica la ruta.")
    exit(1)

# Crear directorio de salida
GOLD_INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

# ==================== FUNCIONES DE PROMEDIO VECTORIAL ====================
def circular_mean(degrees):
    """Promedio vectorial de ángulos (0-360 grados)"""
    radians = np.deg2rad(degrees)
    sin_mean = np.mean(np.sin(radians))
    cos_mean = np.mean(np.cos(radians))
    mean_rad = np.arctan2(sin_mean, cos_mean)
    mean_deg = np.rad2deg(mean_rad)
    return (mean_deg + 360) % 360

def avg_wind_dir(series):
    """Wrapper para pandas resample"""
    valid = series.dropna()
    if len(valid) == 0:
        return np.nan
    return circular_mean(valid)

def std_wind_dir(series):
    """Desviación estándar circular"""
    valid = series.dropna()
    if len(valid) == 0:
        return np.nan
    
    radians = np.deg2rad(valid)
    sin_mean = np.mean(np.sin(radians))
    cos_mean = np.mean(np.cos(radians))
    R = np.sqrt(sin_mean**2 + cos_mean**2)
    R = np.clip(R, 0, 1)  # Evitar problemas numéricos
    std_rad = np.sqrt(-2 * np.log(R))
    return np.rad2deg(std_rad)

# ==================== T3 DAVIS ====================
print("\n" + "="*60)
print("PROCESANDO DAVIS T3 (1-min → 10-min)")
print("="*60)

# 1. Cargar DAVIS T2
df_davis = pd.read_parquet(SILVER_DAVIS)
print(f"Registros DAVIS T2: {len(df_davis):,}")

# 2. Preparar timestamp
df_davis["timestamp"] = pd.to_datetime(df_davis["timestamp"])
df_davis = df_davis.sort_values("timestamp")

# 3. Establecer índice para resample
df_davis.set_index("timestamp", inplace=True)

# 4. Definir agregaciones según TU ARQUITECTURA
# Lista completa de columnas en DAVIS T2:
# ['timestamp', 'WS_10m_DAVIS_inst', 'WD_10m_DAVIS_inst_deg', 
#  'HiWS_10m_DAVIS_inst', 'HiWD_10m_DAVIS_inst_deg', 
#  'TEMP_10m_DAVIS_inst', 'PRES_10m_DAVIS_inst', 'RAIN_10m_DAVIS_inst', 
#  'QC_WS_10m_DAVIS', 'QC_WD_10m_DAVIS', 'QC_TEMP_10m_DAVIS', 'gap_flag_DAVIS']

agg_dict = {
    # Velocidad instantánea
    "WS_10m_DAVIS_inst": ["mean", "std", "max", "min"],
    
    # Dirección instantánea (vectorial)
    "WD_10m_DAVIS_inst_deg": [avg_wind_dir, std_wind_dir],
    
    # Ráfagas
    "HiWS_10m_DAVIS_inst": ["mean", "max"],
    "HiWD_10m_DAVIS_inst_deg": [avg_wind_dir],
    
    # Variables meteorológicas
    "TEMP_10m_DAVIS_inst": ["mean", "min", "max"],
    "PRES_10m_DAVIS_inst": "mean",
    "RAIN_10m_DAVIS_inst": "sum",  # Acumulado en 10 min
    
    # QC (si algún minuto es malo, el periodo es malo)
    "QC_WS_10m_DAVIS": "min",
    "QC_WD_10m_DAVIS": "min", 
    "QC_TEMP_10m_DAVIS": "min",
    
    # Gaps (si hay gap en algún minuto, el periodo tiene gap)
    "gap_flag_DAVIS": "max"
}

# 5. Resample a 10 minutos
df_davis_10min = df_davis.resample("10min").agg(agg_dict)

# 6. Renombrar columnas para coincidir con tu esquema
df_davis_10min.columns = [
    # WS
    "WS_10m_DAVIS_Avg", "WS_10m_DAVIS_Std", "WS_10m_DAVIS_Max", "WS_10m_DAVIS_Min",
    # WD  
    "WD_10m_DAVIS_Avg", "WD_10m_DAVIS_Std",
    # HiWS
    "HiWS_10m_DAVIS_Avg", "HiWS_10m_DAVIS_Max",
    # HiWD
    "HiWD_10m_DAVIS_Avg",
    # TEMP
    "TEMP_10m_DAVIS_Avg", "TEMP_10m_DAVIS_Min", "TEMP_10m_DAVIS_Max",
    # PRES
    "PRES_10m_DAVIS_Avg",
    # RAIN
    "RAIN_10m_DAVIS_Sum",
    # QC
    "QC_WS_10m_DAVIS", "QC_WD_10m_DAVIS", "QC_TEMP_10m_DAVIS",
    # Gap
    "gap_flag_DAVIS"
]

# 7. Resetear índice
df_davis_10min = df_davis_10min.reset_index()

# 8. Guardar
output_davis = GOLD_INTERMEDIATE_DIR / "davis_10min.parquet"
df_davis_10min.to_parquet(output_davis, index=False)
print(f" DAVIS T3 guardado: {output_davis}")
print(f"   Registros: {len(df_davis_10min):,}")

# ==================== T3 NRG ====================
print("\n" + "="*60)
print("PROCESANDO NRG/THIES T3")
print("="*60)

# 1. Cargar NRG T2
df_nrg = pd.read_parquet(SILVER_NRG)
print(f"Registros NRG T2: {len(df_nrg):,}")

# 2. NRG ya debería estar en 10-minutos, pero redondeamos para asegurar
df_nrg["timestamp"] = pd.to_datetime(df_nrg["timestamp"])

# 3. Redondear a ventanas fijas de 10 minutos
df_nrg["timestamp"] = df_nrg["timestamp"].dt.round("10min")

# 4. Si hay duplicados por redondeo, consolidar
# Identificar columnas numéricas (excluyendo timestamp y flags)
numeric_cols = df_nrg.select_dtypes(include=[np.number]).columns.tolist()
# Quitar columnas QC si existen (se tratan diferente)
numeric_cols = [col for col in numeric_cols if not col.startswith('QC_') and col != 'gap_flag_NRG']

# Agrupar por timestamp
agg_dict_nrg = {}
for col in numeric_cols:
    agg_dict_nrg[col] = 'mean'

# Para columnas QC: usar min (si algún registro es malo, el periodo es malo)
qc_cols = [col for col in df_nrg.columns if col.startswith('QC_')]
for col in qc_cols:
    agg_dict_nrg[col] = 'min'

# Para gap flag: usar max (si hay gap en algún registro, el periodo tiene gap)
if 'gap_flag_NRG' in df_nrg.columns:
    agg_dict_nrg['gap_flag_NRG'] = 'max'

df_nrg_10min = df_nrg.groupby("timestamp").agg(agg_dict_nrg).reset_index()

# 5. Guardar
output_nrg = GOLD_INTERMEDIATE_DIR / "nrg_thies_10min.parquet"
df_nrg_10min.to_parquet(output_nrg, index=False)
print(f" NRG T3 guardado: {output_nrg}")
print(f"   Registros: {len(df_nrg_10min):,}")

print("\n" + "="*60)
print(" T3 COMPLETADO EXITOSAMENTE")
print("="*60)
print(f"DAVIS: {len(df_davis_10min):,} registros (10-min)")
print(f"NRG:   {len(df_nrg_10min):,} registros (10-min)")