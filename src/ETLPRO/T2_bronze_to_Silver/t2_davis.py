import pandas as pd
import numpy as np
from pathlib import Path
from src.ETLPRO.config.paths import BRONZE_DAVIS

SILVER_DIR = BRONZE_DAVIS.parent.parent / "silver" / "davis"
SILVER_DIR.mkdir(parents=True, exist_ok=True)

def apply_qc_ws(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Aplica QC a velocidad de viento: 0-60 m/s
    Devuelve: (serie con NaN donde es inválida, flags QC)
    """
    # Crear copia para no modificar original
    series_qc = series.copy()
    
    # Identificar valores inválidos
    invalid_mask = (series_qc < 0) | (series_qc > 60)
    
    # Crear flags QC: 1=válido, 0=inválido
    qc_flags = pd.Series(1, index=series.index, dtype='int8')
    qc_flags[invalid_mask] = 0
    
    # Reemplazar valores inválidos con NaN
    series_qc[invalid_mask] = np.nan
    
    return series_qc, qc_flags

def apply_qc_wd(wd_series: pd.Series, ws_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Aplica QC a dirección: 0-360°, y WD=NaN si WS=0
    """
    wd_qc = wd_series.copy()
    
    # 1. Dirección fuera de rango 0-360
    invalid_wd = (wd_qc < 0) | (wd_qc > 360)
    
    # 2. Si WS=0, WD debe ser NaN
    ws_zero_mask = (ws_series == 0) | (ws_series.isna())
    
    # Combinar máscaras
    invalid_mask = invalid_wd | ws_zero_mask
    
    # Crear flags QC
    qc_flags = pd.Series(1, index=wd_series.index, dtype='int8')
    qc_flags[invalid_mask] = 0
    
    # Aplicar NaN
    wd_qc[invalid_mask] = np.nan
    
    return wd_qc, qc_flags

def apply_qc_temp(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Aplica QC a temperatura: -40 a 60°C
    """
    series_qc = series.copy()
    
    invalid_mask = (series_qc < -40) | (series_qc > 60)
    
    qc_flags = pd.Series(1, index=series.index, dtype='int8')
    qc_flags[invalid_mask] = 0
    
    series_qc[invalid_mask] = np.nan
    
    return series_qc, qc_flags

def detect_temporal_gaps(df: pd.DataFrame, freq: str = '1min') -> pd.Series:
    """
    Detecta gaps temporales reales (registros faltantes)
    
    Args:
        df: DataFrame con columna 'timestamp'
        freq: Frecuencia esperada de datos ('1min' para DAVIS)
    
    Returns:
        Serie con flags: 1 si hay gap antes del registro, 0 si no
    """
    if len(df) < 2:
        return pd.Series(0, index=df.index, dtype='int8')
    
    # Ordenar por timestamp
    df_sorted = df.sort_values('timestamp').reset_index(drop=True)
    
    # Calcular diferencia entre timestamps consecutivos
    time_diff = df_sorted['timestamp'].diff()
    
    # Crear flag: 1 si la diferencia > 1.5 veces la frecuencia esperada
    expected_td = pd.Timedelta(freq)
    gap_flag = (time_diff > (expected_td * 1.5)).astype('int8')
    
    # El primer registro no puede tener gap
    gap_flag.iloc[0] = 0
    
    return gap_flag

def run_davis_t2():
    print("📊 PROCESANDO DAVIS T2...")
    
    # Cargar todos los archivos T1
    files = list(BRONZE_DAVIS.glob("*_T1.parquet"))
    
    if not files:
        print("❌ No se encontraron archivos T1 de DAVIS")
        return
    
    all_dfs = []
    
    for f in files:
        print(f"  ➡️ Cargando: {f.name}")
        df = pd.read_parquet(f)
        
        # Asegurar tipos numéricos
        numeric_cols = ['WS_10m_DAVIS_inst', 'WD_10m_DAVIS_inst_deg', 
                       'HiWS_10m_DAVIS_inst', 'HiWD_10m_DAVIS_inst_deg',
                       'TEMP_10m_DAVIS_inst', 'PRES_10m_DAVIS_inst', 
                       'RAIN_10m_DAVIS_inst']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        all_dfs.append(df)
    
    # Combinar todos los datos
    df_all = pd.concat(all_dfs, ignore_index=True)
    
    print(f"  Total registros: {len(df_all):,}")
    
    # Aplicar QC
    print("  Aplicando QC...")
    
    # 1. Velocidad del viento
    df_all['WS_10m_DAVIS_inst'], df_all['QC_WS_10m_DAVIS'] = apply_qc_ws(df_all['WS_10m_DAVIS_inst'])
    
    # 2. Dirección del viento (usa velocidad)
    df_all['WD_10m_DAVIS_inst_deg'], df_all['QC_WD_10m_DAVIS'] = apply_qc_wd(
        df_all['WD_10m_DAVIS_inst_deg'],
        df_all['WS_10m_DAVIS_inst']
    )
    
    # 3. Temperatura
    df_all['TEMP_10m_DAVIS_inst'], df_all['QC_TEMP_10m_DAVIS'] = apply_qc_temp(df_all['TEMP_10m_DAVIS_inst'])
    
    # 4. Detectar gaps temporales
    print("  Detectando gaps...")
    df_all = df_all.sort_values('timestamp').reset_index(drop=True)
    df_all['gap_flag_DAVIS'] = detect_temporal_gaps(df_all, freq='1min')
    
    # Estadísticas
    gaps = df_all['gap_flag_DAVIS'].sum()
    print(f"  Gaps detectados: {gaps} ({gaps/len(df_all)*100:.2f}%)")
    
    # Guardar
    out_file = SILVER_DIR / "davis_clean_T2.parquet"
    df_all.to_parquet(out_file, index=False, compression='snappy')
    
    print(f"✅ DAVIS T2 guardado en: {out_file}")
    print(f"  Registros: {len(df_all):,}")
    print(f"  Columnas: {len(df_all.columns)}")
    
    return df_all