"""
T2 NRG/THIES - Versión simplificada y corregida
"""
import pandas as pd
import numpy as np
from pathlib import Path

# Configurar rutas
BASE_DIR = Path(__file__).parent.parent.parent.parent
BRONZE_NRG = BASE_DIR / "data" / "bronze" / "nrg"
SILVER_DIR = BASE_DIR / "data" / "silver" / "nrg_thies"
SILVER_DIR.mkdir(parents=True, exist_ok=True)

def filter_10min_only(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filtra solo datos con frecuencia de 10 minutos (±5 minutos de tolerancia).
    Elimina registros horarios y gaps grandes.
    """
    print("\n FILTRANDO SOLO DATOS DE 10 MINUTOS...")
    
    before = len(df)
    
    # Ordenar por timestamp
    df_sorted = df.sort_values('timestamp').reset_index(drop=True)
    
    # Calcular diferencia entre registros consecutivos
    time_diff = df_sorted['timestamp'].diff()
    
    # Mantener solo registros con diferencia <= 15 minutos (tolerancia de 5 minutos)
    # Esto elimina los datos horarios y gaps grandes
    mask = (time_diff <= pd.Timedelta('15min')) | (time_diff.isna())
    
    df_filtered = df_sorted[mask].copy()
    
    after = len(df_filtered)
    removed = before - after
    
    print(f"  Registros antes: {before:,}")
    print(f"  Registros después: {after:,}")
    print(f"  Registros eliminados (horarios/gaps): {removed:,} ({removed/before*100:.1f}%)")
    
    return df_filtered

def clean_nrg_data_simple(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza simplificada pero efectiva"""
    print("1. Eliminando duplicados exactos...")
    before = len(df)
    df = df.drop_duplicates()
    print(f"    Duplicados eliminados: {before - len(df)}")
    
    print("2. Consolidando timestamps únicos...")
    # Columnas numéricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Agrupar por timestamp (promedio)
    df_grouped = df.groupby('timestamp')[numeric_cols].mean().reset_index()
    print(f"    Registros después de agrupar: {len(df_grouped):,}")
    
    print("3. Forzando frecuencia de 10 minutos...")
    # Redondear a 10 minutos
    df_grouped['timestamp'] = df_grouped['timestamp'].dt.round('10min')
    
    # Si hay duplicados después de redondear, promediar nuevamente
    if df_grouped['timestamp'].duplicated().any():
        print("    Consolidando ventanas de 10 minutos...")
        df_grouped = df_grouped.groupby('timestamp')[numeric_cols].mean().reset_index()
    
    print(f"    Registros finales: {len(df_grouped):,}")
    return df_grouped

def apply_qc_nrg(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica QC simplificado"""
    df_qc = df.copy()
    
    # 1. Velocidad de viento (0-60 m/s)
    ws_cols = [col for col in df.columns if 'WS_' in col and ('Avg' in col or 'Std' in col or 'Max' in col or 'Min' in col)]
    for col in ws_cols:
        if col in df_qc.columns:
            valid = (df_qc[col] >= 0) & (df_qc[col] <= 60)
            df_qc[f'QC_{col}'] = valid.astype('int8')
            df_qc.loc[~valid, col] = np.nan
    
    # 2. Dirección del viento (0-360°, y WD=NaN si WS=0)
    wd_cols = [col for col in df.columns if 'WD_' in col and ('Avg' in col or 'Std' in col or 'Max' in col or 'Min' in col)]
    for wd_col in wd_cols:
        if wd_col in df_qc.columns:
            # Buscar WS correspondiente
            base = wd_col.replace('WD_', 'WS_')
            ws_col = base.replace('_Avg', '_Avg') if '_Avg' in base else base
            
            if ws_col in df_qc.columns:
                # Regla: WD válido si entre 0-360 y WS >= 0.5
                valid_wd = (df_qc[wd_col] >= 0) & (df_qc[wd_col] <= 360)
                calm_ws = (df_qc[ws_col] < 0.5) | df_qc[ws_col].isna()
                valid = valid_wd & ~calm_ws
            else:
                valid = (df_qc[wd_col] >= 0) & (df_qc[wd_col] <= 360)
            
            df_qc[f'QC_{wd_col}'] = valid.astype('int8')
            df_qc.loc[~valid, wd_col] = np.nan
    
    # 3. Temperatura (-40 a 60°C)
    temp_cols = [col for col in df.columns if 'TEMP_' in col]
    for col in temp_cols:
        if col in df_qc.columns:
            valid = (df_qc[col] >= -40) & (df_qc[col] <= 60)
            df_qc[f'QC_{col}'] = valid.astype('int8')
            df_qc.loc[~valid, col] = np.nan
    
    return df_qc

def run_nrg_t2():
    """Ejecuta T2 simplificado pero efectivo"""
    print("="*60)
    print(" T2 NRG/THIES - VERSIÓN SIMPLIFICADA")
    print("="*60)
    
    # 1. Cargar archivos
    files = list(BRONZE_NRG.glob("*_T1.parquet"))
    print(f"\nEncontrados {len(files)} archivos")
    
    all_dfs = []
    for f in files:
        print(f"  Cargando: {f.stem}")
        df = pd.read_parquet(f)
        all_dfs.append(df)
    
    df_all = pd.concat(all_dfs, ignore_index=True)
    print(f"\nTotal registros combinados: {len(df_all):,}")
    
    # --- CORRECCIÓN FINAL Y ROBUSTA PARA ELIMINAR REGISTRO ANÓMALO DE 2008 ---
    before_clean = len(df_all)
    df_all = df_all.sort_values('timestamp').reset_index(drop=True)
    
    # Identificar la fecha de inicio de los datos "buenos" (2010-04-14)
    # y eliminar cualquier cosa anterior, o simplemente lo que esté antes de 2010.
    cutoff_date = pd.to_datetime('2010-01-01')
    
    if df_all['timestamp'].min() < cutoff_date:
        df_filtered_time = df_all[df_all['timestamp'] >= cutoff_date].reset_index(drop=True)
        removed = before_clean - len(df_filtered_time)
        
        if removed > 0:
            print(f"\n ELIMINACIÓN ROBUSTA DE REGISTROS ANTIGUOS...")
            print(f"   Registros anteriores a {cutoff_date.date()} eliminados: {removed:,}")
            df_all = df_filtered_time
            print(f"   Nuevo registro inicial: {df_all.loc[0, 'timestamp']}")
        else:
            print("   No se encontraron registros anteriores a 2010 para eliminar.")

    # --------------------------------------------------------------------------
    
    # 2. Limpiar
    df_clean = clean_nrg_data_simple(df_all)
    
    # 3. Aplicar QC
    print("\nAplicando control de calidad...")
    df_qc = apply_qc_nrg(df_clean)
    
    # 4. Filtrar solo datos de 10 minutos
    print("\n4️ FILTRANDO SOLO DATOS DE 10 MINUTOS...")
    df_qc = filter_10min_only(df_qc)
    
    # 5. Detectar gaps
    print("\n5. Detectando gaps...")
    df_qc = df_qc.sort_values('timestamp').reset_index(drop=True)
    time_diff = df_qc['timestamp'].diff()
    # Usar '20min' como límite de gap después del filtrado (ya que la frecuencia esperada es 10min)
    df_qc['gap_flag_NRG'] = (time_diff > pd.Timedelta('20min')).astype('int8') 
    df_qc.loc[0, 'gap_flag_NRG'] = 0
    
    gaps = df_qc['gap_flag_NRG'].sum()
    print(f"Gaps detectados: {gaps}")
    
    # 6. Guardar
    out_file = SILVER_DIR / "nrg_thies_clean_T2.parquet"
    df_qc.to_parquet(out_file, index=False, compression='snappy')
    
    print(f"\n GUARDADO: {out_file}")
    print(f"  Registros: {len(df_qc):,}")
    print(f"  Rango: {df_qc['timestamp'].min()} a {df_qc['timestamp'].max()}")
    
    return df_qc

if __name__ == "__main__":
    run_nrg_t2()