"""
T4 - GOLD FINAL: Unifica DAVIS y NRG en wind_master_10min
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==================== CONFIGURACIÓN ====================
BASE_DIR = Path(r"E:\17-avatar-mlv1")

# Archivos T3
GOLD_INTERMEDIATE_DIR = BASE_DIR / "data" / "gold_intermediate"
DAVIS_T3_FILE = GOLD_INTERMEDIATE_DIR / "davis_10min.parquet"
NRG_T3_FILE = GOLD_INTERMEDIATE_DIR / "nrg_thies_10min.parquet"

# Archivo final GOLD
GOLD_DIR = BASE_DIR / "data" / "gold"
GOLD_DIR.mkdir(parents=True, exist_ok=True)
GOLD_OUTPUT = GOLD_DIR / "wind_master_10min.parquet"

# ==================== ESQUEMA FINAL DEFINIDO ====================
"""
COLUMNAS DEL ESQUEMA wind_master_10min:

1. timestamp (datetime64[ns])
2. NRG/THIES (core):
   - WS_20m_NRG_Avg
   - WS_40m_THIES_Avg
   - WS_60m_NRG_Avg
   - WS_80m_NRG_Avg
   - WS_80m_THIES_Avg
   - WD_30m_NRG_Avg
   - WD_50m_NRG_Avg
   - WD_77m_NRG_Avg
3. DAVIS (support):
   - WS_10m_DAVIS_Avg
   - WD_10m_DAVIS_Avg
   - RAIN_10m_DAVIS_Sum
4. Meteo:
   - TEMP_15m_NRG_Avg
   - PRES_15m_NRG_Avg
5. Calidad:
   - QC_WS_20m_NRG
   - QC_WD_30m_NRG
   - QC_WS_10m_DAVIS
   - QC_WD_10m_DAVIS
   - gap_flag_NRG
   - gap_flag_DAVIS
"""

# ==================== FUNCIÓN PRINCIPAL ====================
def create_wind_master_10min():
    """Crea el dataset final wind_master_10min"""
    
    print("\n" + "="*60)
    print(" T4 - CREANDO wind_master_10min (DATASET GOLD)")
    print("="*60)
    
    # 1. CARGAR DATOS T3
    print("\n CARGANDO DATOS T3...")
    
    if not DAVIS_T3_FILE.exists():
        print(f" Error: No existe {DAVIS_T3_FILE}")
        return None
    if not NRG_T3_FILE.exists():
        print(f" Error: No existe {NRG_T3_FILE}")
        return None
    
    df_davis = pd.read_parquet(DAVIS_T3_FILE)
    df_nrg = pd.read_parquet(NRG_T3_FILE)
    
    print(f"  DAVIS T3: {len(df_davis):,} registros, {len(df_davis.columns)} columnas")
    print(f"  NRG T3: {len(df_nrg):,} registros, {len(df_nrg.columns)} columnas")
    
    # 2. PREPARAR TIMESTAMPS
    print("\n PREPARANDO TIMESTAMPS...")
    
    # Asegurar formato datetime
    df_davis['timestamp'] = pd.to_datetime(df_davis['timestamp'])
    df_nrg['timestamp'] = pd.to_datetime(df_nrg['timestamp'])
    
    # Ordenar por timestamp
    df_davis = df_davis.sort_values('timestamp').reset_index(drop=True)
    df_nrg = df_nrg.sort_values('timestamp').reset_index(drop=True)
    
    # 3. SELECCIONAR COLUMNAS SEGÚN ESQUEMA
    print("\n SELECCIONANDO COLUMNAS PARA ESQUEMA FINAL...")
    
    # Columnas NRG/THIES (core) - basado en análisis de tus datos
    nrg_core_columns = [
        # Velocidad del viento - NRG
        'WS_20m_NRG_Avg', 
        'WS_60m_NRG_Avg', 
        'WS_80m_NRG_Avg',
        # Velocidad del viento - THIES
        'WS_40m_THIES_Avg',
        'WS_80m_THIES_Avg',
        # Dirección del viento - NRG
        'WD_30m_NRG_Avg',
        'WD_50m_NRG_Avg',
        'WD_77m_NRG_Avg',
        # Meteo
        'TEMP_15m_Avg',
        'PRES_15m_Avg'
    ]
    
    # Columnas DAVIS (support)
    davis_support_columns = [
        'WS_10m_DAVIS_Avg',
        'WD_10m_DAVIS_Avg',
        'RAIN_10m_DAVIS_Sum'
    ]
    
    # Columnas de calidad NRG
    nrg_qc_columns = [
        'QC_WS_20m_NRG_Avg',
        'QC_WD_30m_NRG_Avg',
        'gap_flag_NRG'
    ]
    
    # Columnas de calidad DAVIS
    davis_qc_columns = [
        'QC_WS_10m_DAVIS',
        'QC_WD_10m_DAVIS',
        'gap_flag_DAVIS'
    ]
    
    # 4. FILTRAR Y RENOMBRAR COLUMNAS EXISTENTES
    print("\n FILTRANDO COLUMNAS DISPONIBLES...")
    
    # NRG: seleccionar solo las columnas que existen
    nrg_available = [col for col in nrg_core_columns + nrg_qc_columns if col in df_nrg.columns]
    df_nrg_selected = df_nrg[['timestamp'] + nrg_available].copy()
    
    # DAVIS: seleccionar solo las columnas que existen
    davis_available = [col for col in davis_support_columns + davis_qc_columns if col in df_davis.columns]
    df_davis_selected = df_davis[['timestamp'] + davis_available].copy()
    
    print(f"  Columnas NRG seleccionadas: {len(nrg_available)} de {len(nrg_core_columns + nrg_qc_columns)}")
    print(f"  Columnas DAVIS seleccionadas: {len(davis_available)} de {len(davis_support_columns + davis_qc_columns)}")
    
    # 5. UNIFICAR DATASETS (MERGE)
    print("\n UNIFICANDO DATASETS...")
    
    # Merge outer para mantener todos los timestamps
    df_master = pd.merge(
        df_nrg_selected,
        df_davis_selected,
        on='timestamp',
        how='outer',
        suffixes=('', '_DAVIS')
    )
    
    # Ordenar por timestamp
    df_master = df_master.sort_values('timestamp').reset_index(drop=True)
    
    print(f"  Registros después de merge: {len(df_master):,}")
    
    # 6. APLICAR REGLAS DE CALIDAD
    print("\n APLICANDO REGLAS DE CALIDAD...")
    
    # Regla 1: No rellenar viento faltante con DAVIS
    # (Ya está implementado por el merge, solo hay valores donde existían)
    
    # Regla 2: Si gap_flag = 1, marcar QC correspondiente como 0
    if 'gap_flag_NRG' in df_master.columns:
        nrg_gap_mask = df_master['gap_flag_NRG'] == 1
        # Marcar todas las columnas NRG con QC=0 si hay gap
        for col in df_master.columns:
            if col.startswith('QC_') and 'NRG' in col:
                df_master.loc[nrg_gap_mask, col] = 0
    
    if 'gap_flag_DAVIS' in df_master.columns:
        davis_gap_mask = df_master['gap_flag_DAVIS'] == 1
        # Marcar todas las columnas DAVIS con QC=0 si hay gap
        for col in df_master.columns:
            if col.startswith('QC_') and 'DAVIS' in col:
                df_master.loc[davis_gap_mask, col] = 0
    
    # 7. VERIFICAR INTEGRIDAD
    print("\n ESTADÍSTICAS DEL DATASET FINAL...")
    
    # Completitud por fuente
    nrg_columns = [col for col in df_master.columns if 'NRG' in col or 'THIES' in col]
    davis_columns = [col for col in df_master.columns if 'DAVIS' in col]
    
    if nrg_columns:
        nrg_completeness = df_master[nrg_columns].notna().mean().mean() * 100
        print(f"  Completitud NRG/THIES: {nrg_completeness:.1f}%")
    
    if davis_columns:
        davis_completeness = df_master[davis_columns].notna().mean().mean() * 100
        print(f"  Completitud DAVIS: {davis_completeness:.1f}%")
    
    # Rango temporal
    print(f"  Rango temporal: {df_master['timestamp'].min()} a {df_master['timestamp'].max()}")
    
    # 8. GUARDAR DATASET FINAL
    print("\n GUARDANDO DATASET GOLD...")
    
    df_master.to_parquet(GOLD_OUTPUT, index=False, compression='snappy')
    
    print(f"\n✅ DATASET GOLD CREADO: {GOLD_OUTPUT}")
    print(f"   Registros: {len(df_master):,}")
    print(f"   Columnas: {len(df_master.columns)}")
    print(f"   Tamaño estimado: {df_master.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    
    # 9. CREAR REPORTE DE RESUMEN
    create_summary_report(df_master)
    
    return df_master

def create_summary_report(df: pd.DataFrame):
    """Crea un reporte de resumen del dataset final"""
    
    report_file = GOLD_DIR / "wind_master_10min_report.txt"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("REPORTE: wind_master_10min - DATASET GOLD\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Fecha de generación: {pd.Timestamp.now()}\n")
        f.write(f"Total registros: {len(df):,}\n")
        f.write(f"Total columnas: {len(df.columns)}\n")
        f.write(f"Rango temporal: {df['timestamp'].min()} a {df['timestamp'].max()}\n\n")
        
        f.write("-"*80 + "\n")
        f.write("COLUMNAS POR CATEGORÍA:\n")
        f.write("-"*80 + "\n")
        
        # Agrupar columnas por categoría
        categories = {
            "NRG/THIES Core": [col for col in df.columns if ('WS_' in col or 'WD_' in col) and ('NRG' in col or 'THIES' in col) and 'QC_' not in col],
            "DAVIS Support": [col for col in df.columns if 'DAVIS' in col and 'QC_' not in col and 'gap_' not in col],
            "Meteo": [col for col in df.columns if 'TEMP_' in col or 'PRES_' in col],
            "Calidad NRG": [col for col in df.columns if 'QC_' in col and ('NRG' in col or 'THIES' in col)],
            "Calidad DAVIS": [col for col in df.columns if 'QC_' in col and 'DAVIS' in col],
            "Gap Flags": [col for col in df.columns if 'gap_' in col]
        }
        
        for category, columns in categories.items():
            if columns:
                f.write(f"\n{category} ({len(columns)}):\n")
                for col in columns:
                    completeness = df[col].notna().sum() / len(df) * 100
                    if 'QC_' in col:
                        good_qc = (df[col] == 1).sum() / len(df) * 100 if df[col].notna().any() else 0
                        f.write(f"  - {col}: {completeness:.1f}% completitud, {good_qc:.1f}% QC bueno\n")
                    else:
                        f.write(f"  - {col}: {completeness:.1f}% completitud\n")
        
        f.write("\n" + "-"*80 + "\n")
        f.write("ESTADÍSTICAS DE CALIDAD:\n")
        f.write("-"*80 + "\n")
        
        # Calcular estadísticas de QC
        qc_columns = [col for col in df.columns if col.startswith('QC_')]
        for qc_col in qc_columns:
            if qc_col in df.columns:
                good = (df[qc_col] == 1).sum()
                total = df[qc_col].notna().sum()
                if total > 0:
                    percentage = good / total * 100
                    f.write(f"{qc_col}: {good:,}/{total:,} ({percentage:.1f}%) bueno\n")
        
        # Estadísticas de gaps
        gap_columns = [col for col in df.columns if 'gap_' in col]
        for gap_col in gap_columns:
            if gap_col in df.columns:
                gaps = df[gap_col].sum()
                f.write(f"{gap_col}: {gaps:,} gaps ({gaps/len(df)*100:.1f}%)\n")
    
    print(f" Reporte generado: {report_file}")

# ==================== EJECUCIÓN ====================
if __name__ == "__main__":
    print("="*80)
    print("  ETL PRO - T4: GOLD FINAL")
    print("="*80)
    
    df_gold = create_wind_master_10min()
    
    if df_gold is not None:
        print("\n" + "="*80)
        print(" T4 COMPLETADO EXITOSAMENTE!")
        print("\nUbicación: data/gold/wind_master_10min.parquet")
    else:
        print("\n T4 falló. Verifica los errores anteriores.")