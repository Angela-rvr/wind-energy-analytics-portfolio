import pandas as pd
import numpy as np
from pathlib import Path
from src.ETLPRO.config.paths import RAW_DAVIS, BRONZE_DAVIS
from src.ETLPRO.utils.wind import dir_text_to_deg
from src.ETLPRO.utils.qc import qc_wind_speed, qc_wind_dir
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def cardinal_to_degrees(direction: str) -> float:
    """
    Convierte dirección cardinal (N, NNE, NE, etc.) a grados (0-360)
    
    Args:
        direction: Dirección cardinal como string
        
    Returns:
        Grados numéricos (0-360) o NaN si no es válido
    """
    if not isinstance(direction, str):
        return np.nan
    
    direction = direction.strip().upper()
    
    cardinal_map = {
        'N': 0, 'NNE': 22.5, 'NE': 45, 'ENE': 67.5,
        'E': 90, 'ESE': 112.5, 'SE': 135, 'SSE': 157.5,
        'S': 180, 'SSW': 202.5, 'SW': 225, 'WSW': 247.5,
        'W': 270, 'WNW': 292.5, 'NW': 315, 'NNW': 337.5,
        'CALM': 0, '---': np.nan
    }
    
    return cardinal_map.get(direction, np.nan)

def qc_wind_speed(speed: float) -> int:
    """Validador simple de velocidad de viento"""
    if pd.isna(speed):
        return 0  # Missing
    if speed < 0 or speed > 60:
        return 0  # Fuera de rango físico
    return 1  # OK

def qc_wind_dir(direction: float) -> int:
    """Validador simple de dirección de viento"""
    if pd.isna(direction):
        return 0  # Missing
    if direction < 0 or direction > 360:
        return 0  # Fuera de rango
    return 1  # OK

def process_davis_file(file_path: Path):
    """Procesa archivo DAVIS con la estructura real detectada"""
    
    print(f" DAVIS: {file_path.name}")
    
    try:
        # 1. LEER CON skiprows=1 (CORRECTO según diagnóstico)
        df = pd.read_csv(
            file_path,
            sep="\t",
            skiprows=1,  # ¡CORRECCIÓN! skiprows=1, no 2
            encoding="utf-8",
            engine="python",
            na_values=["---", "--", "-", "", "NA", "N/A", "NaN", "nan"]
        )
        
        print(f"   Columnas leídas: {len(df.columns)}")
        print(f"   Registros leídos: {len(df)}")
        print(f"   Primeras columnas: {df.columns[:10].tolist()}")
        
        # 2. VERIFICAR ESTRUCTURA
        # El diagnóstico muestra que con skiprows=1 tenemos columnas como:
        # ['Date', 'Time', 'Out', 'Temp', 'Temp.1', 'Hum', 'Pt.', 'Speed', 'Dir', 'Run', ...]
        
        # 3. CREAR TIMESTAMP (usando columnas reales)
        if 'Date' in df.columns and 'Time' in df.columns:
            df['timestamp'] = pd.to_datetime(
                df['Date'].astype(str) + ' ' + df['Time'].astype(str),
                format='%d/%m/%y %H:%M',
                errors='coerce'
            )
        else:
            print(f" ERROR: No se encontraron columnas Date y Time")
            print(f"   Columnas disponibles: {df.columns.tolist()}")
            return None
        
        # Verificar conversión
        before_count = len(df)
        df = df[df['timestamp'].notna()].copy()
        after_count = len(df)
        
        print(f"   Timestamps válidos: {after_count}/{before_count}")
        
        if after_count == 0:
            print(f" ERROR: No hay timestamps válidos")
            return None
        
        # 4. MAPEAR COLUMNAS A ESQUEMA T1
        # Basado en el diagnóstico con skiprows=1:
        # 'Speed' = velocidad instantánea
        # 'Dir' = dirección instantánea  
        # 'Speed.1' = velocidad máxima (Hi Wind Speed)
        # 'Dir.1' = dirección de la máxima
        # 'Out' = temperatura exterior
        # 'Bar  ' = presión (¡ojo con espacios!)
        # 'Rain' = lluvia
        
        # Renombrar columnas clave
        rename_map = {}
        
        # Velocidad del viento
        if 'Speed' in df.columns:
            rename_map['Speed'] = 'WS_10m_DAVIS_inst'
        if 'Speed.1' in df.columns:
            rename_map['Speed.1'] = 'HiWS_10m_DAVIS_inst'
            
        # Dirección del viento
        if 'Dir' in df.columns:
            rename_map['Dir'] = 'WD_10m_DAVIS_inst'
        if 'Dir.1' in df.columns:
            rename_map['Dir.1'] = 'HiWD_10m_DAVIS_inst'
            
        # Temperatura
        if 'Out' in df.columns:
            rename_map['Out'] = 'TEMP_10m_DAVIS_inst'
            
        # Presión (¡puede tener espacios!)
        pressure_col = None
        for col in df.columns:
            if 'Bar' in col:
                pressure_col = col
                rename_map[col] = 'PRES_10m_DAVIS_inst'
                break
        
        # Lluvia
        if 'Rain' in df.columns:
            rename_map['Rain'] = 'RAIN_10m_DAVIS_inst'
        
        # Aplicar renombrado
        df = df.rename(columns=rename_map)
        
        # 5. CONVERTIR COLUMNAS NUMÉRICAS
        numeric_cols = [
            'WS_10m_DAVIS_inst', 'HiWS_10m_DAVIS_inst',
            'TEMP_10m_DAVIS_inst', 'PRES_10m_DAVIS_inst',
            'RAIN_10m_DAVIS_inst'
        ]
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                print(f"   {col}: {df[col].notna().sum()} valores no-nulos")
        
        # 6. CONVERTIR DIRECCIÓN DE VIENTO A GRADOS
        if 'WD_10m_DAVIS_inst' in df.columns:
            df['WD_10m_DAVIS_inst_deg'] = df['WD_10m_DAVIS_inst'].apply(cardinal_to_degrees)
            print(f"   WD convertida: {df['WD_10m_DAVIS_inst_deg'].notna().sum()} valores")
        
        if 'HiWD_10m_DAVIS_inst' in df.columns:
            df['HiWD_10m_DAVIS_inst_deg'] = df['HiWD_10m_DAVIS_inst'].apply(cardinal_to_degrees)
            print(f"   HiWD convertida: {df['HiWD_10m_DAVIS_inst_deg'].notna().sum()} valores")
        
        # 7. APLICAR QC
        if 'WS_10m_DAVIS_inst' in df.columns:
            df['QC_WS_10m_DAVIS'] = df['WS_10m_DAVIS_inst'].apply(qc_wind_speed)
        
        if 'WD_10m_DAVIS_inst_deg' in df.columns:
            df['QC_WD_10m_DAVIS'] = df['WD_10m_DAVIS_inst_deg'].apply(qc_wind_dir)
        
        # 8. SELECCIONAR COLUMNAS FINALES
        output_cols = [
            'timestamp',
            'WS_10m_DAVIS_inst',
            'WD_10m_DAVIS_inst_deg',
            'HiWS_10m_DAVIS_inst',
            'HiWD_10m_DAVIS_inst_deg',
            'TEMP_10m_DAVIS_inst',
            'PRES_10m_DAVIS_inst',
            'RAIN_10m_DAVIS_inst',
            'QC_WS_10m_DAVIS',
            'QC_WD_10m_DAVIS'
        ]
        
        # Filtrar solo columnas existentes
        existing_cols = [col for col in output_cols if col in df.columns]
        df_out = df[existing_cols].copy()
        
        print(f"   Columnas de salida: {len(df_out.columns)}")
        print(f"   Registros de salida: {len(df_out)}")
        
        if len(df_out) == 0:
            print(f" ERROR: DataFrame de salida vacío")
            return None
        
        # 9. GUARDAR
        out_file = BRONZE_DAVIS / f"{file_path.stem}_T1.parquet"
        df_out.to_parquet(out_file, index=False, compression="snappy")
        
        print(f" Guardado: {out_file.name} ({len(df_out):,} registros)")
        print(f"   Rango temporal: {df_out['timestamp'].min()} a {df_out['timestamp'].max()}")
        
        return df_out
        
    except Exception as e:
        print(f" ERROR procesando {file_path.name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def run_davis_t1():
    """Ejecuta ingesta T1 para todos los archivos DAVIS"""
    
    print("\n" + "="*60)
    print("PROCESANDO DATOS DAVIS T1")
    print("="*60)
    
    # Crear directorio de salida
    BRONZE_DAVIS.mkdir(parents=True, exist_ok=True)
    
    files = list(RAW_DAVIS.glob("*.txt"))
    print(f"Encontrados {len(files)} archivos")
    
    if not files:
        print(" No se encontraron archivos .txt")
        return
    
    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] ", end="")
        result = process_davis_file(file_path)
        
        if result is None:
            print(f"✗ Falló: {file_path.name}")
        else:
            print(f"✓ Éxito: {file_path.name}")
    
    print("\n" + "="*60)
    print("PROCESO DAVIS T1 COMPLETADO")
    print("="*60)

if __name__ == "__main__":
    run_davis_t1()