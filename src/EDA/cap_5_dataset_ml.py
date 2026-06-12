"""
CAPÍTULO 5 – DISEÑO DEL DATASET PARA ML
---------------------------------
• Proyecto: Wind Resource → ML Forecasting
• Dataset: wind_master_10min.parquet
• Periodo: 2010–2011
• Resolución: 10 minutos
• Objetivo: Crear dataset ML-ready (NO entrenar)

SALIDAS:
• data/gold/ml_ready/ws80m_ml_10min_2010_2011.parquet
• data/gold/ml_ready/dataset_metadata.json
• data/gold/ml_ready/features_description.csv

REGLAS NO NEGOCIABLES:
1. Solo wind_master_10min.parquet
2. Variable objetivo: WS_80m_NRG_Avg
3. Periodo: 2010–2011
4. QC estricto aplicado
5. NO entrenar modelos
6. NO métricas
7. NO validación cruzada
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

class ConfigMLDataset:
    """Configuración centralizada para el dataset ML"""
    
    # ========== DATOS ==========
    DATA_PATH = Path("data/gold/wind_master_10min.parquet")
    OUTPUT_DIR = Path("data/gold/ml_ready")
    
    # ========== PERIODO ML ==========
    START_DATE = "2010-01-01"
    END_DATE = "2011-12-31"
    
    # ========== VARIABLE OBJETIVO ==========
    TARGET = "WS_80m_NRG_Avg"
    TARGET_NAME = "ws_80m"
    
    # ========== FEATURES TEMPORALES ==========
    HORIZON_STEPS = 6  # 1 hora adelante (6 * 10 min)
    HORIZON_NAME = "ws_80m_t+1h"
    
    # ========== LAGS (basado en Capítulo 4.1) ==========
    LAGS = [1, 2, 3, 6, 12, 24]  # 10 min - 4 horas
    
    # ========== VENTANAS MÓVILES (basado en Capítulo 4.3) ==========
    ROLL_WINDOWS_HOURS = [1, 3, 6, 12, 24]  # 1 hora - 1 día
    
    # ========== QC ==========
    QC_WS_20M = "QC_WS_20m_NRG_Avg"  # Proxy para QC de viento
    QC_GAP_FLAG = "gap_flag_NRG"
    
    # ========== VARIABLES BASE (justificadas en Capítulo 4) ==========
    BASE_VARIABLES = {
        # Viento (alturas justificadas)
        "WS_80m_NRG_Avg": "ws_80m",
        "WS_60m_NRG_Avg": "ws_60m",
        "WD_77m_NRG_Avg": "wd_77m",
        
        # Variables meteorológicas (justificadas en Capítulo 3)
        "TEMP_15m_Avg": "temp_15m",
        "PRES_15m_Avg": "pres_15m",
        
        # DAVIS (solo variables con justificación física)
        "WS_10m_DAVIS_Avg": "ws_10m_davis",
        "WD_10m_DAVIS_Avg": "wd_10m_davis",
        "RAIN_10m_DAVIS_Sum": "rain_davis"
    }
    
    @classmethod
    def setup_directories(cls):
        """Crear estructura de directorios"""
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
    @classmethod
    def get_period_str(cls):
        """Obtener string del periodo"""
        return f"{cls.START_DATE}_{cls.END_DATE}"

# ============================================================================
# 1. CARGA Y FILTRADO DEFINITIVO
# ============================================================================

def load_and_filter():
    """
    Carga y aplica filtros definitivos según reglas Capítulos 1-4.
    
    Returns:
        DataFrame filtrado y preparado
    """
    print("="*70)
    print("CAPÍTULO 5 - DISEÑO DEL DATASET PARA ML")
    print("="*70)
    print("\n1️⃣ CARGANDO Y FILTRANDO DATOS...")
    
    # 1. Cargar dataset
    print(f"   📂 Cargando: {ConfigMLDataset.DATA_PATH}")
    df = pd.read_parquet(ConfigMLDataset.DATA_PATH)
    
    # 2. Procesar timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()
    
    print(f"   📊 Dataset crudo: {len(df):,} registros")
    print(f"   📅 Rango completo: {df.index.min()} a {df.index.max()}")
    
    # 3. Filtrar periodo ML (2010-2011)
    mask_period = (df.index >= ConfigMLDataset.START_DATE) & \
                  (df.index <= ConfigMLDataset.END_DATE)
    df = df.loc[mask_period].copy()
    
    print(f"   🎯 Periodo ML ({ConfigMLDataset.START_DATE} a {ConfigMLDataset.END_DATE}):")
    print(f"     • Registros en periodo: {len(df):,}")
    
    # 4. Aplicar QC estricto (basado en Capítulo 4)
    print("\n   🔍 Aplicando filtros de calidad...")
    
    # QC para viento NRG (proxy con WS_20m)
    if ConfigMLDataset.QC_WS_20M in df.columns:
        df = df[df[ConfigMLDataset.QC_WS_20M] == 1]
        print(f"     • {ConfigMLDataset.QC_WS_20M} == 1: {len(df):,} registros")
    
    # Gap flag
    if ConfigMLDataset.QC_GAP_FLAG in df.columns:
        df = df[df[ConfigMLDataset.QC_GAP_FLAG] == 0]
        print(f"     • {ConfigMLDataset.QC_GAP_FLAG} == 0: {len(df):,} registros")
    
    # 5. Filtrar nulos en variable objetivo
    inicial = len(df)
    df = df.dropna(subset=[ConfigMLDataset.TARGET])
    final = len(df)
    perdidos = inicial - final
    
    print(f"     • Sin nulos en {ConfigMLDataset.TARGET}: {final:,} registros")
    if perdidos > 0:
        print(f"       (eliminados {perdidos:,} registros con nulos)")
    
    return df

# ============================================================================
# 2. SELECCIÓN DE VARIABLES BASE
# ============================================================================

def select_base_features(df):
    """
    Selecciona variables base justificadas físicamente.
    
    Args:
        df: DataFrame filtrado
        
    Returns:
        DataFrame con variables base seleccionadas
    """
    print("\n2️⃣ SELECCIONANDO VARIABLES BASE...")
    
    # Identificar variables disponibles
    variables_disponibles = []
    variables_no_disponibles = []
    
    for col_db, col_nombre in ConfigMLDataset.BASE_VARIABLES.items():
        if col_db in df.columns:
            completitud = df[col_db].notna().sum() / len(df) * 100
            variables_disponibles.append((col_db, col_nombre, completitud))
        else:
            variables_no_disponibles.append(col_db)
    
    # Crear nuevo DataFrame con variables disponibles
    selected_cols = [col[0] for col in variables_disponibles]
    df_base = df[selected_cols].copy()
    
    # Renombrar columnas a nombres más limpios
    rename_dict = {col_db: col_nombre for col_db, col_nombre, _ in variables_disponibles}
    df_base = df_base.rename(columns=rename_dict)
    
    # Reporte
    print(f"   ✅ Variables seleccionadas ({len(variables_disponibles)}):")
    for col_db, col_nombre, completitud in variables_disponibles:
        print(f"     • {col_nombre:15s} ({col_db:25s}): {completitud:5.1f}%")
    
    if variables_no_disponibles:
        print(f"\n   ⚠️  Variables NO disponibles ({len(variables_no_disponibles)}):")
        for col in variables_no_disponibles[:5]:  # Mostrar solo primeras 5
            print(f"     • {col}")
        if len(variables_no_disponibles) > 5:
            print(f"     • ... y {len(variables_no_disponibles) - 5} más")
    
    return df_base

# ============================================================================
# 3. FEATURES TEMPORALES (ENCODING CORRECTO)
# ============================================================================

def add_time_features(df):
    """
    Añade features temporales con encoding circular.
    
    Args:
        df: DataFrame base
        
    Returns:
        DataFrame con features temporales añadidos
    """
    print("\n3️⃣ AÑADIENDO FEATURES TEMPORALES...")
    
    df = df.copy()
    
    # Features básicos (justificados en Capítulo 4.2)
    df["hour"] = df.index.hour
    df["dayofyear"] = df.index.dayofyear
    df["month"] = df.index.month
    df["dayofweek"] = df.index.dayofweek
    df["quarter"] = df.index.quarter
    
    # Encoding circular para hora (BEST PRACTICE - Capítulo 4.2)
    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24)
    
    # Encoding circular para día del año (para estacionalidad)
    df["sin_dayofyear"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["cos_dayofyear"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    
    # Features compuestos (justificados por ciclo diurno en Capítulo 4.2)
    df["is_daytime"] = ((df["hour"] >= 6) & (df["hour"] <= 18)).astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    
    print("   ✅ Features temporales añadidos:")
    print("     • hour, dayofyear, month, dayofweek, quarter")
    print("     • sin_hour, cos_hour (encoding circular)")
    print("     • sin_dayofyear, cos_dayofyear (estacionalidad)")
    print("     • is_daytime, is_weekend (indicadores)")
    
    return df

# ============================================================================
# 4. FEATURES AUTOREGRESIVOS (LAGS)
# ============================================================================

def add_lag_features(df):
    """
    Añade features de lag basados en persistencia (Capítulo 4.1).
    
    Args:
        df: DataFrame con variables base
        
    Returns:
        DataFrame con features de lag añadidos
    """
    print("\n4️⃣ AÑADIENDO FEATURES AUTOREGRESIVOS (LAGS)...")
    
    df = df.copy()
    target = ConfigMLDataset.TARGET_NAME
    
    if target not in df.columns:
        print(f"   ❌ Error: Variable objetivo '{target}' no encontrada")
        return df
    
    # Crear lags para variable objetivo (justificado en Capítulo 4.1)
    for lag in ConfigMLDataset.LAGS:
        df[f"{target}_lag_{lag}"] = df[target].shift(lag)
    
    # Crear lags para otras variables de viento
    wind_vars = ["ws_60m", "ws_10m_davis"]
    for var in wind_vars:
        if var in df.columns:
            df[f"{var}_lag_1"] = df[var].shift(1)
            df[f"{var}_lag_3"] = df[var].shift(3)
    
    print(f"   ✅ Lags añadidos para {target}: {ConfigMLDataset.LAGS}")
    print(f"   • Total lags: {len(ConfigMLDataset.LAGS)}")
    print(f"   • Horizonte cubierto: {max(ConfigMLDataset.LAGS)*10/60:.1f} horas")
    
    return df

# ============================================================================
# 5. FEATURES DE VARIABILIDAD
# ============================================================================

def add_variability_features(df):
    """
    Añade features de variabilidad (justificados en Capítulo 4.3).
    
    Args:
        df: DataFrame con datos base
        
    Returns:
        DataFrame con features de variabilidad
    """
    print("\n5️⃣ AÑADIENDO FEATURES DE VARIABILIDAD...")
    
    df = df.copy()
    target = ConfigMLDataset.TARGET_NAME
    
    if target not in df.columns:
        print(f"   ❌ Error: Variable objetivo '{target}' no encontrada")
        return df
    
    # Features de ventana móvil (justificados en Capítulo 4.3)
    for hours in ConfigMLDataset.ROLL_WINDOWS_HOURS:
        window = hours * 6  # 6 registros por hora en datos de 10 min
        
        # Desviación estándar (volatilidad)
        df[f"{target}_std_{hours}h"] = df[target].rolling(
            window=window, min_periods=max(1, window//2)
        ).std()
        
        # Rango (máx - mín)
        df[f"{target}_range_{hours}h"] = df[target].rolling(
            window=window, min_periods=max(1, window//2)
        ).apply(lambda x: x.max() - x.min() if len(x) > 1 else np.nan)
        
        # Media móvil (tendencia)
        df[f"{target}_ma_{hours}h"] = df[target].rolling(
            window=window, min_periods=max(1, window//2)
        ).mean()
        
        # Coeficiente de variación (volatilidad relativa)
        df[f"{target}_cv_{hours}h"] = (
            df[f"{target}_std_{hours}h"] / df[f"{target}_ma_{hours}h"]
        )
    
    # Feature de cambio porcentual reciente
    df[f"{target}_pct_change_1h"] = df[target].pct_change(periods=6)  # 1 hora
    
    print("   ✅ Features de variabilidad añadidos:")
    print(f"     • Ventanas: {ConfigMLDataset.ROLL_WINDOWS_HOURS} horas")
    print(f"     • Métricas: std, range, ma, cv")
    print(f"     • Cambio porcentual: 1 hora")
    
    return df

# ============================================================================
# 6. ENCODING DE DIRECCIÓN
# ============================================================================

def add_direction_features(df):
    """
    Añade encoding circular para dirección del viento (Capítulo 4.4).
    
    Args:
        df: DataFrame con datos base
        
    Returns:
        DataFrame con features de dirección
    """
    print("\n6️⃣ AÑADIENDO ENCODING DE DIRECCIÓN...")
    
    df = df.copy()
    
    # Encoding circular para dirección a 77m (justificado en Capítulo 4.4)
    if "wd_77m" in df.columns:
        # Convertir grados a radianes
        df["wd_77m_rad"] = np.deg2rad(df["wd_77m"])
        
        # Encoding circular (sin y cos)
        df["wd_77m_sin"] = np.sin(df["wd_77m_rad"])
        df["wd_77m_cos"] = np.cos(df["wd_77m_rad"])
        
        # Direcciones cardinales simplificadas
        # N: 0°, E: 90°, S: 180°, W: 270°
        df["wd_77m_N"] = np.cos(df["wd_77m_rad"])  # Norte = 1 en cos(0)
        df["wd_77m_E"] = np.sin(df["wd_77m_rad"])  # Este = 1 en sin(90)
        
        print("   ✅ Encoding circular para wd_77m:")
        print("     • wd_77m_sin, wd_77m_cos")
        print("     • Componentes N, E")
    else:
        print("   ⚠️  wd_77m no disponible, omitiendo features de dirección")
    
    # Encoding circular para dirección DAVIS a 10m
    if "wd_10m_davis" in df.columns:
        df["wd_10m_davis_rad"] = np.deg2rad(df["wd_10m_davis"])
        df["wd_10m_davis_sin"] = np.sin(df["wd_10m_davis_rad"])
        df["wd_10m_davis_cos"] = np.cos(df["wd_10m_davis_rad"])
        
        print("   ✅ Encoding circular para wd_10m_davis")
    
    return df

# ============================================================================
# 7. FEATURES DE INTERACCIÓN
# ============================================================================

def add_interaction_features(df):
    """
    Añade features de interacción justificados físicamente.
    
    Args:
        df: DataFrame con features base
        
    Returns:
        DataFrame con features de interacción
    """
    print("\n7️⃣ AÑADIENDO FEATURES DE INTERACCIÓN...")
    
    df = df.copy()
    
    # 1. Shear vertical (justificado en Capítulo 2)
    if all(col in df.columns for col in ["ws_80m", "ws_60m", "ws_10m_davis"]):
        df["shear_80_60"] = df["ws_80m"] / (df["ws_60m"] + 0.001)  # Evitar división por 0
        df["shear_80_10"] = df["ws_80m"] / (df["ws_10m_davis"] + 0.001)
        df["shear_log_80_60"] = np.log(df["ws_80m"] / (df["ws_60m"] + 0.001))
        
        print("   ✅ Features de shear vertical:")
        print("     • shear_80_60, shear_80_10")
        print("     • shear_log_80_60")
    
    # 2. Interacciones temporales (justificadas en Capítulo 4.2)
    if all(col in df.columns for col in ["ws_80m", "sin_hour", "cos_hour"]):
        df["ws_80m_x_sin_hour"] = df["ws_80m"] * df["sin_hour"]
        df["ws_80m_x_cos_hour"] = df["ws_80m"] * df["cos_hour"]
        
        print("   ✅ Interacciones temporales:")
        print("     • ws_80m_x_sin_hour, ws_80m_x_cos_hour")
    
    # 3. Interacciones dirección-velocidad (justificadas en Capítulo 4.4)
    if all(col in df.columns for col in ["ws_80m", "wd_77m_sin", "wd_77m_cos"]):
        df["ws_80m_x_wd_sin"] = df["ws_80m"] * df["wd_77m_sin"]
        df["ws_80m_x_wd_cos"] = df["ws_80m"] * df["wd_77m_cos"]
        
        print("   ✅ Interacciones dirección-velocidad:")
        print("     • ws_80m_x_wd_sin, ws_80m_x_wd_cos")
    
    # 4. Features de estabilidad atmosférica (simplificados)
    if all(col in df.columns for col in ["temp_15m", "ws_80m"]):
        # Gradiente térmico simplificado
        df["temp_ws_interaction"] = df["temp_15m"] * df["ws_80m"]
        
        print("   ✅ Features de estabilidad atmosférica:")
        print("     • temp_ws_interaction")
    
    return df

# ============================================================================
# 8. DEFINICIÓN DEL TARGET (HORIZONTE DE PREDICCIÓN)
# ============================================================================

def define_target(df):
    """
    Define la variable objetivo para el problema de ML.
    
    Args:
        df: DataFrame con todos los features
        
    Returns:
        DataFrame con target definido
    """
    print(f"\n8️⃣ DEFINICIÓN DEL TARGET (HORIZONTE: {ConfigMLDataset.HORIZON_STEPS} pasos)...")
    
    df = df.copy()
    target_name = ConfigMLDataset.TARGET_NAME
    
    if target_name not in df.columns:
        print(f"   ❌ Error: Variable objetivo '{target_name}' no encontrada")
        return df
    
    # Crear target desplazado hacia adelante
    target_col = f"{target_name}_t+{ConfigMLDataset.HORIZON_STEPS}"
    df[ConfigMLDataset.HORIZON_NAME] = df[target_name].shift(-ConfigMLDataset.HORIZON_STEPS)
    
    # Eliminar la variable objetivo original (evita data leakage)
    if target_name in df.columns and target_name != ConfigMLDataset.HORIZON_NAME:
        df = df.drop(columns=[target_name])
    
    horizon_hours = (ConfigMLDataset.HORIZON_STEPS * 10) / 60
    print(f"   ✅ Target definido: {ConfigMLDataset.HORIZON_NAME}")
    print(f"   • Horizonte temporal: {ConfigMLDataset.HORIZON_STEPS} pasos ({horizon_hours:.1f} horas)")
    print(f"   • Problema ML: Predicción de {horizon_hours:.1f} horas adelante")
    
    return df

# ============================================================================
# 9. LIMPIEZA FINAL (ML-SAFE)
# ============================================================================

def final_cleanup(df):
    """
    Limpieza final del dataset para ML.
    
    Args:
        df: DataFrame con todos los features y target
        
    Returns:
        DataFrame limpio y listo para ML
    """
    print("\n9️⃣ LIMPIEZA FINAL DEL DATASET...")
    
    df_clean = df.copy()
    
    # 1. Eliminar filas con nulos
    initial_rows = len(df_clean)
    df_clean = df_clean.dropna()
    final_rows = len(df_clean)
    removed_rows = initial_rows - final_rows
    
    print(f"   🧹 Eliminación de nulos:")
    print(f"     • Filas iniciales: {initial_rows:,}")
    print(f"     • Filas finales: {final_rows:,}")
    print(f"     • Filas eliminadas: {removed_rows:,} ({removed_rows/initial_rows*100:.1f}%)")
    
    # 2. Verificar que el target no tenga nulos
    if ConfigMLDataset.HORIZON_NAME in df_clean.columns:
        target_nulls = df_clean[ConfigMLDataset.HORIZON_NAME].isna().sum()
        if target_nulls > 0:
            print(f"   ⚠️  ADVERTENCIA: {target_nulls} nulos en el target")
    
    # 3. Ordenar por índice (timestamp)
    df_clean = df_clean.sort_index()
    
    # 4. Verificar duplicados en índice
    duplicates = df_clean.index.duplicated().sum()
    if duplicates > 0:
        print(f"   ⚠️  Eliminando {duplicates} duplicados en índice")
        df_clean = df_clean[~df_clean.index.duplicated(keep='first')]
    
    print(f"   ✅ Dataset final: {df_clean.shape[0]:,} filas × {df_clean.shape[1]:,} columnas")
    
    return df_clean

# ============================================================================
# 10. GUARDADO DEL DATASET ML-READY
# ============================================================================

def save_dataset(df, metadata=None):
    """
    Guarda el dataset ML-ready con metadatos.
    
    Args:
        df: DataFrame listo para ML
        metadata: Diccionario con metadatos adicionales
    """
    print("\n🔟 GUARDANDO DATASET ML-READY...")
    
    # Configurar directorios
    ConfigMLDataset.setup_directories()
    
    # 1. Nombre del archivo principal
    filename = f"ws80m_ml_{ConfigMLDataset.get_period_str()}.parquet"
    output_path = ConfigMLDataset.OUTPUT_DIR / filename
    
    # 2. Guardar dataset principal
    df.to_parquet(output_path)
    print(f"   💾 Dataset principal: {output_path}")
    print(f"     • Shape: {df.shape}")
    print(f"     • Memoria: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    # 3. Crear y guardar metadatos
    if metadata is None:
        metadata = {}
    
    # Metadatos básicos
    dataset_metadata = {
        "creation_date": datetime.now().isoformat(),
        "period": f"{ConfigMLDataset.START_DATE} to {ConfigMLDataset.END_DATE}",
        "original_data": str(ConfigMLDataset.DATA_PATH),
        "target_variable": ConfigMLDataset.HORIZON_NAME,
        "horizon_steps": ConfigMLDataset.HORIZON_STEPS,
        "horizon_hours": (ConfigMLDataset.HORIZON_STEPS * 10) / 60,
        "features_count": len(df.columns) - 1,  # Excluyendo target
        "samples_count": len(df),
        "timestamp_range": {
            "start": df.index.min().isoformat(),
            "end": df.index.max().isoformat()
        },
        "qc_applied": {
            ConfigMLDataset.QC_WS_20M: 1,
            ConfigMLDataset.QC_GAP_FLAG: 0
        },
        "feature_categories": {
            "base_variables": list(ConfigMLDataset.BASE_VARIABLES.values()),
            "time_features": ["hour", "dayofyear", "month", "sin_hour", "cos_hour"],
            "lag_features": [f"ws_80m_lag_{lag}" for lag in ConfigMLDataset.LAGS],
            "variability_features": [
                f"ws_80m_std_{h}h" for h in ConfigMLDataset.ROLL_WINDOWS_HOURS
            ],
            "direction_features": ["wd_77m_sin", "wd_77m_cos"]
        }
    }
    
    # Combinar con metadatos adicionales
    dataset_metadata.update(metadata)
    
    # Guardar metadatos
    metadata_path = ConfigMLDataset.OUTPUT_DIR / "dataset_metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(dataset_metadata, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"   📄 Metadatos: {metadata_path}")
    
    # 4. Crear descripción de features
    features_info = []
    for col in df.columns:
        col_info = {
            "feature_name": col,
            "dtype": str(df[col].dtype),
            "non_null_count": df[col].notna().sum(),
            "null_count": df[col].isna().sum(),
            "completeness_pct": df[col].notna().sum() / len(df) * 100,
            "is_target": 1 if col == ConfigMLDataset.HORIZON_NAME else 0
        }
        
        # Estadísticas numéricas
        if pd.api.types.is_numeric_dtype(df[col]):
            col_info.update({
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "median": float(df[col].median())
            })
        
        features_info.append(col_info)
    
    features_df = pd.DataFrame(features_info)
    features_path = ConfigMLDataset.OUTPUT_DIR / "features_description.csv"
    features_df.to_csv(features_path, index=False, encoding='utf-8')
    
    print(f"   📊 Descripción de features: {features_path}")
    
    # 5. Guardar dataset también en formato CSV (opcional, para inspección)
    csv_path = ConfigMLDataset.OUTPUT_DIR / f"ws80m_ml_{ConfigMLDataset.get_period_str()}_sample.csv"
    df.head(1000).to_csv(csv_path, encoding='utf-8')  # Solo primeras 1000 filas
    
    print(f"   📋 Muestra CSV: {csv_path} (primeras 1000 filas)")
    
    return output_path, metadata_path, features_path

# ============================================================================
# 11. VALIDACIÓN DEL DATASET
# ============================================================================

def validate_dataset(df):
    """
    Valida que el dataset cumpla con requisitos para ML.
    
    Args:
        df: DataFrame a validar
        
    Returns:
        Dict con resultados de validación
    """
    print("\n🔍 VALIDANDO DATASET PARA ML...")
    
    validation_results = {
        "checks_passed": 0,
        "checks_total": 0,
        "issues": []
    }
    
    def check(condition, message, critical=False):
        validation_results["checks_total"] += 1
        if condition:
            validation_results["checks_passed"] += 1
            print(f"   ✅ {message}")
        else:
            print(f"   {'❌' if critical else '⚠️'} {message}")
            validation_results["issues"].append({
                "message": message,
                "critical": critical
            })
    
    # 1. Verificar que el target existe
    check(
        ConfigMLDataset.HORIZON_NAME in df.columns,
        f"Target '{ConfigMLDataset.HORIZON_NAME}' presente",
        critical=True
    )
    
    # 2. Verificar que no haya nulos
    null_counts = df.isna().sum()
    total_nulls = null_counts.sum()
    check(
        total_nulls == 0,
        f"Sin valores nulos en dataset ({total_nulls} nulos encontrados)",
        critical=False
    )
    
    # 3. Verificar tamaño mínimo del dataset
    min_samples = 1000  # Mínimo para ML básico
    check(
        len(df) >= min_samples,
        f"Tamaño suficiente: {len(df):,} ≥ {min_samples:,} muestras",
        critical=True
    )
    
    # 4. Verificar que hay features (excluyendo target)
    n_features = len(df.columns) - 1
    check(
        n_features >= 5,
        f"Features suficientes: {n_features} columnas (excluyendo target)",
        critical=False
    )
    
    # 5. Verificar orden temporal
    is_sorted = df.index.is_monotonic_increasing
    check(
        is_sorted,
        "Índice temporal ordenado correctamente",
        critical=False
    )
    
    # 6. Verificar que el target no es constante
    if ConfigMLDataset.HORIZON_NAME in df.columns:
        target_unique = df[ConfigMLDataset.HORIZON_NAME].nunique()
        check(
            target_unique > 1,
            f"Target tiene variabilidad: {target_unique} valores únicos",
            critical=True
        )
    
    # 7. Calcular completitud por columna
    for col in df.columns[:10]:  # Solo primeras 10 columnas
        completeness = df[col].notna().sum() / len(df) * 100
        if completeness < 100:
            check(
                False,
                f"Columna '{col}' incompleta: {completeness:.1f}%",
                critical=False
            )
    
    # Resumen de validación
    print(f"\n📋 RESUMEN DE VALIDACIÓN:")
    print(f"   • Checks pasados: {validation_results['checks_passed']}/{validation_results['checks_total']}")
    print(f"   • Issues encontrados: {len(validation_results['issues'])}")
    
    if validation_results['issues']:
        print(f"\n⚠️  ISSUES ENCONTRADOS:")
        for issue in validation_results['issues']:
            print(f"   • {'[CRÍTICO] ' if issue['critical'] else ''}{issue['message']}")
    
    return validation_results

# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """
    Función principal del Capítulo 5.
    Construye el dataset ML-ready paso a paso.
    """
    print("="*80)
    print("CAPÍTULO 5 – DISEÑO DEL DATASET PARA ML")
    print("="*80)
    print("🎯 OBJETIVO: Crear dataset ML-ready físicamente coherente")
    print("📌 REGLAS: Solo wind_master, WS_80m_NRG_Avg, 2010-2011, QC estricto")
    print("="*80)
    
    try:
        # Paso 1: Cargar y filtrar
        df = load_and_filter()
        
        # Paso 2: Seleccionar variables base
        df = select_base_features(df)
        
        # Paso 3: Añadir features temporales
        df = add_time_features(df)
        
        # Paso 4: Añadir features de lag
        df = add_lag_features(df)
        
        # Paso 5: Añadir features de variabilidad
        df = add_variability_features(df)
        
        # Paso 6: Añadir encoding de dirección
        df = add_direction_features(df)
        
        # Paso 7: Añadir features de interacción
        df = add_interaction_features(df)
        
        # Paso 8: Definir target
        df = define_target(df)
        
        # Paso 9: Limpieza final
        df = final_cleanup(df)
        
        # Paso 10: Validar dataset
        validation = validate_dataset(df)
        
        # Paso 11: Guardar dataset
        dataset_path, metadata_path, features_path = save_dataset(
            df, 
            metadata={"validation_results": validation}
        )
        
        # Resumen final
        print("\n" + "="*80)
        print("✅ CAPÍTULO 5 COMPLETADO EXITOSAMENTE")
        print("="*80)
        
        print(f"\n📁 SALIDAS GENERADAS:")
        print(f"   1. Dataset ML-ready: {dataset_path}")
        print(f"   2. Metadatos: {metadata_path}")
        print(f"   3. Descripción de features: {features_path}")
        
        print(f"\n📊 RESUMEN DEL DATASET:")
        print(f"   • Muestras: {len(df):,}")
        print(f"   • Features: {len(df.columns) - 1}")  # Excluyendo target
        print(f"   • Target: {ConfigMLDataset.HORIZON_NAME}")
        print(f"   • Periodo: {df.index.min().date()} a {df.index.max().date()}")
        print(f"   • Horizonte de predicción: {ConfigMLDataset.HORIZON_STEPS} pasos "
              f"({(ConfigMLDataset.HORIZON_STEPS * 10) / 60:.1f} horas)")
        
        print(f"\n🔧 FEATURES PRINCIPALES:")
        feature_categories = {
            "Variables base": [c for c in df.columns if c in ConfigMLDataset.BASE_VARIABLES.values()],
            "Features temporales": [c for c in df.columns if any(x in c for x in ['hour', 'day', 'month', 'sin_', 'cos_'])],
            "Lags": [c for c in df.columns if 'lag' in c],
            "Variabilidad": [c for c in df.columns if any(x in c for x in ['std_', 'range_', 'ma_', 'cv_'])],
            "Dirección": [c for c in df.columns if 'wd_' in c and ('sin' in c or 'cos' in c)],
            "Interacciones": [c for c in df.columns if '_x_' in c]
        }
        
        for category, features in feature_categories.items():
            if features:
                print(f"   • {category}: {len(features)} features")
        
        print(f"\n🎯 LISTO PARA CAPÍTULO 6 (MODELADO ML)")
        print("="*80)
        
        return {
            "dataset": df,
            "dataset_path": dataset_path,
            "metadata_path": metadata_path,
            "features_path": features_path,
            "validation": validation
        }
        
    except Exception as e:
        print(f"\n❌ ERROR EN CAPÍTULO 5: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# EJECUCIÓN
# ============================================================================

if __name__ == "__main__":
    resultados = main()