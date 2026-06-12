"""
 CAPÍTULO 2: Perfil vertical del viento - AJUSTADO PARA DATA REAL


ESTRUCTURA REAL DEL DATASET:
• 43,912 registros (2010-04-14 a 2011-08-02)
• 78 columnas
• Columnas de QC separadas para Avg, Std, Max, Min
• timestamp como columna (no índice)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

# ============================================================================
# CONFIGURACIÓN AJUSTADA
# ============================================================================

class Config:
    # Rutas
    DATA_PATH = Path("E:/17-avatar-mlv1/data/gold_intermediate/nrg_thies_10min.parquet")
    OUTPUT_DIR = Path("E:/17-avatar-mlv1/data/gold_intermediate/eda/capitulo_2_report")
    
    # Alturas de análisis (en metros)
    ALTURAS = [20, 40, 60, 80]
    
    # Nombres de columnas REALES según tu dataset
    WS_COLS = {
        20: 'WS_20m_NRG_Avg',
        40: 'WS_40m_THIES_Avg',
        60: 'WS_60m_NRG_Avg',
        80: 'WS_80m_NRG_Avg'
    }
    
    # QC columns REALES (solo Avg para simplificar)
    QC_COLS = {
        20: 'QC_WS_20m_NRG_Avg',      # Existe en tu dataset
        40: 'QC_WS_40m_THIES_Avg',    # Existe en tu dataset
        60: 'QC_WS_60m_NRG_Avg',      # Existe en tu dataset
        80: 'QC_WS_80m_NRG_Avg'       # Existe en tu dataset
    }
    
    # Columnas existentes en tu dataset para validación
    GAP_COL = 'gap_flag_NRG'
    
    # Alturas para extrapolación
    ALTURAS_EXTRAPOLACION = [100, 120]
    
    # Regímenes de viento (m/s)
    REGIMENES = {
        'bajo': (0, 6),
        'medio': (6, 10),
        'alto': (10, np.inf)
    }
    
    # Configuración de gráficos
    FIG_SIZE = (12, 8)
    PALETTE = 'viridis'
    
    @classmethod
    def setup_output_dir(cls):
        """Crear directorio de salida si no existe"""
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# CARGAR Y FILTRAR DATOS - AJUSTADO
# ============================================================================

def cargar_y_filtrar_datos():
    """
    Cargar dataset T3 y filtrar por QC=1 y gap_flag=0
    AJUSTADO para estructura real del dataset
    """
    print(" Cargando datos T3...")
    
    # Cargar datos
    df = pd.read_parquet(Config.DATA_PATH)
    print(f"   Datos originales: {len(df):,} registros")
    print(f"   Periodo: {df['timestamp'].min()} a {df['timestamp'].max()}")
    
    # Convertir timestamp a datetime y establecer como índice
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    
    # Verificar columnas necesarias
    columnas_necesarias = list(Config.WS_COLS.values()) + list(Config.QC_COLS.values()) + [Config.GAP_COL]
    columnas_disponibles = [col for col in columnas_necesarias if col in df.columns]
    columnas_faltantes = [col for col in columnas_necesarias if col not in df.columns]
    
    print(f"\n Verificación de columnas:")
    print(f"   Disponibles: {len(columnas_disponibles)}/{len(columnas_necesarias)}")
    
    if columnas_faltantes:
        print(f"     Faltantes: {columnas_faltantes}")
        print(f"   Columnas disponibles similares:")
        for col in columnas_faltantes:
            similares = [c for c in df.columns if col.split('_')[-1] in c]
            if similares:
                print(f"     {col} -> {similares[:3]}")
    
    # 1. Filtrar por gap_flag_NRG = 0 (sin gaps)
    if Config.GAP_COL in df.columns:
        df = df[df[Config.GAP_COL] == 0].copy()
        print(f"\n Sin gaps NRG: {len(df):,} registros")
    else:
        print(f"\n  Columna {Config.GAP_COL} no encontrada, omitiendo filtro de gaps")
    
    # 2. Filtrar por QC=1 para cada altura (solo para columnas disponibles)
    mascara_qc = pd.Series(True, index=df.index)
    
    for altura, ws_col in Config.WS_COLS.items():
        qc_col = Config.QC_COLS.get(altura)
        
        if qc_col in df.columns and ws_col in df.columns:
            # Filtrar QC=1 y valor no nulo
            mascara_altura = (df[qc_col] == 1) & (df[ws_col].notna())
            mascara_qc = mascara_qc & mascara_altura
            
            n_validos = mascara_altura.sum()
            print(f"   QC {altura}m válido: {n_validos:,} registros ({n_validos/len(df)*100:.1f}%)")
        else:
            print(f"     Columnas para {altura}m no encontradas: {ws_col}, {qc_col}")
    
    df_qc = df[mascara_qc].copy()
    
    # 3. Filtrar timestamps con datos en TODAS las alturas disponibles
    ws_cols_disponibles = [Config.WS_COLS[h] for h in Config.ALTURAS 
                          if Config.WS_COLS[h] in df_qc.columns]
    
    if len(ws_cols_disponibles) < 2:
        raise ValueError(f"Se necesitan al menos 2 alturas para el análisis. Disponibles: {ws_cols_disponibles}")
    
    mascara_completos = df_qc[ws_cols_disponibles].notna().all(axis=1)
    df_final = df_qc[mascara_completos].copy()
    
    print(f"\n Datos filtrados finales: {len(df_final):,} registros válidos")
    print(f"   Alturas disponibles: {len(ws_cols_disponibles)} de {len(Config.ALTURAS)}")
    print(f"   Periodo filtrado: {df_final.index.min()} a {df_final.index.max()}")
    print(f"   Duración: {(df_final.index.max() - df_final.index.min()).days} días")
    
    return df_final, ws_cols_disponibles

# ============================================================================
# 2.1 DISPONIBILIDAD VERTICAL - AJUSTADO
# ============================================================================

def analizar_disponibilidad_vertical(df, df_original, ws_cols_disponibles):
    """
    Analizar disponibilidad simultánea de todas las alturas
    AJUSTADO para dataset real
    """
    print("\n" + "="*60)
    print("2.1 DISPONIBILIDAD VERTICAL Y COHERENCIA TEMPORAL")
    print("="*60)
    
    # Calcular disponibilidad por mes
    df['año_mes'] = df.index.to_period('M')
    disponibilidad_mensual = df.groupby('año_mes').size()
    
    # Calcular máximo teórico por mes (días * 144 registros/día)
    meses = pd.period_range(df.index.min(), df.index.max(), freq='M')
    disponibilidad_teorica = {}
    
    for mes in meses:
        dias_mes = mes.days_in_month
        registros_teoricos = dias_mes * 144  # 144 registros/día (10-min)
        disponibilidad_teorica[mes] = registros_teoricos
    
    disponibilidad_pct = {}
    for mes in disponibilidad_mensual.index:
        teorico = disponibilidad_teorica.get(mes, 4320)  # 4320 = 30 días * 144
        disponibilidad_pct[mes] = (disponibilidad_mensual[mes] / teorico * 100) if teorico > 0 else 0
    
    disponibilidad_pct_series = pd.Series(disponibilidad_pct)
    
    print(f"\n Disponibilidad mensual promedio: {disponibilidad_pct_series.mean():.1f}%")
    if not disponibilidad_pct_series.empty:
        print(f"   Mejor mes: {disponibilidad_pct_series.idxmax()} ({disponibilidad_pct_series.max():.1f}%)")
        print(f"   Peor mes: {disponibilidad_pct_series.idxmin()} ({disponibilidad_pct_series.min():.1f}%)")
    
    # Gráfico 1: Barra de disponibilidad por altura
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Disponibilidad por altura individual (del dataset original)
    disponibilidad_alturas = {}
    
    for altura in Config.ALTURAS:
        ws_col = Config.WS_COLS.get(altura)
        qc_col = Config.QC_COLS.get(altura)
        
        if ws_col in df_original.columns and qc_col in df_original.columns:
            # Para NRG: QC=1 y gap_flag=0 (si existe)
            if altura in [20, 60, 80]:  # Sensores NRG
                if Config.GAP_COL in df_original.columns:
                    mascara = (df_original[qc_col] == 1) & (df_original[Config.GAP_COL] == 0)
                else:
                    mascara = (df_original[qc_col] == 1)
            else:  # THIES (40m)
                mascara = (df_original[qc_col] == 1)
            
            n_valido = mascara.sum()
            disponibilidad_alturas[altura] = n_valido / len(df_original) * 100
    
    if disponibilidad_alturas:
        axes[0].bar(disponibilidad_alturas.keys(), disponibilidad_alturas.values())
        axes[0].set_xlabel('Altura (m)')
        axes[0].set_ylabel('Disponibilidad (%)')
        axes[0].set_title('Disponibilidad Individual por Altura')
        axes[0].grid(True, alpha=0.3)
        
        # Añadir etiquetas
        for altura, pct in disponibilidad_alturas.items():
            axes[0].text(altura, pct, f'{pct:.1f}%', 
                        ha='center', va='bottom', fontweight='bold')
    else:
        axes[0].text(0.5, 0.5, 'Datos no disponibles', 
                    ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_title('Disponibilidad Individual - Sin datos')
    
    # Gráfico 2: Línea temporal de cobertura común
    if not df.empty:
        # Crear serie temporal mensual
        df_mensual = df.resample('M').size()
        
        # Calcular porcentaje
        df_mensual_pct = pd.Series(disponibilidad_pct)
        
        if not df_mensual_pct.empty:
            axes[1].plot(df_mensual_pct.index.to_timestamp(), df_mensual_pct.values, 
                        marker='o', linewidth=2)
            axes[1].set_xlabel('Fecha')
            axes[1].set_ylabel('Cobertura Simultánea (%)')
            axes[1].set_title(f'Cobertura Temporal Común ({len(ws_cols_disponibles)} alturas)')
            axes[1].grid(True, alpha=0.3)
            axes[1].tick_params(axis='x', rotation=45)
            
            # Línea de promedio
            axes[1].axhline(y=df_mensual_pct.mean(), color='r', linestyle='--', 
                           label=f'Promedio: {df_mensual_pct.mean():.1f}%')
            axes[1].legend()
        else:
            axes[1].text(0.5, 0.5, 'Datos mensuales no disponibles', 
                        ha='center', va='center', transform=axes[1].transAxes)
    else:
        axes[1].text(0.5, 0.5, 'Datos filtrados vacíos', 
                    ha='center', va='center', transform=axes[1].transAxes)
    
    plt.tight_layout()
    plt.savefig(Config.OUTPUT_DIR / '2.1_disponibilidad_vertical.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n Gráficos guardados en: {Config.OUTPUT_DIR / '2.1_disponibilidad_vertical.png'}")
    
    return df

# ============================================================================
# 2.2 PERFIL VERTICAL MEDIO - AJUSTADO
# ============================================================================

def calcular_perfil_vertical(df, ws_cols_disponibles):
    """
    Calcular y graficar el perfil vertical promedio del viento
    AJUSTADO para alturas disponibles
    """
    print("\n" + "="*60)
    print("2.2 PERFIL VERTICAL MEDIO DEL VIENTO")
    print("="*60)
    
    # Obtener alturas disponibles
    alturas_disponibles = []
    ws_cols_por_altura = {}
    
    for altura, ws_col in Config.WS_COLS.items():
        if ws_col in ws_cols_disponibles:
            alturas_disponibles.append(altura)
            ws_cols_por_altura[altura] = ws_col
    
    if len(alturas_disponibles) < 2:
        print("  No hay suficientes alturas para calcular perfil vertical")
        return None, None
    
    # Calcular promedios mensuales por altura
    perfiles_mensuales = {}
    df['año_mes'] = df.index.to_period('M')
    
    for mes in df['año_mes'].unique():
        df_mes = df[df['año_mes'] == mes]
        perfil = {}
        for altura in alturas_disponibles:
            ws_col = ws_cols_por_altura[altura]
            perfil[altura] = df_mes[ws_col].mean()
        perfiles_mensuales[mes] = perfil
    
    # Perfil anual promedio
    perfil_anual = {}
    for altura in alturas_disponibles:
        ws_col = ws_cols_por_altura[altura]
        perfil_anual[altura] = df[ws_col].mean()
    
    # Estadísticas básicas
    print(f"\n Perfil vertical anual promedio:")
    for altura in sorted(alturas_disponibles):
        ws_col = ws_cols_por_altura[altura]
        media = df[ws_col].mean()
        std = df[ws_col].std()
        n = df[ws_col].count()
        print(f"   {altura:3d}m: {media:5.2f} ± {std:4.2f} m/s (n={n:,})")
    
    # Calcular shear aproximado
    if len(alturas_disponibles) >= 2:
        altura_min = min(alturas_disponibles)
        altura_max = max(alturas_disponibles)
        
        ws_min = perfil_anual[altura_min]
        ws_max = perfil_anual[altura_max]
        
        # Shear aproximado (no es α, solo diferencia relativa)
        shear_rel = (ws_max - ws_min) / ws_min * 100 if ws_min > 0 else 0
        print(f"\n Shear {altura_min}m → {altura_max}m: {shear_rel:.1f}%")
        print(f"   {ws_min:.2f} m/s → {ws_max:.2f} m/s")
    
    # Gráfico: Perfil vertical
    fig, ax = plt.subplots(figsize=Config.FIG_SIZE)
    
    # Perfil anual (línea gruesa)
    alturas_ordenadas = sorted(perfil_anual.keys())
    ws_anual = [perfil_anual[h] for h in alturas_ordenadas]
    
    ax.plot(ws_anual, alturas_ordenadas, 'k-', linewidth=3, 
            label='Promedio Anual', marker='o', markersize=8)
    
    # Perfiles mensuales (solo si hay datos)
    if perfiles_mensuales:
        meses = list(perfiles_mensuales.keys())
        # Usar colores diferentes para primeros meses
        colores = plt.cm.viridis(np.linspace(0, 1, min(len(meses), 12)))
        
        for i, (mes, perfil) in enumerate(list(perfiles_mensuales.items())[:12]):
            ws_mensual = [perfil.get(h, np.nan) for h in alturas_ordenadas]
            # Solo graficar si hay al menos 2 puntos válidos
            if pd.notna(ws_mensual).sum() >= 2:
                ax.plot(ws_mensual, alturas_ordenadas, alpha=0.3, 
                       linewidth=0.8, color=colores[i])
    
    ax.set_xlabel('Velocidad del Viento (m/s)', fontsize=12)
    ax.set_ylabel('Altura (m)', fontsize=12)
    ax.set_title(f'Perfil Vertical del Viento ({len(alturas_disponibles)} alturas)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Añadir anotaciones
    for altura, ws in zip(alturas_ordenadas, ws_anual):
        ax.annotate(f'{ws:.2f} m/s', (ws, altura), 
                   xytext=(10, 0), textcoords='offset points',
                   fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(Config.OUTPUT_DIR / '2.2_perfil_vertical.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n Perfil vertical guardado en: {Config.OUTPUT_DIR / '2.2_perfil_vertical.png'}")
    
    return perfiles_mensuales, perfil_anual, alturas_disponibles

# ============================================================================
# 2.3 EXPONENTE DE CORTE (α) - AJUSTADO
# ============================================================================

def calcular_exponente_corte(df, alturas_disponibles, ws_cols_por_altura):
    """
    Calcular exponente de corte (α) usando ley de potencia
    AJUSTADO para alturas disponibles
    """
    print("\n" + "="*60)
    print("2.3 EXPONENTE DE CORTE (α)")
    print("="*60)
    
    if len(alturas_disponibles) < 2:
        print("  Se necesitan al menos 2 alturas para calcular α")
        return df, None
    
    # Usar la altura más baja como referencia
    z_ref = min(alturas_disponibles)
    ws_ref_col = ws_cols_por_altura[z_ref]
    
    # Función para calcular α para un instante dado
    def calcular_alpha_instante(row):
        """Calcular α para un instante dado usando alturas disponibles"""
        ws_ref = row[ws_ref_col]
        if pd.isna(ws_ref) or ws_ref <= 0.1:  # Evitar división por 0
            return np.nan
        
        # Preparar datos para regresión log-log
        z_values = []
        ws_values = []
        
        for altura in alturas_disponibles:
            if altura != z_ref:
                ws_col = ws_cols_por_altura[altura]
                ws = row[ws_col]
                
                if pd.notna(ws) and ws > 0:
                    z_values.append(np.log(altura / z_ref))
                    ws_values.append(np.log(ws / ws_ref))
        
        # Necesitamos al menos 2 puntos para regresión
        if len(z_values) >= 2:
            try:
                slope, intercept, r_value, p_value, std_err = stats.linregress(z_values, ws_values)
                return slope  # α es la pendiente
            except:
                return np.nan
        return np.nan
    
    # Calcular α para cada registro
    print("   Calculando α para cada registro...")
    df['alpha_instante'] = df.apply(calcular_alpha_instante, axis=1)
    
    # Filtrar valores extremos (físicamente razonables)
    df['alpha_instante'] = df['alpha_instante'].clip(-0.5, 0.5)
    
    # Calcular α mensual
    if 'año_mes' not in df.columns:
        df['año_mes'] = df.index.to_period('M')
    
    alpha_mensual = df.groupby('año_mes')['alpha_instante'].mean()
    
    # Estadísticas
    alpha_validos = df['alpha_instante'].dropna()
    
    if len(alpha_validos) > 0:
        print(f"\n Exponente de corte (α):")
        print(f"   Promedio anual: {alpha_validos.mean():.3f}")
        print(f"   Desviación estándar: {alpha_validos.std():.3f}")
        print(f"   Rango: [{alpha_validos.min():.3f}, {alpha_validos.max():.3f}]")
        print(f"   Registros válidos: {len(alpha_validos):,} de {len(df):,}")
        
        # Interpretación según terreno
        alpha_promedio = alpha_validos.mean()
        if alpha_promedio < 0.12:
            terreno = "Mar / superficie muy lisa"
        elif alpha_promedio < 0.16:
            terreno = "Campo abierto / terreno plano"
        elif alpha_promedio < 0.20:
            terreno = "Terreno con obstáculos bajos"
        else:
            terreno = "Terreno complejo / urbano"
        
        print(f"\n🌄 Interpretación según terreno:")
        print(f"   α = {alpha_promedio:.3f} → {terreno}")
    else:
        print("⚠️  No se pudieron calcular valores de α válidos")
        alpha_mensual = None
    
    # Gráficos (solo si hay datos)
    if alpha_mensual is not None and len(alpha_mensual) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Gráfico de barras mensual
        axes[0].bar(range(len(alpha_mensual)), alpha_mensual.values)
        axes[0].axhline(y=alpha_validos.mean(), color='r', linestyle='--', 
                       label=f'Promedio: {alpha_validos.mean():.3f}')
        axes[0].set_xlabel('Mes')
        axes[0].set_ylabel('Exponente de corte (α)')
        axes[0].set_title('Exponente de Corte Mensual')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Añadir etiquetas de mes
        if len(alpha_mensual) <= 12:
            meses_labels = [str(m)[5:7] for m in alpha_mensual.index]
            axes[0].set_xticks(range(len(alpha_mensual)))
            axes[0].set_xticklabels(meses_labels, rotation=45)
        
        # Gráfico 2: Distribución de α
        axes[1].boxplot(alpha_validos.values)
        axes[1].set_ylabel('Exponente de corte (α)')
        axes[1].set_title('Distribución de α (todos los datos)')
        axes[1].grid(True, alpha=0.3)
        
        # Líneas de referencia para tipos de terreno
        axes[1].axhline(y=0.10, color='green', linestyle=':', alpha=0.5, label='Mar (α=0.10)')
        axes[1].axhline(y=0.14, color='blue', linestyle=':', alpha=0.5, label='Campo abierto (α=0.14)')
        axes[1].axhline(y=0.20, color='red', linestyle=':', alpha=0.5, label='Complejo (α=0.20)')
        axes[1].legend(fontsize=9)
        
        plt.tight_layout()
        plt.savefig(Config.OUTPUT_DIR / '2.3_exponente_corte.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n Gráficos de α guardados en: {Config.OUTPUT_DIR / '2.3_exponente_corte.png'}")
    else:
        print("  No hay suficientes datos para gráficos de α")
    
    return df, alpha_mensual

# ============================================================================
# 2.4 EXTRAPOLACIÓN A ALTURA DE BUJE - AJUSTADO
# ============================================================================

def extrapolar_a_altura_buje(df, alpha_mensual, alturas_disponibles, ws_cols_por_altura):
    """
    Extrapolar velocidad del viento a alturas de buje
    AJUSTADO para usar altura disponible más alta como referencia
    """
    print("\n" + "="*60)
    print("2.4 EXTRAPOLACIÓN A ALTURA DE BUJE")
    print("="*60)
    
    if alpha_mensual is None or len(alpha_mensual) == 0:
        print("⚠️  No hay datos de α para extrapolación")
        return df
    
    # Usar la altura disponible más alta como referencia
    z_ref = max(alturas_disponibles)
    ws_ref_col = ws_cols_por_altura[z_ref]
    
    if ws_ref_col not in df.columns:
        print(f"⚠️  Columna de referencia {ws_ref_col} no encontrada")
        return df
    
    # Preparar DataFrame para extrapolaciones
    df_ext = df.copy()
    
    # Para cada mes, extrapolar usando su α
    print("   Extrapolando a alturas de buje...")
    
    for mes in alpha_mensual.index:
        mask_mes = df_ext['año_mes'] == mes
        alpha_mes = alpha_mensual[mes]
        
        if pd.isna(alpha_mes):
            continue
        
        for z_target in Config.ALTURAS_EXTRAPOLACION:
            if z_target > z_ref:  # Solo extrapolar hacia arriba
                col_name = f'WS_{z_target}m_ext'
                df_ext.loc[mask_mes, col_name] = (
                    df_ext.loc[mask_mes, ws_ref_col] * 
                    (z_target / z_ref) ** alpha_mes
                )
    
    # Calcular estadísticas de extrapolación
    print(f"\n📐 Velocidad extrapolada a altura de buje:")
    print(f"   Altura de referencia: {z_ref}m")
    
    ws_ref_media = df[ws_ref_col].mean()
    print(f"\n   {z_ref}m (medido): {ws_ref_media:.2f} m/s")
    
    for z_target in Config.ALTURAS_EXTRAPOLACION:
        if z_target > z_ref:
            col_name = f'WS_{z_target}m_ext'
            if col_name in df_ext.columns:
                media = df_ext[col_name].mean()
                std = df_ext[col_name].std()
                p50 = df_ext[col_name].median()
                
                aumento = ((media - ws_ref_media) / ws_ref_media * 100) if ws_ref_media > 0 else 0
                
                print(f"\n   {z_target}m (extrapolado):")
                print(f"      Media: {media:.2f} m/s (+{aumento:.1f}%)")
                print(f"      P50: {p50:.2f} m/s")
                print(f"      Std: {std:.2f} m/s")
    
    # Gráfico: Perfil vertical extendido
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Gráfico 1: Perfil completo
    alturas_completas = sorted(alturas_disponibles)
    ws_promedio = []
    
    for altura in alturas_completas:
        ws_col = ws_cols_por_altura[altura]
        ws_promedio.append(df[ws_col].mean())
    
    # Añadir alturas extrapoladas
    for z_target in Config.ALTURAS_EXTRAPOLACION:
        if z_target > z_ref:
            col_name = f'WS_{z_target}m_ext'
            if col_name in df_ext.columns:
                alturas_completas.append(z_target)
                ws_promedio.append(df_ext[col_name].mean())
    
    axes[0].plot(ws_promedio, alturas_completas, 'b-', linewidth=2, marker='o')
    axes[0].fill_betweenx(alturas_completas, 
                         np.array(ws_promedio) - 1, 
                         np.array(ws_promedio) + 1, 
                         alpha=0.2, color='blue')
    
    # Marcar diferencia entre medido y extrapolado
    axes[0].axhline(y=z_ref, color='gray', linestyle='--', alpha=0.5, 
                   label=f'Medición más alta ({z_ref}m)')
    
    axes[0].set_xlabel('Velocidad del Viento (m/s)')
    axes[0].set_ylabel('Altura (m)')
    axes[0].set_title(f'Perfil Vertical Extendido ({min(alturas_completas)}-{max(alturas_completas)}m)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Gráfico 2: Comparación boxplot (solo si hay extrapolaciones)
    datos_comparacion = {}
    
    # Añadir alturas medidas
    for altura in sorted(alturas_disponibles)[-3:]:  # Últimas 3 alturas
        ws_col = ws_cols_por_altura[altura]
        datos_comparacion[f'{altura}m (med.)'] = df[ws_col].values
    
    # Añadir extrapolaciones
    for z_target in Config.ALTURAS_EXTRAPOLACION:
        if z_target > z_ref:
            col_name = f'WS_{z_target}m_ext'
            if col_name in df_ext.columns:
                datos_comparacion[f'{z_target}m (ext.)'] = df_ext[col_name].values
    
    if len(datos_comparacion) >= 2:
        axes[1].boxplot(datos_comparacion.values(), labels=datos_comparacion.keys())
        axes[1].set_ylabel('Velocidad del Viento (m/s)')
        axes[1].set_title('Distribución: Medido vs Extrapolado')
        axes[1].grid(True, alpha=0.3)
        axes[1].tick_params(axis='x', rotation=45)
    else:
        axes[1].text(0.5, 0.5, 'No hay suficientes datos\npara comparación', 
                    ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('Comparación - Datos insuficientes')
    
    plt.tight_layout()
    plt.savefig(Config.OUTPUT_DIR / '2.4_extrapolacion_buje.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n Gráficos de extrapolación guardados en: {Config.OUTPUT_DIR / '2.4_extrapolacion_buje.png'}")
    
    return df_ext

# ============================================================================
# 2.5 ESTABILIDAD VERTICAL - SIMPLIFICADO
# ============================================================================

def analizar_shear_por_regimen(df, alturas_disponibles, ws_cols_por_altura):
    """
    Analizar cómo cambia el perfil vertical según el régimen de viento
    SIMPLIFICADO para dataset real
    """
    print("\n" + "="*60)
    print("2.5 ESTABILIDAD VERTICAL POR RÉGIMEN")
    print("="*60)
    
    if len(alturas_disponibles) < 2:
        print("  Se necesitan al menos 2 alturas para análisis por régimen")
        return df, {}, {}
    
    # Usar altura más alta disponible como referencia para clasificación
    altura_ref = max(alturas_disponibles)
    ws_ref_col = ws_cols_por_altura[altura_ref]
    
    # Clasificar por régimen de viento
    ws_ref = df[ws_ref_col].copy()
    
    # Crear bins dinámicos basados en percentiles si hay suficientes datos
    if len(ws_ref) > 100:
        q33 = ws_ref.quantile(0.33)
        q66 = ws_ref.quantile(0.66)
        
        bins = [0, q33, q66, ws_ref.max() + 0.1]
        labels = [f'bajo (<{q33:.1f} m/s)', 
                 f'medio ({q33:.1f}-{q66:.1f} m/s)', 
                 f'alto (>={q66:.1f} m/s)']
    else:
        # Bins fijos si pocos datos
        bins = [0, 6, 10, ws_ref.max() + 0.1]
        labels = ['bajo (<6 m/s)', 'medio (6-10 m/s)', 'alto (>=10 m/s)']
    
    df['regimen'] = pd.cut(ws_ref, bins=bins, labels=labels, include_lowest=True)
    
    # Calcular estadísticas por régimen
    print(f"\n📊 Distribución por régimen de viento ({altura_ref}m):")
    
    alpha_por_regimen = {}
    perfiles_por_regimen = {}
    
    for regimen in df['regimen'].cat.categories:
        df_reg = df[df['regimen'] == regimen]
        n = len(df_reg)
        
        if n > 10:  # Mínimo para estadística
            print(f"   {regimen}: {n:,} registros ({n/len(df)*100:.1f}%)")
            
            # Calcular perfil promedio para este régimen
            perfil = {}
            for altura in alturas_disponibles:
                ws_col = ws_cols_por_altura[altura]
                perfil[altura] = df_reg[ws_col].mean()
            perfiles_por_regimen[regimen] = perfil
            
            # Calcular α promedio para este régimen
            if 'alpha_instante' in df_reg.columns:
                alpha_reg = df_reg['alpha_instante'].mean()
                alpha_por_regimen[regimen] = alpha_reg
    
    # Gráfico (solo si hay datos)
    if perfiles_por_regimen:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Gráfico 1: α por régimen (si disponible)
        if alpha_por_regimen:
            regimenes = list(alpha_por_regimen.keys())
            alphas = list(alpha_por_regimen.values())
            
            bars = axes[0].bar(regimenes, alphas)
            axes[0].set_xlabel('Régimen de Viento')
            axes[0].set_ylabel('Exponente de corte (α)')
            axes[0].set_title(f'Shear por Régimen (ref: {altura_ref}m)')
            axes[0].grid(True, alpha=0.3)
            axes[0].tick_params(axis='x', rotation=45)
            
            # Añadir valores en las barras
            for bar, alpha in zip(bars, alphas):
                height = bar.get_height()
                axes[0].text(bar.get_x() + bar.get_width()/2., height,
                            f'{alpha:.3f}', ha='center', va='bottom', fontweight='bold')
        else:
            axes[0].text(0.5, 0.5, 'No hay datos de α\npor régimen', 
                        ha='center', va='center', transform=axes[0].transAxes)
            axes[0].set_title('Shear por Régimen - Sin datos')
        
        # Gráfico 2: Perfiles por régimen
        for regimen, perfil in perfiles_por_regimen.items():
            alturas = sorted(perfil.keys())
            ws_values = [perfil[h] for h in alturas]
            axes[1].plot(ws_values, alturas, 'o-', label=regimen, linewidth=2, markersize=8)
        
        axes[1].set_xlabel('Velocidad del Viento (m/s)')
        axes[1].set_ylabel('Altura (m)')
        axes[1].set_title('Perfil Vertical por Régimen de Viento')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(Config.OUTPUT_DIR / '2.5_shear_por_regimen.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n Gráficos de shear por régimen guardados en: {Config.OUTPUT_DIR / '2.5_shear_por_regimen.png'}")
    else:
        print("  No hay suficientes datos para análisis por régimen")
    
    return df, alpha_por_regimen, perfiles_por_regimen

# ============================================================================
# 2.6 IMPLICACIONES - AJUSTADO
# ============================================================================

def generar_reporte_aerogenerador(df, df_ext, alturas_disponibles, ws_cols_por_altura, 
                                 alpha_promedio, alpha_por_regimen):
    """
    Generar reporte con implicaciones para selección de aerogenerador
    AJUSTADO para datos reales
    """
    print("\n" + "="*60)
    print("2.6 IMPLICACIONES PARA SELECCIÓN DE AEROGENERADOR")
    print("="*60)
    
    # Altura de referencia (la más alta medida)
    z_ref = max(alturas_disponibles)
    ws_ref_col = ws_cols_por_altura[z_ref]
    
    # Calcular estadísticas clave
    ws_ref = df[ws_ref_col].mean() if ws_ref_col in df.columns else np.nan
    
    # Obtener velocidades extrapoladas
    ws_extrapoladas = {}
    for z_target in Config.ALTURAS_EXTRAPOLACION:
        col_name = f'WS_{z_target}m_ext'
        if col_name in df_ext.columns:
            ws_extrapoladas[z_target] = df_ext[col_name].mean()
    
    # Generar reporte
    reporte = f"""
    📋 REPORTE TÉCNICO - IMPLICACIONES PARA AEROGENERADOR
    ================================================================
    
    BASADO EN ANÁLISIS DE PERFIL VERTICAL
    Periodo de datos: {df.index.min().date()} a {df.index.max().date()}
    Alturas disponibles: {sorted(alturas_disponibles)} m
    Altura de referencia: {z_ref} m
    
    1. VELOCIDAD DEL VIENTO EN ALTURA DE BUJE:
    """
    
    if not np.isnan(ws_ref):
        reporte += f"    • {z_ref}m (medido): {ws_ref:.2f} m/s\n"
    
    for z_target, ws in ws_extrapoladas.items():
        if z_target > z_ref:
            aumento = ((ws - ws_ref) / ws_ref * 100) if ws_ref > 0 else 0
            reporte += f"    • {z_target}m (extrapolado): {ws:.2f} m/s (+{aumento:.1f}%)\n"
    
    reporte += f"""
    2. CARACTERÍSTICAS DEL SHEAR:
    """
    
    if not np.isnan(alpha_promedio):
        reporte += f"    • Exponente de corte (α) promedio: {alpha_promedio:.3f}\n"
        
        # Interpretación
        if alpha_promedio < 0.12:
            terreno = "Mar / superficie muy lisa"
        elif alpha_promedio < 0.16:
            terreno = "Campo abierto / terreno plano"
        elif alpha_promedio < 0.20:
            terreno = "Terreno con obstáculos bajos"
        else:
            terreno = "Terreno complejo / urbano"
        
        reporte += f"    • Tipo de terreno inferido: {terreno}\n"
        
        if 'alpha_instante' in df.columns:
            alpha_std = df['alpha_instante'].std()
            reporte += f"    • Variabilidad (std): {alpha_std:.3f}\n"
    
    reporte += f"""
    3. RECOMENDACIONES DE ALTURA DE BUJE:
    """
    
    if ws_extrapoladas:
        # Encontrar la mejor ganancia
        mejor_ganancia = 0
        mejor_altura = z_ref
        
        for z_target, ws in ws_extrapoladas.items():
            if z_target > z_ref and ws_ref > 0:
                ganancia = ((ws - ws_ref) / ws_ref * 100)
                if ganancia > mejor_ganancia:
                    mejor_ganancia = ganancia
                    mejor_altura = z_target
        
        if mejor_ganancia > 5:
            recomendacion = f"{mejor_altura}m - Ganancia del {mejor_ganancia:.1f}% justifica mayor torre"
        elif mejor_ganancia > 2:
            recomendacion = f"80-100m - Ganancia moderada ({mejor_ganancia:.1f}%), evaluar costo-beneficio"
        else:
            recomendacion = f"{z_ref}m - Ganancia limitada, mantener altura actual"
        
        reporte += f"    • {recomendacion}\n"
    else:
        reporte += f"    • Mantener {z_ref}m (sin datos para extrapolación)\n"
    
    reporte += f"""
    4. CONSIDERACIONES DE DISEÑO:
    """
    
    if alpha_por_regimen:
        reporte += "    • Shear varía según régimen de viento:\n"
        for regimen, alpha in alpha_por_regimen.items():
            reporte += f"      - {regimen}: α = {alpha:.3f}\n"
    
    reporte += f"""
    5. LIMITACIONES DEL ANÁLISIS:
    • Periodo de datos limitado: {len(df):,} registros
    • Alturas disponibles: {len(alturas_disponibles)} de 4 esperadas
    • No incluye efectos de estacionalidad completa
    """
    
    print(reporte)
    
    # Guardar reporte
    with open(Config.OUTPUT_DIR / '2.6_reporte_aerogenerador.txt', 'w', encoding='utf-8') as f:
        f.write(reporte)
    
    print(f"\n Reporte técnico guardado en: {Config.OUTPUT_DIR / '2.6_reporte_aerogenerador.txt'}")

# ============================================================================
# FUNCIÓN PRINCIPAL - AJUSTADA
# ============================================================================

def main():
    """Función principal del Capítulo 2 - AJUSTADA"""
    print("" * 30)
    print("CAPÍTULO 2: PERFIL VERTICAL DEL VIENTO")
    print("" * 30)
    print("AJUSTADO PARA DATASET REAL nrg_thies_10min.parquet")
    print("=" * 60)
    
    # Configurar entorno
    Config.setup_output_dir()
    
    try:
        # 1. Cargar datos originales para referencia
        print("\n Cargando dataset original para referencia...")
        df_original = pd.read_parquet(Config.DATA_PATH)
        df_original['timestamp'] = pd.to_datetime(df_original['timestamp'])
        df_original.set_index('timestamp', inplace=True)
        
        # 2. Cargar y filtrar datos
        df, ws_cols_disponibles = cargar_y_filtrar_datos()
        
        if df.empty:
            print("\n No hay datos válidos después del filtrado")
            return 1
        
        # Crear mapeo de alturas a columnas disponibles
        ws_cols_por_altura = {}
        alturas_disponibles = []
        
        for altura, ws_col in Config.WS_COLS.items():
            if ws_col in ws_cols_disponibles:
                ws_cols_por_altura[altura] = ws_col
                alturas_disponibles.append(altura)
        
        print(f"\n Alturas disponibles para análisis: {sorted(alturas_disponibles)} m")
        print(f"   Columnas WS: {ws_cols_por_altura}")
        
        # 2.1 Disponibilidad vertical
        df = analizar_disponibilidad_vertical(df, df_original, ws_cols_disponibles)
        
        # 2.2 Perfil vertical medio
        perfiles_mensuales, perfil_anual, alturas_disponibles = calcular_perfil_vertical(df, ws_cols_disponibles)
        
        if perfil_anual is None:
            print("\n  No se pudo calcular perfil vertical")
            return 1
        
        # 2.3 Exponente de corte (α)
        df, alpha_mensual = calcular_exponente_corte(df, alturas_disponibles, ws_cols_por_altura)
        
        # Calcular α promedio
        alpha_promedio = df['alpha_instante'].mean() if 'alpha_instante' in df.columns else np.nan
        
        # 2.4 Extrapolación a altura de buje
        if alpha_mensual is not None:
            df_ext = extrapolar_a_altura_buje(df, alpha_mensual, alturas_disponibles, ws_cols_por_altura)
        else:
            df_ext = df.copy()
            print("\n  Omitiendo extrapolación por falta de datos de α")
        
        # 2.5 Shear por régimen
        df, alpha_por_regimen, perfiles_por_regimen = analizar_shear_por_regimen(df, alturas_disponibles, ws_cols_por_altura)
        
        # 2.6 Implicaciones para aerogenerador
        generar_reporte_aerogenerador(df, df_ext, alturas_disponibles, ws_cols_por_altura, 
                                     alpha_promedio, alpha_por_regimen)
        
        print("\n" + "="*60)
        print(" CAPÍTULO 2 COMPLETADO")
        print("="*60)
        print(f" Resultados guardados en: {Config.OUTPUT_DIR}")
        print("\n RESUMEN EJECUTIVO:")
        print(f"   • Periodo analizado: {len(df):,} registros válidos")
        print(f"   • Alturas disponibles: {len(alturas_disponibles)} de 4")
        print(f"   • Exponente de corte (α): {alpha_promedio:.3f}")
        print(f"   • Gráficos generados: 5")
        print(f"   • Reporte técnico: 1")
        
    except Exception as e:
        print(f"\n Error en el Capítulo 2: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

# ============================================================================
# EJECUCIÓN
# ============================================================================

if __name__ == "__main__":
    exit_code = main()
    if exit_code == 0:
        print("\n ¡Listo para el Capítulo 3 (Weibull energético)!")
    else:
        print("\n  El Capítulo 2 tuvo problemas. Revisa los mensajes de error.")