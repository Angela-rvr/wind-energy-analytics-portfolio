import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# FUNCIONES DE AYUDA (MOVIMIENTO DE CÓDIGO)
# ============================================================================
# [CORRECCIÓN] Mover la definición de la función antes de su primer uso (Línea 337)
def circular_mean(degrees):
    """Calcula promedio circular de ángulos"""
    radians = np.deg2rad(degrees)
    sin_mean = np.mean(np.sin(radians))
    cos_mean = np.mean(np.cos(radians))
    mean_rad = np.arctan2(sin_mean, cos_mean)
    mean_deg = np.rad2deg(mean_rad) % 360
    return mean_deg

# ============================================================================
# CONFIGURACIÓN
# ============================================================================
print("🔬 AUDITORÍA PROFUNDA: wind_master_10min.parquet")
print("="*80)

# Rutas
BASE_DIR = Path(r"E:\17-avatar-mlv1")
GOLD_FILE = BASE_DIR / "data" / "gold" / "wind_master_10min.parquet"
AUDIT_DIR = BASE_DIR / "logs" / "audit_reports"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

# Cargar datos
print(" Cargando dataset...")
df = pd.read_parquet(GOLD_FILE)
df['timestamp'] = pd.to_datetime(df['timestamp'])

# ============================================================================
# 1.  ESTRUCTURA
# ============================================================================
print("\n" + "="*80)
print("1.   ESTRUCTURA DEL DATASET")
print("="*80)

# 1.1 Columnas finales
print("\n COLUMNAS FINALES:")
print(f"Total: {len(df.columns)} columnas")
print("-" * 50)

# Clasificar columnas
categories = {
    'NRG Core (WS)': [c for c in df.columns if 'WS_' in c and 'NRG' in c and 'QC_' not in c],
    'NRG Core (WD)': [c for c in df.columns if 'WD_' in c and 'NRG' in c and 'QC_' not in c],
    'THIES': [c for c in df.columns if 'THIES' in c and 'QC_' not in c],
    'DAVIS Support': [c for c in df.columns if 'DAVIS' in c and 'QC_' not in c and 'gap_' not in c],
    'Meteo': [c for c in df.columns if ('TEMP_' in c or 'PRES_' in c) and 'QC_' not in c],
    'QC Flags': [c for c in df.columns if c.startswith('QC_')],
    'Gap Flags': [c for c in df.columns if 'gap_flag' in c]
}

for category, cols in categories.items():
    if cols:
        print(f"\n{category} ({len(cols)}):")
        for col in cols:
            completitud = df[col].notna().mean() * 100
            print(f"  • {col:30s} {completitud:5.1f}%")
            if 'WS_' in col or 'WD_' in col:
                # Extraer altura
                height = ''.join([c for c in col if c.isdigit() or c == '.'])
                print(f"      Altura: {height}m" if height else "")

# 1.2 Unidades
print("\n UNIDADES CONFIRMADAS:")
unidades = {
    'WS_*_Avg': 'm/s (promedio 10-min)',
    'WS_*_Std': 'm/s (desviación estándar)',
    'WS_*_Max': 'm/s (máximo 10-min)',
    'WS_*_Min': 'm/s (mínimo 10-min)',
    'WD_*_Avg': 'grados (0-360, Norte=0)',
    'WD_*_Std': 'grados (desviación estándar circular)',
    'TEMP_*_Avg': '°C',
    'PRES_*_Avg': 'hPa',
    'RAIN_*_Sum': 'mm (acumulado 10-min)',
    'QC_*': '0=malo, 1=bueno',
    'gap_flag_*': '0=sin gap, 1=con gap'
}

for pattern, unidad in unidades.items():
    matching = [c for c in df.columns if pattern.replace('*', '') in c]
    if matching:
        print(f"  • {pattern:<15s} → {unidad:30s} ({len(matching)} columnas)")

# 1.3 Alturas disponibles
print("\n📐 ALTURAS DE MEDICIÓN:")
alturas = {}
for col in df.columns:
    if 'WS_' in col or 'WD_' in col:
        # Extraer número de la columna
        import re
        match = re.search(r'(\d+)m', col)
        if match:
            altura = int(match.group(1))
            sensor = 'NRG' if 'NRG' in col else 'THIES' if 'THIES' in col else 'DAVIS'
            tipo = 'WS' if 'WS_' in col else 'WD'
            key = (altura, sensor, tipo)
            alturas[key] = alturas.get(key, []) + [col]

# Mostrar por altura
alturas_ordenadas = sorted(alturas.keys(), key=lambda x: (x[0], x[1]))
current_height = None
for (altura, sensor, tipo) in alturas_ordenadas:
    if altura != current_height:
        print(f"\n  {altura:3d}m:")
        current_height = altura
    cols = alturas[(altura, sensor, tipo)]
    print(f"      {sensor:6s} {tipo:2s}: {len(cols)} columnas")

# 1.4 Sensores dominantes
print("\n📡 SENSORES DOMINANTES:")
sensor_counts = {}
for col in df.columns:
    if 'NRG' in col and 'QC_' not in col:
        sensor_counts['NRG'] = sensor_counts.get('NRG', 0) + 1
    elif 'THIES' in col and 'QC_' not in col:
        sensor_counts['THIES'] = sensor_counts.get('THIES', 0) + 1
    elif 'DAVIS' in col and 'QC_' not in col and 'gap_' not in col:
        sensor_counts['DAVIS'] = sensor_counts.get('DAVIS', 0) + 1

total_cols = sum(sensor_counts.values())
for sensor, count in sensor_counts.items():
    porcentaje = count / total_cols * 100
    print(f"  • {sensor:6s}: {count:2d} columnas ({porcentaje:5.1f}%)")

# Análisis de cobertura por sensor
print("\n JERARQUÍA DE SENSORES:")
print("  PRIMARIO (CORE): NRG/THIES - Variables principales de viento")
print("  SECUNDARIO: DAVIS - Variables de soporte y validación")
print("  REGLA: Nunca rellenar NRG faltante con DAVIS")

# ============================================================================
# 2.  COMPLETITUD REAL
# ============================================================================
print("\n" + "="*80)
print("2.  COMPLETITUD REAL")
print("="*80)

# 2.1 Cobertura temporal por fuente
print("\n📅 COBERTURA TEMPORAL POR FUENTE:")

# Extraer años de datos por sensor
df['year'] = df['timestamp'].dt.year
df['month'] = df['timestamp'].dt.month

# Función para analizar cobertura de una columna
def analizar_cobertura(col, nombre):
    if col in df.columns:
        mask = df[col].notna()
        if mask.any():
            min_date = df.loc[mask, 'timestamp'].min()
            max_date = df.loc[mask, 'timestamp'].max()
            days = (max_date - min_date).days
            completitud = mask.mean() * 100
            return {
                'Sensor': nombre,
                'Inicio': min_date.date(),
                'Fin': max_date.date(),
                'Días': days,
                'Completitud': completitud
            }
    return None

# Analizar columnas clave
columnas_clave = [
    ('WS_80m_NRG_Avg', 'NRG 80m'),
    ('WD_77m_NRG_Avg', 'NRG 77m'),
    ('TEMP_15m_Avg', 'NRG Temp'),
    ('WS_10m_DAVIS_Avg', 'DAVIS 10m'),
    ('RAIN_10m_DAVIS_Sum', 'DAVIS Rain')
]

coberturas = []
for col, nombre in columnas_clave:
    cobertura = analizar_cobertura(col, nombre)
    if cobertura:
        coberturas.append(cobertura)

for c in coberturas:
    print(f"  • {c['Sensor']:15s}: {c['Inicio']} a {c['Fin']} ({c['Días']} días, {c['Completitud']:.1f}%)")

# 2.2 Meses con mayor/menor data
print("\n MESES CON MAYOR/MENOR DATA (NRG Core):")

if 'WS_80m_NRG_Avg' in df.columns:
    # Completitud mensual
    df['year_month'] = df['timestamp'].dt.to_period('M')
    monthly_completeness = df.groupby('year_month')['WS_80m_NRG_Avg'].apply(
        lambda x: x.notna().mean() * 100
    )
    
    # Top 5 mejores meses
    print("\n   TOP 5 MEJORES MESES:")
    for month, pct in monthly_completeness.nlargest(5).items():
        print(f"      {month}: {pct:.1f}%")
    
    # Top 5 peores meses
    print("\n    TOP 5 PEORES MESES:")
    for month, pct in monthly_completeness.nsmallest(5).items():
        print(f"      {month}: {pct:.1f}%")
    
    # Estacionalidad
    print("\n   ESTACIONALIDAD (promedio por mes del año):")
    df['month_only'] = df['timestamp'].dt.month
    seasonal = df.groupby('month_only')['WS_80m_NRG_Avg'].apply(
        lambda x: x.notna().mean() * 100
    ).sort_index()
    
    meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
             'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
    for i, (mes_num, pct) in enumerate(seasonal.items(), 1):
        print(f"      {meses[mes_num-1]}: {pct:.1f}%")

# 2.3 Continuidad NRG (clave)
print("\n CONTINUIDAD NRG (ANÁLISIS DE GAPS):")

if 'WS_80m_NRG_Avg' in df.columns:
    # Identificar períodos continuos de datos NRG
    df_nrg = df[['timestamp', 'WS_80m_NRG_Avg']].copy()
    df_nrg = df_nrg.sort_values('timestamp')
    
    # Crear flag de datos presentes
    df_nrg['has_data'] = df_nrg['WS_80m_NRG_Avg'].notna()
    df_nrg['group'] = (df_nrg['has_data'] != df_nrg['has_data'].shift()).cumsum()
    
    # Analizar cada grupo
    groups = df_nrg.groupby('group')
    periods = []
    
    for name, group in groups:
        if group['has_data'].iloc[0]:  # Solo grupos con datos
            start = group['timestamp'].min()
            end = group['timestamp'].max()
            duration = (end - start).days + (end - start).seconds / 86400
            records = len(group)
            periods.append({
                'start': start,
                'end': end,
                'duration_days': duration,
                'records': records
            })
    
    # Ordenar por duración
    periods.sort(key=lambda x: x['duration_days'], reverse=True)
    
    print(f"  Total períodos NRG continuos: {len(periods)}")
    print(f"  Período continuo más largo: {periods[0]['duration_days']:.1f} días")
    print(f"    Desde: {periods[0]['start'].date()} hasta: {periods[0]['end'].date()}")
    
    # Distribución de períodos
    print("\n   DISTRIBUCIÓN DE PERÍODOS CONTINUOS:")
    bins = [0, 1, 7, 30, 90, 365, float('inf')]
    labels = ['<1d', '1-7d', '1-4s', '1-3m', '3-12m', '>1a']
    
    period_counts = {label: 0 for label in labels}
    for p in periods:
        for i, bin_max in enumerate(bins[1:]):
            if p['duration_days'] <= bin_max:
                period_counts[labels[i]] += 1
                break
    
    for label, count in period_counts.items():
        if count > 0:
            print(f"      {label:6s}: {count:2d} períodos")

# ============================================================================
# 3.  CALIDAD
# ============================================================================
print("\n" + "="*80)
print("3.   CALIDAD DE DATOS")
print("="*80)

# 3.1 Distribución de QC flags
print("\n DISTRIBUCIÓN DE QC FLAGS:")

qc_cols = [c for c in df.columns if c.startswith('QC_')]
if qc_cols:
    qc_stats = []
    for qc_col in qc_cols:
        total = df[qc_col].notna().sum()
        good = (df[qc_col] == 1).sum() if total > 0 else 0
        bad = (df[qc_col] == 0).sum() if total > 0 else 0
        
        if total > 0:
            pct_good = good / total * 100
            variable = qc_col.replace('QC_', '')
            qc_stats.append({
                'Variable': variable,
                'Total': total,
                'Bueno': good,
                '% Bueno': pct_good,
                'Malo': bad,
                '% Malo': 100 - pct_good
            })
    
    # Ordenar por % bueno
    qc_stats.sort(key=lambda x: x['% Bueno'])
    
    print("\n   MEJORES QC FLAGS:")
    for stats in qc_stats[-5:]:  # Top 5
        print(f"      {stats['Variable']:25s}: {stats['% Bueno']:5.1f}% bueno")
    
    print("\n    PEORES QC FLAGS:")
    for stats in qc_stats[:5]:  # Bottom 5
        print(f"      {stats['Variable']:25s}: {stats['% Bueno']:5.1f}% bueno")
    
    # Promedio general
    avg_qc = sum(s['% Bueno'] for s in qc_stats) / len(qc_stats)
    print(f"\n   QC PROMEDIO: {avg_qc:.1f}% bueno")

# 3.2 Comportamiento de WD
print("\n COMPORTAMIENTO DE DIRECCIÓN (WD):")

wd_cols = [c for c in df.columns if 'WD_' in c and 'QC_' not in c]
for wd_col in wd_cols:
    if wd_col in df.columns:
        wd_data = df[wd_col].dropna()
        if len(wd_data) > 0:
            print(f"\n  📊 {wd_col}:")
            print(f"      Registros: {len(wd_data):,}")
            print(f"      Rango: [{wd_data.min():.1f}°, {wd_data.max():.1f}°]")
            # [CORRECCIÓN] La función circular_mean ahora está definida al inicio del script.
            print(f"      Media circular: {circular_mean(wd_data):.1f}°") 
            
            # Distribución por cuadrantes
            bins = [0, 45, 90, 135, 180, 225, 270, 315, 360]
            labels = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
            counts, _ = np.histogram(wd_data, bins=bins)
            
            # Dirección predominante
            predominant_idx = np.argmax(counts)
            predominant_dir = labels[predominant_idx]
            predominant_pct = counts[predominant_idx] / len(wd_data) * 100
            print(f"      Dirección predominante: {predominant_dir} ({predominant_pct:.1f}%)")
            
            # Análisis de ceros (posible missing)
            zeros = (wd_data == 0).sum()
            if zeros > 0:
                zero_pct = zeros / len(wd_data) * 100
                print(f"        Valores en 0°: {zeros:,} ({zero_pct:.1f}%)")

# [CÓDIGO ELIMINADO] Se elimina la definición original de circular_mean

# 3.3 Rangos reales de WS
print("\n RANGOS REALES DE VELOCIDAD (WS):")

ws_cols = [c for c in df.columns if 'WS_' in c and 'Avg' in c and 'QC_' not in c]
ws_stats = []

for ws_col in ws_cols:
    if ws_col in df.columns:
        ws_data = df[ws_col].dropna()
        if len(ws_data) > 0:
            stats = {
                'Columna': ws_col,
                'N': len(ws_data),
                'Mean': ws_data.mean(),
                'Std': ws_data.std(),
                'Min': ws_data.min(),
                'P05': ws_data.quantile(0.05),
                'P25': ws_data.quantile(0.25),
                'Median': ws_data.median(),
                'P75': ws_data.quantile(0.75),
                'P95': ws_data.quantile(0.95),
                'Max': ws_data.max(),
                'Completitud': len(ws_data) / len(df) * 100
            }
            ws_stats.append(stats)

# Mostrar por altura
ws_stats.sort(key=lambda x: x['Columna'])

print("\n   ESTADÍSTICAS POR ALTURA:")
print("  " + "-" * 90)
print("  Altura      N         Mean    P50    P95    Max   Completo")
print("  " + "-" * 90)

for stats in ws_stats:
    altura = ''.join([c for c in stats['Columna'] if c.isdigit() or c == '.'])
    print(f"  {altura:>5}m {stats['N']:8,} {stats['Mean']:7.2f} {stats['Median']:6.2f} "
          f"{stats['P95']:6.2f} {stats['Max']:6.2f} {stats['Completitud']:7.1f}%")

# 3.4 Outliers físicos
print("\n OUTLIERS FÍSICOS DETECTADOS:")

# Definir límites físicos
limites = {
    'WS': (0, 60),  # 0-60 m/s
    'WD': (0, 360),  # 0-360 grados
    'TEMP': (-40, 60),  # -40 a 60 °C
    'PRES': (800, 1100) # 800-1100 hPa
}

outliers_summary = []

for col in df.columns:
    if any(keyword in col for keyword in ['WS_', 'WD_', 'TEMP_', 'PRES_']):
        data = df[col].dropna()
        if len(data) > 0:
            # Identificar tipo de variable
            var_type = None
            for key in limites:
                if key in col:
                    var_type = key
                    break
            
            if var_type:
                lim_min, lim_max = limites[var_type]
                outliers = data[(data < lim_min) | (data > lim_max)]
                
                if len(outliers) > 0:
                    outlier_pct = len(outliers) / len(data) * 100
                    outliers_summary.append({
                        'Variable': col,
                        'Tipo': var_type,
                        'Outliers': len(outliers),
                        '%': outlier_pct,
                        'Min_obs': data.min(),
                        'Max_obs': data.max(),
                        'Lim_min': lim_min,
                        'Lim_max': lim_max
                    })

if outliers_summary:
    for outlier in outliers_summary:
        print(f"    {outlier['Variable']:25s}: {outlier['Outliers']:,} outliers ({outlier['%']:.2f}%)")
        print(f"      Rango observado: [{outlier['Min_obs']:.1f}, {outlier['Max_obs']:.1f}]")
        print(f"      Límites físicos: [{outlier['Lim_min']}, {outlier['Lim_max']}]")
else:
    print("   No se detectaron outliers fuera de límites físicos")

# ============================================================================
# 4.  RESOLUCIÓN
# ============================================================================
print("\n" + "="*80)
print("4.   RESOLUCIÓN TEMPORAL")
print("="*80)

# 4.1 Confirmación 10-min
print("\n CONFIRMACIÓN DE RESOLUCIÓN 10-MINUTOS:")

# Verificar frecuencia
df_sorted = df.sort_values('timestamp')
time_diffs = df_sorted['timestamp'].diff().dropna()

print(f"  Total registros: {len(df):,}")
print(f"  Diferencia temporal mínima: {time_diffs.min()}")
print(f"  Diferencia temporal máxima: {time_diffs.max()}")

# Distribución de diferencias
diff_counts = time_diffs.value_counts().head(10)
print("\n   DISTRIBUCIÓN DE DIFERENCIAS TEMPORALES:")
for diff, count in diff_counts.items():
    pct = count / len(time_diffs) * 100
    print(f"      {diff}: {count:,} veces ({pct:.1f}%)")

# Verificar que al menos el 95% son exactamente 10 minutos
exact_10min = (time_diffs == pd.Timedelta('10min')).sum()
exact_pct = exact_10min / len(time_diffs) * 100
print(f"\n   Exactamente 10 minutos: {exact_pct:.1f}%")

# 4.2 Gaps relevantes
print("\n GAPS RELEVANTES EN LA SERIE TEMPORAL:")

# Detectar gaps mayores a 1 hora
gaps = time_diffs[time_diffs > pd.Timedelta('1 hour')]

if len(gaps) > 0:
    print(f"  Total gaps > 1 hora: {len(gaps)}")
    
    # Estadísticas de gaps
    gap_stats = {
        '>1h': len(gaps[gaps <= pd.Timedelta('1 day')]),
        '>1d': len(gaps[gaps > pd.Timedelta('1 day')]),
        '>7d': len(gaps[gaps > pd.Timedelta('7 days')]),
        '>30d': len(gaps[gaps > pd.Timedelta('30 days')])
    }
    
    print("\n   DISTRIBUCIÓN DE GAPS:")
    for desc, count in gap_stats.items():
        if count > 0:
            print(f"      {desc:4s}: {count:3d} gaps")
    
    # Gap más largo
    longest_gap = gaps.max()
    longest_gap_idx = gaps.idxmax()
    gap_start = df_sorted.loc[longest_gap_idx - 1, 'timestamp']
    gap_end = df_sorted.loc[longest_gap_idx, 'timestamp']
    
    print(f"\n    GAP MÁS LARGO:")
    print(f"      Duración: {longest_gap}")
    print(f"      Desde: {gap_start}")
    print(f"      Hasta: {gap_end}")
    
    # Análisis de gaps por año
    print("\n   GAPS POR AÑO:")
    df_sorted['gap_size'] = time_diffs
    df_sorted['year'] = df_sorted['timestamp'].dt.year
    gaps_by_year = df_sorted[df_sorted['gap_size'] > pd.Timedelta('1 hour')].groupby('year').size()
    
    for year, count in gaps_by_year.items():
        print(f"      {year}: {count} gaps")
else:
    print("   No se detectaron gaps mayores a 1 hora")

# Análisis de flags de gaps
print("\n ANÁLISIS DE GAP_FLAGS:")

gap_flag_cols = [c for c in df.columns if 'gap_flag' in c]
for gap_col in gap_flag_cols:
    if gap_col in df.columns:
        gaps_detected = df[gap_col].sum()
        gap_pct = gaps_detected / len(df) * 100
        print(f"  • {gap_col:20s}: {gaps_detected:6,} gaps ({gap_pct:.2f}%)")

# ============================================================================
# 5.  GENERACIÓN DE REPORTE COMPLETO
# ============================================================================
print("\n" + "="*80)
print("5.  GENERANDO REPORTE COMPLETO")
print("="*80)

# Crear reporte consolidado
report_file = AUDIT_DIR / f"audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# ... (El resto de la sección 5 y las secciones 6 y Resumen Final permanecen sin cambios) ...

with open(report_file, 'w', encoding='utf-8') as f:
    f.write("="*100 + "\n")
    f.write("AUDITORÍA PROFUNDA: wind_master_10min.parquet\n")
    f.write("="*100 + "\n\n")
    
    f.write(f"Fecha de auditoría: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Total registros: {len(df):,}\n")
    f.write(f"Total columnas: {len(df.columns)}\n")
    f.write(f"Período: {df['timestamp'].min()} a {df['timestamp'].max()}\n")
    f.write(f"Duración: {(df['timestamp'].max() - df['timestamp'].min()).days} días\n\n")
    
    # 1. ESTRUCTURA
    f.write("1.  ESTRUCTURA\n")
    f.write("="*50 + "\n")
    f.write(f"Columnas totales: {len(df.columns)}\n\n")
    
    for category, cols in categories.items():
        if cols:
            f.write(f"{category.upper()} ({len(cols)}):\n")
            for col in cols[:10]:  # Mostrar primeras 10
                completitud = df[col].notna().mean() * 100
                f.write(f"  • {col} ({completitud:.1f}%)\n")
            if len(cols) > 10:
                f.write(f"  ... y {len(cols)-10} más\n")
            f.write("\n")
    
    # 2. COMPLETITUD
    f.write("\n2.  COMPLETITUD\n")
    f.write("="*50 + "\n")
    
    # Cobertura por sensor
    f.write("Cobertura temporal por sensor:\n")
    for c in coberturas:
        f.write(f"  • {c['Sensor']:15s}: {c['Inicio']} a {c['Fin']} ({c['Días']} días, {c['Completitud']:.1f}%)\n")
    
    # Completitud general
    overall_completeness = df.notna().mean().mean() * 100
    f.write(f"\nCompletitud general: {overall_completeness:.1f}%\n")
    
    # 3. CALIDAD
    f.write("\n3.  CALIDAD\n")
    f.write("="*50 + "\n")
    
    f.write("QC Flags (resumen):\n")
    if qc_stats:
        for stats in qc_stats:
            f.write(f"  • {stats['Variable']:25s}: {stats['% Bueno']:5.1f}% bueno\n")
    
    f.write(f"\nQC promedio: {avg_qc:.1f}% bueno\n")
    
    # Outliers
    f.write("\nOutliers detectados:\n")
    if outliers_summary:
        for outlier in outliers_summary:
            f.write(f"  • {outlier['Variable']:25s}: {outlier['Outliers']:,} ({outlier['%']:.2f}%)\n")
    else:
        f.write("   No se detectaron outliers\n")
    
    # 4. RESOLUCIÓN
    f.write("\n4.  RESOLUCIÓN\n")
    f.write("="*50 + "\n")
    
    f.write(f"Resolución confirmada: 10 minutos ({exact_pct:.1f}% exactos)\n")
    f.write(f"Gaps detectados (>1h): {len(gaps) if 'gaps' in locals() else 0}\n")
    
    # 5. RECOMENDACIONES
    f.write("\n5.  RECOMENDACIONES\n")
    f.write("="*50 + "\n")
    
    recomendaciones = []
    
    # Basado en completitud
    if overall_completeness < 70:
        recomendaciones.append("• Completitud general baja (<70%). Considerar fuentes adicionales.")
    
    # Basado en QC
    if 'avg_qc' in locals() and avg_qc < 90:
        recomendaciones.append(f"• Calidad moderada ({avg_qc:.1f}% bueno). Revisar validaciones T2.")
    
    # Basado en período NRG
    nrg_days = None
    for c in coberturas:
        if 'NRG' in c['Sensor']:
            nrg_days = c['Días']
            break
    
    if nrg_days and nrg_days < 365:
        recomendaciones.append(f"• Período NRG corto ({nrg_days} días). Limitado para análisis interanual.")
    
    # Basado en gaps
    if 'gaps' in locals() and len(gaps) > 10:
        recomendaciones.append(f"• Muchos gaps detectados ({len(gaps)}). Considerar en análisis.")
    
    # Si no hay problemas críticos
    if not recomendaciones:
        recomendaciones.append("• Dataset de buena calidad. Listo para análisis avanzado.")
    
    for i, rec in enumerate(recomendaciones, 1):
        f.write(f"{i}. {rec}\n")
    
    f.write("\n" + "="*100 + "\n")
    f.write("FIN DEL REPORTE DE AUDITORÍA\n")
    f.write("="*100 + "\n")

print(f"📄 Reporte guardado en: {report_file}")

# ============================================================================
# 6. 📈 VISUALIZACIONES DE RESUMEN
# ============================================================================
print("\n GENERANDO VISUALIZACIONES DE RESUMEN...")

# Crear figura de resumen
fig, axes = plt.subplots(3, 3, figsize=(18, 12))
fig.suptitle('AUDITORÍA VISUAL: wind_master_10min.parquet', fontsize=16, fontweight='bold')

# 1. Completitud por categoría
ax1 = axes[0, 0]
category_names = []
category_completeness = []

for category, cols in categories.items():
    if cols and category not in ['QC Flags', 'Gap Flags']:
        cat_comp = df[cols].notna().mean().mean() * 100
        category_names.append(category)
        category_completeness.append(cat_comp)

bars = ax1.barh(range(len(category_names)), category_completeness)
ax1.set_title('Completitud por Categoría', fontweight='bold')
ax1.set_xlabel('% Completitud')
ax1.set_yticks(range(len(category_names)))
ax1.set_yticklabels(category_names)
ax1.set_xlim(0, 100)

# Colorear barras
for bar, comp in zip(bars, category_completeness):
    if comp >= 80:
        bar.set_color('green')
    elif comp >= 50:
        bar.set_color('orange')
    else:
        bar.set_color('red')

# 2. QC Flags
ax2 = axes[0, 1]
if qc_stats:
    qc_vars = [s['Variable'][:20] for s in qc_stats]  # Truncar nombres largos
    qc_values = [s['% Bueno'] for s in qc_stats]
    
    bars_qc = ax2.barh(range(len(qc_vars)), qc_values)
    ax2.set_title('QC Flags - % Datos Buenos', fontweight='bold')
    ax2.set_xlabel('% Bueno')
    ax2.set_yticks(range(len(qc_vars)))
    ax2.set_yticklabels(qc_vars)
    ax2.set_xlim(0, 100)
    
    for bar, value in zip(bars_qc, qc_values):
        if value >= 95:
            bar.set_color('green')
        elif value >= 80:
            bar.set_color('orange')
        else:
            bar.set_color('red')

# 3. Perfil vertical de velocidad
ax3 = axes[0, 2]
if ws_stats:
    alturas = []
    velocidades = []
    
    for stats in ws_stats:
        # Extraer altura de nombre de columna
        altura = ''.join([c for c in stats['Columna'] if c.isdigit() or c == '.'])
        if altura:
            alturas.append(float(altura))
            velocidades.append(stats['Mean'])
    
    if alturas and velocidades:
        ax3.plot(velocidades, alturas, 'o-', linewidth=2)
        ax3.set_title('Perfil Vertical de Velocidad', fontweight='bold')
        ax3.set_xlabel('Velocidad Media (m/s)')
        ax3.set_ylabel('Altura (m)')
        ax3.grid(True, alpha=0.3)

# 4. Distribución temporal de datos NRG
ax4 = axes[1, 0]
if 'WS_80m_NRG_Avg' in df.columns:
    # Crear matriz de disponibilidad
    df['date'] = df['timestamp'].dt.date
    availability = df.groupby('date')['WS_80m_NRG_Avg'].apply(lambda x: x.notna().any())
    
    # Convertir a matriz para heatmap
    dates = sorted(availability.index.unique())
    years = sorted(df['timestamp'].dt.year.unique())
    
    # Crear matriz año x día del año
    import calendar
    year_day_matrix = np.full((len(years), 366), np.nan)
    
    for i, year in enumerate(years):
        year_dates = [d for d in dates if d.year == year]
        for date in year_dates:
            day_of_year = date.timetuple().tm_yday - 1
            year_day_matrix[i, day_of_year] = availability[date]
    
    im = ax4.imshow(year_day_matrix, aspect='auto', cmap='RdYlGn', 
                    extent=[0, 366, len(years)-0.5, -0.5])
    ax4.set_title('Disponibilidad NRG por Día', fontweight='bold')
    ax4.set_xlabel('Día del año')
    ax4.set_ylabel('Año')
    ax4.set_yticks(range(len(years)))
    ax4.set_yticklabels(years)
    
    # Marcar meses
    month_starts = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    month_names = ['E', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']
    ax4.set_xticks([(month_starts[i] + month_starts[i+1])/2 if i < 11 else 360 for i in range(12)])
    ax4.set_xticklabels(month_names)

# 5. Rosa de vientos (WD_77m)
ax5 = axes[1, 1]
if 'WD_77m_NRG_Avg' in df.columns and 'WS_80m_NRG_Avg' in df.columns:
    mask = df['WD_77m_NRG_Avg'].notna() & df['WS_80m_NRG_Avg'].notna()
    if mask.any():
        theta = np.deg2rad(df.loc[mask, 'WD_77m_NRG_Avg'])
        radii = df.loc[mask, 'WS_80m_NRG_Avg']
        
        ax5 = plt.subplot(3, 3, 5, polar=True)
        scatter = ax5.scatter(theta, radii, alpha=0.3, s=1, cmap='viridis')
        ax5.set_theta_zero_location('N')
        ax5.set_theta_direction(-1)
        ax5.set_title('Rosa de Vientos (WD_77m)', fontweight='bold', pad=20)

# 6. Histograma de velocidades
ax6 = axes[1, 2]
if 'WS_80m_NRG_Avg' in df.columns:
    ws_data = df['WS_80m_NRG_Avg'].dropna()
    ax6.hist(ws_data, bins=50, alpha=0.7, density=True, edgecolor='black')
    ax6.set_title('Distribución WS_80m_NRG_Avg', fontweight='bold')
    ax6.set_xlabel('Velocidad (m/s)')
    ax6.set_ylabel('Densidad')
    ax6.grid(True, alpha=0.3)

# 7. Correlación entre alturas
ax7 = axes[2, 0]
if 'WS_80m_NRG_Avg' in df.columns and 'WS_60m_NRG_Avg' in df.columns:
    mask = df['WS_80m_NRG_Avg'].notna() & df['WS_60m_NRG_Avg'].notna()
    if mask.any():
        ax7.scatter(df.loc[mask, 'WS_60m_NRG_Avg'], df.loc[mask, 'WS_80m_NRG_Avg'], 
                    alpha=0.3, s=1)
        max_val = max(df.loc[mask, 'WS_60m_NRG_Avg'].max(), 
                      df.loc[mask, 'WS_80m_NRG_Avg'].max())
        ax7.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='1:1')
        ax7.set_title('Correlación WS_60m vs WS_80m', fontweight='bold')
        ax7.set_xlabel('WS_60m_NRG_Avg (m/s)')
        ax7.set_ylabel('WS_80m_NRG_Avg (m/s)')
        ax7.legend()
        ax7.grid(True, alpha=0.3)

# 8. Gaps temporales
ax8 = axes[2, 1]
if 'gap_flag_NRG' in df.columns:
    # Serie temporal de gaps
    df_sorted = df.sort_values('timestamp').reset_index(drop=True)
    ax8.plot(df_sorted['timestamp'], df_sorted['gap_flag_NRG'].cumsum(), 
             linewidth=1, alpha=0.7)
    ax8.set_title('Acumulado de Gaps NRG', fontweight='bold')
    ax8.set_xlabel('Fecha')
    ax8.set_ylabel('Gaps acumulados')
    ax8.tick_params(axis='x', rotation=45)
    ax8.grid(True, alpha=0.3)

# 9. Boxplot por altura
ax9 = axes[2, 2]
if ws_stats and len(ws_stats) >= 3:
    # Seleccionar 3 alturas representativas
    heights_to_plot = []
    data_to_plot = []
    
    for stats in ws_stats[:3]:  # Primeras 3 alturas
        col = stats['Columna']
        if col in df.columns:
            data = df[col].dropna().values
            if len(data) > 0:
                heights_to_plot.append(col.replace('WS_', '').replace('_Avg', ''))
                data_to_plot.append(data)
    
    if data_to_plot:
        box = ax9.boxplot(data_to_plot, labels=heights_to_plot, patch_artist=True)
        ax9.set_title('Distribución por Altura', fontweight='bold')
        ax9.set_ylabel('Velocidad (m/s)')
        ax9.grid(True, alpha=0.3)
        
        # Colorear boxes
        colors = ['lightblue', 'lightgreen', 'lightcoral']
        for patch, color in zip(box['boxes'], colors[:len(data_to_plot)]):
            patch.set_facecolor(color)

plt.tight_layout()
plt.savefig(AUDIT_DIR / 'audit_visual_summary.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"📊 Visualizaciones guardadas en: {AUDIT_DIR / 'audit_visual_summary.png'}")

# ============================================================================
# RESUMEN FINAL
# ============================================================================
print("\n" + "="*80)
print("✅ AUDITORÍA COMPLETADA")
print("="*80)

print(f"\n📋 RESUMEN EJECUTIVO:")
print(f"  • Dataset: {len(df):,} registros × {len(df.columns)} columnas")
print(f"  • Período: {df['timestamp'].min().date()} a {df['timestamp'].max().date()}")
print(f"  • Duración: {(df['timestamp'].max() - df['timestamp'].min()).days} días")

print(f"\n🎯 CALIDAD GENERAL:")
print(f"  • Completitud: {overall_completeness:.1f}%")
print(f"  • QC promedio: {avg_qc if 'avg_qc' in locals() else 'N/A':.1f}% bueno")
print(f"  • Gaps detectados: {len(gaps) if 'gaps' in locals() else 0}")

print(f"\n📁 ARCHIVOS GENERADOS:")
print(f"  1. 📄 Reporte detallado: {report_file}")
print(f"  2. 📊 Visualizaciones: {AUDIT_DIR / 'audit_visual_summary.png'}")

print("\n" + "="*80)
print("🏁 AUDITORÍA TERMINADA")
print("="*80)