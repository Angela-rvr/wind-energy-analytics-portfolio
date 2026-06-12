# cap_1_caracterizacion_eolica_T4.py

"""
CAPÍTULO 1 – Caracterización del recurso eólico (CORE)

Fuente de datos:
- Dataset T4: wind_master_10min.parquet

Metodología:
- Análisis del recurso eólico a partir del dataset unificado T4
- Uso exclusivo de variables NRG validadas (sin interpolación)
- Periodo condicionado por disponibilidad real de datos NRG (2010-04-14 a 2011-08-02)
- QC explícito y trazabilidad T1 → T4
- Análisis mensual según disponibilidad real de datos


"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
from scipy.special import gamma
import warnings
import os

warnings.filterwarnings('ignore')

# Configuración de estilo
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['font.size'] = 11

class Cap1CaracterizacionEolicaT4:
    """
    CAPÍTULO 1 - Caracterización del recurso eólico (CORE)
    Análisis sobre dataset T4 con datos NRG validados
    """
    
    def __init__(self, filepath, output_dir):
        """
        Inicializa la clase con la ruta del dataset T4
        
        Args:
            filepath: Ruta al archivo wind_master_10min.parquet (T4)
            output_dir: Directorio para guardar salidas
        """
        self.filepath = filepath
        self.output_dir = output_dir
        self.df_t4 = None  # Dataset T4 base
        self.df_nrg_validado = None  # Datos NRG validados para análisis
        self.metadata = {}
        
        # Crear directorio de salida si no existe
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Cargar dataset T4
        self._cargar_dataset_T4()
    
    def _cargar_dataset_T4(self):
        """Carga y prepara el dataset T4 para análisis"""
        print(" Cargando dataset T4: wind_master_10min.parquet")
        
        # ============================================
        # CARGA DIRECTA DEL DATASET T4
        # ============================================
        self.df_t4 = pd.read_parquet(self.filepath)
        
        # Convertir índice a datetime si es necesario
        if not isinstance(self.df_t4.index, pd.DatetimeIndex):
            if 'timestamp' in self.df_t4.columns:
                self.df_t4['timestamp'] = pd.to_datetime(self.df_t4['timestamp'])
                self.df_t4 = self.df_t4.set_index('timestamp')
        
        # Ordenar por índice
        self.df_t4 = self.df_t4.sort_index()
        
        print(f"  Dataset T4 cargado: {len(self.df_t4):,} registros × {len(self.df_t4.columns)} columnas")
        print(f"  Período T4 completo: {self.df_t4.index.min()} a {self.df_t4.index.max()}")
        
        # ============================================
        # SELECCIÓN DE VARIABLES NRG VALIDADAS (T4)
        # ============================================
        print("\n Seleccionando variables NRG validadas del T4...")
        
        # Columnas NRG según arquitectura T4
        # NOTA: Estas son las columnas NRG que existen en el T4 (del contexto)
        columnas_nrg_t4 = [
            'WS_20m_NRG_Avg', 'WS_60m_NRG_Avg', 'WS_80m_NRG_Avg',
            'WD_30m_NRG_Avg', 'WD_50m_NRG_Avg', 'WD_77m_NRG_Avg',
            'QC_WS_20m_NRG_Avg', 'QC_WD_30m_NRG_Avg', 'gap_flag_NRG'
        ]
        
        # Verificar disponibilidad en T4
        columnas_disponibles = [col for col in columnas_nrg_t4 if col in self.df_t4.columns]
        columnas_faltantes = [col for col in columnas_nrg_t4 if col not in self.df_t4.columns]
        
        print(f"  Columnas NRG disponibles en T4: {len(columnas_disponibles)}/{len(columnas_nrg_t4)}")
        if columnas_faltantes:
            print(f"    Columnas faltantes en T4: {columnas_faltantes}")
        
        # ============================================
        # FILTRO TEMPORAL: PERÍODO REAL NRG (T4)
        # ============================================
        print("\n Aplicando filtro temporal (periodo real NRG)...")
        
        # Periodo real de disponibilidad NRG en T4: 2010-04-14 a 2011-08-02
        mask_periodo = (
            (self.df_t4.index >= '2010-04-14') &
            (self.df_t4.index <= '2011-08-02')
        )
        
        self.df_nrg_validado = self.df_t4.loc[mask_periodo, columnas_disponibles].copy()
        
        print(f"  Período NRG real: 2010-04-14 a 2011-08-02")
        print(f"  Registros en período NRG: {len(self.df_nrg_validado):,}")
        
        # Metadatos
        self.metadata = {
            'dataset': 'T4 (wind_master_10min.parquet)',
            'registros_t4_total': len(self.df_t4),
            'registros_nrg_periodo': len(self.df_nrg_validado),
            'columnas_nrg': len(columnas_disponibles),
            'periodo_inicio': '2010-04-14',
            'periodo_fin': '2011-08-02',
            'duracion_dias': (pd.Timestamp('2011-08-02') - pd.Timestamp('2010-04-14')).days,
            'variables_nrg': columnas_disponibles
        }
    
    def _aplicar_filtro_calidad_T4(self):
        """Aplica filtro de calidad sobre variables NRG validadas del T4"""
        print("\n Aplicando filtro de calidad T4 (QC = 1)...")
        
        # ============================================
        # FILTRO QC: USAR FLAGS ESPECÍFICOS DEL T4
        # ============================================
        
        # 1. Para velocidad: usar QC_WS_20m_NRG_Avg (proxy para todas las WS NRG en T4)
        if 'QC_WS_20m_NRG_Avg' in self.df_nrg_validado.columns:
            mask_qc_ws = self.df_nrg_validado['QC_WS_20m_NRG_Avg'] == 1
            print(f"  QC_WS_20m_NRG_Avg = 1: {mask_qc_ws.sum():,} de {len(self.df_nrg_validado):,} registros")
            self.df_nrg_validado = self.df_nrg_validado[mask_qc_ws].copy()
        
        # 2. Para dirección: usar QC_WD_30m_NRG_Avg (proxy para todas las WD NRG en T4)
        if 'QC_WD_30m_NRG_Avg' in self.df_nrg_validado.columns:
            mask_qc_wd = self.df_nrg_validado['QC_WD_30m_NRG_Avg'] == 1
            print(f"  QC_WD_30m_NRG_Avg = 1: {mask_qc_wd.sum():,} de {len(self.df_nrg_validado):,} registros")
            self.df_nrg_validado = self.df_nrg_validado[mask_qc_wd].copy()
        
        # 3. Filtrar gap_flag (datos continuos en T4)
        if 'gap_flag_NRG' in self.df_nrg_validado.columns:
            mask_gap = self.df_nrg_validado['gap_flag_NRG'] == 0
            print(f"  gap_flag_NRG = 0: {mask_gap.sum():,} registros")
            self.df_nrg_validado = self.df_nrg_validado[mask_gap].copy()
        
        # 4. Eliminar registros donde la variable principal es nula
        col_principal = 'WS_80m_NRG_Avg'
        if col_principal in self.df_nrg_validado.columns:
            mask_notnull = self.df_nrg_validado[col_principal].notna()
            print(f"  {col_principal} no nulo: {mask_notnull.sum():,} registros")
            self.df_nrg_validado = self.df_nrg_validado[mask_notnull].copy()
        
        print(f" Datos NRG validados (T4): {len(self.df_nrg_validado):,} registros después de filtros QC")
    
    def _crear_grupos_mensuales_T4(self):
        """Crea grupos mensuales para análisis basado en T4"""
        df = self.df_nrg_validado.copy()
        
        # Crear columnas de año y mes
        df['year'] = df.index.year
        df['month'] = df.index.month
        df['year_month'] = df.index.strftime('%Y-%m')
        
        # Solo mantener período NRG
        mask_periodo = (df['year'] >= 2010) & (df['year'] <= 2011)
        df = df[mask_periodo].copy()
        
        return df
    
    # ============================================================================
    # 1.1 VELOCIDAD MEDIA MENSUAL DEL VIENTO (T4)
    # ============================================================================
    
    def analizar_velocidad_media_mensual_T4(self):
        """1.1 Velocidad media mensual del viento - Dataset T4"""
        print("\n" + "="*60)
        print("1.1 VELOCIDAD MEDIA MENSUAL DEL VIENTO (T4)")
        print("="*60)
        print("Dataset: T4 (wind_master_10min.parquet)")
        print("Variable principal: WS_80m_NRG_Avg")
        print("Filtro: QC_WS_20m_NRG_Avg = 1")
        print("="*60)
        
        # Aplicar filtro de calidad T4
        self._aplicar_filtro_calidad_T4()
        
        # Preparar datos
        df = self._crear_grupos_mensuales_T4()
        
        # Variable principal según T4
        col_principal = 'WS_80m_NRG_Avg'
        
        if col_principal not in df.columns:
            print(f" Variable {col_principal} no disponible en T4")
            return None
        
        # Calcular media mensual
        media_mensual = df.groupby('year_month')[col_principal].mean()
        
        # Guardar resultados
        output_path = f"{self.output_dir}/1_1_velocidad_media_mensual_T4.csv"
        media_mensual.to_csv(output_path)
        print(f" Resultados T4 guardados en: {output_path}")
        
        # Generar gráficos
        self._grafico_velocidad_media_mensual_T4(media_mensual)
        
        return media_mensual
    
    def _grafico_velocidad_media_mensual_T4(self, media_mensual):
        """Genera gráficos para velocidad media mensual (T4)"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Gráfico 1: Línea WS̄ mensual (T4)
        ax1.plot(media_mensual.index, media_mensual.values, 
                marker='o', linewidth=2, markersize=8, color='blue')
        
        ax1.set_xlabel('Mes (T4 - NRG validado)', fontsize=12)
        ax1.set_ylabel('Velocidad media (m/s)', fontsize=12)
        ax1.set_title('Velocidad media mensual del viento - T4 (WS_80m_NRG_Avg)', 
                     fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.tick_params(axis='x', rotation=45)
        
        # Añadir valores
        for i, (idx, val) in enumerate(zip(media_mensual.index, media_mensual.values)):
            if not pd.isna(val):
                ax1.text(i, val + 0.1, f'{val:.1f}', ha='center', va='bottom', fontsize=9)
        
        # Gráfico 2: Barras por mes (promedio mensual)
        ax2.bar(range(len(media_mensual)), media_mensual.values, 
               color='skyblue', alpha=0.7, edgecolor='black')
        
        ax2.set_xlabel('Mes (T4 - NRG validado)', fontsize=12)
        ax2.set_ylabel('Velocidad media (m/s)', fontsize=12)
        ax2.set_title('Distribución mensual - T4 (WS_80m_NRG_Avg)', 
                     fontsize=14, fontweight='bold')
        ax2.set_xticks(range(len(media_mensual)))
        ax2.set_xticklabels(media_mensual.index, rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Añadir valores en barras
        for i, val in enumerate(media_mensual.values):
            if not pd.isna(val):
                ax2.text(i, val + 0.05, f'{val:.1f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/1_1_velocidad_media_mensual_T4.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        # Análisis de meses energéticos (T4)
        print("\n ANÁLISIS DE MESES ENERGÉTICOS (T4):")
        top_3 = media_mensual.nlargest(3)
        bottom_3 = media_mensual.nsmallest(3)
        
        print(f"  Top 3 meses más energéticos:")
        for mes, valor in top_3.items():
            print(f"    • {mes}: {valor:.2f} m/s")
        
        print(f"  3 meses menos energéticos:")
        for mes, valor in bottom_3.items():
            print(f"    • {mes}: {valor:.2f} m/s")
    
    # ============================================================================
    # 1.2 SERIE TEMPORAL DE VELOCIDAD INSTANTÁNEA (T4)
    # ============================================================================
    
    def analizar_serie_temporal_mensual_T4(self):
        """1.2 Serie temporal de velocidad instantánea - Dataset T4"""
        print("\n" + "="*60)
        print("1.2 SERIE TEMPORAL DE VELOCIDAD INSTANTÁNEA (T4)")
        print("="*60)
        print("Dataset: T4 (wind_master_10min.parquet)")
        print("Variable: WS_80m_NRG_Avg")
        print("Resolución: 10 minutos (T4 original)")
        print("="*60)
        
        # Usar datos ya filtrados por calidad
        df = self.df_nrg_validado.copy()
        
        if 'WS_80m_NRG_Avg' not in df.columns:
            print(" Variable WS_80m_NRG_Avg no disponible en T4")
            return None
        
        # Seleccionar mes con mayor disponibilidad
        df['year_month'] = df.index.strftime('%Y-%m')
        conteo_mensual = df.groupby('year_month').size()
        
        if conteo_mensual.empty:
            print(" No hay datos mensuales en T4")
            return None
        
        # Seleccionar mes con más datos (mejor representatividad)
        mes_representativo = conteo_mensual.idxmax()
        datos_mes = conteo_mensual.max()
        
        print(f"  Mes representativo: {mes_representativo} ({datos_mes:,} registros)")
        
        # Filtrar datos del mes
        df_mes = df[df['year_month'] == mes_representativo].copy()
        
        # Generar gráfico
        self._grafico_serie_temporal_mensual_T4(df_mes, mes_representativo)
        
        return df_mes
    
    def _grafico_serie_temporal_mensual_T4(self, df_mes, mes_representativo):
        """Genera gráfico de serie temporal mensual (T4)"""
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        
        # Gráfico 1: Serie temporal completa (T4 - 10 minutos)
        ax1 = axes[0]
        ax1.plot(df_mes.index, df_mes['WS_80m_NRG_Avg'], 
                linewidth=0.5, alpha=0.7, color='blue', label='T4 (10-min)')
        
        # Media móvil de 1 hora
        if len(df_mes) > 6:
            media_movil = df_mes['WS_80m_NRG_Avg'].rolling(window=6, center=True).mean()
            ax1.plot(df_mes.index, media_movil, 
                    linewidth=2, color='red', label='Media móvil 1h')
        
        ax1.set_xlabel('Fecha y hora', fontsize=12)
        ax1.set_ylabel('Velocidad (m/s)', fontsize=12)
        ax1.set_title(f'Serie temporal T4 - {mes_representativo} (WS_80m_NRG_Avg)', 
                     fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='best')
        
        # Formatear eje X
        ax1.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%d-%b'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Gráfico 2: Zoom en 3 días representativos
        ax2 = axes[1]
        if len(df_mes) > 432:  # 3 días * 24h * 6 registros/hora
            zoom = df_mes.iloc[:432]  # Primeros 3 días
            ax2.plot(zoom.index, zoom['WS_80m_NRG_Avg'], 
                    linewidth=1, alpha=0.8, color='green', label='T4 (10-min)')
            
            # Media móvil
            media_movil_zoom = zoom['WS_80m_NRG_Avg'].rolling(window=6, center=True).mean()
            ax2.plot(zoom.index, media_movil_zoom, 
                    linewidth=2, color='orange', label='Media móvil 1h')
            
            ax2.set_xlabel('Fecha y hora', fontsize=12)
            ax2.set_ylabel('Velocidad (m/s)', fontsize=12)
            ax2.set_title(f'Zoom: Primeros 3 días de {mes_representativo} (T4)', 
                         fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3, linestyle='--')
            ax2.legend(loc='best')
            
            # Formatear eje X
            ax2.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%d-%b %H:%M'))
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/1_2_serie_temporal_mensual_T4.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        # Estadísticas del mes (T4)
        print("\n ESTADÍSTICAS DEL MES (T4):")
        stats = df_mes['WS_80m_NRG_Avg'].describe()
        print(f"  Media: {stats['mean']:.2f} m/s")
        print(f"  Desviación estándar: {stats['std']:.2f} m/s")
        print(f"  Mínimo: {stats['min']:.2f} m/s")
        print(f"  Máximo: {stats['max']:.2f} m/s")
        print(f"  Percentil 95: {df_mes['WS_80m_NRG_Avg'].quantile(0.95):.2f} m/s")
    
    # ============================================================================
    # 1.3 HISTOGRAMA DE VELOCIDAD DEL VIENTO (T4)
    # ============================================================================
    
    def analizar_histograma_velocidad_mensual_T4(self):
        """1.3 Histograma de velocidad del viento - Dataset T4"""
        print("\n" + "="*60)
        print("1.3 HISTOGRAMA DE VELOCIDAD DEL VIENTO (T4)")
        print("="*60)
        print("Dataset: T4 (wind_master_10min.parquet)")
        print("Variable: WS_80m_NRG_Avg")
        print("Bins: 0-1, 1-2, ... m/s (estándar)")
        print("="*60)
        
        df = self._crear_grupos_mensuales_T4()
        
        if 'WS_80m_NRG_Avg' not in df.columns:
            print(" Variable WS_80m_NRG_Avg no disponible en T4")
            return None
        
        # Crear bins estándar
        max_ws = df['WS_80m_NRG_Avg'].max()
        bins = np.arange(0, np.ceil(max_ws) + 1, 1)
        
        # Obtener meses únicos
        meses_unicos = sorted(df['year_month'].unique())
        
        # Generar histogramas
        self._grafico_histogramas_mensuales_T4(df, meses_unicos, bins)
        
        return meses_unicos
    
    def _grafico_histogramas_mensuales_T4(self, df, meses_unicos, bins):
        """Genera gráficos de histogramas mensuales (T4)"""
        # Determinar disposición de subplots
        n_meses = len(meses_unicos)
        n_cols = min(4, n_meses)
        n_rows = int(np.ceil(n_meses / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5*n_rows))
        axes = axes.flatten() if n_meses > 1 else [axes]
        
        for idx, mes in enumerate(meses_unicos[:len(axes)]):
            ax = axes[idx]
            df_mes = df[df['year_month'] == mes]
            
            if len(df_mes) > 0:
                # Histograma con frecuencia relativa
                hist, bin_edges, patches = ax.hist(df_mes['WS_80m_NRG_Avg'].dropna(), 
                                                  bins=bins, alpha=0.7, color='skyblue',
                                                  edgecolor='black', linewidth=0.5,
                                                  density=True)
                
                ax.set_xlabel('Velocidad (m/s)', fontsize=10)
                ax.set_ylabel('Frecuencia relativa', fontsize=10)
                ax.set_title(f'T4 - {mes}\nn={len(df_mes):,}', fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3, linestyle='--')
                
                # Añadir estadísticas
                media = df_mes['WS_80m_NRG_Avg'].mean()
                mediana = df_mes['WS_80m_NRG_Avg'].median()
                ax.axvline(media, color='red', linestyle='--', linewidth=2, 
                          label=f'Media: {media:.1f} m/s')
                ax.axvline(mediana, color='green', linestyle='--', linewidth=2, 
                          label=f'Mediana: {mediana:.1f} m/s')
                ax.legend(loc='upper right', fontsize=8)
            else:
                ax.text(0.5, 0.5, f'Sin datos\n{mes}', 
                       ha='center', va='center', fontsize=12, transform=ax.transAxes)
                ax.set_title(f'T4 - {mes}', fontsize=11)
        
        # Ocultar ejes vacíos
        for idx in range(len(meses_unicos), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('Distribución mensual de velocidad - T4 (WS_80m_NRG_Avg)', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/1_3_histogramas_mensuales_T4.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    # ============================================================================
    # 1.4 DISTRIBUCIÓN WEIBULL (T4)
    # ============================================================================
    
    def _weibull_pdf_T4(self, x, k, c):
        """Función PDF de Weibull para T4"""
        return (k/c) * ((x/c)**(k-1)) * np.exp(-(x/c)**k)
    
    def ajustar_weibull_T4(self, data):
        """Ajusta distribución Weibull a datos T4"""
        data = data[data > 0].dropna()
        if len(data) < 10:
            return None, None, None
        
        try:
            # Método de momentos (robusto para T4)
            mean = np.mean(data)
            std = np.std(data)
            
            if mean > 0 and std > 0:
                k = (std/mean)**(-1.086) if std/mean > 0 else 2.0
                c = mean / np.exp(np.log(gamma(1 + 1/k)))
                
                # Generar PDF
                x = np.linspace(0, np.max(data)*1.2, 200)
                y = self._weibull_pdf_T4(x, k, c)
                
                return k, c, (x, y)
            else:
                return None, None, None
        except Exception as e:
            print(f"    Error ajustando Weibull T4: {e}")
            return None, None, None
    
    def analizar_distribucion_weibull_T4(self):
        """1.4 Distribución Weibull mensual - Dataset T4"""
        print("\n" + "="*60)
        print("1.4 DISTRIBUCIÓN WEIBULL (T4)")
        print("="*60)
        print("Dataset: T4 (wind_master_10min.parquet)")
        print("Variable: WS_80m_NRG_Avg")
        print("Ajuste: Weibull por método de momentos")
        print("="*60)
        
        df = self._crear_grupos_mensuales_T4()
        
        if 'WS_80m_NRG_Avg' not in df.columns:
            print(" Variable WS_80m_NRG_Avg no disponible en T4")
            return None
        
        # Ajustar Weibull por mes
        resultados_weibull = {}
        
        for mes in sorted(df['year_month'].unique()):
            df_mes = df[df['year_month'] == mes]
            data = df_mes['WS_80m_NRG_Avg'].dropna()
            
            if len(data) >= 10:
                k, c, pdf = self.ajustar_weibull_T4(data)
                if k is not None and c is not None:
                    resultados_weibull[mes] = {
                        'k': k,
                        'c': c,
                        'n': len(data),
                        'mean': data.mean(),
                        'pdf': pdf
                    }
                    print(f"  {mes}: k={k:.2f}, c={c:.2f} m/s")
                else:
                    print(f"  {mes}: Ajuste no convergió")
            else:
                print(f"  {mes}: Datos insuficientes (n={len(data)})")
        
        # Generar gráficos
        self._grafico_weibull_mensual_T4(resultados_weibull)
        
        # Guardar resultados
        if resultados_weibull:
            df_resultados = pd.DataFrame.from_dict(resultados_weibull, orient='index')
            df_resultados.index.name = 'mes'
            df_resultados = df_resultados[['k', 'c', 'n', 'mean']]
            
            output_path = f"{self.output_dir}/1_4_parametros_weibull_T4.csv"
            df_resultados.to_csv(output_path)
            print(f" Parámetros Weibull T4 guardados en: {output_path}")
        
        return resultados_weibull
    
    def _grafico_weibull_mensual_T4(self, resultados_weibull):
        """Genera gráficos de distribución Weibull por mes (T4)"""
        if not resultados_weibull:
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Gráfico 1: Parámetro k (forma)
        meses = list(resultados_weibull.keys())
        k_values = [resultados_weibull[mes]['k'] for mes in meses]
        
        bars1 = ax1.bar(meses, k_values, color='skyblue', alpha=0.7)
        ax1.set_xlabel('Mes (T4)', fontsize=12)
        ax1.set_ylabel('Parámetro k (forma)', fontsize=12)
        ax1.set_title('Parámetro de forma Weibull - T4', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.tick_params(axis='x', rotation=45)
        
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)
        
        # Gráfico 2: Parámetro c (escala)
        c_values = [resultados_weibull[mes]['c'] for mes in meses]
        
        bars2 = ax2.bar(meses, c_values, color='lightgreen', alpha=0.7)
        ax2.set_xlabel('Mes (T4)', fontsize=12)
        ax2.set_ylabel('Parámetro c (escala, m/s)', fontsize=12)
        ax2.set_title('Parámetro de escala Weibull - T4', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.tick_params(axis='x', rotation=45)
        
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/1_4_parametros_weibull_T4.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    # ============================================================================
    # 1.5 ROSA DE VIENTOS (T4)
    # ============================================================================
    
    def analizar_rosa_vientos_mensual_T4(self):
        """1.5 Rosa de vientos mensual - Dataset T4"""
        print("\n" + "="*60)
        print("1.5 ROSA DE VIENTOS (T4)")
        print("="*60)
        print("Dataset: T4 (wind_master_10min.parquet)")
        print("Dirección: WD_77m_NRG_Avg")
        print("Velocidad: WS_80m_NRG_Avg")
        print("Sectores: 16")
        print("="*60)
        
        df = self._crear_grupos_mensuales_T4()
        
        # Verificar columnas en T4
        wd_column = 'WD_77m_NRG_Avg'
        if wd_column not in df.columns:
            print(f" Variable {wd_column} no disponible en T4")
            return None
        
        if 'WS_80m_NRG_Avg' not in df.columns:
            print(" Variable WS_80m_NRG_Avg no disponible en T4")
            return None
        
        # Obtener meses únicos
        meses_unicos = sorted(df['year_month'].unique())
        
        # Generar gráficos alternativos (sin windrose)
        self._grafico_direccion_mensual_T4(df, wd_column, meses_unicos)
        
        return meses_unicos
    
    def _grafico_direccion_mensual_T4(self, df, wd_column, meses_unicos):
        """Genera gráficos de distribución direccional (T4)"""
        n_meses = len(meses_unicos)
        n_cols = min(4, n_meses)
        n_rows = int(np.ceil(n_meses / n_cols))
        
        fig, axes = plt.subplots(
            n_rows, 
            n_cols, 
            figsize=(20, 5*n_rows), 
            subplot_kw={'projection': 'polar'}
        )
        axes = axes.flatten() if n_meses > 1 else [axes]
        
        for idx, mes in enumerate(meses_unicos[:len(axes)]):
            ax = axes[idx]
            df_mes = df[df['year_month'] == mes]
            
            if len(df_mes) > 0:
                # Histograma direccional
                bins = np.arange(0, 361, 22.5)  # 8 sectores
                hist, bin_edges = np.histogram(df_mes[wd_column].dropna(), bins=bins)
                
                # Convertir a coordenadas polares
                theta = np.deg2rad(bin_edges[:-1] + 22.5)  # Centro del sector
                width = np.deg2rad(45)
                
                bars = ax.bar(theta, hist, width=width, alpha=0.7, edgecolor='black')
                
                # Configurar gráfico polar
                ax.set_theta_zero_location('N')
                ax.set_theta_direction(-1)
                ax.set_title(f'T4 - {mes}\nn={len(df_mes):,}', fontsize=11, pad=10)
            else:
                ax.text(0.5, 0.5, f'Sin datos\n{mes}', 
                       ha='center', va='center', transform=ax.transAxes, fontsize=10)
                ax.set_title(f'T4 - {mes}', fontsize=11)
        
        # Ocultar ejes vacíos
        for idx in range(len(meses_unicos), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('Distribución direccional mensual - T4 (WD_77m_NRG_Avg)', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/1_5_direccion_mensual_T4.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    # ============================================================================
    # 1.6 ÍNDICE DE TURBULENCIA (T4)
    # ============================================================================
    
    def analizar_indice_turbulencia_T4(self):
        """1.6 Índice de turbulencia mensual - Dataset T4"""
        print("\n" + "="*60)
        print("1.6 ÍNDICE DE TURBULENCIA (T4)")
        print("="*60)
        print("Dataset: T4 (wind_master_10min.parquet)")
        print("Variable: WS_80m_NRG_Avg")
        print("Criterio: WS > 4 m/s")
        print("TI = σ(WS) / μ(WS)")
        print("="*60)
        
        df = self._crear_grupos_mensuales_T4()
        
        if 'WS_80m_NRG_Avg' not in df.columns:
            print(" Variable WS_80m_NRG_Avg no disponible en T4")
            return None
        
        # Calcular TI por mes
        resultados_ti = {}
        
        for mes in sorted(df['year_month'].unique()):
            df_mes = df[df['year_month'] == mes]
            
            if len(df_mes) > 0:
                # Filtrar WS > 4 m/s
                df_filtrado = df_mes[df_mes['WS_80m_NRG_Avg'] > 4].copy()
                
                if len(df_filtrado) >= 10:
                    mean_ws = df_filtrado['WS_80m_NRG_Avg'].mean()
                    std_ws = df_filtrado['WS_80m_NRG_Avg'].std()
                    
                    if mean_ws > 0:
                        ti = std_ws / mean_ws
                        resultados_ti[mes] = {
                            'TI': ti,
                            'mean_ws': mean_ws,
                            'std_ws': std_ws,
                            'n': len(df_filtrado),
                            'n_total': len(df_mes)
                        }
                        print(f"  {mes}: TI={ti:.3f}, WS̄={mean_ws:.1f} m/s")
                    else:
                        print(f"  {mes}: WS̄ <= 0")
                else:
                    print(f"  {mes}: WS>4 insuficientes (n={len(df_filtrado)})")
            else:
                print(f"  {mes}: Sin datos")
        
        # Generar gráficos
        self._grafico_indice_turbulencia_T4(resultados_ti)
        
        # Guardar resultados
        if resultados_ti:
            df_resultados = pd.DataFrame.from_dict(resultados_ti, orient='index')
            output_path = f"{self.output_dir}/1_6_indice_turbulencia_T4.csv"
            df_resultados.to_csv(output_path)
            print(f" Resultados TI T4 guardados en: {output_path}")
        
        return resultados_ti
    
    def _grafico_indice_turbulencia_T4(self, resultados_ti):
        """Genera gráficos del índice de turbulencia (T4)"""
        if not resultados_ti:
            return
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        meses = list(resultados_ti.keys())
        ti_values = [resultados_ti[mes]['TI'] for mes in meses]
        
        # Gráfico de barras
        bars = ax.bar(meses, ti_values, color='lightcoral', alpha=0.7, edgecolor='black')
        
        # Líneas de referencia IEC
        ax.axhline(y=0.12, color='green', linestyle='--', linewidth=2, label='IEC A (0.12)')
        ax.axhline(y=0.14, color='orange', linestyle='--', linewidth=2, label='IEC B (0.14)')
        ax.axhline(y=0.16, color='red', linestyle='--', linewidth=2, label='IEC C (0.16)')
        
        ax.set_xlabel('Mes (T4)', fontsize=12)
        ax.set_ylabel('Índice de Turbulencia (TI)', fontsize=12)
        ax.set_title('Índice de Turbulencia mensual - T4 (WS_80m_NRG_Avg > 4 m/s)', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(loc='best')
        ax.tick_params(axis='x', rotation=45)
        
        # Añadir valores
        for bar, ti in zip(bars, ti_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                   f'{ti:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/1_6_indice_turbulencia_T4.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    # ============================================================================
    # EJECUCIÓN COMPLETA DEL CAPÍTULO 1 (T4)
    # ============================================================================
    
    def ejecutar_capitulo_completo_T4(self):
        """Ejecuta todo el análisis del Capítulo 1 sobre T4"""
        print("\n" + "="*80)
        print("CAPÍTULO 1 - CARACTERIZACIÓN DEL RECURSO EÓLICO (T4)")
        print("="*80)
        print("REGLAS T4:")
        print("  • Dataset base: wind_master_10min.parquet (T4)")
        print("  • Solo variables NRG validadas en T4")
        print("  • Periodo real NRG: 2010-04-14 a 2011-08-02")
        print("  • QC explícito: QC_WS_20m_NRG_Avg = 1, QC_WD_30m_NRG_Avg = 1")
        print("  • Sin interpolación entre sensores")
        print("="*80)
        
        # Verificar datos
        if self.df_nrg_validado is None or len(self.df_nrg_validado) == 0:
            print("❌ No hay datos NRG validados en T4 para análisis")
            return
        
        print(f"\n DATOS T4 PARA ANÁLISIS CORE:")
        print(f"  • Registros T4 totales: {self.metadata['registros_t4_total']:,}")
        print(f"  • Registros NRG período real: {self.metadata['registros_nrg_periodo']:,}")
        print(f"  • Columnas NRG en T4: {self.metadata['columnas_nrg']}")
        print(f"  • Periodo: {self.metadata['periodo_inicio']} a {self.metadata['periodo_fin']}")
        print(f"  • Duración: {self.metadata['duracion_dias']} días")
        
        # Ejecutar todos los análisis T4
        print("\n🔬 EJECUTANDO ANÁLISIS T4...")
        
        resultados = {}
        
        # 1.1 Velocidad media mensual (T4)
        resultados['velocidad_media'] = self.analizar_velocidad_media_mensual_T4()
        
        # 1.2 Serie temporal instantánea (T4)
        resultados['serie_temporal'] = self.analizar_serie_temporal_mensual_T4()
        
        # 1.3 Histogramas mensuales (T4)
        resultados['histogramas'] = self.analizar_histograma_velocidad_mensual_T4()
        
        # 1.4 Distribución Weibull (T4)
        resultados['weibull'] = self.analizar_distribucion_weibull_T4()
        
        # 1.5 Rosa de vientos (T4)
        resultados['direccion'] = self.analizar_rosa_vientos_mensual_T4()
        
        # 1.6 Índice de turbulencia (T4)
        resultados['turbulencia'] = self.analizar_indice_turbulencia_T4()
        
        # Generar reporte final T4
        self._generar_reporte_capitulo_1_T4(resultados)
        
        return resultados
    
    def _generar_reporte_capitulo_1_T4(self, resultados):
        """Genera reporte ejecutivo del Capítulo 1 (T4)"""
        print("\n" + "="*80)
        print(" REPORTE EJECUTIVO - CAPÍTULO 1 (T4)")
        print("="*80)
        
        # Información T4
        print(f"\n INFORMACIÓN T4:")
        print(f"  Dataset: {self.metadata['dataset']}")
        print(f"  Periodo analizado: {self.metadata['periodo_inicio']} a {self.metadata['periodo_fin']}")
        print(f"  Duración: {self.metadata['duracion_dias']} días")
        print(f"  Registros NRG validados: {self.metadata['registros_nrg_periodo']:,}")
        print(f"  Variables NRG utilizadas: {len(self.metadata['variables_nrg'])}")
        
        # Resumen por sección
        print("\n" + "-"*40)
        print("RESUMEN POR SECCIÓN (T4):")
        print("-"*40)
        
        # 1.1 Velocidad media
        if resultados.get('velocidad_media') is not None:
            media_mensual = resultados['velocidad_media']
            print(f"1.1 Velocidad media (80m): {media_mensual.mean():.2f} ± {media_mensual.std():.2f} m/s")
            print(f"    Rango: {media_mensual.min():.2f} - {media_mensual.max():.2f} m/s")
        
        # 1.4 Weibull
        if resultados.get('weibull') is not None and resultados['weibull']:
            k_values = [data['k'] for data in resultados['weibull'].values()]
            c_values = [data['c'] for data in resultados['weibull'].values()]
            print(f"1.4 Weibull: k = {np.mean(k_values):.2f} ± {np.std(k_values):.2f}")
            print(f"             c = {np.mean(c_values):.2f} ± {np.std(c_values):.2f} m/s")
        
        # 1.6 Turbulencia
        if resultados.get('turbulencia') is not None and resultados['turbulencia']:
            ti_values = [data['TI'] for data in resultados['turbulencia'].values()]
            ti_mean = np.mean(ti_values)
            print(f"1.6 Turbulencia: TI = {ti_mean:.3f} ± {np.std(ti_values):.3f}")
            print(f"    Clasificación IEC: ", end="")
            if ti_mean < 0.12:
                print("A (baja)")
            elif ti_mean < 0.14:
                print("B (media)")
            elif ti_mean < 0.16:
                print("C (alta)")
            else:
                print("Muy alta")
        
        # Archivos generados
        print("\n" + "-"*40)
        print("ARCHIVOS GENERADOS (T4):")
        print("-"*40)
        
        import os
        archivos = sorted([f for f in os.listdir(self.output_dir) 
                          if f.endswith(('.png', '.csv', '.json'))])
        
        for i, archivo in enumerate(archivos, 1):
            tamaño = os.path.getsize(f"{self.output_dir}/{archivo}") / 1024
            print(f"{i:2d}. {archivo:<45} ({tamaño:.1f} KB)")
        
        # Nota metodológica final (CLAVE)
        print("\n" + "="*80)
        print(" NOTA METODOLÓGICA (T4):")
        print("="*80)
        print("""
Este capítulo utiliza exclusivamente el dataset T4 (wind_master_10min.parquet) 
como fuente de datos, filtrando las variables NRG validadas según la 
arquitectura del data lake.

Características clave:
1. Dataset base: T4 (unificado, 10-min, con QC flags)
2. Variables: Solo NRG validadas (sin DAVIS, sin interpolación)
3. Periodo: Disponibilidad real NRG (2010-04-14 a 2011-08-02)
4. Calidad: Filtro QC explícito (QC = 1, gap_flag = 0)
5. Análisis: Mensual según disponibilidad real de datos

La coherencia vertical entre alturas y análisis de perfiles se aborda
exclusivamente en el Capítulo 2, utilizando el dataset T3 para mayor
resolución vertical.

Esta separación asegura trazabilidad completa T1 → T4 y evita
contaminación metodológica entre capítulos.
""")
        
        print(f"\n CAPÍTULO 1 (T4) COMPLETADO")
        print(f" Resultados en: {self.output_dir}/")


# ============================================================================
# EJECUCIÓN PRINCIPAL (T4)
# ============================================================================

if __name__ == "__main__":
    # Configuración T4
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Retrocedemos dos veces para llegar a la raíz (E:\17-avatar-mlv1)
    # Ejemplo: base_dir (src/EDA) -> parent_dir (src) -> project_root (E:\17-avatar-mlv1)
    project_root = os.path.dirname(os.path.dirname(base_dir))

    # 2. Rutas de ENTRADA y SALIDA usando la raíz
    DATASET_PATH = os.path.join(project_root, 'data', 'gold', 'wind_master_10min.parquet')
    OUTPUT_DIR = os.path.join(project_root, 'data', 'gold', 'eda', 'capitulo_1_report')
    
    print("🚀 INICIANDO CAPÍTULO 1 - VERSIÓN T4")
    print("="*80)
    print("ARQUITECTURA T4:")
    print("  • Dataset: wind_master_10min.parquet (T4)")
    print("  • Variables: NRG validadas con QC flags")
    print("  • Periodo: 2010-04-14 a 2011-08-02 (real NRG)")
    print("  • Calidad: QC = 1, gap_flag = 0")
    print("="*80)
    
    try:
        # Crear analizador T4
        cap1_t4 = Cap1CaracterizacionEolicaT4(DATASET_PATH, OUTPUT_DIR)
        
        # Ejecutar análisis completo T4
        resultados_t4 = cap1_t4.ejecutar_capitulo_completo_T4()
        
        print("\n" + "="*80)
        print("🎯 CAPÍTULO 1 (T4) - ANÁLISIS COMPLETADO")
        print("="*80)
        
    except FileNotFoundError:
        print(f"\n❌ Error: No se encontró el archivo T4: {DATASET_PATH}")
        print("\n💡 VERIFICAR:")
        print("   1. Ruta del dataset T4 (wind_master_10min.parquet)")
        print("   2. Que el archivo existe y es accesible")
        print("   3. La arquitectura T1→T4 está completa")
    except Exception as e:
        print(f"\n❌ Error inesperado: {str(e)}")
        import traceback
        traceback.print_exc()