"""
step5_analisis_direccion.py
4.4 Relación viento-dirección y Encoding Circular para ML
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from .config import Config

class AnalisisDireccion:
    """4.4 Relación viento-dirección (ML-ready)"""
    
    def __init__(self, df_ml):
        self.df = df_ml
        self.config = Config
        self.resultados = {}
        
    def preparar_datos_direccion(self):
        """Preparar datos de dirección con QC"""
        print("\n" + "="*60)
        print("4.4 ANÁLISIS RELACIÓN VIENTO-DIRECCIÓN")
        print("="*60)
        
        # Filtrar por QC de dirección (proxy)
        if self.config.QC_WD in self.df.columns:
            df_dir = self.df[self.df[self.config.QC_WD] == 1].copy()
            print(f"  ✓ Filtrado por {self.config.QC_WD} == 1")
        else:
            df_dir = self.df.copy()
            print(f"  ⚠️  QC_WD no disponible, usando todos los datos")
        
        # Eliminar nulos en dirección
        df_dir = df_dir.dropna(subset=[self.config.SENSOR_DIRECCION, 
                                       self.config.SENSOR_BASE])
        
        print(f"  📊 Registros con dirección válida: {len(df_dir):,}")
        
        # Crear encoding circular
        df_dir['wd_rad'] = np.radians(df_dir[self.config.SENSOR_DIRECCION])
        df_dir['wd_sin'] = np.sin(df_dir['wd_rad'])
        df_dir['wd_cos'] = np.cos(df_dir['wd_rad'])
        
        # Agrupar por sectores
        df_dir['sector'] = (df_dir[self.config.SENSOR_DIRECCION] // 22.5).astype(int)
        
        self.df_direccion = df_dir
        return df_dir
    
    def calcular_estadisticas_sector(self):
        """Calcular estadísticas por sector direccional"""
        df_dir = self.df_direccion
        
        # Estadísticas por sector
        stats_sector = df_dir.groupby('sector').agg({
            self.config.SENSOR_BASE: ['mean', 'std', 'count', 'min', 'max'],
            self.config.SENSOR_DIRECCION: 'mean'
        }).reset_index()
        
        # Aplanar columnas
        stats_sector.columns = [
            'sector', 'ws_mean', 'ws_std', 'count', 'ws_min', 'ws_max', 'wd_mean'
        ]
        
        # Calcular frecuencia y velocidad media ponderada
        total = stats_sector['count'].sum()
        stats_sector['frecuencia'] = stats_sector['count'] / total * 100
        stats_sector['angulo_centro'] = stats_sector['sector'] * 22.5 + 11.25
        
        # Ordenar por frecuencia
        stats_sector = stats_sector.sort_values('frecuencia', ascending=False)
        
        print(f"\n📊 Direcciones predominantes:")
        for i, row in stats_sector.head(3).iterrows():
            print(f"  • Sector {row['sector']} ({row['angulo_centro']:.1f}°): "
                  f"{row['frecuencia']:.1f}%, WS={row['ws_mean']:.2f} m/s")
        
        self.resultados['stats_sector'] = stats_sector
        return stats_sector
    
    def grafico_relacion_ws_wd(self):
        """Gráfico de relación WS vs WD"""
        print("\n📈 Generando gráfico de relación WS-WD...")
        
        df_dir = self.df_direccion
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 1. Scatter plot WS vs WD
        scatter = ax1.scatter(df_dir[self.config.SENSOR_DIRECCION], 
                             df_dir[self.config.SENSOR_BASE],
                             c=df_dir[self.config.SENSOR_BASE], 
                             cmap='viridis', alpha=0.6, s=10)
        
        ax1.set_xlabel('Dirección del viento [grados]', fontweight='bold')
        ax1.set_ylabel('Velocidad del viento [m/s]', fontweight='bold')
        ax1.set_title('a) Relación WS vs WD (raw)', fontweight='bold')
        
        ax1.set_xlim(0, 360)
        ax1.set_xticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
        ax1.set_xticklabels(['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW', 'N'])
        ax1.grid(True, alpha=0.3)
        
        plt.colorbar(scatter, ax=ax1, label='WS [m/s]')
        
        # 2. Boxplot por sector
        ax2.boxplot([df_dir[df_dir['sector'] == i][self.config.SENSOR_BASE].dropna() 
                    for i in range(16)], 
                   positions=range(16))
        
        ax2.set_xlabel('Sector direccional', fontweight='bold')
        ax2.set_ylabel('Velocidad del viento [m/s]', fontweight='bold')
        ax2.set_title('b) Distribución WS por sector', fontweight='bold')
        
        ax2.set_xticks(range(0, 16, 2))
        ax2.set_xticklabels([f'{i*22.5:.0f}°' for i in range(0, 16, 2)])
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle('4.4 Relación entre Velocidad y Dirección del Viento', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "4.4_relacion_ws_wd.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def grafico_encoding_circular_direccion(self):
        """Gráfico de encoding circular para dirección"""
        print("\n🌀 Generando gráfico de encoding circular para dirección...")
        
        df_dir = self.df_direccion
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Representación polar
        ax1 = axes[0, 0]
        ax1 = plt.subplot(2, 2, 1, projection='polar')
        
        # Muestra aleatoria para no saturar
        muestra = df_dir.sample(min(1000, len(df_dir)))
        
        scatter = ax1.scatter(muestra['wd_rad'], muestra[self.config.SENSOR_BASE],
                             c=muestra[self.config.SENSOR_BASE], cmap='viridis',
                             alpha=0.6, s=20)
        
        ax1.set_title('a) Representación polar WS-WD', fontweight='bold')
        ax1.grid(True)
        
        # 2. Scatter sin(WD) vs cos(WD)
        ax2 = axes[0, 1]
        scatter = ax2.scatter(df_dir['wd_sin'], df_dir['wd_cos'],
                             c=df_dir[self.config.SENSOR_BASE], cmap='viridis',
                             alpha=0.3, s=10)
        
        ax2.set_xlabel('sin(WD)', fontweight='bold')
        ax2.set_ylabel('cos(WD)', fontweight='bold')
        ax2.set_title('b) Encoding circular (sin, cos)', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Círculo unitario
        circle = plt.Circle((0, 0), 1, fill=False, linestyle='--', alpha=0.5)
        ax2.add_patch(circle)
        ax2.set_aspect('equal')
        
        plt.colorbar(scatter, ax=ax2, label='WS [m/s]')
        
        # 3. WS vs sin(WD)
        ax3 = axes[1, 0]
        ax3.scatter(df_dir['wd_sin'], df_dir[self.config.SENSOR_BASE],
                   alpha=0.3, s=10)
        ax3.set_xlabel('sin(WD)', fontweight='bold')
        ax3.set_ylabel('WS [m/s]', fontweight='bold')
        ax3.set_title('c) WS vs sin(WD)', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. WS vs cos(WD)
        ax4 = axes[1, 1]
        ax4.scatter(df_dir['wd_cos'], df_dir[self.config.SENSOR_BASE],
                   alpha=0.3, s=10)
        ax4.set_xlabel('cos(WD)', fontweight='bold')
        ax4.set_ylabel('WS [m/s]', fontweight='bold')
        ax4.set_title('d) WS vs cos(WD)', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle('4.4 Encoding Circular para Dirección (BEST PRACTICE ML)', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "4.4_encoding_circular_wd.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def calcular_correlaciones(self):
        """Calcular correlaciones entre WS y componentes direccionales"""
        print("\n📊 Calculando correlaciones...")
        
        df_dir = self.df_direccion
        
        # Matriz de correlación
        vars_corr = [self.config.SENSOR_BASE, 'wd_sin', 'wd_cos']
        if 'hour' in df_dir.columns:
            vars_corr.append('hour')
        if 'month' in df_dir.columns:
            vars_corr.append('month')
        
        correlaciones = df_dir[vars_corr].corr()
        
        print("\n🔗 Matriz de correlaciones:")
        print(correlaciones.round(3))
        
        # Correlaciones específicas
        corr_ws_sin = correlaciones.loc[self.config.SENSOR_BASE, 'wd_sin']
        corr_ws_cos = correlaciones.loc[self.config.SENSOR_BASE, 'wd_cos']
        
        print(f"\n📈 Correlación WS-sin(WD): {corr_ws_sin:.3f}")
        print(f"📈 Correlación WS-cos(WD): {corr_ws_cos:.3f}")
        
        self.resultados['correlaciones'] = correlaciones
        return correlaciones
    
    def generar_features_direccion(self):
        """Generar features de dirección para ML"""
        print("\n🔧 Generando features de dirección para ML...")
        
        df_dir = self.df_direccion
        
        features_direccion = pd.DataFrame(index=df_dir.index)
        
        # Features básicos
        features_direccion['wd_sin'] = df_dir['wd_sin']
        features_direccion['wd_cos'] = df_dir['wd_cos']
        
        # Features avanzados
        features_direccion['wd_quadrant'] = (df_dir[self.config.SENSOR_DIRECCION] // 90).astype(int)
        
        # Velocidad por cuadrante (normalizada)
        for quadrant in range(4):
            mask = features_direccion['wd_quadrant'] == quadrant
            if mask.any():
                mean_ws = df_dir.loc[mask, self.config.SENSOR_BASE].mean()
                features_direccion.loc[mask, 'ws_rel_quadrant'] = (
                    df_dir.loc[mask, self.config.SENSOR_BASE] / mean_ws
                )
        
        print(f"  ✓ Features creados: {len(features_direccion.columns)}")
        
        # Guardar features
        ruta_features = self.config.OUTPUT_DIR / "datos_ml_ready" / "features_direccion.parquet"
        features_direccion.to_parquet(ruta_features)
        
        print(f"  💾 Features guardados: {ruta_features}")
        
        self.resultados['features_direccion'] = features_direccion
        return features_direccion
    
    def generar_tabla_resultados(self):
        """Generar tabla con resultados de dirección"""
        print("\n💾 Guardando tablas de resultados...")
        
        # Guardar estadísticas por sector
        if 'stats_sector' in self.resultados:
            ruta_tabla = self.config.OUTPUT_DIR / "tablas" / "4.4_estadisticas_sector.csv"
            self.resultados['stats_sector'].to_csv(ruta_tabla, index=False, encoding='utf-8')
            print(f"  ✓ Estadísticas por sector: {ruta_tabla}")
        
        # Guardar correlaciones
        if 'correlaciones' in self.resultados:
            ruta_corr = self.config.OUTPUT_DIR / "tablas" / "4.4_correlaciones.csv"
            self.resultados['correlaciones'].to_csv(ruta_corr)
            print(f"  ✓ Matriz de correlaciones: {ruta_corr}")
        
        # Generar recomendaciones
        print("\n📋 RECOMENDACIONES PARA FEATURES DE DIRECCIÓN:")
        
        if 'correlaciones' in self.resultados:
            corr_sin = abs(self.resultados['correlaciones'].loc[
                self.config.SENSOR_BASE, 'wd_sin'
            ])
            corr_cos = abs(self.resultados['correlaciones'].loc[
                self.config.SENSOR_BASE, 'wd_cos'
            ])
            
            max_corr = max(corr_sin, corr_cos)
            
            if max_corr > 0.3:
                print(f"  ✅ DIRECCIÓN INFORMATIVA (corr = {max_corr:.3f})")
                print("     • Incluir features: wd_sin, wd_cos (encoding circular)")
                print("     • Considerar interacciones: dirección × hora")
                print("     • Modelos: tree-based con splits por dirección")
            elif max_corr > 0.15:
                print(f"  ⚠️  DIRECCIÓN MODERADAMENTE INFORMATIVA (corr = {max_corr:.3f})")
                print("     • Incluir encoding circular")
                print("     • Evaluar importancia en feature selection")
            else:
                print(f"  ℹ️  DIRECCIÓN POCO INFORMATIVA (corr = {max_corr:.3f})")
                print("     • Feature secundario")
                print("     • Focus en otras variables")
        
        # Advertencia sobre encoding
        print("\n⚠️  ADVERTENCIA TÉCNICA:")
        print("   • NO usar one-hot encoding para dirección (360 categorías)")
        print("   • NO usar encoding lineal (0° ≠ 360°)")
        print("   • SIEMPRE usar encoding circular: sin(WD) y cos(WD)")
        
        return self.resultados
    
    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo de dirección"""
        self.preparar_datos_direccion()
        self.calcular_estadisticas_sector()
        self.grafico_relacion_ws_wd()
        self.grafico_encoding_circular_direccion()
        self.calcular_correlaciones()
        self.generar_features_direccion()
        self.generar_tabla_resultados()
        
        return self.resultados