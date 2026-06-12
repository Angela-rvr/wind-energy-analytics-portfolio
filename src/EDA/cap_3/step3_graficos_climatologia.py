# src/EDA/cap_3/03_graficos_climatologia.py
"""
03_graficos_climatologia.py
Generación de gráficos para Capítulo 3
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import seaborn as sns
from windrose import WindroseAxes
from matplotlib import colormaps
import warnings
from matplotlib import colormaps
# Ignorar advertencias
warnings.filterwarnings('ignore')

try:
    from .config import Config
except ImportError:
    import config
    Config = config.Config

# Configuración de estilo
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class GraficosClimatologia:
    """Clase para generar todos los gráficos del Capítulo 3"""
    
    def __init__(self, resultados, ruta_graficos):
        self.resultados = resultados
        self.ruta_graficos = Path(ruta_graficos)
        self.ruta_graficos.mkdir(parents=True, exist_ok=True)
        
        # Configuración de colores
        self.colores = {
            'temperatura': '#FF6B6B',
            'presion': '#4ECDC4',
            'viento': '#45B7D1',
            'lluvia': '#96CEB4',
            'disponibilidad': '#FFEAA7'
        }
        
    def grafico_disponibilidad_anual(self):
        """3.1 Gráfico de disponibilidad anual"""
        print("Generando gráfico de disponibilidad anual...")
        
        datos = self.resultados['disponibilidad_anual']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Barras de disponibilidad
        bars = ax.bar(datos['año'].astype(str), datos['disponibilidad_%'], 
                     color=self.colores['disponibilidad'], edgecolor='black', alpha=0.7)
        
        # Línea de umbral 80%
        ax.axhline(y=80, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        ax.text(datos['año'].iloc[0], 82, 'Umbral 80%', color='red', fontweight='bold')
        
        # Etiquetas en barras
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Año', fontsize=12, fontweight='bold')
        ax.set_ylabel('Disponibilidad (%)', fontsize=12, fontweight='bold')
        ax.set_title('3.1 Disponibilidad Climatológica Anual - Estación DAVIS', 
                    fontsize=14, fontweight='bold', pad=20)
        
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)
        
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / '01_disponibilidad_anual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Guardado: {self.ruta_graficos / '01_disponibilidad_anual.png'}")
    
    def grafico_ciclo_temperatura_mensual(self):
        """3.2 Ciclo anual de temperatura"""
        print("Generando gráfico de ciclo de temperatura...")
        
        datos = self.resultados['ciclo_temperatura']
        meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Líneas principales
        ax.plot(meses, datos['temp_promedio_C'], marker='o', linewidth=3, 
               color=self.colores['temperatura'], label='Temperatura Promedio', markersize=8)
        
        ax.plot(meses, datos['temp_min_promedio_C'], marker='s', linewidth=2, 
               color='#FF9999', linestyle='--', label='Mínima Promedio', markersize=6)
        
        ax.plot(meses, datos['temp_max_promedio_C'], marker='^', linewidth=2, 
               color='#CC3333', linestyle='--', label='Máxima Promedio', markersize=6)
        
        # Área sombreada entre min y max
        ax.fill_between(meses, datos['temp_min_promedio_C'], datos['temp_max_promedio_C'],
                       alpha=0.2, color=self.colores['temperatura'])
        
        # Anotar amplitud térmica
        for i, mes in enumerate(meses):
            amplitud = datos['amplitud_termica_C'].iloc[i]
            ax.text(i, datos['temp_max_promedio_C'].iloc[i] + 0.5, 
                   f'{amplitud:.1f}°C', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlabel('Mes', fontsize=12, fontweight='bold')
        ax.set_ylabel('Temperatura (°C)', fontsize=12, fontweight='bold')
        ax.set_title('3.2 Ciclo Anual de Temperatura - Estación DAVIS', 
                    fontsize=14, fontweight='bold', pad=20)
        
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / '02_ciclo_temperatura_mensual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Guardado: {self.ruta_graficos / '02_ciclo_temperatura_mensual.png'}")
    
    def grafico_ciclo_presion_mensual(self):
        """3.3 Ciclo anual de presión"""
        print("Generando gráfico de ciclo de presión...")
        
        datos = self.resultados['ciclo_presion']
        meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Línea principal con barras de error
        ax.errorbar(meses, datos['presion_promedio_hPa'], 
                   yerr=datos['presion_std_hPa'], 
                   marker='o', linewidth=3, markersize=8,
                   color=self.colores['presion'], 
                   ecolor='black', elinewidth=1, capsize=5,
                   label='Presión Promedio ± 1σ')
        
        # Línea suavizada
        from scipy.ndimage import gaussian_filter1d
        presion_suavizada = gaussian_filter1d(datos['presion_promedio_hPa'], sigma=1)
        ax.plot(meses, presion_suavizada, '--', color='#2C7873', linewidth=2, 
               label='Tendencia (suavizada)')
        
        ax.set_xlabel('Mes', fontsize=12, fontweight='bold')
        ax.set_ylabel('Presión Atmosférica (hPa)', fontsize=12, fontweight='bold')
        ax.set_title('3.3 Ciclo Anual de Presión - Estación DAVIS', 
                    fontsize=14, fontweight='bold', pad=20)
        
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / '03_ciclo_presion_mensual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Guardado: {self.ruta_graficos / '03_ciclo_presion_mensual.png'}")
    
    def grafico_ciclo_viento_mensual(self):
        """3.4 Ciclo anual de viento (contexto)"""
        print("Generando gráfico de ciclo de viento...")
        
        datos = self.resultados['ciclo_viento']
        meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Gráfico de barras con línea
        bars = ax.bar(meses, datos['ws_promedio_ms'], 
                     color=self.colores['viento'], alpha=0.7,
                     edgecolor='black', linewidth=1)
        
        # Línea de tendencia
        ax.plot(meses, datos['ws_promedio_ms'], marker='o', linewidth=2,
               color='#2A4B8C', markersize=6, label='Velocidad Promedio')
        
        # Etiquetas en barras
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                   f'{height:.2f} m/s', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Mes', fontsize=12, fontweight='bold')
        ax.set_ylabel('Velocidad del Viento (m/s)', fontsize=12, fontweight='bold')
        ax.set_title('3.4 Ciclo Anual de Viento a 10m - Estación DAVIS\n(Contexto Climatológico, No Energético)', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # Nota importante
        ax.text(0.02, 0.98, '⚠️ NOTA: WS_10m_DAVIS NO representa el recurso a altura de buje',
               transform=ax.transAxes, fontsize=10, style='italic',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3),
               verticalalignment='top')
        
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / '04_ciclo_viento_mensual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Guardado: {self.ruta_graficos / '04_ciclo_viento_mensual.png'}")
    
    def grafico_rosa_vientos_climatologica(self):
        """3.5 Rosa de vientos climatológica"""
        print("Generando rosa de vientos climatológica...")
        
        datos_viento = self.resultados['datos_rosa_vientos']
        tabla_rosa = self.resultados['tabla_rosa']
        
        fig = plt.figure(figsize=(12, 10))
        
        # Crear rosa de vientos
        ax = WindroseAxes.from_ax(fig=fig)
        
        # Definir bins de velocidad
        bins = [0, 2, 4, 6, 8, 10, 12, 15, 20]
        
        # Graficar rosa de vientos
        ax.bar(datos_viento['WD_10m_DAVIS_Avg'], 
              datos_viento['WS_10m_DAVIS_Avg'], 
              normed=True, 
              bins=bins,
              nsector=16,  # 16 sectores = 22.5° cada uno
              cmap=colormaps.get_cmap('viridis'),
              edgecolor='black')
        
        ax.set_legend(title='Velocidad (m/s)', bbox_to_anchor=(1.1, 1))
        ax.set_title('3.5 Rosa de Vientos Climatológica - Estación DAVIS\nPeriodo Completo', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # Agregar texto con estadísticas
        stats_text = f"""
        Total registros: {len(datos_viento):,}
        Dirección predominante: {tabla_rosa.loc[tabla_rosa['frecuencia_porcentaje'].idxmax(), 'sector_grados_inicio']:.1f}°
        Frecuencia predominante: {tabla_rosa['frecuencia_porcentaje'].max():.1f}%
        Velocidad promedio: {datos_viento['WS_10m_DAVIS_Avg'].mean():.2f} m/s
        """
        
        plt.figtext(0.02, 0.02, stats_text, fontsize=9, 
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / '05_rosa_vientos_climatologica.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Guardado: {self.ruta_graficos / '05_rosa_vientos_climatologica.png'}")
    
    def grafico_ciclo_lluvia_mensual(self):
        """3.6 Precipitación y estacionalidad"""
        print("Generando gráfico de ciclo de lluvia...")
        
        datos = self.resultados['ciclo_lluvia']
        meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Barras de lluvia con colores según estación
        colores_barras = ['#5DADE2' if est == 'Seca' else '#3498DB' 
                         for est in datos['estacion']]
        
        bars = ax.bar(meses, datos['lluvia_promedio_mm'], 
                     color=colores_barras, alpha=0.8,
                     edgecolor='black', linewidth=1)
        
        # Línea de tendencia
        ax.plot(meses, datos['lluvia_promedio_mm'], marker='o', linewidth=2,
               color='#2C3E50', markersize=6, label='Lluvia Promedio')
        
        # Etiquetas en barras
        for bar in bars:
            height = bar.get_height()
            if height > 0:  # Solo etiquetar si hay lluvia
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                       f'{height:.1f} mm', ha='center', va='bottom', fontsize=9)
        
        # Línea de mediana
        mediana = datos['lluvia_promedio_mm'].median()
        ax.axhline(y=mediana, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        ax.text(0, mediana + 1, f'Mediana: {mediana:.1f} mm', 
               color='red', fontweight='bold')
        
        ax.set_xlabel('Mes', fontsize=12, fontweight='bold')
        ax.set_ylabel('Precipitación Acumulada (mm)', fontsize=12, fontweight='bold')
        ax.set_title('3.6 Ciclo Anual de Precipitación - Estación DAVIS', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # Leyenda personalizada
        seca_patch = mpatches.Patch(color='#5DADE2', label='Estación Seca')
        lluviosa_patch = mpatches.Patch(color='#3498DB', label='Estación Lluviosa')
        ax.legend(handles=[seca_patch, lluviosa_patch], loc='upper right')
        
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / '06_ciclo_lluvia_mensual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Guardado: {self.ruta_graficos / '06_ciclo_lluvia_mensual.png'}")
    
    def grafico_scatter_ws_temperatura(self):
        """3.7 Scatter plot: WS vs Temperatura"""
        print("Generando scatter plot WS vs Temperatura...")
        
        datos = self.resultados['relaciones_clima_viento']['datos_relaciones']
        regresion = self.resultados['relaciones_clima_viento']['regresion_temp']
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Scatter plot con densidad de puntos
        scatter = ax.scatter(datos['TEMP_10m_DAVIS_Avg'], datos['WS_10m_DAVIS_Avg'],
                           c=datos.index.month, alpha=0.6, s=10, cmap='viridis',
                           edgecolors='none')
        
        # Línea de regresión si existe
        if regresion:
            x_range = np.linspace(datos['TEMP_10m_DAVIS_Avg'].min(), 
                                 datos['TEMP_10m_DAVIS_Avg'].max(), 100)
            y_pred = regresion['pendiente'] * x_range + regresion['intercepto']
            
            ax.plot(x_range, y_pred, 'r-', linewidth=3, 
                   label=f'Regresión (R² = {regresion["r_cuadrado"]:.3f})')
            
            # Texto con ecuación
            eq_text = f'y = {regresion["pendiente"]:.3f}x + {regresion["intercepto"]:.3f}'
            ax.text(0.05, 0.95, eq_text, transform=ax.transAxes, fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Barras de color para meses
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Mes del año', fontsize=10)
        
        ax.set_xlabel('Temperatura (°C)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Velocidad del Viento (m/s)', fontsize=12, fontweight='bold')
        ax.set_title('3.7 Relación Clima-Viento: WS vs Temperatura', 
                    fontsize=14, fontweight='bold', pad=20)
        
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / '07_scatter_ws_temperatura.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Guardado: {self.ruta_graficos / '07_scatter_ws_temperatura.png'}")
    
    def grafico_scatter_ws_presion(self):
        """3.7 Scatter plot: WS vs Presión"""
        print("Generando scatter plot WS vs Presión...")
        
        datos = self.resultados['relaciones_clima_viento']['datos_relaciones']
        regresion = self.resultados['relaciones_clima_viento']['regresion_pres']
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Scatter plot con densidad de puntos (hexbin para muchos puntos)
        hb = ax.hexbin(datos['PRES_10m_DAVIS_Avg'], datos['WS_10m_DAVIS_Avg'],
                      gridsize=50, cmap='YlOrRd', mincnt=1)
        
        # Barra de color para densidad
        cbar = plt.colorbar(hb, ax=ax)
        cbar.set_label('Densidad de puntos', fontsize=10)
        
        # Línea de regresión si existe
        if regresion:
            x_range = np.linspace(datos['PRES_10m_DAVIS_Avg'].min(), 
                                 datos['PRES_10m_DAVIS_Avg'].max(), 100)
            y_pred = regresion['pendiente'] * x_range + regresion['intercepto']
            
            ax.plot(x_range, y_pred, 'b-', linewidth=3, 
                   label=f'Regresión (R² = {regresion["r_cuadrado"]:.3f})')
            
            # Texto con ecuación
            eq_text = f'y = {regresion["pendiente"]:.3f}x + {regresion["intercepto"]:.3f}'
            ax.text(0.05, 0.95, eq_text, transform=ax.transAxes, fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('Presión Atmosférica (hPa)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Velocidad del Viento (m/s)', fontsize=12, fontweight='bold')
        ax.set_title('3.7 Relación Clima-Viento: WS vs Presión', 
                    fontsize=14, fontweight='bold', pad=20)
        
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / '08_scatter_ws_presion.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Guardado: {self.ruta_graficos / '08_scatter_ws_presion.png'}")
    
    def generar_todos_graficos(self):
        """Generar todos los gráficos del Capítulo 3"""
        print("\n" + "=" * 60)
        print("GENERACIÓN DE GRÁFICOS - CAPÍTULO 3")
        print("=" * 60)
        
        self.grafico_disponibilidad_anual()
        self.grafico_ciclo_temperatura_mensual()
        self.grafico_ciclo_presion_mensual()
        self.grafico_ciclo_viento_mensual()
        self.grafico_rosa_vientos_climatologica()
        self.grafico_ciclo_lluvia_mensual()
        self.grafico_scatter_ws_temperatura()
        self.grafico_scatter_ws_presion()
        
        print("\n" + "=" * 60)
        print("GRÁFICOS COMPLETADOS")
        print("=" * 60)
        
        # Crear collage de gráficos
        self.crear_collage_graficos()

    def crear_collage_graficos(self):
        """Crear collage con todos los gráficos principales"""
        print("\nCreando collage de gráficos...")
        
        import matplotlib.image as mpimg
        
        # Lista de gráficos a incluir en el collage
        graficos_principales = [
            '02_ciclo_temperatura_mensual.png',
            '04_ciclo_viento_mensual.png',
            '05_rosa_vientos_climatologica.png',
            '06_ciclo_lluvia_mensual.png'
        ]
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for i, nombre_grafico in enumerate(graficos_principales):
            ruta_grafico = self.ruta_graficos / nombre_grafico
            if ruta_grafico.exists():
                img = mpimg.imread(ruta_grafico)
                axes[i].imshow(img)
                axes[i].axis('off')
                # Extraer título del nombre del archivo
                titulo = nombre_grafico.split('_', 1)[1].replace('.png', '').replace('_', ' ').title()
                axes[i].set_title(titulo, fontsize=10, fontweight='bold')
        
        plt.suptitle('RESUMEN VISUAL - CAPÍTULO 3: CLIMATOLOGÍA DEL SITIO', 
                    fontsize=16, fontweight='bold', y=0.95)
        plt.tight_layout()
        plt.savefig(self.ruta_graficos / 'collage_capitulo3.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Collage creado: {self.ruta_graficos / 'collage_capitulo3.png'}")

# --- BLOQUE PRINCIPAL AJUSTADO ---
if __name__ == "__main__":
    Config.setup_directories()
    
    # Intentar cargar resultados desde los CSVs generados anteriormente
    print(f"Buscando tablas en: {Config.OUTPUTS_REPORT_DIR}")
    resultados_cargados = {}
    
    tablas_requeridas = {
        'disponibilidad_anual': 'disponibilidad_anual.csv',
        'ciclo_temperatura': 'ciclo_temperatura.csv',
        'ciclo_lluvia': 'ciclo_lluvia.csv'
    }
    
    for clave, archivo in tablas_requeridas.items():
        ruta = Config.OUTPUTS_REPORT_DIR / archivo
        if ruta.exists():
            resultados_cargados[clave] = pd.read_csv(ruta, index_col=0)
            
    # Especial: Datos para rosa de vientos (vienen del parquet filtrado)
    if Config.RUTA_DATOS_FILTRADOS.exists():
        df_full = pd.read_parquet(Config.RUTA_DATOS_FILTRADOS)
        resultados_cargados['datos_rosa_vientos'] = df_full.dropna(subset=['WS_10m_DAVIS_Avg', 'WD_10m_DAVIS_Avg'])

    if not resultados_cargados:
        print("No se encontraron datos para graficar. Ejecuta primero el script 02.")
    else:
        generador = GraficosClimatologia(resultados_cargados, Config.OUTPUTS_REPORT_DIR)
        generador.generar_todos_graficos()