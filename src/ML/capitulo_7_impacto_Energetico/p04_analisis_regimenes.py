"""
04_analisis_regimenes.py
7.4 Análisis por regímenes de viento
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap7

class AnalisisRegimenes:
    """7.4 Análisis por regímenes de viento"""
    
    def __init__(self, resultados_energia):
        self.resultados_energia = resultados_energia
        self.config = ConfigCap7
        self.regimenes = {}
        
    def clasificar_regimenes(self):
        """Clasificar datos por régimen de viento"""
        print("\n" + "="*70)
        print("7.4 ANÁLISIS POR REGÍMENES DE VIENTO")
        print("="*70)
        
        print("\n🌬️ Clasificando por régimen de viento...")
        print("   • Bajo: WS < 5 m/s")
        print("   • Medio: 5 ≤ WS < 10 m/s")
        print("   • Alto: WS ≥ 10 m/s")
        print("   • Cortado: WS ≥ 25 m/s (turbina se para)")
        
        regimenes_modelos = {}
        
        for model_name, datos in self.resultados_energia.items():
            print(f"\n   📊 Procesando {model_name}...")
            
            df = datos['df'].copy()
            
            # Clasificar por régimen usando ws_real
            if 'ws_real_mps' not in df.columns:
                # Cargar datos de potencia para obtener ws
                potencia_path = self.config.OUTPUT_DIR / "datos_intermedios" / f"7.1_potencia_{model_name}.parquet"
                if potencia_path.exists():
                    df_potencia = pd.read_parquet(potencia_path)
                    df['ws_real_mps'] = df_potencia['ws_real_mps']
                else:
                    print(f"      ⚠️  No se encontró ws_real para {model_name}")
                    continue
            
            # Aplicar clasificación
            df['regimen'] = df['ws_real_mps'].apply(self.config.get_ws_regime)
            
            # Calcular métricas por régimen
            metricas_regimen = {}
            for regimen in ['bajo', 'medio', 'alto', 'cortado']:
                df_regimen = df[df['regimen'] == regimen]
                
                if len(df_regimen) > 0:
                    # Energía
                    e_real = df_regimen['e_real_kwh'].sum()
                    e_pred = df_regimen['e_pred_kwh'].sum()
                    e_error = e_pred - e_real
                    e_error_porc = (e_error / e_real * 100) if e_real > 0 else np.nan
                    
                    # Potencia promedio
                    p_real_mean = df_regimen['p_real_kw'].mean()
                    p_pred_mean = df_regimen['p_pred_mean_kw'] if 'p_pred_mean_kw' in df_regimen.columns else df_regimen['p_pred_kw'].mean()
                    
                    # Error de potencia
                    p_error_mean = df_regimen['p_error_kw'].mean()
                    p_mae = np.abs(df_regimen['p_error_kw']).mean()
                    p_rmse = np.sqrt(np.mean(df_regimen['p_error_kw'] ** 2))
                    
                    # Tiempo en régimen
                    horas_regimen = len(df_regimen) * self.config.TIME_STEP_HOURS
                    
                    metricas_regimen[regimen] = {
                        'e_real_kwh': e_real,
                        'e_pred_kwh': e_pred,
                        'e_error_kwh': e_error,
                        'e_error_porcentaje': e_error_porc,
                        'p_real_mean_kw': p_real_mean,
                        'p_pred_mean_kw': p_pred_mean,
                        'p_error_mean_kw': p_error_mean,
                        'p_mae_kw': p_mae,
                        'p_rmse_kw': p_rmse,
                        'horas': horas_regimen,
                        'n_muestras': len(df_regimen),
                        'porcentaje_tiempo': (len(df_regimen) / len(df)) * 100,
                        'ws_promedio': df_regimen['ws_real_mps'].mean()
                    }
                    
                    print(f"      • {regimen.upper()}: {len(df_regimen):,} muestras "
                          f"({metricas_regimen[regimen]['porcentaje_tiempo']:.1f}%), "
                          f"Energía: {e_real/1000:,.1f} MWh")
                else:
                    # Inicializar métricas vacías para regímenes sin datos
                    metricas_regimen[regimen] = {
                        'e_real_kwh': 0, 'e_pred_kwh': 0, 'e_error_kwh': 0,
                        'e_error_porcentaje': 0, 'p_real_mean_kw': 0, 'p_pred_mean_kw': 0,
                        'p_error_mean_kw': 0, 'p_mae_kw': 0, 'p_rmse_kw': 0,
                        'horas': 0, 'n_muestras': 0, 'porcentaje_tiempo': 0, 'ws_promedio': 0
                    }
            
            regimenes_modelos[model_name] = {
                'df': df,
                'metricas_regimen': metricas_regimen,
                'estadisticas_globales': {
                    'total_horas': len(df) * self.config.TIME_STEP_HOURS,
                    'total_muestras': len(df),
                    'ws_promedio_global': df['ws_real_mps'].mean()
                }
            }
        
        self.regimenes = regimenes_modelos
        return regimenes_modelos
    
    def grafico_energia_por_regimen(self):
        """Gráfico de energía por régimen de viento"""
        print("\n📈 Generando gráfico de energía por régimen...")
        
        if not self.regimenes:
            print("   ❌ No hay datos clasificados por régimen")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        regimenes = ['bajo', 'medio', 'alto', 'cortado']
        regimenes_labels = ['Bajo (<5 m/s)', 'Medio (5-10 m/s)', 'Alto (≥10 m/s)', 'Cortado (≥25 m/s)']
        
        # Preparar datos para gráficos
        datos_graficos = {regimen: {'real': [], 'pred': [], 'modelos': []} 
                         for regimen in regimenes}
        
        for model_name, datos in self.regimenes.items():
            for regimen in regimenes:
                metricas = datos['metricas_regimen'].get(regimen, {})
                # Usar .get y default 0 para evitar errores de índice
                e_real_mwh = metricas.get('e_real_kwh', 0) / 1000
                e_pred_mwh = metricas.get('e_pred_kwh', 0) / 1000
                
                datos_graficos[regimen]['real'].append(e_real_mwh)
                datos_graficos[regimen]['pred'].append(e_pred_mwh)
                datos_graficos[regimen]['modelos'].append(
                    self.config.MODEL_NAMES.get(model_name, model_name)
                )
        
        # Gráfico 1: Energía real por régimen
        ax1 = axes[0, 0]
        x_pos = np.arange(len(regimenes))
        width = 0.25
        
        # CORRECCIÓN: Manejo seguro de listas vacías
        real_data = []
        for r in regimenes:
            lista_real = datos_graficos[r]['real']
            real_data.append(lista_real[0] if len(lista_real) > 0 else 0)

        ax1.bar(x_pos - width, real_data, width, label='Energía Real', 
                color='blue', alpha=0.7)
        
        # Promedio de predicciones
        pred_data = []
        for r in regimenes:
            lista_pred = datos_graficos[r]['pred']
            pred_data.append(np.mean(lista_pred) if len(lista_pred) > 0 else 0)
        
        ax1.bar(x_pos, pred_data, width, label='Energía Predicha (promedio)',
               color='orange', alpha=0.7)
        
        ax1.set_xlabel('Regimen de Viento', fontweight='bold')
        ax1.set_ylabel('Energía [MWh]', fontweight='bold')
        ax1.set_title('a) Energía Total por Régimen', fontweight='bold')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(regimenes_labels, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Gráfico 2: Porcentaje de tiempo por régimen
        ax2 = axes[0, 1]
        
        # CORRECCIÓN: Acceso seguro al primer modelo disponible
        primer_modelo = list(self.regimenes.keys())[0]
        porcentaje_tiempo = []
        for r in regimenes:
            p = self.regimenes[primer_modelo]['metricas_regimen'].get(r, {}).get('porcentaje_tiempo', 0)
            porcentaje_tiempo.append(p)
        
        bars = ax2.bar(x_pos, porcentaje_tiempo, color='green', alpha=0.7)
        ax2.set_xlabel('Regimen de Viento', fontweight='bold')
        ax2.set_ylabel('Porcentaje de Tiempo [%]', fontweight='bold')
        ax2.set_title('b) Distribución Temporal por Régimen', fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(regimenes_labels, rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, porcentaje in zip(bars, porcentaje_tiempo):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{porcentaje:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # Gráfico 3: Error energético por régimen
        ax3 = axes[1, 0]
        error_data = []
        for r in regimenes:
            errors = []
            for m in self.regimenes.keys():
                e_kwh = self.regimenes[m]['metricas_regimen'].get(r, {}).get('e_error_kwh', 0)
                errors.append(e_kwh / 1000)
            error_data.append(np.mean(errors) if errors else 0)
        
        colors = ['red' if e > 0 else 'blue' for e in error_data]
        ax3.bar(x_pos, error_data, color=colors, alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Regimen de Viento', fontweight='bold')
        ax3.set_ylabel('Error Energético [MWh]', fontweight='bold')
        ax3.set_title('c) Error Energético por Régimen', fontweight='bold')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(regimenes_labels, rotation=45)
        ax3.axhline(y=0, color='black', linewidth=0.8)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Gráfico 4: Contribución energética
        ax4 = axes[1, 1]
        total_energia = sum(real_data)
        if total_energia > 0:
            contribucion_porc = [(e / total_energia * 100) for e in real_data]
            ax4.pie(contribucion_porc, labels=regimenes_labels, autopct='%1.1f%%',
                   colors=['lightblue', 'lightgreen', 'gold', 'lightcoral'])
            ax4.set_title('d) Contribución Energética por Régimen', fontweight='bold')
        
        plt.suptitle('7.4 Análisis por Regímenes de Viento', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.4_analisis_regimenes.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    # ... (Resto de métodos: grafico_boxplot_error_por_regimen, generar_tabla_regimenes, guardar_resultados se mantienen igual) ...

    def grafico_boxplot_error_por_regimen(self):
        """Boxplot del error por régimen de viento"""
        print("\n📊 Generando boxplot de error por régimen...")
        
        if not self.regimenes:
            print("   ❌ No hay datos clasificados por régimen")
            return
        
        n_modelos = len(self.regimenes)
        fig, axes = plt.subplots(1, n_modelos, figsize=(5 * n_modelos, 6), squeeze=False)
        axes = axes.flatten()
        
        regimenes = ['bajo', 'medio', 'alto']
        
        for idx, (model_name, datos) in enumerate(self.regimenes.items()):
            ax = axes[idx]
            box_data = []
            labels = []
            
            for regimen in regimenes:
                df_reg = datos['df'][datos['df']['regimen'] == regimen]
                if len(df_reg) > 0 and 'p_error_kw' in df_reg.columns:
                    sample_size = min(1000, len(df_reg))
                    errors = df_reg['p_error_kw'].sample(sample_size, random_state=42)
                    box_data.append(errors)
                    labels.append(regimen.upper())
            
            if box_data:
                bp = ax.boxplot(box_data, labels=labels, patch_artist=True)
                colors = ['lightblue', 'lightgreen', 'gold']
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                
                model_label = self.config.MODEL_NAMES.get(model_name, model_name)
                ax.set_title(f'{model_label}', fontweight='bold')
                ax.set_ylabel('Error de Potencia [kW]')
                ax.axhline(y=0, color='red', linestyle='--', linewidth=1)
        
        plt.tight_layout()
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.4_boxplot_error_regimen.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ Gráfico guardado: {ruta_grafico}")
        return fig

    def generar_tabla_regimenes(self):
        """Generar tabla resumen por régimen"""
        filas = []
        for model_name, datos in self.regimenes.items():
            for regimen, metricas in datos['metricas_regimen'].items():
                if metricas.get('n_muestras', 0) >= 0:
                    filas.append({
                        'Modelo': self.config.MODEL_NAMES.get(model_name, model_name),
                        'Regimen': regimen.upper(),
                        'Energía Real [MWh]': metricas['e_real_kwh'] / 1000,
                        'Error %': metricas['e_error_porcentaje'],
                        '% Tiempo': metricas['porcentaje_tiempo']
                    })
        
        df_regimenes = pd.DataFrame(filas)
        ruta_tabla = self.config.OUTPUT_DIR / "tablas" / "7.4_analisis_regimenes.csv"
        df_regimenes.to_csv(ruta_tabla, index=False)
        return df_regimenes

    def guardar_resultados(self):
        """Guardar resultados de análisis por régimen"""
        import json
        datos_json = {m: {'metricas_regimen': d['metricas_regimen']} for m, d in self.regimenes.items()}
        ruta_json = self.config.OUTPUT_DIR / "tablas" / "7.4_regimenes_detallado.json"
        with open(ruta_json, 'w', encoding='utf-8') as f:
            json.dump(datos_json, f, indent=2, default=str)
        self.generar_tabla_regimenes()
        return ruta_json

    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo por régimen"""
        self.clasificar_regimenes()
        self.grafico_energia_por_regimen()
        self.grafico_boxplot_error_por_regimen()
        self.guardar_resultados()
        return self.regimenes