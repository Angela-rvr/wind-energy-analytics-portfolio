"""
03_metricas_energeticas.py
7.3 Impacto del error de pronóstico
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap7

class MetricasEnergeticas:
    """7.3 Métricas energéticas del error de pronóstico"""
    
    def __init__(self, resultados_energia):
        self.resultados_energia = resultados_energia
        self.config = ConfigCap7
        self.metricas = {}
        
    def calcular_metricas_energeticas(self):
        """Calcular métricas energéticas para cada modelo"""
        print("\n" + "="*70)
        print("7.3 MÉTRICAS ENERGÉTICAS")
        print("="*70)
        
        print("\n📊 Calculando métricas energéticas...")
        print("   • MAEₑ: Error absoluto medio energético")
        print("   • RMSEₑ: Raíz del error cuadrático medio energético")
        print("   • BIASₑ: Sesgo energético")
        print("   • Error %: Error relativo total")
        
        metricas_modelos = {}
        
        for model_name, datos in self.resultados_energia.items():
            print(f"\n   🔧 {model_name}...")
            
            df = datos['df']
            
            # Métricas energéticas instantáneas
            e_error = df['e_error_kwh']
            e_error_abs = np.abs(e_error)
            
            # MAEₑ (Error absoluto medio energético)
            mae_e = e_error_abs.mean()
            
            # RMSEₑ (Raíz del error cuadrático medio energético)
            rmse_e = np.sqrt(np.mean(e_error ** 2))
            
            # BIASₑ (Sesgo energético)
            bias_e = e_error.mean()
            
            # Error porcentual total
            total_real = df['e_real_kwh'].sum()
            total_pred = df['e_pred_kwh'].sum()
            error_porcentual = ((total_pred - total_real) / total_real * 100) if total_real > 0 else np.nan
            
            # Métricas por mes
            df['mes'] = df.index.month
            metricas_mensuales = {}
            
            for mes in range(1, 13):
                df_mes = df[df['mes'] == mes]
                if len(df_mes) > 0:
                    e_real_mes = df_mes['e_real_kwh'].sum()
                    e_pred_mes = df_mes['e_pred_kwh'].sum()
                    error_mes = e_pred_mes - e_real_mes
                    error_porc_mes = (error_mes / e_real_mes * 100) if e_real_mes > 0 else np.nan
                    
                    metricas_mensuales[mes] = {
                        'e_real_kwh': e_real_mes,
                        'e_pred_kwh': e_pred_mes,
                        'error_kwh': error_mes,
                        'error_porcentaje': error_porc_mes
                    }
            
            # Métricas por rango de velocidad
            metricas_por_ws = self._calcular_metricas_por_ws(df, model_name)
            
            metricas_modelos[model_name] = {
                'mae_e_kwh': mae_e,
                'rmse_e_kwh': rmse_e,
                'bias_e_kwh': bias_e,
                'error_porcentual': error_porcentual,
                'metricas_mensuales': metricas_mensuales,
                'metricas_por_ws': metricas_por_ws,
                'estadisticas_error': {
                    'min_error': e_error.min(),
                    'max_error': e_error.max(),
                    'std_error': e_error.std(),
                    'q25_error': e_error.quantile(0.25),
                    'q50_error': e_error.median(),
                    'q75_error': e_error.quantile(0.75)
                }
            }
            
            print(f"     • MAEₑ: {mae_e:.2f} kWh")
            print(f"     • RMSEₑ: {rmse_e:.2f} kWh")
            print(f"     • BIASₑ: {bias_e:.2f} kWh")
            print(f"     • Error %: {error_porcentual:.2f}%")
        
        self.metricas = metricas_modelos
        return metricas_modelos
    
    def _calcular_metricas_por_ws(self, df, model_name):
        """Calcular métricas por rango de velocidad del viento"""
        # Usar ws_real para clasificación
        if 'ws_real_mps' not in df.columns:
            # Intentar cargar desde datos de potencia si no está presente
            potencia_path = self.config.OUTPUT_DIR / "datos_intermedios" / f"7.1_potencia_{model_name}.parquet"
            if potencia_path.exists():
                df_potencia = pd.read_parquet(potencia_path)
                df['ws_real_mps'] = df_potencia['ws_real_mps']
            else:
                return {}
        
        # Crear bins de velocidad
        ws_bins = [0, 2, 4, 6, 8, 10, 12, 15, 20, np.inf]
        ws_labels = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-12', '12-15', '15-20', '20+']
        
        df['ws_bin'] = pd.cut(df['ws_real_mps'], bins=ws_bins, labels=ws_labels)
        
        metricas_por_bin = {}
        for bin_label in ws_labels:
            df_bin = df[df['ws_bin'] == bin_label]
            if len(df_bin) > 0:
                e_real_bin = df_bin['e_real_kwh'].sum()
                e_pred_bin = df_bin['e_pred_kwh'].sum()
                error_bin = e_pred_bin - e_real_bin
                error_porc_bin = (error_bin / e_real_bin * 100) if e_real_bin > 0 else np.nan
                
                metricas_por_bin[bin_label] = {
                    'e_real_kwh': e_real_bin,
                    'e_pred_kwh': e_pred_bin,
                    'error_kwh': error_bin,
                    'error_porcentaje': error_porc_bin,
                    'n_muestras': len(df_bin),
                    'ws_promedio': df_bin['ws_real_mps'].mean() if 'ws_real_mps' in df_bin.columns else np.nan
                }
        
        return metricas_por_bin
    
    def grafico_histograma_error(self):
        """Gráfico histograma del error energético"""
        print("\n📈 Generando histograma de error energético...")
        
        if not self.metricas:
            print("  ❌ No hay métricas calculadas")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, (model_name, metricas) in enumerate(self.metricas.items()):
            if idx >= 3:
                break
                
            ax = axes[idx]
            
            # Obtener datos de error
            datos_energia = self.resultados_energia[model_name]['df']
            e_error = datos_energia['e_error_kwh']
            
            # Histograma
            ax.hist(e_error, bins=50, edgecolor='black', alpha=0.7,
                   color=self.config.MODEL_COLORS.get(model_name, 'gray'))
            
            # Líneas verticales
            ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
            ax.axvline(x=e_error.mean(), color='red', linestyle='--', 
                      linewidth=2, label=f'Media: {e_error.mean():.1f} kWh')
            
            # Configurar
            model_label = self.config.MODEL_NAMES.get(model_name, model_name)
            ax.set_xlabel('Error Energético [kWh]', fontweight='bold')
            ax.set_ylabel('Frecuencia', fontweight='bold')
            ax.set_title(f'Distribución Error - {model_label}', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Estadísticas en gráfico
            stats_text = f"""Estadísticas:
            Media: {e_error.mean():.1f} kWh
            Std: {e_error.std():.1f} kWh
            Min: {e_error.min():.1f} kWh
            Max: {e_error.max():.1f} kWh
            """
            
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=8,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.suptitle('7.3 Distribución del Error Energético por Modelo', 
                    fontsize=16, fontweight='bold', y=1.05)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.3_histograma_error.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def grafico_error_mensual(self):
        """Gráfico del error energético mensual"""
        print("\n📊 Generando gráfico de error mensual...")
        
        if not self.metricas:
            print("  ❌ No hay métricas calculadas")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        meses_nombre = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
                       'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        # Gráfico 1: Error absoluto mensual
        ax1 = axes[0]
        
        for model_name, metricas in self.metricas.items():
            errores_mensuales = []
            for mes in range(1, 13):
                if mes in metricas['metricas_mensuales']:
                    error = abs(metricas['metricas_mensuales'][mes]['error_kwh'] / 1000)  # MWh
                    errores_mensuales.append(error)
                else:
                    errores_mensuales.append(np.nan)
            
            color = self.config.MODEL_COLORS.get(model_name, 'gray')
            label = self.config.MODEL_NAMES.get(model_name, model_name)
            
            ax1.plot(meses_nombre, errores_mensuales, 'o-', color=color, 
                    linewidth=2, markersize=6, label=label)
        
        ax1.set_xlabel('Mes', fontweight='bold')
        ax1.set_ylabel('Error Absoluto [MWh]', fontweight='bold')
        ax1.set_title('Error Energético Mensual Absoluto', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Gráfico 2: Error porcentual mensual
        ax2 = axes[1]
        
        for model_name, metricas in self.metricas.items():
            errores_porc = []
            for mes in range(1, 13):
                if mes in metricas['metricas_mensuales']:
                    error_porc = metricas['metricas_mensuales'][mes]['error_porcentaje']
                    errores_porc.append(error_porc if not pd.isna(error_porc) else 0)
                else:
                    errores_porc.append(np.nan)
            
            color = self.config.MODEL_COLORS.get(model_name, 'gray')
            label = self.config.MODEL_NAMES.get(model_name, model_name)
            
            ax2.plot(meses_nombre, errores_porc, 'o-', color=color,
                    linewidth=2, markersize=6, label=label)
        
        ax2.set_xlabel('Mes', fontweight='bold')
        ax2.set_ylabel('Error Porcentual [%]', fontweight='bold')
        ax2.set_title('Error Energético Mensual Porcentual', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        
        plt.suptitle('7.3 Análisis Mensual del Error Energético', 
                    fontsize=16, fontweight='bold', y=1.05)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.3_error_mensual.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def grafico_error_por_ws(self):
        """Gráfico del error energético por rango de velocidad"""
        print("\n🌬️ Generando gráfico de error por velocidad...")
        
        if not self.metricas:
            print("  ❌ No hay métricas calculadas")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        ws_labels = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-12', '12-15', '15-20', '20+']
        x_pos = np.arange(len(ws_labels))
        
        for idx, (model_name, metricas) in enumerate(self.metricas.items()):
            if idx >= 3:
                break
                
            ax = axes[idx]
            
            if 'metricas_por_ws' not in metricas:
                continue
            
            errores = []
            for bin_label in ws_labels:
                if bin_label in metricas['metricas_por_ws']:
                    error = metricas['metricas_por_ws'][bin_label]['error_kwh'] / 1000  # MWh
                    errores.append(error)
                else:
                    errores.append(0)
            
            color = self.config.MODEL_COLORS.get(model_name, 'gray')
            bars = ax.bar(x_pos, errores, color=color, alpha=0.7, edgecolor='black')
            
            # Configurar
            model_label = self.config.MODEL_NAMES.get(model_name, model_name)
            ax.set_xlabel('Rango de Velocidad [m/s]', fontweight='bold')
            ax.set_ylabel('Error Energético [MWh]', fontweight='bold')
            ax.set_title(f'Error por Velocidad - {model_label}', fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(ws_labels, rotation=45)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax.grid(True, alpha=0.3, axis='y')
            
            # Añadir valores en barras
            for bar, error in zip(bars, errores):
                if abs(error) > 0.1:  # Solo mostrar si es significativo
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, 
                           height + (0.01 * max(errores)),
                           f'{error:.1f}', ha='center', va='bottom', fontsize=8)
        
        plt.suptitle('7.3 Error Energético por Rango de Velocidad del Viento', 
                    fontsize=16, fontweight='bold', y=1.05)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.3_error_por_ws.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def generar_tabla_metricas(self):
        """Generar tabla resumen de métricas energéticas"""
        print("\n📋 Generando tabla de métricas energéticas...")
        
        if not self.metricas:
            print("  ❌ No hay métricas calculadas")
            return None
        
        # Crear DataFrame con métricas
        filas = []
        for model_name, metricas in self.metricas.items():
            fila = {
                'Modelo': self.config.MODEL_NAMES.get(model_name, model_name),
                'MAEₑ [kWh]': metricas['mae_e_kwh'],
                'RMSEₑ [kWh]': metricas['rmse_e_kwh'],
                'BIASₑ [kWh]': metricas['bias_e_kwh'],
                'Error %': metricas['error_porcentual'],
                'Error Min [kWh]': metricas['estadisticas_error']['min_error'],
                'Error Max [kWh]': metricas['estadisticas_error']['max_error'],
                'Error Std [kWh]': metricas['estadisticas_error']['std_error']
            }
            filas.append(fila)
        
        df_metricas = pd.DataFrame(filas)
        
        # Guardar como CSV
        ruta_tabla = self.config.OUTPUT_DIR / "tablas" / "7.3_metricas_energeticas.csv"
        df_metricas.to_csv(ruta_tabla, index=False, encoding='utf-8')
        
        # Guardar también como Excel para mejor formato
        try:
            ruta_excel = self.config.OUTPUT_DIR / "tablas" / "7.3_metricas_energeticas.xlsx"
            with pd.ExcelWriter(ruta_excel, engine='openpyxl') as writer:
                df_metricas.to_excel(writer, sheet_name='Métricas', index=False)
                
                # Formatear
                worksheet = writer.sheets['Métricas']
                for column in df_metricas.columns:
                    column_width = max(df_metricas[column].astype(str).map(len).max(), len(column))
                    col_idx = df_metricas.columns.get_loc(column)
                    worksheet.column_dimensions[chr(65 + col_idx)].width = column_width + 2
                
                print(f"  ✓ Excel: {ruta_excel}")
        except Exception as e:
            print(f"  ⚠️  No se pudo guardar Excel: {e}")
        
        print(f"  ✓ CSV: {ruta_tabla}")
        
        # Mostrar tabla en consola
        print("\n" + "="*90)
        print("TABLA 7.3 - MÉTRICAS ENERGÉTICAS")
        print("="*90)
        print(df_metricas.to_string(index=False))
        print("="*90)
        
        return df_metricas
    
    def guardar_resultados(self):
        """Guardar resultados de métricas energéticas"""
        print("\n💾 Guardando métricas energéticas...")
        
        # Guardar métricas detalladas en JSON
        import json
        
        ruta_metricas = self.config.OUTPUT_DIR / "tablas" / "7.3_metricas_detalladas.json"
        with open(ruta_metricas, 'w', encoding='utf-8') as f:
            # Convertir numpy types a Python types para JSON
            def convert(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif pd.isna(obj):
                    return None
                return obj
            
            json.dump(self.metricas, f, indent=2, default=convert)
        
        print(f"  ✓ Métricas detalladas: {ruta_metricas}")
        
        # Generar tabla resumen
        tabla = self.generar_tabla_metricas()
        
        return ruta_metricas
    
    def ejecutar_analisis_completo(self):
        """Ejecutar análisis completo de métricas energéticas"""
        self.calcular_metricas_energeticas()
        self.grafico_histograma_error()
        self.grafico_error_mensual()
        self.grafico_error_por_ws()
        self.guardar_resultados()
        
        return self.metricas