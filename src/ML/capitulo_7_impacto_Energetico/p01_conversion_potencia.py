"""
01_conversion_potencia.py
7.1 Conversión viento → potencia
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap7

class ConversionPotencia:
    """7.1 Conversión de velocidad de viento a potencia"""
    
    def __init__(self):
        self.config = ConfigCap7
        self.resultados = {}
        
    def cargar_predicciones(self):
        """Cargar predicciones de todos los modelos"""
        print("="*70)
        print("7.1 CONVERSIÓN VIENTO → POTENCIA")
        print("="*70)
        
        print("\n📂 Cargando predicciones de modelos...")
        
        predicciones = {}
        
        for model_name in self.config.MODEL_NAMES.keys():
            file_path = self.config.PREDICTIONS_DIR / f"{model_name}_predictions.parquet"
            
            if file_path.exists():
                df = pd.read_parquet(file_path)
                print(f"   • {model_name}: {len(df):,} registros")
                
                # Verificar columnas
                required_cols = ['y_test', f'y_pred_{model_name}']
                if all(col in df.columns for col in required_cols):
                    predicciones[model_name] = {
                        'ws_real': df['y_test'],
                        'ws_pred': df[f'y_pred_{model_name}']
                    }
                else:
                    print(f"   ⚠️  {model_name}: Columnas no encontradas")
            else:
                print(f"   ❌ {model_name}: Archivo no encontrado")
        
        if not predicciones:
            print("❌ Error: No se cargaron predicciones")
            return None
        
        print(f"\n✅ Modelos cargados: {list(predicciones.keys())}")
        
        return predicciones
    
    def calcular_potencia(self, predicciones):
        """Calcular potencia real y pronosticada para cada modelo"""
        print("\n⚡ Calculando potencia...")
        print(f"   • Turbina: IEC Class II, {self.config.P_RATED} kW")
        print(f"   • Cut-in: {self.config.WS_CUT_IN} m/s")
        print(f"   • Rated: {self.config.WS_RATED} m/s")
        print(f"   • Cut-out: {self.config.WS_CUT_OUT} m/s")
        
        resultados_potencia = {}
        
        for model_name, datos in predicciones.items():
            print(f"\n   🔧 Procesando {model_name}...")
            
            # Calcular potencia
            p_real = self.config.wind_to_power(datos['ws_real'])
            p_pred = self.config.wind_to_power(datos['ws_pred'])
            
            # Crear DataFrame con resultados
            df_potencia = pd.DataFrame({
                'timestamp': datos['ws_real'].index,
                'ws_real_mps': datos['ws_real'],
                'ws_pred_mps': datos['ws_pred'],
                'p_real_kw': p_real,
                'p_pred_kw': p_pred,
                'p_error_kw': p_pred - p_real
            }).set_index('timestamp')
            
            # Estadísticas
            total_energy_real = self.config.power_to_energy(p_real).sum()
            total_energy_pred = self.config.power_to_energy(p_pred).sum()
            error_energia = total_energy_pred - total_energy_real
            error_porcentaje = (error_energia / total_energy_real * 100) if total_energy_real > 0 else np.nan
            
            resultados_potencia[model_name] = {
                'df': df_potencia,
                'estadisticas': {
                    'total_energy_real_kwh': total_energy_real,
                    'total_energy_pred_kwh': total_energy_pred,
                    'error_energia_kwh': error_energia,
                    'error_porcentaje': error_porcentaje,
                    'p_real_mean_kw': p_real.mean(),
                    'p_pred_mean_kw': p_pred.mean(),
                    'p_error_mean_kw': (p_pred - p_real).mean(),
                    'horas_operativas': (p_real > 0).sum() * self.config.TIME_STEP_HOURS
                }
            }
            
            print(f"     • Energía real: {total_energy_real:,.0f} kWh")
            print(f"     • Energía predicha: {total_energy_pred:,.0f} kWh")
            print(f"     • Error: {error_energia:,.0f} kWh ({error_porcentaje:.2f}%)")
        
        self.resultados = resultados_potencia
        return resultados_potencia
    
    def grafico_curva_potencia(self):
        """Gráfico de curva de potencia de la turbina"""
        print("\n📈 Generando curva de potencia...")
        
        # Crear rango de velocidades
        ws_range = np.linspace(0, 30, 300)
        p_range = self.config.wind_to_power(ws_range)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Curva principal
        ax.plot(ws_range, p_range, 'b-', linewidth=3, label='Curva de potencia')
        
        # Puntos clave
        puntos_clave = [
            (self.config.WS_CUT_IN, 0, 'Cut-in'),
            (self.config.WS_RATED, self.config.P_RATED, 'Rated'),
            (self.config.WS_CUT_OUT, self.config.P_RATED, 'Cut-out')
        ]
        
        for ws, p, label in puntos_clave:
            ax.plot(ws, p, 'ro', markersize=8)
            ax.text(ws + 0.5, p + 50, label, fontweight='bold')
        
        # Áreas sombreadas
        ax.axvspan(0, self.config.WS_CUT_IN, alpha=0.2, color='red', label='Fuera de operación')
        ax.axvspan(self.config.WS_CUT_IN, self.config.WS_RATED, alpha=0.2, color='yellow', label='Régimen parcial')
        ax.axvspan(self.config.WS_RATED, self.config.WS_CUT_OUT, alpha=0.2, color='green', label='Régimen nominal')
        ax.axvspan(self.config.WS_CUT_OUT, 30, alpha=0.2, color='gray', label='Cortado por seguridad')
        
        # Configurar gráfico
        ax.set_xlabel('Velocidad del viento [m/s]', fontsize=12, fontweight='bold')
        ax.set_ylabel('Potencia [kW]', fontsize=12, fontweight='bold')
        ax.set_title('7.1 Curva de Potencia - Turbina IEC Class II (2 MW)', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # Texto con parámetros
        param_text = f"""Parámetros técnicos:
        • Cut-in: {self.config.WS_CUT_IN} m/s
        • Rated: {self.config.WS_RATED} m/s
        • Cut-out: {self.config.WS_CUT_OUT} m/s
        • Potencia nominal: {self.config.P_RATED:,} kW
        • Diámetro rotor: {self.config.ROTOR_DIAMETER} m
        • Altura buje: {self.config.HUB_HEIGHT} m"""
        
        ax.text(0.02, 0.98, param_text, transform=ax.transAxes, fontsize=9,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')
        ax.set_xlim(0, 30)
        ax.set_ylim(-100, self.config.P_RATED * 1.1)
        
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.1_curva_potencia.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def grafico_scatter_potencia(self):
        """Gráfico scatter potencia real vs predicha por modelo"""
        print("\n📊 Generando gráficos scatter potencia...")
        
        if not self.resultados:
            print("  ❌ No hay resultados para graficar")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, (model_name, datos) in enumerate(self.resultados.items()):
            ax = axes[idx]
            df = datos['df']
            
            # Muestra aleatoria para no saturar
            sample_size = min(1000, len(df))
            if sample_size < len(df):
                df_sample = df.sample(sample_size, random_state=42)
            else:
                df_sample = df
            
            # Scatter
            scatter = ax.scatter(df_sample['ws_real_mps'], df_sample['p_real_kw'],
                                c=df_sample['ws_real_mps'], cmap='viridis',
                                alpha=0.6, s=20, label='Real')
            
            # Línea teórica
            ws_range = np.linspace(0, 25, 100)
            p_range = self.config.wind_to_power(ws_range)
            ax.plot(ws_range, p_range, 'r-', linewidth=2, label='Curva teórica')
            
            # Configurar
            ax.set_xlabel('WS Real [m/s]', fontweight='bold')
            ax.set_ylabel('Potencia [kW]', fontweight='bold')
            ax.set_title(f'{self.config.MODEL_NAMES[model_name]}', fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 25)
            ax.set_ylim(-100, self.config.P_RATED * 1.1)
            
            # Estadísticas en gráfico
            stats = datos['estadisticas']
            text = f"""Energía total:
            Real: {stats['total_energy_real_kwh']/1000:.0f} MWh
            Pred: {stats['total_energy_pred_kwh']/1000:.0f} MWh
            Error: {stats['error_porcentaje']:.1f}%"""
            
            ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=8,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.suptitle('7.1 Potencia Real vs Curva Teórica por Modelo', 
                    fontsize=16, fontweight='bold', y=1.05)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "7.1_scatter_potencia.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def guardar_resultados(self):
        """Guardar resultados de conversión de potencia"""
        print("\n💾 Guardando resultados de potencia...")
        
        for model_name, datos in self.resultados.items():
            # Guardar DataFrame
            ruta_datos = self.config.OUTPUT_DIR / "datos_intermedios" / f"7.1_potencia_{model_name}.parquet"
            datos['df'].to_parquet(ruta_datos)
            
            print(f"  • {model_name}: {ruta_datos}")
        
        # Guardar estadísticas resumen
        resumen = {}
        for model_name, datos in self.resultados.items():
            resumen[model_name] = datos['estadisticas']
        
        import json
        ruta_resumen = self.config.OUTPUT_DIR / "tablas" / "7.1_resumen_potencia.json"
        with open(ruta_resumen, 'w', encoding='utf-8') as f:
            json.dump(resumen, f, indent=2, default=str)
        
        print(f"  ✓ Resumen: {ruta_resumen}")
        
        return ruta_resumen
    
    def ejecutar_conversion_completa(self):
        """Ejecutar conversión completa de potencia"""
        predicciones = self.cargar_predicciones()
        if not predicciones:
            return None
        
        self.calcular_potencia(predicciones)
        self.grafico_curva_potencia()
        self.grafico_scatter_potencia()
        self.guardar_resultados()
        
        return self.resultados