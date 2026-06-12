"""
03_baseline_persistencia.py
Modelo baseline de persistencia (OBLIGATORIO)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap6

class ModeloPersistencia:
    """6.2 Modelo baseline de persistencia"""
    
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.config = ConfigCap6
        
        # Resultados
        self.y_pred_train = None
        self.y_pred_test = None
        self.metrics_train = {}
        self.metrics_test = {}
        
    def entrenar_predecir(self):
        """Entrenar y predecir con modelo de persistencia"""
        print("\n" + "="*70)
        print("6.2 BASELINE - MODELO DE PERSISTENCIA")
        print("="*70)
        
        print("\n🔧 Configurando modelo de persistencia...")
        print(f"   • Horizonte: 1 hora ({self.config.TARGET})")
        print(f"   • Suposición: WS(t+1h) = WS(t) [usando lag_6]")
        
        # Buscar la columna de lag 6 (6 * 10min = 1 hora)
        lag_col = None
        for col in self.X_test.columns:
            if 'lag_6' in col and 'ws_80m' in col:
                lag_col = col
                break
        
        if lag_col is None:
            print(f"   ⚠️  No se encontró lag_6, usando lag más cercano...")
            # Buscar cualquier lag
            for col in self.X_test.columns:
                if 'lag' in col and 'ws_80m' in col:
                    lag_col = col
                    print(f"   • Usando {lag_col} como proxy")
                    break
        
        if lag_col is None:
            print(f"   ❌ Error: No se encontró columna de lag para persistencia")
            return None
        
        # Predecir usando el lag correspondiente
        print(f"   • Usando {lag_col} para predicción")
        
        # Para train: usar X_train[lag_col]
        self.y_pred_train = self.X_train[lag_col].copy()
        self.y_pred_test = self.X_test[lag_col].copy()
        
        # Calcular métricas
        self.calcular_metricas()
        
        print(f"\n📊 Métricas de persistencia:")
        for metrica, valor in self.metrics_test.items():
            if metrica != 'skill_score':
                print(f"   • {metrica.upper()}: {valor:.4f}")
        
        print(f"   • Skill Score: {self.metrics_test.get('skill_score', 0):.4f} (baseline = 0)")
        
        return self.y_pred_test
    
    def calcular_metricas(self):
        """Calcular métricas para train y test"""
        
        def calcular_metricas_set(y_true, y_pred, set_name=''):
            """Calcular métricas para un conjunto"""
            if len(y_true) == 0 or len(y_pred) == 0:
                return {}
            
            # Alinear índices (por si hay nulos)
            align_idx = y_true.index.intersection(y_pred.index)
            y_true_aligned = y_true.loc[align_idx]
            y_pred_aligned = y_pred.loc[align_idx]
            
            # Eliminar nulos
            mask = y_true_aligned.notna() & y_pred_aligned.notna()
            y_true_clean = y_true_aligned[mask]
            y_pred_clean = y_pred_aligned[mask]
            
            if len(y_true_clean) == 0:
                return {}
            
            # Métricas básicas
            mae = mean_absolute_error(y_true_clean, y_pred_clean)
            mse = mean_squared_error(y_true_clean, y_pred_clean)
            rmse = np.sqrt(mse)
            bias = np.mean(y_pred_clean - y_true_clean)
            
            # R²
            ss_res = np.sum((y_true_clean - y_pred_clean) ** 2)
            ss_tot = np.sum((y_true_clean - np.mean(y_true_clean)) ** 2)
            r2 = 1 - (ss_res / (ss_tot + 1e-10))
            
            return {
                'mae': mae,
                'rmse': rmse,
                'bias': bias,
                'r2': r2,
                'n_samples': len(y_true_clean)
            }
        
        # Calcular para train y test
        self.metrics_train = calcular_metricas_set(
            self.y_train, self.y_pred_train, 'train'
        )
        self.metrics_test = calcular_metricas_set(
            self.y_test, self.y_pred_test, 'test'
        )
        
        # Skill score (0 para baseline)
        if 'rmse' in self.metrics_test:
            self.metrics_test['skill_score'] = 0.0
        
        return self.metrics_test
    
    def grafico_persistencia(self):
        """Gráfico del modelo de persistencia"""
        print("\n📈 Generando gráficos de persistencia...")
        
        # Crear figura
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. Scatter plot: Observado vs Predicho (test)
        ax1 = axes[0, 0]
        
        # Muestra aleatoria para no saturar
        sample_size = min(1000, len(self.y_test))
        sample_idx = np.random.choice(len(self.y_test), sample_size, replace=False)
        
        y_test_sample = self.y_test.iloc[sample_idx]
        y_pred_sample = self.y_pred_test.iloc[sample_idx]
        
        ax1.scatter(y_test_sample, y_pred_sample, alpha=0.3, s=10)
        
        # Línea 1:1
        lim_min = min(y_test_sample.min(), y_pred_sample.min())
        lim_max = max(y_test_sample.max(), y_pred_sample.max())
        ax1.plot([lim_min, lim_max], [lim_min, lim_max], 
                'r--', alpha=0.7, linewidth=2, label='Línea 1:1')
        
        ax1.set_xlabel('Observado [m/s]', fontweight='bold')
        ax1.set_ylabel('Predicho (Persistencia) [m/s]', fontweight='bold')
        ax1.set_title('a) Observado vs Predicho - Test', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Añadir texto con métricas
        if 'r2' in self.metrics_test:
            text = f"MAE = {self.metrics_test['mae']:.3f}\nRMSE = {self.metrics_test['rmse']:.3f}\nR² = {self.metrics_test['r2']:.3f}"
            ax1.text(0.05, 0.95, text, transform=ax1.transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # 2. Serie temporal corta
        ax2 = axes[0, 1]
        
        # Tomar una semana de datos
        if len(self.y_test) > 7*24*6:  # 7 días * 24 horas * 6 registros/hora
            start_idx = 1000  # Empezar después del inicio
            end_idx = start_idx + 7*24*6
            y_test_week = self.y_test.iloc[start_idx:end_idx]
            y_pred_week = self.y_pred_test.iloc[start_idx:end_idx]
            
            ax2.plot(y_test_week.index, y_test_week.values, 
                    'b-', label='Observado', linewidth=1.5)
            ax2.plot(y_pred_week.index, y_pred_week.values, 
                    'r-', label='Persistencia', linewidth=1.5, alpha=0.7)
            
            ax2.set_xlabel('Fecha', fontweight='bold')
            ax2.set_ylabel('Velocidad [m/s]', fontweight='bold')
            ax2.set_title('b) Serie Temporal (1 semana)', fontweight='bold')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        # 3. Distribución de errores
        ax3 = axes[1, 0]
        
        errors = self.y_pred_test - self.y_test
        errors_clean = errors.dropna()
        
        ax3.hist(errors_clean, bins=50, edgecolor='black', alpha=0.7)
        ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax3.axvline(x=errors_clean.mean(), color='g', linestyle='-', 
                   linewidth=2, label=f'Media: {errors_clean.mean():.3f}')
        
        ax3.set_xlabel('Error (Predicho - Observado) [m/s]', fontweight='bold')
        ax3.set_ylabel('Frecuencia', fontweight='bold')
        ax3.set_title('c) Distribución de Errores', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Error vs velocidad
        ax4 = axes[1, 1]
        
        # Agrupar por bins de velocidad
        ws_bins = self.config.WS_BINS
        ws_labels = self.config.WS_BIN_LABELS
        
        # Crear bins
        y_test_binned = pd.cut(self.y_test, bins=ws_bins, labels=ws_labels)
        errors_binned = errors.groupby(y_test_binned).agg(['mean', 'std', 'count'])
        
        x_pos = np.arange(len(ws_labels))
        ax4.bar(x_pos, errors_binned['mean'], yerr=errors_binned['std'], 
               capsize=5, alpha=0.7, edgecolor='black')
        
        ax4.set_xlabel('Velocidad del viento [m/s]', fontweight='bold')
        ax4.set_ylabel('Error medio [m/s]', fontweight='bold')
        ax4.set_title('d) Error por Rango de Velocidad', fontweight='bold')
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(ws_labels, rotation=45)
        ax4.axhline(y=0, color='r', linestyle='--', linewidth=1)
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('6.2 Modelo Baseline - Persistencia (WS(t+1h) = WS(t))', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "6.2_persistencia.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def guardar_resultados(self):
        """Guardar resultados del modelo de persistencia"""
        print("\n💾 Guardando resultados de persistencia...")
        
        # Guardar predicciones
        pred_df = pd.DataFrame({
            'y_test': self.y_test,
            'y_pred_persistence': self.y_pred_test
        })
        
        ruta_pred = self.config.OUTPUT_DIR / "predictions" / "persistence_predictions.parquet"
        pred_df.to_parquet(ruta_pred)
        
        print(f"  ✓ Predicciones: {ruta_pred}")
        
        # Guardar métricas
        metrics_df = pd.DataFrame({
            'set': ['train', 'test'],
            'mae': [self.metrics_train.get('mae', np.nan), 
                   self.metrics_test.get('mae', np.nan)],
            'rmse': [self.metrics_train.get('rmse', np.nan), 
                    self.metrics_test.get('rmse', np.nan)],
            'bias': [self.metrics_train.get('bias', np.nan), 
                    self.metrics_test.get('bias', np.nan)],
            'r2': [self.metrics_train.get('r2', np.nan), 
                  self.metrics_test.get('r2', np.nan)],
            'skill_score': [np.nan, self.metrics_test.get('skill_score', 0)],
            'n_samples': [self.metrics_train.get('n_samples', 0), 
                         self.metrics_test.get('n_samples', 0)]
        })
        
        ruta_metrics = self.config.OUTPUT_DIR / "metrics" / "persistence_metrics.csv"
        metrics_df.to_csv(ruta_metrics, index=False)
        
        print(f"  ✓ Métricas: {ruta_metrics}")
        
        # Guardar también en JSON para fácil acceso
        import json
        metrics_json = {
            'train': self.metrics_train,
            'test': self.metrics_test,
            'model': 'persistence',
            'timestamp': self.config.get_timestamp()
        }
        
        ruta_json = self.config.OUTPUT_DIR / "metrics" / "persistence_metrics.json"
        with open(ruta_json, 'w', encoding='utf-8') as f:
            json.dump(metrics_json, f, indent=2, default=str)
        
        print(f"  ✓ Métricas JSON: {ruta_json}")
        
        return ruta_pred, ruta_metrics
    
    def ejecutar_modelo_completo(self):
        """Ejecutar modelo completo de persistencia"""
        self.entrenar_predecir()
        self.grafico_persistencia()
        self.guardar_resultados()
        
        return {
            'y_pred_test': self.y_pred_test,
            'metrics_test': self.metrics_test,
            'metrics_train': self.metrics_train
        }