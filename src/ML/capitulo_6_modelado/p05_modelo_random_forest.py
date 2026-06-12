"""
05_modelo_random_forest.py
6.4 Modelo ML #2 - Random Forest
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap6

class ModeloRandomForest:
    """6.4 Modelo Random Forest"""
    
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.config = ConfigCap6
        
        # Modelos y resultados
        self.model = None
        self.y_pred_train = None
        self.y_pred_test = None
        self.metrics_train = {}
        self.metrics_test = {}
        
    def entrenar_modelo(self, n_estimators=100, max_depth=None):
        """Entrenar modelo Random Forest"""
        print("\n" + "="*70)
        print("6.4 MODELO ML #2 - RANDOM FOREST")
        print("="*70)
        
        print(f"\n🌳 Entrenando Random Forest...")
        print(f"   • n_estimators: {n_estimators}")
        print(f"   • max_depth: {max_depth if max_depth else 'No limit'}")
        print(f"   • Random state: {self.config.RANDOM_STATE}")
        
        # Crear y entrenar modelo
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=self.config.RANDOM_STATE,
            n_jobs=-1,  # Usar todos los cores
            verbose=0
        )
        
        print(f"   • Entrenando con {self.X_train.shape[1]} features...")
        self.model.fit(self.X_train, self.y_train)
        
        # Predecir
        self.y_pred_train = pd.Series(
            self.model.predict(self.X_train),
            index=self.X_train.index
        )
        self.y_pred_test = pd.Series(
            self.model.predict(self.X_test),
            index=self.X_test.index
        )
        
        print(f"   • Modelo entrenado exitosamente")
        
        return self.model
    
    def calcular_metricas(self, y_pred_persistence=None):
        """Calcular métricas del modelo"""
        
        def calcular_metricas_set(y_true, y_pred, set_name=''):
            """Calcular métricas para un conjunto"""
            if len(y_true) == 0 or len(y_pred) == 0:
                return {}
            
            # Alinear índices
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
            
            # Skill score vs persistencia
            skill_score = None
            if y_pred_persistence is not None and set_name == 'test':
                # Alinear persistencia
                pers_aligned = y_pred_persistence.loc[align_idx]
                pers_clean = pers_aligned[mask]
                
                if len(pers_clean) > 0:
                    mse_persistence = np.mean((y_true_clean - pers_clean) ** 2)
                    skill_score = 1 - (mse / (mse_persistence + 1e-10))
            
            return {
                'mae': mae,
                'rmse': rmse,
                'bias': bias,
                'r2': r2,
                'skill_score': skill_score,
                'n_samples': len(y_true_clean)
            }
        
        # Calcular métricas
        self.metrics_train = calcular_metricas_set(
            self.y_train, self.y_pred_train, 'train'
        )
        self.metrics_test = calcular_metricas_set(
            self.y_test, self.y_pred_test, 'test'
        )
        
        # Skill score adicional vs persistencia
        if y_pred_persistence is not None:
            self.metrics_test['skill_score_vs_persistence'] = self.metrics_test.get('skill_score', 0)
        
        print(f"\n📊 Métricas del Random Forest:")
        for metrica, valor in self.metrics_test.items():
            if metrica not in ['skill_score', 'skill_score_vs_persistence', 'n_samples']:
                print(f"   • {metrica.upper()}: {valor:.4f}")
        
        if 'skill_score_vs_persistence' in self.metrics_test:
            print(f"   • Skill Score vs Persistencia: {self.metrics_test['skill_score_vs_persistence']:.4f}")
        
        return self.metrics_test
    
    def analizar_importancia_features(self):
        """Analizar importancia de features"""
        print("\n📊 Analizando importancia de features...")
        
        if self.model is None:
            print("   ❌ Modelo no entrenado")
            return None
        
        # Obtener importancia de features
        importance_df = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': self.model.feature_importances_,
            'std': np.std([tree.feature_importances_ for tree in self.model.estimators_], axis=0)
        })
        
        # Ordenar por importancia
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        # Top 15 features
        top_features = importance_df.head(15)
        
        print(f"\n   🏆 Top 15 features más importantes:")
        for idx, row in top_features.iterrows():
            print(f"     • {row['feature']:30s}: {row['importance']:.4f} ± {row['std']:.4f}")
        
        # Interpretación física
        print(f"\n   🔍 Interpretación física:")
        for idx, row in top_features.head(5).iterrows():
            feature = row['feature']
            
            if 'lag' in feature:
                print(f"     • {feature}: Persistencia del viento")
            elif 'sin_' in feature or 'cos_' in feature or 'hour' in feature:
                print(f"     • {feature}: Patrón temporal")
            elif 'std_' in feature or 'ma_' in feature:
                print(f"     • {feature}: Variabilidad reciente")
            elif 'wd_' in feature:
                print(f"     • {feature}: Dirección del viento")
            elif 'temp_' in feature or 'pres_' in feature:
                print(f"     • {feature}: Condición meteorológica")
        
        return importance_df
    
    def analizar_overfitting(self):
        """Analizar overfitting del modelo"""
        print("\n🔍 Analizando overfitting...")
        
        if not self.metrics_train or not self.metrics_test:
            print("   ❌ Métricas no calculadas")
            return None
        
        # Calcular diferencias
        diff_mae = self.metrics_train['mae'] - self.metrics_test['mae']
        diff_rmse = self.metrics_train['rmse'] - self.metrics_test['rmse']
        diff_r2 = self.metrics_test['r2'] - self.metrics_train['r2']
        
        print(f"   • MAE Train: {self.metrics_train['mae']:.4f}, Test: {self.metrics_test['mae']:.4f}, Diff: {diff_mae:.4f}")
        print(f"   • RMSE Train: {self.metrics_train['rmse']:.4f}, Test: {self.metrics_test['rmse']:.4f}, Diff: {diff_rmse:.4f}")
        print(f"   • R² Train: {self.metrics_train['r2']:.4f}, Test: {self.metrics_test['r2']:.4f}, Diff: {diff_r2:.4f}")
        
        # Evaluar overfitting
        overfitting_threshold = 0.1
        is_overfitting = (
            (self.metrics_train['r2'] - self.metrics_test['r2']) > overfitting_threshold or
            (self.metrics_train['mae'] - self.metrics_test['mae']) < -overfitting_threshold
        )
        
        if is_overfitting:
            print(f"   ⚠️  POSIBLE OVERFITTING detectado")
            print(f"     • Diferencias Train-Test mayores que threshold ({overfitting_threshold})")
        else:
            print(f"   ✅ No se detecta overfitting significativo")
        
        return {
            'is_overfitting': is_overfitting,
            'diff_mae': diff_mae,
            'diff_rmse': diff_rmse,
            'diff_r2': diff_r2
        }
    
    def grafico_modelo_random_forest(self, y_pred_persistence=None, y_pred_ridge=None):
        """Gráficos del modelo Random Forest"""
        print("\n📈 Generando gráficos del Random Forest...")
        
        # Crear figura
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. Observado vs Predicho (test)
        ax1 = axes[0, 0]
        
        sample_size = min(1000, len(self.y_test))
        sample_idx = np.random.choice(len(self.y_test), sample_size, replace=False)
        
        y_test_sample = self.y_test.iloc[sample_idx]
        y_pred_sample = self.y_pred_test.iloc[sample_idx]
        
        ax1.scatter(y_test_sample, y_pred_sample, alpha=0.3, s=10, color='green')
        
        # Línea 1:1
        lim_min = min(y_test_sample.min(), y_pred_sample.min())
        lim_max = max(y_test_sample.max(), y_pred_sample.max())
        ax1.plot([lim_min, lim_max], [lim_min, lim_max], 
                'r--', alpha=0.7, linewidth=2, label='Línea 1:1')
        
        ax1.set_xlabel('Observado [m/s]', fontweight='bold')
        ax1.set_ylabel('Predicho (Random Forest) [m/s]', fontweight='bold')
        ax1.set_title('a) Observado vs Predicho - Test', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Métricas
        if self.metrics_test:
            text = f"MAE = {self.metrics_test.get('mae', 0):.3f}\nRMSE = {self.metrics_test.get('rmse', 0):.3f}\nR² = {self.metrics_test.get('r2', 0):.3f}"
            if 'skill_score_vs_persistence' in self.metrics_test:
                text += f"\nSkill = {self.metrics_test['skill_score_vs_persistence']:.3f}"
            ax1.text(0.05, 0.95, text, transform=ax1.transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # 2. Importancia de features
        ax2 = axes[0, 1]
        
        importance_df = self.analizar_importancia_features()
        if importance_df is not None:
            top_importance = importance_df.head(10).sort_values('importance', ascending=True)
            
            ax2.barh(range(len(top_importance)), top_importance['importance'],
                    xerr=top_importance['std'], capsize=3, alpha=0.7, color='green')
            ax2.set_yticks(range(len(top_importance)))
            ax2.set_yticklabels(top_importance['feature'])
            ax2.set_xlabel('Importancia', fontweight='bold')
            ax2.set_title('b) Importancia de Features (Top 10)', fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='x')
        
        # 3. Comparación de modelos (serie temporal corta)
        ax3 = axes[0, 2]
        
        if len(self.y_test) > 2*24*6:  # 2 días
            start_idx = 600
            end_idx = start_idx + 2*24*6
            y_test_short = self.y_test.iloc[start_idx:end_idx]
            y_pred_rf_short = self.y_pred_test.iloc[start_idx:end_idx]
            
            ax3.plot(y_test_short.index, y_test_short.values,
                    'b-', label='Observado', linewidth=1.5)
            ax3.plot(y_pred_rf_short.index, y_pred_rf_short.values,
                    'g-', label='Random Forest', linewidth=1.5, alpha=0.8)
            
            if y_pred_persistence is not None:
                y_pers_short = y_pred_persistence.iloc[start_idx:end_idx]
                ax3.plot(y_pers_short.index, y_pers_short.values,
                        'r-', label='Persistencia', linewidth=1, alpha=0.6)
            
            if y_pred_ridge is not None:
                y_ridge_short = y_pred_ridge.iloc[start_idx:end_idx]
                ax3.plot(y_ridge_short.index, y_ridge_short.values,
                        'orange', label='Ridge', linewidth=1, alpha=0.6, linestyle='--')
            
            ax3.set_xlabel('Fecha', fontweight='bold')
            ax3.set_ylabel('Velocidad [m/s]', fontweight='bold')
            ax3.set_title('c) Comparación de Modelos (2 días)', fontweight='bold')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Distribución de errores
        ax4 = axes[1, 0]
        
        errors = self.y_pred_test - self.y_test
        errors_clean = errors.dropna()
        
        ax4.hist(errors_clean, bins=50, edgecolor='black', alpha=0.7, color='green')
        ax4.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax4.axvline(x=errors_clean.mean(), color='g', linestyle='-',
                   linewidth=2, label=f'Media: {errors_clean.mean():.3f}')
        
        ax4.set_xlabel('Error (Predicho - Observado) [m/s]', fontweight='bold')
        ax4.set_ylabel('Frecuencia', fontweight='bold')
        ax4.set_title('d) Distribución de Errores', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Error vs velocidad
        ax5 = axes[1, 1]
        
        ws_bins = self.config.WS_BINS
        ws_labels = self.config.WS_BIN_LABELS
        
        y_test_binned = pd.cut(self.y_test, bins=ws_bins, labels=ws_labels)
        errors_binned = errors.groupby(y_test_binned).agg(['mean', 'std', 'count'])
        
        x_pos = np.arange(len(ws_labels))
        ax5.bar(x_pos, errors_binned['mean'], yerr=errors_binned['std'],
               capsize=5, alpha=0.7, edgecolor='black', color='green')
        
        ax5.set_xlabel('Velocidad del viento [m/s]', fontweight='bold')
        ax5.set_ylabel('Error medio [m/s]', fontweight='bold')
        ax5.set_title('e) Error por Rango de Velocidad', fontweight='bold')
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(ws_labels, rotation=45)
        ax5.axhline(y=0, color='r', linestyle='--', linewidth=1)
        ax5.grid(True, alpha=0.3, axis='y')
        
        # 6. Comparación de métricas con otros modelos
        ax6 = axes[1, 2]
        
        # Esta gráfica se completará después de tener todas las métricas
        ax6.text(0.5, 0.5, 'Comparación de Modelos\n(Se completará en 6.5)',
                horizontalalignment='center', verticalalignment='center',
                transform=ax6.transAxes, fontsize=12, fontweight='bold')
        ax6.set_title('f) Comparación de Modelos', fontweight='bold')
        ax6.axis('off')
        
        plt.suptitle('6.4 Modelo ML #2 - Random Forest (Captura No Linearidades)', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "6.4_random_forest.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def guardar_resultados(self):
        """Guardar resultados del modelo"""
        print("\n💾 Guardando resultados de Random Forest...")
        
        # Guardar predicciones
        pred_df = pd.DataFrame({
            'y_test': self.y_test,
            'y_pred_rf': self.y_pred_test
        })
        
        ruta_pred = self.config.OUTPUT_DIR / "predictions" / "random_forest_predictions.parquet"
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
            'skill_score': [np.nan, self.metrics_test.get('skill_score_vs_persistence', np.nan)],
            'n_samples': [self.metrics_train.get('n_samples', 0),
                         self.metrics_test.get('n_samples', 0)]
        })
        
        ruta_metrics = self.config.OUTPUT_DIR / "metrics" / "random_forest_metrics.csv"
        metrics_df.to_csv(ruta_metrics, index=False)
        
        print(f"  ✓ Métricas: {ruta_metrics}")
        
        # Guardar importancia de features
        importance_df = self.analizar_importancia_features()
        if importance_df is not None:
            ruta_importance = self.config.OUTPUT_DIR / "feature_importance_rf.csv"
            importance_df.to_csv(ruta_importance, index=False)
            print(f"  ✓ Importancia de features: {ruta_importance}")
        
        # Guardar modelo
        import joblib
        ruta_modelo = self.config.MODELOS_DIR / "random_forest_model.joblib"
        joblib.dump(self.model, ruta_modelo)
        
        print(f"  ✓ Modelo: {ruta_modelo}")
        
        return ruta_pred, ruta_metrics, ruta_modelo
    
    def ejecutar_modelo_completo(self, y_pred_persistence=None, y_pred_ridge=None):
        """Ejecutar modelo completo de Random Forest"""
        self.entrenar_modelo(n_estimators=100, max_depth=None)
        self.calcular_metricas(y_pred_persistence)
        self.analizar_importancia_features()
        self.analizar_overfitting()
        self.grafico_modelo_random_forest(y_pred_persistence, y_pred_ridge)
        self.guardar_resultados()
        
        return {
            'model': self.model,
            'y_pred_test': self.y_pred_test,
            'metrics_test': self.metrics_test,
            'metrics_train': self.metrics_train
        }