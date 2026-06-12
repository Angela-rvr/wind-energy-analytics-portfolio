"""
04_modelo_regresion.py
6.3 Modelo ML #1 - Regresión lineal regularizada
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap6

class ModeloRegresion:
    """6.3 Modelo de regresión lineal regularizada"""
    
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.config = ConfigCap6
        
        # Modelos y resultados
        self.model = None
        self.scaler = None
        self.y_pred_train = None
        self.y_pred_test = None
        self.metrics_train = {}
        self.metrics_test = {}
        
    def preparar_features(self):
        """Preparar features para regresión lineal"""
        print("\n🔧 Preparando features para regresión lineal...")
        
        # Identificar columnas numéricas
        numeric_cols = self.X_train.select_dtypes(include=[np.number]).columns.tolist()
        
        print(f"   • Features numéricos: {len(numeric_cols)}")
        print(f"   • Features totales: {self.X_train.shape[1]}")
        
        # Seleccionar subset de features (para interpretabilidad)
        # Basado en justificaciones físicas del Capítulo 4
        selected_features = []
        
        # 1. Lags (persistencia, Capítulo 4.1)
        lag_features = [col for col in numeric_cols if 'lag' in col and 'ws_80m' in col]
        selected_features.extend(lag_features[:3])  # Primeros 3 lags
        
        # 2. Features temporales (Capítulo 4.2)
        temporal_features = [col for col in numeric_cols if 
                            any(x in col for x in ['sin_', 'cos_', 'hour', 'month'])]
        selected_features.extend(temporal_features[:4])  # 4 features temporales
        
        # 3. Variables meteorológicas (Capítulo 3, 4)
        meteo_features = [col for col in numeric_cols if 
                         any(x in col for x in ['temp_', 'pres_', 'wd_'])]
        selected_features.extend(meteo_features[:2])  # 2 features meteorológicos
        
        # 4. Variabilidad (Capítulo 4.3)
        var_features = [col for col in numeric_cols if 
                       any(x in col for x in ['std_', 'ma_', 'cv_'])]
        selected_features.extend(var_features[:2])  # 2 features de variabilidad
        
        print(f"\n📋 Features seleccionados ({len(selected_features)}):")
        for i, feat in enumerate(selected_features, 1):
            print(f"   {i:2d}. {feat}")
        
        # Crear nuevos X con features seleccionados
        X_train_selected = self.X_train[selected_features].copy()
        X_test_selected = self.X_test[selected_features].copy()
        
        # Escalar features (importante para regresión regularizada)
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train_selected)
        X_test_scaled = self.scaler.transform(X_test_selected)
        
        # Convertir a DataFrame con nombres
        X_train_final = pd.DataFrame(X_train_scaled, 
                                     index=X_train_selected.index,
                                     columns=selected_features)
        X_test_final = pd.DataFrame(X_test_scaled,
                                    index=X_test_selected.index,
                                    columns=selected_features)
        
        print(f"\n   • Features seleccionados: {len(selected_features)}")
        print(f"   • Escalado aplicado: StandardScaler")
        
        return X_train_final, X_test_final, selected_features
    
    def entrenar_modelo(self, model_type='ridge'):
        """Entrenar modelo de regresión lineal"""
        print(f"\n🤖 Entrenando modelo de regresión ({model_type})...")
        
        # Preparar features
        X_train_final, X_test_final, selected_features = self.preparar_features()
        
        # Seleccionar modelo
        if model_type.lower() == 'lasso':
            self.model = Lasso(alpha=self.config.LASSO_ALPHA, 
                              random_state=self.config.RANDOM_STATE,
                              max_iter=10000)
            print(f"   • Modelo: Lasso (alpha={self.config.LASSO_ALPHA})")
        else:  # ridge por defecto
            self.model = Ridge(alpha=self.config.RIDGE_ALPHA,
                              random_state=self.config.RANDOM_STATE)
            print(f"   • Modelo: Ridge (alpha={self.config.RIDGE_ALPHA})")
        
        # Entrenar
        self.model.fit(X_train_final, self.y_train)
        
        # Predecir
        self.y_pred_train = pd.Series(
            self.model.predict(X_train_final),
            index=X_train_final.index
        )
        self.y_pred_test = pd.Series(
            self.model.predict(X_test_final),
            index=X_test_final.index
        )
        
        print(f"   • Coeficientes distintos de cero: "
              f"{np.sum(np.abs(self.model.coef_) > 1e-10)}/{len(self.model.coef_)}")
        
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
        
        return self.metrics_test
    
    def analizar_coeficientes(self):
        """Analizar coeficientes del modelo"""
        print("\n📊 Analizando coeficientes del modelo...")
        
        if self.model is None:
            print("   ❌ Modelo no entrenado")
            return None
        
        # Obtener coeficientes
        coef_df = pd.DataFrame({
            'feature': self.model.feature_names_in_ if hasattr(self.model, 'feature_names_in_') 
                     else [f'feature_{i}' for i in range(len(self.model.coef_))],
            'coeficiente': self.model.coef_,
            'abs_coef': np.abs(self.model.coef_)
        })
        
        # Ordenar por importancia absoluta
        coef_df = coef_df.sort_values('abs_coef', ascending=False)
        
        # Identificar features más importantes
        top_features = coef_df.head(10)
        
        print(f"   • Coeficiente del intercepto: {self.model.intercept_:.4f}")
        print(f"\n   🏆 Top 10 features más importantes:")
        for idx, row in top_features.iterrows():
            sign = '+' if row['coeficiente'] >= 0 else '-'
            print(f"     • {row['feature']:30s}: {sign}{abs(row['coeficiente']):.4f}")
        
        # Interpretación física
        print(f"\n   🔍 Interpretación física de coeficientes:")
        for idx, row in top_features.iterrows():
            feature = row['feature']
            coef = row['coeficiente']
            
            if 'lag' in feature:
                print(f"     • {feature}: Persistencia del viento (coef={coef:.3f})")
            elif 'sin_' in feature or 'cos_' in feature:
                print(f"     • {feature}: Ciclo horario/estacional (coef={coef:.3f})")
            elif 'temp_' in feature:
                print(f"     • {feature}: Efecto de temperatura (coef={coef:.3f})")
            elif 'wd_' in feature:
                print(f"     • {feature}: Dirección del viento (coef={coef:.3f})")
            elif 'std_' in feature or 'cv_' in feature:
                print(f"     • {feature}: Variabilidad (coef={coef:.3f})")
        
        return coef_df
    
    def grafico_modelo_regresion(self, y_pred_persistence=None):
        """Gráficos del modelo de regresión"""
        print("\n📈 Generando gráficos del modelo de regresión...")
        
        # Crear figura
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 1. Observado vs Predicho (test)
        ax1 = axes[0, 0]
        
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
        ax1.set_ylabel('Predicho (Regresión) [m/s]', fontweight='bold')
        ax1.set_title('a) Observado vs Predicho - Test', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Métricas
        if self.metrics_test:
            text = f"MAE = {self.metrics_test.get('mae', 0):.3f}\nRMSE = {self.metrics_test.get('rmse', 0):.3f}\nR² = {self.metrics_test.get('r2', 0):.3f}"
            ax1.text(0.05, 0.95, text, transform=ax1.transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # 2. Coeficientes del modelo
        ax2 = axes[0, 1]
        
        if self.model is not None and hasattr(self.model, 'coef_'):
            coef_df = self.analizar_coeficientes()
            if coef_df is not None:
                top_coef = coef_df.head(10).sort_values('coeficiente', ascending=True)
                
                colors = ['red' if c < 0 else 'green' for c in top_coef['coeficiente']]
                ax2.barh(range(len(top_coef)), top_coef['coeficiente'], color=colors)
                ax2.set_yticks(range(len(top_coef)))
                ax2.set_yticklabels(top_coef['feature'])
                ax2.axvline(x=0, color='black', linewidth=0.8)
                ax2.set_xlabel('Valor del coeficiente', fontweight='bold')
                ax2.set_title('b) Coeficientes del Modelo (Top 10)', fontweight='bold')
                ax2.grid(True, alpha=0.3, axis='x')
        
        # 3. Comparación con persistencia (serie temporal corta)
        ax3 = axes[0, 2]
        
        if len(self.y_test) > 3*24*6:  # 3 días
            start_idx = 500
            end_idx = start_idx + 3*24*6
            y_test_short = self.y_test.iloc[start_idx:end_idx]
            y_pred_short = self.y_pred_test.iloc[start_idx:end_idx]
            
            ax3.plot(y_test_short.index, y_test_short.values, 
                    'b-', label='Observado', linewidth=1.5)
            ax3.plot(y_pred_short.index, y_pred_short.values, 
                    'g-', label='Regresión', linewidth=1.5, alpha=0.8)
            
            if y_pred_persistence is not None:
                y_pers_short = y_pred_persistence.iloc[start_idx:end_idx]
                ax3.plot(y_pers_short.index, y_pers_short.values,
                        'r-', label='Persistencia', linewidth=1.5, alpha=0.6)
            
            ax3.set_xlabel('Fecha', fontweight='bold')
            ax3.set_ylabel('Velocidad [m/s]', fontweight='bold')
            ax3.set_title('c) Comparación Temporal (3 días)', fontweight='bold')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Distribución de errores
        ax4 = axes[1, 0]
        
        errors = self.y_pred_test - self.y_test
        errors_clean = errors.dropna()
        
        ax4.hist(errors_clean, bins=50, edgecolor='black', alpha=0.7)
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
               capsize=5, alpha=0.7, edgecolor='black')
        
        ax5.set_xlabel('Velocidad del viento [m/s]', fontweight='bold')
        ax5.set_ylabel('Error medio [m/s]', fontweight='bold')
        ax5.set_title('e) Error por Rango de Velocidad', fontweight='bold')
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(ws_labels, rotation=45)
        ax5.axhline(y=0, color='r', linestyle='--', linewidth=1)
        ax5.grid(True, alpha=0.3, axis='y')
        
        # 6. Comparación train vs test (overfitting)
        ax6 = axes[1, 2]
        
        if self.metrics_train and self.metrics_test:
            metrics_compare = pd.DataFrame({
                'MAE': [self.metrics_train.get('mae', 0), self.metrics_test.get('mae', 0)],
                'RMSE': [self.metrics_train.get('rmse', 0), self.metrics_test.get('rmse', 0)],
                'R²': [self.metrics_train.get('r2', 0), self.metrics_test.get('r2', 0)]
            }, index=['Train', 'Test'])
            
            metrics_compare.plot(kind='bar', ax=ax6, alpha=0.7, edgecolor='black')
            ax6.set_xlabel('Conjunto', fontweight='bold')
            ax6.set_ylabel('Valor', fontweight='bold')
            ax6.set_title('f) Comparación Train vs Test', fontweight='bold')
            ax6.legend()
            ax6.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('6.3 Modelo ML #1 - Regresión Lineal Regularizada', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "6.3_regresion_lineal.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Gráfico guardado: {ruta_grafico}")
        
        return fig
    
    def guardar_resultados(self, model_type='ridge'):
        """Guardar resultados del modelo"""
        print("\n💾 Guardando resultados de regresión...")
        
        # Guardar predicciones
        pred_df = pd.DataFrame({
            'y_test': self.y_test,
            f'y_pred_{model_type}': self.y_pred_test
        })
        
        ruta_pred = self.config.OUTPUT_DIR / "predictions" / f"{model_type}_predictions.parquet"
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
        
        ruta_metrics = self.config.OUTPUT_DIR / "metrics" / f"{model_type}_metrics.csv"
        metrics_df.to_csv(ruta_metrics, index=False)
        
        print(f"  ✓ Métricas: {ruta_metrics}")
        
        # Guardar modelo
        import joblib
        ruta_modelo = self.config.MODELOS_DIR / f"{model_type}_model.joblib"
        joblib.dump(self.model, ruta_modelo)
        
        print(f"  ✓ Modelo: {ruta_modelo}")
        
        # Guardar también scaler
        if self.scaler:
            ruta_scaler = self.config.MODELOS_DIR / f"{model_type}_scaler.joblib"
            joblib.dump(self.scaler, ruta_scaler)
            print(f"  ✓ Scaler: {ruta_scaler}")
        
        return ruta_pred, ruta_metrics, ruta_modelo
    
    def ejecutar_modelo_completo(self, model_type='ridge', y_pred_persistence=None):
        """Ejecutar modelo completo de regresión"""
        self.entrenar_modelo(model_type)
        self.calcular_metricas(y_pred_persistence)
        self.analizar_coeficientes()
        self.grafico_modelo_regresion(y_pred_persistence)
        self.guardar_resultados(model_type)
        
        return {
            'model': self.model,
            'y_pred_test': self.y_pred_test,
            'metrics_test': self.metrics_test,
            'metrics_train': self.metrics_train
        }