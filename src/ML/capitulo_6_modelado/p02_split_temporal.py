"""
02_split_temporal.py
Split temporal del dataset (CRÍTICO) - CORREGIDO
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap6

class SplitTemporal:
    """Manejo del split temporal"""
    
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.config = ConfigCap6
        
        # Resultados
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.train_idx = None
        self.test_idx = None
        
    def aplicar_split(self, split_date=None):
        """Aplicar split temporal"""
        print("\n" + "="*70)
        print("6.1 SPLIT TEMPORAL")
        print("="*70)
        
        if split_date is None:
            split_date = self.config.SPLIT_DATE
        
        print(f"\n📅 Aplicando split temporal:")
        print(f"   • Train: hasta {split_date}")
        print(f"   • Test: desde {split_date}")
        
        # Convertir split_date a datetime
        split_dt = pd.Timestamp(split_date)
        
        # Crear máscaras
        train_mask = self.X.index < split_dt
        test_mask = self.X.index >= split_dt
        
        # Aplicar split
        self.X_train = self.X[train_mask]
        self.X_test = self.X[test_mask]
        self.y_train = self.y[train_mask]
        self.y_test = self.y[test_mask]
        
        # Guardar índices
        self.train_idx = self.X_train.index
        self.test_idx = self.X_test.index
        
        # Estadísticas
        n_total = len(self.X)
        n_train = len(self.X_train)
        n_test = len(self.X_test)
        
        print(f"\n📊 Estadísticas del split:")
        print(f"   • Total muestras: {n_total:,}")
        print(f"   • Train: {n_train:,} ({n_train/n_total*100:.1f}%)")
        print(f"   • Test: {n_test:,} ({n_test/n_total*100:.1f}%)")
        print(f"   • Features: {self.X.shape[1]}")
        
        # Rango temporal
        print(f"\n📅 Rango temporal:")
        print(f"   • Train: {self.X_train.index.min()} a {self.X_train.index.max()}")
        print(f"   • Test: {self.X_test.index.min()} a {self.X_test.index.max()}")
        
        # Estadísticas del target
        print(f"\n📈 Estadísticas del target por split:")
        print(f"   • Train - Media: {self.y_train.mean():.3f} m/s, Std: {self.y_train.std():.3f} m/s")
        print(f"   • Test  - Media: {self.y_test.mean():.3f} m/s, Std: {self.y_test.std():.3f} m/s")
        
        # Verificar distribución similar
        diff_mean = abs(self.y_train.mean() - self.y_test.mean())
        diff_std = abs(self.y_train.std() - self.y_test.std())
        
        print(f"\n🔍 Comparación de distribuciones:")
        print(f"   • Diferencia en media: {diff_mean:.3f} m/s")
        print(f"   • Diferencia en std: {diff_std:.3f} m/s")
        
        if diff_mean > 1.0 or diff_std > 0.5:
            print("   ⚠️  Advertencia: Distribuciones significativamente diferentes")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def grafico_split_temporal(self):
        """Gráfico del split temporal"""
        print("\n📈 Generando gráfico del split temporal...")
        
        # Crear figura
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Gráfico 1: Serie temporal del target
        ax1 = axes[0]
        sample_freq = 36
        y_train_sample = self.y_train.iloc[::sample_freq]
        y_test_sample = self.y_test.iloc[::sample_freq]
        
        ax1.plot(y_train_sample.index, y_train_sample.values, 
                'b-', alpha=0.6, linewidth=0.5, label='Train')
        ax1.plot(y_test_sample.index, y_test_sample.values, 
                'r-', alpha=0.6, linewidth=0.5, label='Test')
        
        split_date = self.X_test.index.min()
        ax1.axvline(x=split_date, color='k', linestyle='--', 
                   linewidth=2, alpha=0.7, label=f'Split: {split_date.date()}')
        
        ax1.set_xlabel('Fecha', fontweight='bold')
        ax1.set_ylabel('Velocidad del viento [m/s]', fontweight='bold')
        ax1.set_title('6.1 Split Temporal - Serie Temporal del Target', 
                     fontsize=14, fontweight='bold', pad=20)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # Gráfico 2: Distribución mensual (SECCIÓN CORREGIDA)
        ax2 = axes[1]
        
        # Obtener counts y asegurar que todos los meses (1-12) existan con reindex
        train_counts = self.y_train.index.month.value_counts().sort_index().reindex(range(1, 13), fill_value=0)
        test_counts = self.y_test.index.month.value_counts().sort_index().reindex(range(1, 13), fill_value=0)
        
        meses_nombre = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
                       'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        
        x = np.arange(len(meses_nombre))
        width = 0.35
        
        # Ahora ambos arrays tienen exactamente el mismo tamaño (12,)
        ax2.bar(x - width/2, train_counts.values, width, label='Train', alpha=0.7, color='steelblue')
        ax2.bar(x + width/2, test_counts.values, width, label='Test', alpha=0.7, color='coral')
        
        ax2.set_xlabel('Mes', fontweight='bold')
        ax2.set_ylabel('Número de muestras', fontweight='bold')
        ax2.set_title('Distribución de Muestras por Mes', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(meses_nombre)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Añadir texto con estadísticas
        stats_text = f"""Split Temporal:
        • Train: {len(self.X_train):,} muestras ({len(self.X_train)/len(self.X)*100:.1f}%)
        • Test:  {len(self.X_test):,} muestras ({len(self.X_test)/len(self.X)*100:.1f}%)
        • Features: {self.X.shape[1]}
        • Split date: {split_date.date()}
        """
        
        plt.figtext(0.02, 0.02, stats_text, fontsize=9,
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.suptitle('CAPÍTULO 6 - Validación Temporal para ML (Sin Data Leakage)', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Guardar
        ruta_grafico = self.config.OUTPUT_DIR / "graficos" / "6.1_split_temporal.png"
        plt.savefig(ruta_grafico, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Gráfico guardado: {ruta_grafico}")
        return fig
    
    def guardar_splits(self):
        """Guardar los splits para uso posterior"""
        print("\n💾 Guardando splits temporales...")
        
        splits_data = {
            'train_idx': [str(x) for x in self.train_idx],
            'test_idx': [str(x) for x in self.test_idx],
            'split_date': str(self.config.SPLIT_DATE),
            'n_train': len(self.X_train),
            'n_test': len(self.X_test),
            'n_features': self.X.shape[1]
        }
        
        import json
        ruta_splits = self.config.OUTPUT_DIR / "splits_temporales.json"
        with open(ruta_splits, 'w', encoding='utf-8') as f:
            json.dump(splits_data, f, indent=2)
        
        print(f"   ✓ Splits guardados: {ruta_splits}")
        return ruta_splits
    
    def ejecutar_split_completo(self):
        """Ejecutar split completo"""
        self.aplicar_split()
        self.grafico_split_temporal()
        self.guardar_splits()
        
        return {
            'X_train': self.X_train,
            'X_test': self.X_test,
            'y_train': self.y_train,
            'y_test': self.y_test,
            'train_idx': self.train_idx,
            'test_idx': self.test_idx
        }