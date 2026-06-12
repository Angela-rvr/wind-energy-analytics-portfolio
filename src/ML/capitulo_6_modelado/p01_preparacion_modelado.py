"""
01_preparacion_modelado.py
Preparación del dataset ML-ready para modelado
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from config import ConfigCap6

class PreparacionModelado:
    """Prepara el dataset para modelado ML"""
    
    def __init__(self):
        self.config = ConfigCap6
        self.df = None
        self.X = None
        self.y = None
        
    def cargar_dataset(self):
        """Cargar dataset ML-ready del Capítulo 5"""
        print("="*70)
        print("6.0 PREPARACIÓN PARA MODELADO")
        print("="*70)
        
        if not self.config.DATASET_ML_PATH.exists():
            print(f"❌ Error: Dataset no encontrado en {self.config.DATASET_ML_PATH}")
            return None
        
        print(f"\n📂 Cargando dataset: {self.config.DATASET_ML_PATH}")
        self.df = pd.read_parquet(self.config.DATASET_ML_PATH)
        
        print(f"📊 Dataset cargado: {self.df.shape[0]:,} filas × {self.df.shape[1]:,} columnas")
        print(f"📅 Rango temporal: {self.df.index.min()} a {self.df.index.max()}")
        print(f"🎯 Target: {self.config.TARGET}")
        
        # Verificar que el target existe
        if self.config.TARGET not in self.df.columns:
            print(f"❌ Error: Target '{self.config.TARGET}' no encontrado en dataset")
            print(f"   Columnas disponibles: {self.df.columns.tolist()}")
            return None
        
        return self.df
    
    def separar_features_target(self):
        """Separar features (X) y target (y)"""
        print("\n🔧 Separando features y target...")
        
        # Definir target
        self.y = self.df[self.config.TARGET].copy()
        
        # Definir features (excluyendo target y columnas que no deben usarse)
        excluir = [
            self.config.TARGET,
            'wd_77m_rad',  # Ya tenemos sin/cos
            'wd_10m_davis_rad',
            'timestamp'  # Ya está en el índice
        ]
        
        # Solo columnas existentes
        excluir = [col for col in excluir if col in self.df.columns]
        
        self.X = self.df.drop(columns=excluir)
        
        print(f"   • Features (X): {self.X.shape[1]} variables")
        print(f"   • Target (y): {self.y.name}")
        
        # Mostrar tipos de features
        print("\n📋 Tipos de features:")
        tipos = self.X.dtypes.value_counts()
        for tipo, count in tipos.items():
            print(f"   • {tipo}: {count} variables")
        
        # Estadísticas básicas del target
        print(f"\n📊 Estadísticas del target ({self.config.TARGET}):")
        print(f"   • Media: {self.y.mean():.3f} m/s")
        print(f"   • Std: {self.y.std():.3f} m/s")
        print(f"   • Min: {self.y.min():.3f} m/s")
        print(f"   • Max: {self.y.max():.3f} m/s")
        print(f"   • Completitud: {self.y.notna().sum()}/{len(self.y)} ({self.y.notna().sum()/len(self.y)*100:.1f}%)")
        
        return self.X, self.y
    
    def identificar_features_categoricos(self):
        """Identificar features categóricos"""
        print("\n🏷️ Identificando features categóricos...")
        
        categoricos = []
        for col in self.X.columns:
            if self.X[col].dtype == 'object' or self.X[col].nunique() < 10:
                categoricos.append(col)
        
        if categoricos:
            print(f"   • Features categóricos encontrados: {len(categoricos)}")
            for col in categoricos:
                print(f"     - {col}: {self.X[col].nunique()} categorías")
        else:
            print("   • No se encontraron features categóricos explícitos")
        
        return categoricos
    
    def verificar_fuga_datos(self):
        """Verificar que no hay data leakage"""
        print("\n🔒 Verificando data leakage...")
        
        issues = []
        
        # 1. Verificar que no hay lags que usen información futura
        for col in self.X.columns:
            if 'lag' in col and self.X[col].isna().mean() < 0.1:
                # Verificar correlación con target actual (no debería ser alta)
                corr = self.X[col].corr(self.y)
                if abs(corr) > 0.9:
                    issues.append(f"Alta correlación con target en {col}: {corr:.3f}")
        
        # 2. Verificar que no hay variables con información del futuro
        # (esto ya se aseguró en Capítulo 5 con shift negativo)
        
        if issues:
            print("   ⚠️  Posibles issues de data leakage:")
            for issue in issues:
                print(f"     • {issue}")
        else:
            print("   ✅ No se detectaron issues de data leakage")
        
        return len(issues) == 0
    
    def guardar_dataset_preparado(self):
        """Guardar dataset preparado para referencia"""
        dataset_preparado = pd.concat([self.X, self.y], axis=1)
        
        ruta_salida = self.config.OUTPUT_DIR / "dataset_preparado.parquet"
        dataset_preparado.to_parquet(ruta_salida)
        
        print(f"\n💾 Dataset preparado guardado en: {ruta_salida}")
        
        # Guardar también descripción
        descripcion = {
            'n_features': self.X.shape[1],
            'n_samples': len(self.X),
            'features_list': self.X.columns.tolist(),
            'target_name': self.y.name,
            'timestamp': self.config.get_timestamp()
        }
        
        import json
        ruta_desc = self.config.OUTPUT_DIR / "dataset_descripcion.json"
        with open(ruta_desc, 'w', encoding='utf-8') as f:
            json.dump(descripcion, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Descripción guardada en: {ruta_desc}")
        
        return ruta_salida
    
    def ejecutar_preparacion_completa(self):
        """Ejecutar preparación completa"""
        self.cargar_dataset()
        if self.df is None:
            return None
        
        self.separar_features_target()
        self.identificar_features_categoricos()
        self.verificar_fuga_datos()
        self.guardar_dataset_preparado()
        
        return self.X, self.y, self.df