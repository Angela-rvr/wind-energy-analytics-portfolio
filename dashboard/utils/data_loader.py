# dashboard/utils/data_loader.py
import json
import pandas as pd
import os
from pathlib import Path

# Configurar rutas base
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

def load_kpis_metricas_clave():
    """Cargar KPIs energéticos clave desde JSON"""
    file_path = DATA_ROOT / "gold/impacto_energetico/tablas/7.5_metricas_clave.json"
    
    if not file_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Extraer datos del modelo Ridge (modelo seleccionado)
    ridge_data = data.get('ridge', {})
    persistence_data = data.get('persistence', {})
    
    # Calcular mejora vs persistencia si no está directamente
    if 'mejora_vs_persistencia_pct' not in ridge_data:
        if ridge_data.get('delta_AEP_pct') and persistence_data.get('delta_AEP_pct'):
            mejora = (abs(persistence_data['delta_AEP_pct']) - abs(ridge_data['delta_AEP_pct'])) / abs(persistence_data['delta_AEP_pct']) * 100
            ridge_data['mejora_vs_persistencia_pct'] = round(mejora, 1)
    
    return ridge_data

def load_resumen_metricas_csv():
    """Cargar tabla resumen de métricas en CSV"""
    file_path = DATA_ROOT / "gold/impacto_energetico/tablas/7.5_resumen_metricas_clave.csv"
    
    if not file_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {file_path}")
    
    return pd.read_csv(file_path)

def load_resumen_ejecutivo_json():
    """Cargar resumen ejecutivo si existe"""
    file_path = DATA_ROOT / "gold/impacto_energetico/reportes/resumen_ejecutivo.json"
    
    if file_path.exists():
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def get_metricas_ml():
    """Cargar métricas de modelos ML para comparación"""
    metrics_paths = {
        'ridge': DATA_ROOT / "gold/ml_results/metrics/ridge_metrics.csv",
        'persistence': DATA_ROOT / "gold/ml_results/metrics/persistence_metrics.csv",
        'random_forest': DATA_ROOT / "gold/ml_results/metrics/random_forest_metrics.csv"
    }
    
    metrics = {}
    for model, path in metrics_paths.items():
        if path.exists():
            df = pd.read_csv(path)
            # Buscar métricas de test set
            test_metrics = df[df['set'] == 'test']
            if not test_metrics.empty:
                metrics[model] = test_metrics.iloc[0].to_dict()
    
    return metrics

def get_image_path(image_name):
    """Obtener ruta completa de imagen"""
    image_mapping = {
        'metricas_clave': 'gold/impacto_energetico/graficos/7.5_metricas_clave.png',
        'error_por_ws': 'gold/impacto_energetico/graficos/7.3_error_por_ws.png',
        'energia_acumulada': 'gold/impacto_energetico/graficos/7.2_energia_acumulada.png',
        'rosa_vientos': 'gold_intermediate/eda/capitulo_3_report/graficos/05_rosa_vientos_climatologica.png'
    }
    
    if image_name in image_mapping:
        path = DATA_ROOT / image_mapping[image_name]
        if path.exists():
            return path
    
    return None