# Proyecto 17-Avatar-MLv1 - Panel de Prediccion  Eólica

## 📋 Descripción
Sistema integral de análisis de datos eólicos que incluye:
- **ETL**: Pipeline de ingestión y transformación de datos
- **EDA**: Análisis exploratorio completo
- **ML**: Modelos predictivos para velocidad del viento
- **Dashboard**: Visualización interactiva con Streamlit

# Ejecutar todo el proyecto
python run_project.py --all

- **Ejecutar Modulos Especificos**:
# Solo ETL
python run_project.py --etl

# Solo análisis exploratorio
python run_project.py --eda

# Solo modelos ML
python run_project.py --ml

# Solo dashboard
python run_project.py --dashboard

# Pipeline completo sin dashboard
python run_project.py --pipeline

# ESTRUCTURA DEL PROYECTO 
17-avatar-mlv1/
├── data/                 # Datos crudos y procesados
├── src/                  # Código fuente
│   ├── ETLPRO/          # Pipeline ETL (T1-T4)
│   ├── EDA/             # Análisis exploratorio
│   └── ML/              # Modelos de machine learning
├── dashboard/           # Aplicación Streamlit
├── models/              # Modelos entrenados
├── logs/                # Logs de ejecución
├── run_project.py       # Orquestador principal
├── requirements.txt     # Dependencias
└── README.md           # Esta documentación