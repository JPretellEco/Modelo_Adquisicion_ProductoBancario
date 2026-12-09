# Modelo Predictivo de Propensión InstaCash — Banco "X"

Pipeline modular de Ciencia de Datos para predecir la propensión de adquisición del producto **InstaCash** (línea paralela de efectivo en tarjeta de crédito sin afectar la línea regular de compras), perfilar los segmentos de mayor conversión y optimizar el retorno comercial (ROI).

## Estructura del Proyecto

```text
Prueba_Tecnica_Ds/
├── data/
│   ├── raw/               <- Colocar aquí: Base InstaCash Original.csv
│   ├── interim/           <- Datos saneados en formato Parquet
│   └── processed/         <- Dataset con 51 predictores listos para modelado
├── models/                <- Artefactos serializados (.joblib) del modelo campeón
├── notebooks/             <- Notebooks ejecutables de EDA, modelamiento y perfilamiento
├── prueba_tecnica_ds/     <- Código fuente modular del paquete Python
│   ├── config.py          <- Rutas centralizadas y parámetros de negocio
│   ├── dataset.py         <- Ingesta, auditoría de calidad y limpieza
│   ├── features.py        <- Ingeniería de variables financieras (anti-leakage)
│   └── modeling/
│       ├── train.py       <- Entrenamiento, benchmark y validación Out-of-Time
│       └── predict.py     <- Scoring batch y generación de matriz de deciles
├── references/            <- Diccionario_Variables.xlsx y enunciado del caso
├── reports/               <- Tablas de resultados, Excel de ROI, figuras y PPT
├── Makefile               <- Automatización de comandos del pipeline
├── pyproject.toml         <- Configuración del paquete Python
└── requirements.txt       <- Dependencias exactas del entorno