from pathlib import Path

# Raíz del proyecto: Prueba_Tecnica_Ds/
PROJ_ROOT = Path(__file__).resolve().parents[1]

# Directorios de datos
DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Otros directorios estándar
MODELS_DIR = PROJ_ROOT / "models"
REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
REFERENCES_DIR = PROJ_ROOT / "references"

# Archivos fuente y artefactos intermedios/procesados
RAW_DATASET_PATH = RAW_DATA_DIR / "Base InstaCash Original.csv"
DICTIONARY_PATH = REFERENCES_DIR / "Diccionario_Variables.xlsx"

INTERIM_DATASET_PATH = INTERIM_DATA_DIR / "instacash_clean.parquet"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "instacash_features.parquet"

CHAMPION_MODEL_PATH = MODELS_DIR / "champion_instacash_ensemble.joblib"
OOT_SCORING_PATH = REPORTS_DIR / "scoring_instacash_oot_201611.csv"
DECILE_REPORT_PATH = REPORTS_DIR / "Analisis_Propension_Deciles_ROI_InstaCash.xlsx"

# Configuración de validación temporal (Out-of-Time)
OOT_PERIOD = 201611
RANDOM_STATE = 42

# Esquema de columnas base
ID_COLS = ["Periodo", "Identificador"]
TARGET_COL = "Target_TC"
CAT_FEATURES = ["SegmentoRFMTC", "SituacionLaboral", "Macrozona", "Genero"]
ORDINAL_RAW_COLS = ["RangoIngreso", "RangoEdad"]

# Parámetros financieros para simulación de campaña (Soles - PEN)
CAMPAIGN_PARAMS = {
    "ticket_promedio": 3500.0,
    "spread_anual": 0.18,
    "plazo_anios": 1.0,
    "tasa_aprobacion_riesgos": 0.85,
    "costo_televentas_unit": 4.50,  # Aplicado a Deciles 1 y 2
    "costo_digital_unit": 0.35,     # Aplicado a Deciles 3 a 10
}