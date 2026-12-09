from pathlib import Path
from loguru import logger
import numpy as np
import pandas as pd
import typer

from prueba_tecnica_ds.config import (
    CAT_FEATURES,
    ID_COLS,
    INTERIM_DATASET_PATH,
    ORDINAL_RAW_COLS,
    RAW_DATASET_PATH,
    TARGET_COL,
)

app = typer.Typer()


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Verifica integridad estructural, completitud y unicidad de llave primaria."""
    required_cols = set(ID_COLS + [TARGET_COL] + CAT_FEATURES + ORDINAL_RAW_COLS)
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Faltan columnas obligatorias en el dataset crudo: {missing_cols}")

    null_count = int(df.isnull().sum().sum())
    if null_count > 0:
        logger.warning(f"Se detectaron {null_count} valores nulos en el dataset crudo.")

    dup_count = int(df.duplicated(subset=ID_COLS).sum())
    if dup_count > 0:
        raise ValueError(f"Se detectaron {dup_count} duplicados en la llave primaria {ID_COLS}.")

    logger.info(
        f"Esquema validado: {df.shape[0]:,} filas x {df.shape[1]} columnas | "
        f"Clientes únicos: {df['Identificador'].nunique():,} | "
        f"Tasa base {TARGET_COL}: {df[TARGET_COL].mean():.4%}"
    )


def clean_rcc_artifacts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica winsorización determinística sobre artefactos de ratios financieros (RCC)
    con denominadores cercanos a cero o redondeos contables, preservando las
    variables originales para modelos basados en árboles.
    """
    d = df.copy()

    # 1. Redondeo marginal > 1.0 en Share of Wallet de Bancos Grandes (4,679 registros)
    d["Rat_SOWBG_T1_clean"] = d["Rat_SOWBG_T1"].clip(lower=0.0, upper=1.0)

    # 2. Sobregiros temporales > 100% en saturación de tarjeta (346 registros, max 7.35)
    d["Rat_SaturacionTC_T1_clean"] = d["Rat_SaturacionTC_T1"].clip(lower=0.0, upper=1.5)

    # 3. Explosión por deuda TC mínima en el denominador (max 1,133.03)
    d["Rat_Ing_DeudaTC_T1_clean"] = d["Rat_Ing_DeudaTC_T1"].clip(lower=0.0, upper=50.0)

    # 4. Explosión por saldo de préstamo personal cercano a cero en T1 (max 1.22e6)
    d["PersonalLoanTotalBalance_T2_T1_clean"] = d["PersonalLoanTotalBalance_T2_T1"].clip(
        lower=0.0, upper=10.0
    )

    # 5. Acotamiento de colas extremas en ratios de apalancamiento sistémico
    d["Mean_Rat_Apalancamiento_T1_clean"] = d["Mean_Rat_Apalancamiento_T1"].clip(
        lower=0.0, upper=25.0
    )
    d["Mean_Rat_Apalancamiento_6UM_clean"] = d["Mean_Rat_Apalancamiento_6UM"].clip(
        lower=0.0, upper=25.0
    )

    # Estandarización de tipos categóricos y enteros
    for col in CAT_FEATURES:
        d[col] = d[col].astype(str).str.strip()

    d[TARGET_COL] = d[TARGET_COL].astype(np.int8)
    d["Periodo"] = d["Periodo"].astype(np.int32)
    d["Identificador"] = d["Identificador"].astype(np.int64)

    return d


@app.command()
def main(
    input_path: Path = RAW_DATASET_PATH,
    output_path: Path = INTERIM_DATASET_PATH,
) -> None:
    """Ejecuta el pipeline de ingesta, validación y saneamiento inicial."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"No se encontró la fuente de datos en: {input_path}\n"
            "Coloque 'Base InstaCash Original.csv' dentro de data/raw/."
        )

    logger.info(f"Cargando datos crudos desde {input_path}...")
    df_raw = pd.read_csv(input_path)

    validate_raw_schema(df_raw)
    df_clean = clean_rcc_artifacts(df_raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(output_path, index=False)
    logger.success(
        f"Dataset saneado exportado en {output_path} "
        f"({df_clean.shape[0]:,} filas x {df_clean.shape[1]} columnas)."
    )


if __name__ == "__main__":
    app()