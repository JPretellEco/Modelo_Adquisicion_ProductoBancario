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
    PROCESSED_DATASET_PATH,
    TARGET_COL,
)

app = typer.Typer()

INGRESO_ORD_MAP = {
    "1.<=1000": 1,
    "2.<1000-1300]": 2,
    "3.<1300-2000]": 3,
    "4.<2000-3500]": 4,
    "5.<3500-5000]": 5,
    "6.<5000-10000]": 6,
    "7.<10000-15000]": 7,
    "8.>15000": 8,
}

INGRESO_MID_MAP = {
    "1.<=1000": 850.0,
    "2.<1000-1300]": 1150.0,
    "3.<1300-2000]": 1650.0,
    "4.<2000-3500]": 2750.0,
    "5.<3500-5000]": 4250.0,
    "6.<5000-10000]": 7500.0,
    "7.<10000-15000]": 12500.0,
    "8.>15000": 18000.0,
}

EDAD_ORD_MAP = {
    "1.<=30": 1,
    "2.<30-35]": 2,
    "3.<35-40]": 3,
    "4.<40-45]": 4,
    "5.<45-50]": 5,
    "6.<50-55]": 6,
    "7.<55-60]": 7,
    "8.<60-65]": 8,
    "9.>65": 9,
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera predictores financieros y conductuales ex-ante a nivel de fila
    (estrictamente libre de data leakage temporal).
    """
    d = df.copy()

    # 1. Codificación ordinal y proxy monetario de ingreso
    d["Ingreso_Ord"] = d["RangoIngreso"].map(INGRESO_ORD_MAP).astype(np.int8)
    d["Ingreso_Mid"] = d["RangoIngreso"].map(INGRESO_MID_MAP).astype(np.float64)
    d["Edad_Ord"] = d["RangoEdad"].map(EDAD_ORD_MAP).astype(np.int8)

    # 2. Utilización reciente de tarjeta de crédito y tensión de línea
    d["Utilizacion_TC_1"] = np.where(
        d["CreditCardTotalCreditLimit_T1"] > 0,
        (d["CreditCardTotalBalance_1"] / d["CreditCardTotalCreditLimit_T1"]).clip(0.0, 1.5),
        0.0,
    )
    d["Delta_Utilizacion_TC_1_T1"] = d["Utilizacion_TC_1"] - d["Rat_SaturacionTC_T1_clean"]
    d["Linea_Disponible_Est"] = (
        d["CreditCardTotalCreditLimit_T1"] - d["CreditCardTotalBalance_1"]
    ).clip(lower=0.0)
    d["Ratio_LineaTC_Ingreso"] = d["CreditCardTotalCreditLimit_T1"] / d["Ingreso_Mid"]

    # 3. Momentum de endeudamiento en Tarjeta de Crédito y Préstamos Personales
    d["Delta_CC_Bal_1_T1"] = d["CreditCardTotalBalance_1"] - d["CreditCardTotalBalance_T1"]
    d["Delta_CC_Bal_T1_T2"] = d["CreditCardTotalBalance_1"] - d["CreditCardTotalBalance_T2"]
    d["Ratio_CC_Bal_1_T1"] = np.where(
        d["CreditCardTotalBalance_T1"] > 10.0,
        (d["CreditCardTotalBalance_1"] / d["CreditCardTotalBalance_T1"]).clip(0.0, 5.0),
        np.where(d["CreditCardTotalBalance_1"] > 10.0, 2.0, 1.0),
    )

    d["Tiene_Prestamo_Personal"] = (d["PersonalLoanTotalBalance_T1"] > 0).astype(np.int8)
    d["Delta_PL_Bal_T1_T2"] = d["PersonalLoanTotalBalance_T1"] - d["PersonalLoanTotalBalance_T2"]

    # 4. Deuda total consolidada y carga relativa al ingreso
    d["Deuda_Total_1"] = d["CreditCardTotalBalance_1"] + d["PersonalLoanTotalBalance_T1"]
    d["Ratio_DeudaTotal_Ingreso"] = d["Deuda_Total_1"] / d["Ingreso_Mid"]

    # 5. Concentración bancaria (Share of Wallet en Bancos Grandes: BCP, BBVA, IBK, SBP)
    d["Share_BG_CC_1"] = np.where(
        d["CreditCardTotalBalance_1"] > 0,
        (d["BGCreditCardBalance_1"] / d["CreditCardTotalBalance_1"]).clip(0.0, 1.0),
        0.0,
    )
    d["Share_BG_PL_1"] = np.where(
        d["PersonalLoanTotalBalance_T1"] > 0,
        (d["BGPersonalLoanBalance_1"] / d["PersonalLoanTotalBalance_T1"]).clip(0.0, 1.0),
        0.0,
    )

    # 6. Aceleración de apalancamiento y profundidad de productos
    d["Delta_Apalancamiento_T1_6UM"] = (
        d["Mean_Rat_Apalancamiento_T1_clean"] - d["Mean_Rat_Apalancamiento_6UM_clean"]
    )
    d["Productos_Por_Banco"] = np.where(
        d["NroBanks_01_T1"] > 0,
        d["NRO_PROD_FIN_1"] / d["NroBanks_01_T1"],
        d["NRO_PROD_FIN_1"].astype(np.float64),
    )
    d["Delta_Prod_Fin_1_6UM"] = d["NRO_PROD_FIN_1"] - d["NRO_PROD_FIN_6UM"]

    # 7. Madurez de relación y suavizamiento logarítmico de colas derechas
    d["Es_Cliente_Reciente_TC"] = (d["AntMeses"] <= 6).astype(np.int8)
    d["Log_AntMeses"] = np.log1p(d["AntMeses"])
    d["Log_CreditLimit"] = np.log1p(d["CreditCardTotalCreditLimit_T1"])
    d["Log_DeudaTotal_1"] = np.log1p(d["Deuda_Total_1"])

    return d


def get_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Retorna las listas ordenadas de variables numéricas y categóricas del modelo."""
    exclude = set(ID_COLS + [TARGET_COL] + ORDINAL_RAW_COLS + CAT_FEATURES)
    num_features = [c for c in df.columns if c not in exclude]
    return num_features, list(CAT_FEATURES)


@app.command()
def main(
    input_path: Path = INTERIM_DATASET_PATH,
    output_path: Path = PROCESSED_DATASET_PATH,
) -> None:
    """Ejecuta el pipeline de ingeniería de variables y guarda la tabla analítica final."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo intermedio en {input_path}. "
            "Ejecute primero: python -m prueba_tecnica_ds.dataset"
        )

    logger.info(f"Cargando dataset saneado desde {input_path}...")
    df_clean = pd.read_parquet(input_path)

    df_feat = build_features(df_clean)
    num_features, cat_features = get_feature_lists(df_feat)

    # Verificación estricta de ausencia de NaNs o infinitos en predictores
    nulls = int(df_feat[num_features + cat_features].isnull().sum().sum())
    infs = int(np.isinf(df_feat[num_features].to_numpy()).sum())
    if nulls > 0 or infs > 0:
        raise ValueError(f"Error de calidad en features: {nulls} nulos, {infs} infinitos.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_parquet(output_path, index=False)
    logger.success(
        f"Tabla analítica exportada en {output_path} | "
        f"Total predictores: {len(num_features) + len(cat_features)} "
        f"({len(num_features)} numéricas, {len(cat_features)} categóricas)."
    )


if __name__ == "__main__":
    app()