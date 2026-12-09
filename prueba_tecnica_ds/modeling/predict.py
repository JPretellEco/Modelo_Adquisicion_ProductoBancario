from pathlib import Path
import joblib
from loguru import logger
import numpy as np
import pandas as pd
import typer

from prueba_tecnica_ds.config import (
    CAMPAIGN_PARAMS,
    CHAMPION_MODEL_PATH,
    OOT_PERIOD,
    OOT_SCORING_PATH,
    PROCESSED_DATASET_PATH,
    REPORTS_DIR,
    TARGET_COL,
)
from prueba_tecnica_ds.modeling.train import prepare_hgb_matrix

app = typer.Typer()


def score_dataframe(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Aplica el ensamble campeón sobre un DataFrame procesado y asigna deciles y tiers."""
    num_features = artifact["num_features"]
    cat_features = artifact["cat_features"]
    cat_categories = artifact["cat_categories"]
    w_hgb = artifact["weights"]["hgb"]
    w_rf = artifact["weights"]["rf"]

    X_str = df[num_features + cat_features].copy()
    for c in cat_features:
        X_str[c] = X_str[c].astype(str)

    X_hgb, _ = prepare_hgb_matrix(df, num_features, cat_features, cat_categories)

    prob_hgb = artifact["hgb_model"].predict_proba(X_hgb)[:, 1]
    prob_rf = artifact["rf_pipeline"].predict_proba(X_str)[:, 1]

    scored = df.copy()
    scored["prob_instacash"] = w_hgb * prob_hgb + w_rf * prob_rf
    scored = scored.sort_values("prob_instacash", ascending=False).reset_index(drop=True)
    scored["Ranking"] = np.arange(1, len(scored) + 1)
    scored["Decil"] = pd.qcut(scored.index, q=10, labels=[f"D{i}" for i in range(1, 11)])

    scored["Tier_Propension"] = np.where(
        scored["Decil"] == "D1",
        "1. Alta Propensión (Decil 1 - Top 10%)",
        np.where(
            scored["Decil"].isin(["D2", "D3"]),
            "2. Propensión Media-Alta (Deciles 2-3)",
            "3. Baja Propensión (Deciles 4-10)",
        ),
    )

    scored["Accion_Comercial"] = np.where(
        scored["Decil"] == "D1",
        "Televentas Outbound Prioritario + Push App 1-Clic",
        np.where(
            scored["Decil"].isin(["D2", "D3"]),
            "Automatización Digital (App Móvil + SMS + Emailing)",
            "Banner Pasivo In-App (Exclusión Call Center)",
        ),
    )
    return scored


def build_decile_and_roi_tables(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye la matriz de ganancias acumuladas y la simulación financiera de ROI por decil."""
    base_rate = scored[TARGET_COL].mean()
    total_buyers = scored[TARGET_COL].sum()

    margen_por_venta = (
        CAMPAIGN_PARAMS["ticket_promedio"]
        * CAMPAIGN_PARAMS["spread_anual"]
        * CAMPAIGN_PARAMS["plazo_anios"]
        * CAMPAIGN_PARAMS["tasa_aprobacion_riesgos"]
    )

    dec_rows = []
    roi_rows = []
    cum_clients = 0
    cum_buyers = 0
    cum_margin = 0.0
    cum_cost = 0.0

    for idx, (decil, grp) in enumerate(scored.groupby("Decil", observed=False)):
        n_cli = int(len(grp))
        buyers = int(grp[TARGET_COL].sum())
        conv = float(grp[TARGET_COL].mean())
        lift = conv / base_rate

        cum_clients += n_cli
        cum_buyers += buyers

        dec_rows.append(
            {
                "Decil": str(decil),
                "Clientes": n_cli,
                "Score_Min": round(float(grp["prob_instacash"].min()), 4),
                "Score_Max": round(float(grp["prob_instacash"].max()), 4),
                "Score_Medio": round(float(grp["prob_instacash"].mean()), 4),
                "Adquirentes_Reales": buyers,
                "Tasa_Conversion": round(conv, 4),
                "Lift_Puntual": round(lift, 2),
                "Captura_Acumulada": round(cum_buyers / total_buyers, 4),
                "Lift_Acumulado": round((cum_buyers / cum_clients) / base_rate, 2),
            }
        )

        costo_unit = (
            CAMPAIGN_PARAMS["costo_televentas_unit"]
            if idx < 2
            else CAMPAIGN_PARAMS["costo_digital_unit"]
        )
        costo_decil = n_cli * costo_unit
        margen_decil = buyers * margen_por_venta
        util_decil = margen_decil - costo_decil

        cum_margin += margen_decil
        cum_cost += costo_decil
        util_acum = cum_margin - cum_cost

        roi_rows.append(
            {
                "Decil": str(decil),
                "Clientes": n_cli,
                "Ventas_Reales": buyers,
                "Desembolsos_Aprobados": round(buyers * CAMPAIGN_PARAMS["tasa_aprobacion_riesgos"], 1),
                "Margen_Bruto_S": round(margen_decil, 2),
                "Costo_Campana_S": round(costo_decil, 2),
                "Utilidad_Neta_Decil_S": round(util_decil, 2),
                "ROI_Decil": round(util_decil / costo_decil, 4),
                "Utilidad_Neta_Acum_S": round(util_acum, 2),
                "ROI_Acumulado": round(util_acum / cum_cost, 4),
                "Captura_Ventas_Acum": round(cum_buyers / total_buyers, 4),
            }
        )

    return pd.DataFrame(dec_rows), pd.DataFrame(roi_rows)


def build_persona_profile(scored: pd.DataFrame) -> pd.DataFrame:
    """Genera el perfilamiento comparativo por Tier de Propensión."""
    profile = (
        scored.groupby("Tier_Propension")
        .agg(
            Clientes=("Identificador", "count"),
            Tasa_Conversion_Real=(TARGET_COL, "mean"),
            Score_Predicho_Medio=("prob_instacash", "mean"),
            AntMeses_Mediana=("AntMeses", "median"),
            Pct_RFM_0=("SegmentoRFMTC", lambda s: (s == "0").mean()),
            SaturacionTC_Mediana=("Rat_SaturacionTC_T1_clean", "median"),
            Apalancamiento_Mediana=("Mean_Rat_Apalancamiento_T1_clean", "median"),
            LineaTC_Mediana=("CreditCardTotalCreditLimit_T1", "median"),
            Pct_Con_Prestamo_Personal=("Tiene_Prestamo_Personal", "mean"),
            Pct_Provincias=("Macrozona", lambda s: (s == "PR").mean()),
            Pct_Indep_Informal=("SituacionLaboral", lambda s: s.isin(["IND", "INF"]).mean()),
            Pct_Masculino=("Genero", lambda s: (s == "M").mean()),
        )
        .reset_index()
    )
    return profile


@app.command()
def main(
    input_path: Path = PROCESSED_DATASET_PATH,
    model_path: Path = CHAMPION_MODEL_PATH,
    output_scoring_path: Path = OOT_SCORING_PATH,
    reports_dir: Path = REPORTS_DIR,
    target_period: int = OOT_PERIOD,
) -> None:
    """Ejecuta el scoring batch sobre la cartera objetivo y genera reportes de negocio."""
    if not input_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            "Faltan insumos procesados o modelo entrenado. "
            "Ejecute primero: python -m prueba_tecnica_ds.modeling.train"
        )

    logger.info(f"Cargando modelo campeón desde {model_path}...")
    artifact = joblib.load(model_path)

    logger.info(f"Cargando cartera procesada desde {input_path} (Periodo={target_period})...")
    df = pd.read_parquet(input_path)
    df_target = df[df["Periodo"] == target_period].copy()

    scored = score_dataframe(df_target, artifact)
    deciles_df, roi_df = build_decile_and_roi_tables(scored)
    personas_df = build_persona_profile(scored)

    logger.info(f"\n=== MATRIZ DE DECILES ({target_period}) ===\n{deciles_df.to_string(index=False)}")
    logger.info(f"\n=== SIMULACIÓN ROI ({target_period}) ===\n{roi_df.to_string(index=False)}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    export_cols = [
        "Ranking",
        "Periodo",
        "Identificador",
        "prob_instacash",
        "Decil",
        "Tier_Propension",
        "Accion_Comercial",
        TARGET_COL,
    ]
    scored[export_cols].to_csv(output_scoring_path, index=False)
    deciles_df.to_csv(reports_dir / f"decile_gains_oot_{target_period}.csv", index=False)
    roi_df.to_csv(reports_dir / f"roi_simulation_oot_{target_period}.csv", index=False)
    personas_df.to_csv(reports_dir / f"persona_profiling_oot_{target_period}.csv", index=False)

    logger.success(
        f"Scoring completado ({len(scored):,} clientes) y reportes exportados en {reports_dir}."
    )


if __name__ == "__main__":
    app()