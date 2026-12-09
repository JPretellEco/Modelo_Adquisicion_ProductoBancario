from pathlib import Path
import joblib
from loguru import logger
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import typer

from prueba_tecnica_ds.config import (
    CHAMPION_MODEL_PATH,
    OOT_PERIOD,
    PROCESSED_DATASET_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from prueba_tecnica_ds.features import get_feature_lists

app = typer.Typer()


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Calcula el Population Stability Index (PSI) entre el score Train y OOT."""
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    exp_dist = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    act_dist = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    exp_dist = np.clip(exp_dist, 1e-6, None)
    act_dist = np.clip(act_dist, 1e-6, None)
    return float(np.sum((act_dist - exp_dist) * np.log(act_dist / exp_dist)))


def evaluate_binary_classifier(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Calcula métricas estándar de banca minorista y clasificación desbalanceada."""
    auc = roc_auc_score(y_true, y_prob)
    gini = 2.0 * auc - 1.0
    pr_auc = average_precision_score(y_true, y_prob)
    ks = ks_2samp(y_prob[y_true == 1], y_prob[y_true == 0]).statistic
    brier = brier_score_loss(y_true, y_prob)

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    base_rate = y_true.mean()
    total_events = y_true.sum()

    n10 = int(len(y_true) * 0.10)
    n20 = int(len(y_true) * 0.20)

    conv_d1 = y_sorted[:n10].mean()
    lift_d1 = conv_d1 / base_rate
    cap_d1 = y_sorted[:n10].sum() / total_events

    conv_top20 = y_sorted[:n20].mean()
    lift_top20 = conv_top20 / base_rate
    cap_top20 = y_sorted[:n20].sum() / total_events

    best_f1, best_th = 0.0, 0.5
    for th in np.linspace(0.03, 0.30, 55):
        f1 = f1_score(y_true, (y_prob >= th).astype(int))
        if f1 > best_f1:
            best_f1, best_th = f1, th

    y_pred_opt = (y_prob >= best_th).astype(int)

    return {
        "Modelo": name,
        "ROC_AUC": round(float(auc), 4),
        "Gini": round(float(gini), 4),
        "KS": round(float(ks), 4),
        "PR_AUC": round(float(pr_auc), 4),
        "Brier_Score": round(float(brier), 4),
        "Conv_Decil1": round(float(conv_d1), 4),
        "Lift_Decil1": round(float(lift_d1), 2),
        "Captura_Decil1": round(float(cap_d1), 4),
        "Lift_Top20": round(float(lift_top20), 2),
        "Captura_Top20": round(float(cap_top20), 4),
        "Umbral_F1_Opt": round(float(best_th), 4),
        "F1_Opt": round(float(best_f1), 4),
        "Precision_Opt": round(float(precision_score(y_true, y_pred_opt)), 4),
        "Recall_Opt": round(float(recall_score(y_true, y_pred_opt)), 4),
    }


def prepare_hgb_matrix(
    df: pd.DataFrame,
    num_features: list[str],
    cat_features: list[str],
    cat_categories: dict[str, pd.Index] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.Index]]:
    """Prepara matriz con categorías alineadas para HistGradientBoostingClassifier."""
    X = df[num_features + cat_features].copy()
    learned_cats: dict[str, pd.Index] = {}
    for c in cat_features:
        s = X[c].astype(str)
        if cat_categories is None:
            cat_series = s.astype("category")
            learned_cats[c] = cat_series.cat.categories
            X[c] = cat_series
        else:
            X[c] = pd.Categorical(s, categories=cat_categories[c])
            learned_cats[c] = cat_categories[c]
    return X, learned_cats


def run_rolling_backtest(
    df: pd.DataFrame, num_features: list[str], cat_features: list[str]
) -> pd.DataFrame:
    """Evalúa estabilidad temporal mediante validación expanding-window OOT."""
    rows = []
    for val_period in [201609, 201610, 201611]:
        tr = df[df["Periodo"] < val_period]
        va = df[df["Periodo"] == val_period]
        X_tr, cats = prepare_hgb_matrix(tr, num_features, cat_features)
        X_va, _ = prepare_hgb_matrix(va, num_features, cat_features, cats)

        model = HistGradientBoostingClassifier(
            max_iter=280,
            learning_rate=0.045,
            max_leaf_nodes=31,
            min_samples_leaf=80,
            l2_regularization=5.0,
            categorical_features=cat_features,
            random_state=RANDOM_STATE,
        )
        model.fit(X_tr, tr[TARGET_COL].values)
        probs = model.predict_proba(X_va)[:, 1]
        metrics = evaluate_binary_classifier(f"OOT_{val_period}", va[TARGET_COL].values, probs)
        rows.append(
            {
                "Ventana_Train": f"201607-{tr['Periodo'].max()}",
                "Periodo_OOT": val_period,
                "Clientes_OOT": len(va),
                "Tasa_Base": round(float(va[TARGET_COL].mean()), 4),
                "ROC_AUC": metrics["ROC_AUC"],
                "Gini": metrics["Gini"],
                "KS": metrics["KS"],
                "PR_AUC": metrics["PR_AUC"],
                "Lift_Decil1": metrics["Lift_Decil1"],
                "Captura_Decil1": metrics["Captura_Decil1"],
            }
        )
    return pd.DataFrame(rows)


@app.command()
def main(
    input_path: Path = PROCESSED_DATASET_PATH,
    model_output_path: Path = CHAMPION_MODEL_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Entrena, valida Out-of-Time y serializa el modelo campeón de propensión."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"No se encontró {input_path}. Ejecute primero: python -m prueba_tecnica_ds.features"
        )

    logger.info(f"Cargando tabla analítica desde {input_path}...")
    df = pd.read_parquet(input_path)
    num_features, cat_features = get_feature_lists(df)
    all_features = num_features + cat_features

    # 1. Backtesting Rolling Out-of-Time
    logger.info("Ejecutando backtesting temporal expanding-window (201609, 201610, 201611)...")
    backtest_df = run_rolling_backtest(df, num_features, cat_features)
    logger.info(f"\n{backtest_df.to_string(index=False)}")

    # 2. Partición estricta In-Time (201607-201610) vs Out-of-Time (201611)
    train_df = df[df["Periodo"] < OOT_PERIOD].copy()
    oot_df = df[df["Periodo"] == OOT_PERIOD].copy()

    X_train_str = train_df[all_features].copy()
    X_oot_str = oot_df[all_features].copy()
    for c in cat_features:
        X_train_str[c] = X_train_str[c].astype(str)
        X_oot_str[c] = X_oot_str[c].astype(str)

    y_train = train_df[TARGET_COL].values
    y_oot = oot_df[TARGET_COL].values

    logger.info(
        f"Entrenando modelos | In-Time: N={len(train_df):,} (Conv={y_train.mean():.2%}) | "
        f"OOT ({OOT_PERIOD}): N={len(oot_df):,} (Conv={y_oot.mean():.2%})"
    )

    # Modelo 1: Regresión Logística L2 (Benchmark Lineal)
    pre_lr = ColumnTransformer(
        [
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features),
        ]
    )
    pipe_lr = Pipeline([("pre", pre_lr), ("clf", LogisticRegression(max_iter=1000, C=0.5))])
    pipe_lr.fit(X_train_str, y_train)
    pred_lr = pipe_lr.predict_proba(X_oot_str)[:, 1]

    # Modelo 2: Random Forest (Bagging)
    pre_rf = ColumnTransformer(
        [
            ("num", "passthrough", num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )
    pipe_rf = Pipeline(
        [
            ("pre", pre_rf),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=12,
                    min_samples_leaf=50,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipe_rf.fit(X_train_str, y_train)
    pred_rf = pipe_rf.predict_proba(X_oot_str)[:, 1]

    # Modelo 3: HistGradientBoosting (GBDT Regularizado)
    X_train_hgb, cat_categories = prepare_hgb_matrix(train_df, num_features, cat_features)
    X_oot_hgb, _ = prepare_hgb_matrix(oot_df, num_features, cat_features, cat_categories)

    hgb = HistGradientBoostingClassifier(
        max_iter=280,
        learning_rate=0.045,
        max_leaf_nodes=31,
        min_samples_leaf=80,
        l2_regularization=5.0,
        categorical_features=cat_features,
        random_state=RANDOM_STATE,
    )
    hgb.fit(X_train_hgb, y_train)
    pred_hgb = hgb.predict_proba(X_oot_hgb)[:, 1]

    # Modelo 4: Ensamble Campeón (0.75 GBDT + 0.25 RF)
    w_hgb, w_rf = 0.75, 0.25
    pred_ens = w_hgb * pred_hgb + w_rf * pred_rf
    pred_ens_train = (
        w_hgb * hgb.predict_proba(X_train_hgb)[:, 1]
        + w_rf * pipe_rf.predict_proba(X_train_str)[:, 1]
    )

    psi_score = compute_psi(pred_ens_train, pred_ens)
    logger.info(f"Estabilidad del Score (PSI Train vs OOT {OOT_PERIOD}): {psi_score:.6f}")

    benchmark_df = pd.DataFrame(
        [
            evaluate_binary_classifier("1. Regresión Logística L2 (Benchmark)", y_oot, pred_lr),
            evaluate_binary_classifier("2. Random Forest (Bagging)", y_oot, pred_rf),
            evaluate_binary_classifier("3. HistGradientBoosting (GBDT)", y_oot, pred_hgb),
            evaluate_binary_classifier("4. Ensamble Campeón (75% GBDT + 25% RF)", y_oot, pred_ens),
        ]
    )
    logger.info(f"\n=== BENCHMARK OUT-OF-TIME ({OOT_PERIOD}) ===\n{benchmark_df.to_string(index=False)}")

    # 3. Explicabilidad por Permutation Importance en muestra OOT
    logger.info("Calculando Permutation Importance sobre muestra OOT...")
    rng = np.random.RandomState(RANDOM_STATE)
    sub_idx = rng.choice(len(X_oot_hgb), size=5000, replace=False)
    perm = permutation_importance(
        hgb,
        X_oot_hgb.iloc[sub_idx],
        y_oot[sub_idx],
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "Variable": all_features,
            "Importancia_AUC_Media": perm.importances_mean,
            "Importancia_AUC_Std": perm.importances_std,
        }
    ).sort_values("Importancia_AUC_Media", ascending=False)

    # 4. Guardar reportes tabulares y serializar modelo campeón
    reports_dir.mkdir(parents=True, exist_ok=True)
    benchmark_df.to_csv(reports_dir / "model_benchmark_oot.csv", index=False)
    backtest_df.to_csv(reports_dir / "rolling_backtest_oot.csv", index=False)
    imp_df.to_csv(reports_dir / "feature_importance_oot.csv", index=False)

    model_artifact = {
        "model_name": "Champion_InstaCash_Ensemble_v1",
        "oot_period": OOT_PERIOD,
        "weights": {"hgb": w_hgb, "rf": w_rf},
        "hgb_model": hgb,
        "rf_pipeline": pipe_rf,
        "num_features": num_features,
        "cat_features": cat_features,
        "cat_categories": cat_categories,
        "psi_oot": psi_score,
        "oot_metrics": benchmark_df.iloc[-1].to_dict(),
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_artifact, model_output_path)
    logger.success(f"Modelo campeón serializado exitosamente en {model_output_path}.")


if __name__ == "__main__":
    app()