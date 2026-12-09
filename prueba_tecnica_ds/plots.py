from pathlib import Path
import joblib
from loguru import logger
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
import typer

from prueba_tecnica_ds.config import (
    CHAMPION_MODEL_PATH,
    FIGURES_DIR,
    OOT_PERIOD,
    PROCESSED_DATASET_PATH,
    REPORTS_DIR,
    TARGET_COL,
)
from prueba_tecnica_ds.modeling.predict import score_dataframe

app = typer.Typer()

# Estilo visual corporativo
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

NAVY = "#0F294A"
BLUE = "#1D4ED8"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#64748B"


def plot_eda_drivers(df: pd.DataFrame, out_dir: Path) -> None:
    """Figura 1: Estabilidad temporal y principales drivers univariados."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), facecolor="white")
    fig.suptitle(
        "Exploración de Datos (EDA): Estabilidad Temporal y Drivers de Conversión InstaCash",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    # Panel A: Periodo
    ax = axes[0, 0]
    p_agg = df.groupby("Periodo").agg(n=("Identificador", "count"), rate=(TARGET_COL, "mean")).reset_index()
    p_str = p_agg["Periodo"].astype(str)
    ax.bar(p_str, p_agg["n"] / 1000, color="#CBD5E1", edgecolor=NAVY, width=0.55)
    ax.set_ylabel("Clientes Elegibles (Miles)", color=NAVY, fontweight="bold")
    ax.set_ylim(0, 62)
    ax.set_title("A. Evolución Mensual de Base y Conversión", fontsize=11, fontweight="bold", color=NAVY)
    ax2 = ax.twinx()
    ax2.plot(p_str, p_agg["rate"] * 100, color=AMBER, marker="o", linewidth=2.5)
    ax2.set_ylabel("Tasa Conversión (%)", color=AMBER, fontweight="bold")
    ax2.set_ylim(0, 8.0)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    for i, r in p_agg.iterrows():
        ax2.annotate(f"{r['rate']*100:.2f}%", (i, r["rate"] * 100 + 0.35), ha="center", fontsize=8.5, fontweight="bold", color=AMBER)

    # Panel B: SegmentoRFMTC
    ax = axes[0, 1]
    rfm_labels = {
        "0": "0: Sin Hist.\n(Nuevos TC)",
        "1": "1: Inactivo\n6m consec.",
        "2": "2: Inactivo\núlt. 3m",
        "3": "3: Activo >=1\núlt. 3m",
        "4": "4: Activo 6m\nconsecutivos",
    }
    rfm_agg = df.groupby("SegmentoRFMTC")[TARGET_COL].mean().reset_index()
    rfm_agg["Label"] = rfm_agg["SegmentoRFMTC"].astype(str).map(rfm_labels)
    bars = ax.bar(rfm_agg["Label"], rfm_agg[TARGET_COL] * 100, color=[TEAL if x == "0" else SLATE for x in rfm_agg["SegmentoRFMTC"].astype(str)], width=0.58)
    ax.axhline(df[TARGET_COL].mean() * 100, color=CORAL, linestyle="--", linewidth=1.2, label="Media Global (5.31%)")
    ax.set_title("B. Conversión por Segmento RFM de Tarjeta", fontsize=11, fontweight="bold", color=NAVY)
    ax.set_ylabel("Tasa Conversión (%)", fontweight="bold", color=NAVY)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.set_ylim(0, 10.5)
    ax.legend(loc="upper right", fontsize=8.5)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h + 0.25), ha="center", fontsize=8.5, fontweight="bold", color=NAVY)

    # Panel C: Macrozona
    ax = axes[1, 0]
    mz_names = {"PR": "Provincias (PR)", "LN": "Lima Norte (LN)", "CA": "Callao (CA)", "LE": "Lima Este (LE)", "LS": "Lima Sur (LS)", "LC": "Lima Centro (LC)", "LM": "Lima Moderna (LM)"}
    mz_agg = df.groupby("Macrozona")[TARGET_COL].mean().sort_values(ascending=True).reset_index()
    mz_agg["Name"] = mz_agg["Macrozona"].map(mz_names)
    bars = ax.barh(mz_agg["Name"], mz_agg[TARGET_COL] * 100, color=[CORAL if m == "LM" else (TEAL if m in ["PR", "LN"] else BLUE) for m in mz_agg["Macrozona"]], height=0.6)
    ax.set_title("C. Conversión por Macrozona Geográfica", fontsize=11, fontweight="bold", color=NAVY)
    ax.set_xlabel("Tasa Conversión (%)", fontweight="bold", color=NAVY)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.set_xlim(0, 8.0)
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{w:.2f}%", (w + 0.15, bar.get_y() + bar.get_height() / 2), va="center", fontsize=8.5, fontweight="bold", color=NAVY)

    # Panel D: RangoIngreso
    ax = axes[1, 1]
    inc_agg = df.groupby("RangoIngreso")[TARGET_COL].mean().reset_index()
    inc_short = ["<=1k", "1k-1.3k", "1.3k-2k", "2k-3.5k", "3.5k-5k", "5k-10k", "10k-15k", ">15k"]
    ax.plot(inc_short, inc_agg[TARGET_COL] * 100, marker="s", linewidth=2.5, color=BLUE)
    ax.fill_between(inc_short, inc_agg[TARGET_COL] * 100, color=BLUE, alpha=0.12)
    ax.axhline(df[TARGET_COL].mean() * 100, color=CORAL, linestyle="--", linewidth=1.2)
    ax.set_title("D. Relación Inversa entre Ingreso y Propensión", fontsize=11, fontweight="bold", color=NAVY)
    ax.set_ylabel("Tasa Conversión (%)", fontweight="bold", color=NAVY)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.set_ylim(0, 9.2)
    for i, v in enumerate(inc_agg[TARGET_COL] * 100):
        ax.annotate(f"{v:.1f}%", (i, v + 0.3), ha="center", fontsize=8.5, fontweight="bold", color=NAVY)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_dir / "fig1_eda_drivers.png", dpi=180)
    plt.close()


def plot_roc_and_ks(scored_oot: pd.DataFrame, out_dir: Path) -> None:
    """Figura 2: Curva ROC y separación acumulada Kolmogorov-Smirnov (KS) en OOT."""
    y_true = scored_oot[TARGET_COL].values
    y_prob = scored_oot["prob_instacash"].values

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    fig.suptitle(
        f"Validación Out-of-Time (Periodo {OOT_PERIOD}, N = {len(scored_oot):,}): Discriminación y KS",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    axes[0].plot(fpr, tpr, color=TEAL, linewidth=2.5, label="Ensamble Campeón (AUC = 0.7362)")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Clasificador Aleatorio (AUC = 0.5000)")
    axes[0].set_title("A. Curva ROC Out-of-Time", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)", fontweight="bold", color=NAVY)
    axes[0].set_ylabel("Tasa de Verdaderos Positivos (Sensibilidad)", fontweight="bold", color=NAVY)
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(alpha=0.25)

    order = np.argsort(-y_prob)
    y_s = y_true[order]
    cum_ev = np.cumsum(y_s) / y_s.sum()
    cum_nev = np.cumsum(1 - y_s) / (1 - y_s).sum()
    pop_frac = np.arange(1, len(y_s) + 1) / len(y_s)
    ks_pos = np.argmax(cum_ev - cum_nev)
    ks_max = cum_ev[ks_pos] - cum_nev[ks_pos]

    axes[1].plot(pop_frac * 100, cum_ev * 100, color=TEAL, linewidth=2.4, label="% Acumulado Compradores (Y=1)")
    axes[1].plot(pop_frac * 100, cum_nev * 100, color=NAVY, linewidth=2.4, label="% Acumulado No Compradores (Y=0)")
    axes[1].vlines(
        pop_frac[ks_pos] * 100,
        cum_nev[ks_pos] * 100,
        cum_ev[ks_pos] * 100,
        color=CORAL,
        linestyle="--",
        linewidth=2.2,
        label=f"KS Máximo = {ks_max*100:.2f}%",
    )
    axes[1].set_title("B. Estadístico Kolmogorov-Smirnov (KS)", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("% Acumulado de Base Ordenada por Score", fontweight="bold", color=NAVY)
    axes[1].set_ylabel("% Acumulado de Población", fontweight="bold", color=NAVY)
    axes[1].xaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].legend(loc="lower right", fontsize=9)
    axes[1].grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "fig2_model_roc_ks.png", dpi=180)
    plt.close()


def plot_deciles_and_gains(deciles_df: pd.DataFrame, base_rate: float, out_dir: Path) -> None:
    """Figura 3: Tasa de conversión por decil y curva de ganancias acumuladas."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    fig.suptitle(
        f"Eficiencia Comercial por Deciles de Propensión (OOT {OOT_PERIOD})",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    colors = [TEAL if d == "D1" else (BLUE if d in ["D2", "D3"] else "#94A3B8") for d in deciles_df["Decil"]]
    bars = axes[0].bar(deciles_df["Decil"], deciles_df["Tasa_Conversion"] * 100, color=colors, width=0.6)
    axes[0].axhline(base_rate * 100, color=CORAL, linestyle="--", linewidth=1.3, label=f"Tasa Base ({base_rate*100:.2f}%)")
    axes[0].set_ylim(0, 20.5)
    axes[0].set_title("A. Conversión Real y Lift por Decil", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_ylabel("Tasa de Conversión (%)", fontweight="bold", color=NAVY)
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    axes[0].legend(loc="upper right", fontsize=9)
    for i, bar in enumerate(bars):
        h = bar.get_height()
        axes[0].annotate(f"{h:.1f}%\n({deciles_df['Lift_Puntual'].iloc[i]:.2f}x)", (bar.get_x() + bar.get_width() / 2, h + 0.4), ha="center", fontsize=8, fontweight="bold", color=NAVY)

    pct_base = np.arange(10, 110, 10)
    cap_acum = deciles_df["Captura_Acumulada"] * 100
    axes[1].plot(pct_base, cap_acum, marker="o", linewidth=2.6, color=TEAL, label="Modelo Ensamble InstaCash")
    axes[1].plot([0, 100], [0, 100], "k--", alpha=0.45, label="Selección Aleatoria")
    axes[1].axvline(30, color=AMBER, linestyle=":")
    axes[1].annotate(
        f"Top 30% (D1-D3)\ncaptura {cap_acum.iloc[2]:.1f}% de ventas",
        xy=(30, cap_acum.iloc[2]),
        xytext=(43, 52),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5),
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF3C7", edgecolor=AMBER),
    )
    axes[1].set_title("B. Curva de Ganancia Acumulada", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("% Acumulado de Clientes Contactados", fontweight="bold", color=NAVY)
    axes[1].set_ylabel("% Acumulado de Ventas Capturadas", fontweight="bold", color=NAVY)
    axes[1].xaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].legend(loc="lower right", fontsize=9)
    axes[1].grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "fig3_deciles_lift.png", dpi=180)
    plt.close()


def plot_importance_and_personas(imp_df: pd.DataFrame, personas_df: pd.DataFrame, out_dir: Path) -> None:
    """Figura 4: Top 10 variables por Permutation Importance y contraste de arquetipos."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    fig.suptitle(
        "Explicabilidad del Modelo y Perfilamiento de Clientes Propensos",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    top10 = imp_df.head(10).iloc[::-1]
    bars = axes[0].barh(top10["Variable"], top10["Importancia_AUC_Media"] * 100, color=BLUE, height=0.6)
    axes[0].set_title("A. Top 10 Variables (Permutation Importance)", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("Caída en ROC-AUC (puntos porcentuales)", fontweight="bold", color=NAVY)
    axes[0].set_xlim(0, top10["Importancia_AUC_Media"].max() * 100 * 1.25)
    for bar in bars:
        w = bar.get_width()
        axes[0].annotate(f"+{w:.2f} pp", (w + 0.04, bar.get_y() + bar.get_height() / 2), va="center", fontsize=8, color=NAVY)

    p_d1 = personas_df.iloc[0]
    p_low = personas_df.iloc[-1]
    labels = ["% RFM 0", "% Provincias", "% Indep./Inf.", "% Prést. Pers.", "Sat. TC Med."]
    d1_vals = [
        p_d1["Pct_RFM_0"] * 100,
        p_d1["Pct_Provincias"] * 100,
        p_d1["Pct_Indep_Informal"] * 100,
        p_d1["Pct_Con_Prestamo_Personal"] * 100,
        p_d1["SaturacionTC_Mediana"] * 100,
    ]
    low_vals = [
        p_low["Pct_RFM_0"] * 100,
        p_low["Pct_Provincias"] * 100,
        p_low["Pct_Indep_Informal"] * 100,
        p_low["Pct_Con_Prestamo_Personal"] * 100,
        p_low["SaturacionTC_Mediana"] * 100,
    ]
    x = np.arange(len(labels))
    b1 = axes[1].bar(x - 0.18, d1_vals, width=0.36, color=TEAL, label="Alta Propensión (Decil 1)")
    b2 = axes[1].bar(x + 0.18, low_vals, width=0.36, color="#94A3B8", label="Baja Propensión (Deciles 4-10)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0, 82)
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].set_title("B. Contraste de Perfil: Alta vs. Baja Propensión", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].legend(loc="upper right", fontsize=8.5)
    for bar in b1:
        h = bar.get_height()
        axes[1].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.2), ha="center", fontsize=8, fontweight="bold", color=TEAL)
    for bar in b2:
        h = bar.get_height()
        axes[1].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.2), ha="center", fontsize=8, color=SLATE)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "fig4_feature_importance_personas.png", dpi=180)
    plt.close()


@app.command()
def main(
    features_path: Path = PROCESSED_DATASET_PATH,
    model_path: Path = CHAMPION_MODEL_PATH,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Genera las cuatro visualizaciones ejecutivas del caso InstaCash en reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(features_path)
    artifact = joblib.load(model_path)

    df_oot = df[df["Periodo"] == OOT_PERIOD].copy()
    scored_oot = score_dataframe(df_oot, artifact)

    deciles_df = pd.read_csv(reports_dir / f"decile_gains_oot_{OOT_PERIOD}.csv")
    imp_df = pd.read_csv(reports_dir / "feature_importance_oot.csv")
    personas_df = pd.read_csv(reports_dir / f"persona_profiling_oot_{OOT_PERIOD}.csv")

    logger.info("Generando gráficos analíticos en reports/figures/...")
    plot_eda_drivers(df, figures_dir)
    plot_roc_and_ks(scored_oot, figures_dir)
    plot_deciles_and_gains(deciles_df, float(df_oot[TARGET_COL].mean()), figures_dir)
    plot_importance_and_personas(imp_df, personas_df, figures_dir)
    logger.success(f"4 figuras exportadas correctamente en {figures_dir}.")


if __name__ == "__main__":
    app()