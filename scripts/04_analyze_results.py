"""
04_analyze_results.py
Analyse statistique multifactorielle (ANOVA) et génération des 4 figures officielles
Cible directe : ~/Bureau/results_global_consolidated.csv
"""

from pathlib import Path
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Fichier source exact et dossier de sortie
# ---------------------------------------------------------------------------
DESKTOP = Path.home() / "Bureau"
CSV_FILE = DESKTOP / "results_global_consolidated.csv"
OUTPUT_DIR = DESKTOP / "figures_memoire"
OUTPUT_DIR.mkdir(exist_ok=True)

# Configuration esthétique pour les figures de publication
plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.autolayout": True,
})


def load_data():
  if not CSV_FILE.exists():
    raise FileNotFoundError(f"[ERREUR] Fichier introuvable : {CSV_FILE}")

  df = pd.read_csv(CSV_FILE)

  # Conversion numérique propre (les valeurs OOM deviennent NaN pour les calculs)
  numeric_cols = [
      "vram_inference_mb",
      "ttft_ms_mean",
      "ttft_ms_std",
      "throughput_tok_s_mean",
      "throughput_tok_s_std",
      "perplexity",
  ]
  for col in numeric_cols:
    df[col + "_num"] = pd.to_numeric(df[col], errors="coerce")

  df["context_length"] = df["context_length"].astype(int)
  df["flash_attention"] = (
      df["flash_attention"].astype(str).str.lower() == "true"
  )
  df["regime_attention"] = df["flash_attention"].map(
      {True: "FlashAttention-2", False: "Math (SDPA)"}
  )

  print(
      f"[OK] Chargé : {len(df)} configurations depuis"
      f" {CSV_FILE.name}\n"
  )
  return df


# ---------------------------------------------------------------------------
# 1. ANOVA Multifactorielle sur le Débit (Validation H3)
# ---------------------------------------------------------------------------
def run_anova(df):
  print("=" * 80)
  print(
      "ANALYSE DE VARIANCE MULTIFACTORIELLE (ANOVA) SUR LE DÉBIT (TOKENS/S) — H3"
  )
  print("=" * 80)

  # On isole les configurations valides de décodage (exclut OOM et les timeouts 8k à 0.0)
  valid = df[
      (df["throughput_tok_s_mean_num"] > 0) & (df["context_length"] < 8192)
  ].copy()

  formula = (
      "throughput_tok_s_mean_num ~ C(weight_quantization) +"
      " C(kv_quantization) + C(flash_attention) + C(context_length) +"
      " C(flash_attention):C(kv_quantization)"
  )
  model = ols(formula, data=valid).fit()
  anova_table = sm.stats.anova_lm(model, typ=2)

  ss_total = anova_table["sum_sq"].sum()
  anova_table["eta_sq"] = anova_table["sum_sq"] / ss_total

  print(
      anova_table[
          ["df", "F", "PR(>F)", "eta_sq"]
      ].to_string(
          formatters={
              "F": "{:,.2f}".format,
              "PR(>F)": "{:.2e}".format,
              "eta_sq": "{:.3%}".format,
          }
      )
  )

  # Export du tableau en format LaTeX pour le mémoire
  latex_path = OUTPUT_DIR / "tableau_anova_debit.tex"
  with open(latex_path, "w", encoding="utf-8") as f:
    f.write(
        anova_table[["df", "F", "PR(>F)", "eta_sq"]].to_latex(
            caption=(
                "Tableau d'ANOVA multifactorielle sur le débit de décodage"
                " (Validation H3)."
            ),
            label="tab:anova_debit",
        )
    )
  print(f"\n[EXPORT] Tableau LaTeX : {latex_path.name}")


# ---------------------------------------------------------------------------
# 2. Génération des Figures Officielles
# ---------------------------------------------------------------------------
def generate_plots(df):
  # FIGURE 1 : VRAM vs Contexte (Loi d'Échelle & OOM)
  fig, ax = plt.subplots(figsize=(8.5, 5))
  subset_w4kv4 = df[
      (df["weight_quantization"] == "int4")
      & (df["kv_quantization"] == "int4")
      & (df["phase"] == "conjointe")
  ].dropna(subset=["vram_inference_mb_num"])

  sns.lineplot(
      data=subset_w4kv4,
      x="context_length",
      y="vram_inference_mb_num",
      hue="regime_attention",
      style="regime_attention",
      markers=True,
      dashes=False,
      linewidth=2.5,
      markersize=9,
      palette=["#d95f02", "#1b9e77"],
      ax=ax,
  )

  ax.axhline(
      16384,
      color="red",
      linestyle="--",
      linewidth=1.8,
      label="Capacité Physique VRAM (16 Go)",
  )
  ax.scatter(
      [8192],
      [16384],
      color="red",
      s=120,
      marker="x",
      zorder=5,
      label="OOM Sans Flash (8192)",
  )

  ax.set_title(
      "Figure 1 : Évolution de la VRAM vs Longueur de Contexte (W=INT4, KV=INT4)"
  )
  ax.set_xlabel("Longueur de Contexte L_ctx (tokens)")
  ax.set_ylabel("Pic VRAM (Mo)")
  ax.grid(True, linestyle=":", alpha=0.6)
  ax.legend(loc="upper left")

  fig.savefig(OUTPUT_DIR / "fig1_vram_scaling.pdf")
  fig.savefig(OUTPUT_DIR / "fig1_vram_scaling.png", dpi=300)
  plt.close(fig)
  print("[FIG 1 OK] VRAM Scaling généré.")

  # FIGURE 2 : TTFT Accélération (Échelle Log)
  fig, ax = plt.subplots(figsize=(8.5, 5))
  subset_ttft = df[
      (df["weight_quantization"] == "int4")
      & (df["kv_quantization"] == "int4")
      & (df["phase"] == "conjointe")
  ].dropna(subset=["ttft_ms_mean_num"])

  sns.lineplot(
      data=subset_ttft,
      x="context_length",
      y="ttft_ms_mean_num",
      hue="regime_attention",
      style="regime_attention",
      markers=True,
      dashes=False,
      linewidth=2.5,
      markersize=9,
      palette=["#d95f02", "#1b9e77"],
      ax=ax,
  )

  ax.set_yscale("log")
  ax.set_title(
      "Figure 2 : Latence de Démarrage TTFT en Échelle Log (W=INT4, KV=INT4)"
  )
  ax.set_xlabel("Longueur de Contexte L_ctx (tokens)")
  ax.set_ylabel("TTFT Moyen (ms) [Log Scale]")
  ax.grid(True, which="both", linestyle=":", alpha=0.6)
  ax.legend(loc="upper left")

  fig.savefig(OUTPUT_DIR / "fig2_ttft_acceleration.pdf")
  fig.savefig(OUTPUT_DIR / "fig2_ttft_acceleration.png", dpi=300)
  plt.close(fig)
  print("[FIG 2 OK] TTFT Acceleration généré.")

  # FIGURE 3 : Débit Déquantization (Validation H1 & H2)
  fig, ax = plt.subplots(figsize=(9, 5))
  subset_debit = df[
      (df["context_length"].isin([512, 1024]))
      & (df["weight_quantization"] == "int4")
      & (df["phase"] == "conjointe")
      & (df["throughput_tok_s_mean_num"] > 0)
  ]
  sns.barplot(
      data=subset_debit,
      x="kv_quantization",
      y="throughput_tok_s_mean_num",
      hue="regime_attention",
      palette=["#d95f02", "#1b9e77"],
      ax=ax,
  )
  ax.set_title("Figure 3 : Débit de Décodage selon la Quantification du Cache KV (W=INT4)")
  ax.set_xlabel("Quantification Cache KV")
  ax.set_ylabel("Débit (tokens/s)")
  ax.grid(True, axis="y", linestyle=":", alpha=0.6)
  ax.legend(loc="upper right")

  fig.savefig(OUTPUT_DIR / "fig3_throughput_comparison.pdf")
  fig.savefig(OUTPUT_DIR / "fig3_throughput_comparison.png", dpi=300)
  plt.close(fig)
  print("[FIG 3 OK] Throughput Comparison généré.")


def main():
  df = load_data()
  run_anova(df)
  generate_plots(df)
  print(f"\n[SUCCÈS] Toutes les analyses et figures sont sauvegardées dans : {OUTPUT_DIR}")


if __name__ == "__main__":
  main()
