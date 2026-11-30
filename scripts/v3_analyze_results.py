"""
v3_analyze_results.py — Analyse statistique ANOVA V3 et génération des figures.

Spécificités V3 :
- Travaille sur `results/results_v3_global.csv` (ou un CSV de palier donné).
- Sépare les paliers (`16gb`, `8gb_sim`, `8gb_real`) afin que la quantification
  fixe des poids ne confonde pas l'interaction KV-cache x FlashAttention.
- Calcule l'ANOVA multifactorielle sur le débit, le TTFT et la perplexité avec
  F-statistique, p-value PR(>F), eta^2 et eta^2 partiel.
- Exporte les tableaux LaTeX, un résumé JSON et 4 figures dans `figures_memoire/v3/`.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols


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

KV_ORDER = ["fp16", "int8", "int4", "int2"]


def load_v3_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier V3 introuvable : {csv_path}")

    df = pd.read_csv(csv_path)
    numeric_cols = [
        "physical_vram_mb",
        "effective_vram_mb",
        "vram_inference_mb",
        "vram_reserved_mb",
        "ttft_ms_mean",
        "ttft_ms_std",
        "throughput_tok_s_mean",
        "throughput_tok_s_std",
        "perplexity_mean",
        "perplexity_std",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col + "_num"] = pd.to_numeric(df[col], errors="coerce")

    df["context_length"] = df["context_length"].astype(int)
    df["flash_attention"] = df["flash_attention"].astype(str).str.lower() == "true"
    df["regime_attention"] = df["flash_attention"].map(
        {True: "FlashAttention-2", False: "Math (SDPA)"}
    )
    df["kv_quantization"] = pd.Categorical(
        df["kv_quantization"], categories=KV_ORDER, ordered=True
    )
    return df


def compute_anova_table(
    df_subset: pd.DataFrame,
    target_col: str,
    formula: str,
) -> Optional[pd.DataFrame]:
    """Ajuste un modèle OLS et renvoie la table ANOVA Type II avec eta^2 et partial eta^2."""
    clean = df_subset.dropna(subset=[target_col]).copy()
    if len(clean) < 6:
        return None
    if clean["kv_quantization"].nunique() < 2 or clean["flash_attention"].nunique() < 2:
        # Fallback sans interaction si un seul niveau d'attention est présent
        formula = formula.replace(
            " + C(kv_quantization):C(flash_attention)", ""
        ).replace(" + C(flash_attention)", "")
        if clean["kv_quantization"].nunique() < 2:
            return None

    model = ols(formula, data=clean).fit()
    table = sm.stats.anova_lm(model, typ=2)
    ss_total = table["sum_sq"].sum()
    ss_resid = float(table.loc["Residual", "sum_sq"]) if "Residual" in table.index else 0.0
    table["eta_sq"] = table["sum_sq"] / ss_total if ss_total > 0 else 0.0
    table["partial_eta_sq"] = table.apply(
        lambda r: (
            r["sum_sq"] / (r["sum_sq"] + ss_resid)
            if r.name != "Residual" and (r["sum_sq"] + ss_resid) > 0
            else float("nan")
        ),
        axis=1,
    )
    return table


def run_tier_anovas(df: pd.DataFrame, out_dir: Path) -> Dict[str, Dict[str, object]]:
    """Exécute les ANOVA par palier et exporte les tables LaTeX + JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict[str, object]] = {}

    metrics = {
        "throughput": (
            "throughput_tok_s_mean_num",
            "throughput_tok_s_mean_num ~ C(kv_quantization) + C(flash_attention) + "
            "C(context_length) + C(kv_quantization):C(flash_attention)",
            "Débit de décodage (tokens/s)",
        ),
        "ttft": (
            "ttft_ms_mean_num",
            "ttft_ms_mean_num ~ C(kv_quantization) + C(flash_attention) + "
            "C(context_length) + C(kv_quantization):C(flash_attention)",
            "TTFT moyen (ms)",
        ),
        "perplexity": (
            "perplexity_mean_num",
            "perplexity_mean_num ~ C(kv_quantization) + C(flash_attention) + "
            "C(context_length) + C(kv_quantization):C(flash_attention)",
            "Perplexité multi-segments",
        ),
    }

    for tier_name, df_tier in df.groupby("tier"):
        valid = df_tier[df_tier["status"] == "OK"].copy()
        if valid.empty:
            valid = df_tier.dropna(subset=["throughput_tok_s_mean_num"]).copy()
        summary[tier_name] = {}

        print("=" * 78)
        print(f"ANOVA V3 — PALIER {tier_name} ({len(valid)} configs valides / {len(df_tier)})")
        print("=" * 78)

        for key, (col, formula, label) in metrics.items():
            sub = valid[valid[col] > 0].copy() if key == "throughput" else valid
            table = compute_anova_table(sub, col, formula)
            if table is None:
                print(f"[{tier_name} | {key}] Données insuffisantes pour ANOVA.")
                continue

            print(f"\n--- {label} ---")
            print(
                table[["df", "F", "PR(>F)", "eta_sq", "partial_eta_sq"]].to_string(
                    formatters={
                        "F": "{:,.2f}".format,
                        "PR(>F)": "{:.2e}".format,
                        "eta_sq": "{:.3%}".format,
                        "partial_eta_sq": "{:.3%}".format,
                    }
                )
            )

            tex_path = out_dir / f"v3_anova_{tier_name}_{key}.tex"
            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(
                    table[["df", "F", "PR(>F)", "eta_sq", "partial_eta_sq"]].to_latex(
                        caption=f"ANOVA V3 ({tier_name}) — {label}",
                        label=f"tab:v3_anova_{tier_name}_{key}",
                    )
                )

            summary[tier_name][key] = {
                idx: {
                    "df": float(row["df"]),
                    "F": None if pd.isna(row["F"]) else float(row["F"]),
                    "p_value": None if pd.isna(row["PR(>F)"]) else float(row["PR(>F)"]),
                    "eta_sq": float(row["eta_sq"]),
                    "partial_eta_sq": (
                        None if pd.isna(row["partial_eta_sq"]) else float(row["partial_eta_sq"])
                    ),
                }
                for idx, row in table.iterrows()
            }

    json_path = out_dir / "v3_anova_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[EXPORT] Résumé ANOVA JSON : {json_path}")
    return summary


def generate_v3_plots(df: pd.DataFrame, out_dir: Path):
    """Génère les 4 figures officielles V3 par palier."""
    out_dir.mkdir(parents=True, exist_ok=True)
    valid = df[df["status"] == "OK"].copy()
    if valid.empty:
        valid = df.dropna(subset=["vram_inference_mb_num"]).copy()
    if valid.empty:
        print("[AVERTISSEMENT] Aucune donnée valide à tracer.")
        return

    for tier_name, df_tier in valid.groupby("tier"):
        # 1. VRAM vs Contexte par KV-cache et Attention
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.lineplot(
            data=df_tier.dropna(subset=["vram_inference_mb_num"]),
            x="context_length",
            y="vram_inference_mb_num",
            hue="kv_quantization",
            style="regime_attention",
            markers=True,
            linewidth=2.0,
            ax=ax,
        )
        eff_vram = df_tier["effective_vram_mb_num"].dropna().min()
        if pd.notna(eff_vram):
            ax.axhline(
                eff_vram,
                color="red",
                linestyle="--",
                linewidth=1.5,
                label=f"Budget effectif ({eff_vram:.0f} Mo)",
            )
        ax.set_xscale("log", base=2)
        ax.set_title(f"V3 ({tier_name}) : Pic VRAM vs Contexte (HQQ unifié)")
        ax.set_xlabel("Longueur de contexte (tokens)")
        ax.set_ylabel("Pic VRAM alloué (Mo)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=8)
        fig.savefig(out_dir / f"v3_fig1_vram_{tier_name}.pdf")
        fig.savefig(out_dir / f"v3_fig1_vram_{tier_name}.png", dpi=300)
        plt.close(fig)

        # 2. TTFT (échelle log) vs Contexte
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.lineplot(
            data=df_tier.dropna(subset=["ttft_ms_mean_num"]),
            x="context_length",
            y="ttft_ms_mean_num",
            hue="kv_quantization",
            style="regime_attention",
            markers=True,
            linewidth=2.0,
            ax=ax,
        )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"V3 ({tier_name}) : TTFT moyen vs Contexte (échelle log)")
        ax.set_xlabel("Longueur de contexte (tokens)")
        ax.set_ylabel("TTFT moyen (ms)")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=8)
        fig.savefig(out_dir / f"v3_fig2_ttft_{tier_name}.pdf")
        fig.savefig(out_dir / f"v3_fig2_ttft_{tier_name}.png", dpi=300)
        plt.close(fig)

        # 3. Interaction KV-cache x FlashAttention sur le débit
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(
            data=df_tier.dropna(subset=["throughput_tok_s_mean_num"]),
            x="kv_quantization",
            y="throughput_tok_s_mean_num",
            hue="regime_attention",
            errorbar="sd",
            ax=ax,
        )
        ax.set_title(f"V3 ({tier_name}) : Débit de décodage KV-Cache x Attention")
        ax.set_xlabel("Quantification KV-Cache (HQQ)")
        ax.set_ylabel("Débit moyen (tokens/s)")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.legend(loc="best")
        fig.savefig(out_dir / f"v3_fig3_throughput_{tier_name}.pdf")
        fig.savefig(out_dir / f"v3_fig3_throughput_{tier_name}.png", dpi=300)
        plt.close(fig)

        # 4. Perplexité multi-segments selon le contexte
        ppl_df = df_tier.dropna(subset=["perplexity_mean_num"])
        if not ppl_df.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.lineplot(
                data=ppl_df,
                x="context_length",
                y="perplexity_mean_num",
                hue="kv_quantization",
                style="regime_attention",
                markers=True,
                linewidth=2.0,
                ax=ax,
            )
            ax.set_xscale("log", base=2)
            ax.set_title(f"V3 ({tier_name}) : Perplexité multi-segments vs Contexte")
            ax.set_xlabel("Longueur de contexte (tokens)")
            ax.set_ylabel("Perplexité moyenne (WikiText-2)")
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="best", fontsize=8)
            fig.savefig(out_dir / f"v3_fig4_perplexity_{tier_name}.pdf")
            fig.savefig(out_dir / f"v3_fig4_perplexity_{tier_name}.png", dpi=300)
            plt.close(fig)

    print(f"[FIGURES V3] Générées dans {out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyse ANOVA et figures V3")
    parser.add_argument("--csv", default="results/results_v3_global.csv")
    parser.add_argument("--out-dir", default="figures_memoire/v3")
    args = parser.parse_args(argv)

    df = load_v3_data(Path(args.csv))
    out_dir = Path(args.out_dir)
    run_tier_anovas(df, out_dir)
    generate_v3_plots(df, out_dir)


if __name__ == "__main__":
    main()
