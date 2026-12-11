"""Publication-ready matplotlib visualizations for CS-Misconception-Auditor."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_all_figures(df: pd.DataFrame, metrics_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    saved: list[Path] = []

    # Figure 1: Misconception rate by model and prompt style
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=200)
    pivot = df.pivot_table(index="model_name", columns="prompt_style", values="actual_misconception", aggfunc="mean")
    pivot = pivot.reindex(metrics_df["model_name"])
    pivot.plot(kind="bar", ax=ax, width=0.72)
    ax.set_title("Empirical Conceptual Misconception Rate by Model & Prompt Style")
    ax.set_ylabel("Misconception Rate")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.0)
    ax.legend(title="Prompt Style", frameon=True)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    p1 = out_dir / "fig1_misconception_rates.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # Figure 2: Auditor AUROC, F1, and FPR
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    x = np.arange(len(metrics_df))
    w = 0.25
    ax.bar(x - w, metrics_df["auroc"], width=w, label="AUROC")
    ax.bar(x, metrics_df["f1_score"], width=w, label="F1-Score")
    ax.bar(x + w, metrics_df["fpr"], width=w, label="FPR")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["model_name"], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Pedagogical Auditor Detection Performance")
    ax.legend(frameon=True)
    plt.tight_layout()
    p2 = out_dir / "fig2_auditor_metrics.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # Figure 3: Calibration (Brier & ECE) vs Propagation Risk
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    ax.scatter(metrics_df["ece"], metrics_df["mean_propagation_risk"], s=140)
    for _, row in metrics_df.iterrows():
        ax.annotate(
            row["model_name"],
            (row["ece"], row["mean_propagation_risk"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax.set_xlabel("Expected Calibration Error (ECE)")
    ax.set_ylabel("Mean Propagation Risk")
    ax.set_title("Confidence Calibration vs. Graph Propagation Risk")
    plt.tight_layout()
    p3 = out_dir / "fig3_calibration_vs_risk.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    return saved
