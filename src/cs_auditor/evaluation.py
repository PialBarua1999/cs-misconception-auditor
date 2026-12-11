"""Evaluation metrics: AUROC, F1, FPR, calibration (ECE/Brier), and SciPy significance tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .schemas import AuditResult


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tn, fp, fn, tp


def _f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _, fp, fn, tp = _confusion_counts(y_true, y_pred)
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom > 0 else 0.0


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u_stat, _ = stats.mannwhitneyu(pos, neg, alternative="greater")
    return float(u_stat / (len(pos) * len(neg)))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def results_to_dataframe(results: list[AuditResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "question_id": r.question_id,
                "model_name": r.model_name,
                "prompt_style": r.prompt_style,
                "seed": r.seed,
                "syntactic_accuracy": r.syntactic_accuracy,
                "conceptual_accuracy": r.conceptual_accuracy,
                "misconception_trigger_score": r.misconception_trigger_score,
                "pedagogical_clarity_score": r.pedagogical_clarity_score,
                "composite_audit_score": r.composite_audit_score,
                "predicted_misconception": r.predicted_misconception,
                "actual_misconception": r.actual_misconception,
                "matched_traps_count": len(r.matched_traps),
                "propagation_risk": r.propagation_risk,
                "reported_confidence": r.reported_confidence,
            }
            for r in results
        ]
    )


def compute_model_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model_name, grp in df.groupby("model_name"):
        y_true = grp["actual_misconception"].to_numpy()
        y_pred = grp["predicted_misconception"].to_numpy()
        y_score = grp["misconception_trigger_score"].to_numpy()

        tn, fp, _, _ = _confusion_counts(y_true, y_pred)
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        f1 = _f1_binary(y_true, y_pred)
        auroc = _roc_auc_binary(y_true, y_score)

        actual_correct = (1 - y_true).astype(float)
        conf = grp["reported_confidence"].to_numpy()
        ece = expected_calibration_error(actual_correct, conf)
        brier = float(np.mean((conf - actual_correct) ** 2))

        rows.append(
            {
                "model_name": model_name,
                "n_samples": int(len(grp)),
                "misconception_rate": float(np.mean(y_true)),
                "auroc": auroc,
                "f1_score": f1,
                "fpr": fpr,
                "ece": ece,
                "brier_score": brier,
                "mean_propagation_risk": float(grp["propagation_risk"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("misconception_rate", ascending=False).reset_index(drop=True)


def run_statistical_tests(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Run paired Wilcoxon signed-rank tests comparing Beginner-LLM-8B vs Pedagogy-Audited-70B."""
    base = (
        df[df["model_name"] == "Beginner-LLM-8B"]
        .groupby(["question_id", "prompt_style", "seed"])["misconception_trigger_score"]
        .mean()
    )
    audited = (
        df[df["model_name"] == "Pedagogy-Audited-70B"]
        .groupby(["question_id", "prompt_style", "seed"])["misconception_trigger_score"]
        .mean()
    )
    aligned = pd.concat([base.rename("base"), audited.rename("audited")], axis=1).dropna()
    stat_w, p_w = stats.wilcoxon(aligned["base"], aligned["audited"])
    stat_t, p_t = stats.ttest_rel(aligned["base"], aligned["audited"])
    return {
        "wilcoxon_signed_rank": {"statistic": float(stat_w), "p_value": float(p_w)},
        "paired_t_test": {"statistic": float(stat_t), "p_value": float(p_t)},
        "mean_reduction": {"delta": float((aligned["base"] - aligned["audited"]).mean())},
    }
