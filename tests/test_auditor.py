"""Unit tests for CS-Misconception-Auditor."""

from pathlib import Path

from cs_auditor.auditor import PedagogicalAuditor
from cs_auditor.evaluation import compute_model_metrics, results_to_dataframe, run_statistical_tests
from cs_auditor.generators import generate_synthetic_responses, load_questions
from cs_auditor.graph_propagation import compute_propagation_risk


def test_end_to_end_pipeline() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    questions = load_questions(repo_root / "data" / "benchmark_questions.json")
    assert len(questions) >= 15

    risks = compute_propagation_risk(questions)
    assert set(risks.keys()) == {q.question_id for q in questions}
    assert all(0.0 <= v <= 1.0 for v in risks.values())

    responses = generate_synthetic_responses(questions, seeds=[42])
    auditor = PedagogicalAuditor(threshold=0.50)
    results = auditor.audit_batch(questions, responses, risk_lookup=risks)
    df = results_to_dataframe(results)

    metrics = compute_model_metrics(df)
    assert {"auroc", "f1_score", "fpr", "ece", "brier_score"}.issubset(metrics.columns)
    assert (metrics["auroc"].between(0.0, 1.0)).all()

    stats_out = run_statistical_tests(df)
    assert stats_out["mean_reduction"]["delta"] > 0.0
