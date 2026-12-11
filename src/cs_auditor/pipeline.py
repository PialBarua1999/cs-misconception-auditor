"""CLI entry point for running CS-Misconception-Auditor experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .auditor import PedagogicalAuditor
from .evaluation import compute_model_metrics, results_to_dataframe, run_statistical_tests
from .generators import generate_synthetic_responses, load_questions
from .graph_propagation import compute_propagation_risk
from .visualization import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CS-Misconception-Auditor pipeline.")
    parser.add_argument("--data", type=Path, default=Path("data/benchmark_questions.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    questions = load_questions(args.data)
    risk_lookup = compute_propagation_risk(questions)
    responses = generate_synthetic_responses(questions)

    auditor = PedagogicalAuditor(threshold=args.threshold)
    results = auditor.audit_batch(questions, responses, risk_lookup=risk_lookup)

    df = results_to_dataframe(results)
    metrics_df = compute_model_metrics(df)
    stats_summary = run_statistical_tests(df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "audit_results.csv", index=False)
    metrics_df.to_csv(args.out_dir / "model_metrics.csv", index=False)
    (args.out_dir / "statistical_tests.json").write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")

    figs = generate_all_figures(df, metrics_df, args.out_dir / "figures")
    print(f"Audited {len(df)} responses across {len(questions)} diagnostic questions.")
    print(metrics_df.to_string(index=False))
    print("Statistical tests:", json.dumps(stats_summary))
    print("Generated figures:", [str(p) for p in figs])


if __name__ == "__main__":
    main()
