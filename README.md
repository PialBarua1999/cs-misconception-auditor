# CS-Misconception-Auditor

A pedagogy-informed, reproducible auditing framework for detecting **conceptual misconceptions**, **confidence miscalibration**, and **prerequisite-graph propagation risk** in Large Language Model (LLM) programming explanations. Targeted for **Python 3.15.2** and VS Code workflows.

## Research Motivation & RAIDAR Lab Context
While LLMs can produce syntactically valid code in Computer Science (CS) education, they frequently introduce **conceptual misconceptions**—especially under beginner-oriented prompting (`ELI5_Beginner`)—and remain overconfident when wrong. This repository addresses the auditing gap identified across recent CS education and generative AI work (including ChatGPT programming assistant usability studies and AI/XR learning prototypes), providing a zero-external-dependency proof-of-concept with optional hooks for live APIs (such as Groq) or local models.

## Repository Structure
- `data/benchmark_questions.json`: 18 diagnostic CS questions across Python Semantics, Data Structures, Algorithms & Complexity, OOP & Memory, and Concurrency & Systems, annotated with Bloom's taxonomy levels, misconception tags, trap phrases, and prerequisite concepts.
- `src/cs_auditor/schemas.py`: Immutable dataclasses for questions, responses, and audit outputs.
- `src/cs_auditor/generators.py`: Deterministic multi-seed synthetic response generator plus optional `try_groq_generate` hook.
- `src/cs_auditor/auditor.py`: Hybrid trap-phrase, conceptual-grounding, clarity-rubric, and trigger-scoring engine.
- `src/cs_auditor/graph_propagation.py`: `NetworkX` directed prerequisite graph (with pure-Python fallback) and downstream propagation risk scorer.
- `src/cs_auditor/evaluation.py`: `AUROC`, `F1-Score`, `FPR`, `ECE`, `Brier Score`, and `SciPy` Wilcoxon / paired t-test suite.
- `src/cs_auditor/visualization.py`: Publication-ready `Matplotlib` figure generator.
- `src/cs_auditor/pipeline.py`: End-to-end CLI runner.
- `app/streamlit_app.py`: Interactive Streamlit inspection dashboard.
- `tests/test_auditor.py`: Automated verification test suite.
- `docs/paper_writing_guide.md`: Venue framing, section blueprint, and reproducibility checklist.

## Quickstart (VS Code / Python 3.15.2)
```bash
python3.15 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run end-to-end audit pipeline
PYTHONPATH=src python3 -m cs_auditor.pipeline --data data/benchmark_questions.json --out-dir outputs

# Run unit tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Launch interactive dashboard
PYTHONPATH=src streamlit run app/streamlit_app.py
```

## Outputs Generated
- `outputs/audit_results.csv`: Per-question, per-model, per-prompt-style audit records.
- `outputs/model_metrics.csv`: Aggregated AUROC, F1, FPR, ECE, Brier score, and propagation risk.
- `outputs/statistical_tests.json`: Paired Wilcoxon signed-rank and t-test summaries.
- `outputs/figures/fig1_misconception_rates.png`
- `outputs/figures/fig2_auditor_metrics.png`
- `outputs/figures/fig3_calibration_vs_risk.png`

## License
MIT License — see `LICENSE`.
