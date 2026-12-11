# Paper Writing & Submission Guide: CS-Misconception-Auditor

## Target Venues & Framing
- **Primary alignment**: Computer Science Education & Applied Generative AI tracks (e.g., IEEE/ACIS SNPD, IEEE ICMI, ACM SIGCSE / ITiCSE workshop papers, or RAIDAR lab technical reports).
- **Core gap addressed**: Prior LLM-assisted CS education studies (including usability analyses of ChatGPT programming assistants and AI/XR learning prototypes) measure perceived helpfulness or short-term satisfaction without auditing **conceptual misconceptions**, **confidence miscalibration**, or **prerequisite-graph propagation risk**.

## Recommended Paper Structure (6–8 Pages)
1. **Abstract**: State the misconception-auditing gap, summarize the 18-question diagnostic benchmark + hybrid trap/rubric/DAG auditor, and report AUROC, F1, FPR, ECE reduction, and Wilcoxon significance.
2. **Introduction**: Contrast syntactic code pass rates with conceptual accuracy; explain why `ELI5_Beginner` prompts amplify subtle traps (e.g., mutable defaults, `is` vs `==`, call-by-sharing, Dijkstra negative edges).
3. **Related Work & Gap Analysis**: Position against LLM-assisted programming usability studies, synthetic-data hallucination risks, and lack of XAI/calibration in CS tutoring.
4. **Methodology (`CS-Misconception-Auditor`)**:
   - Diagnostic CS benchmark schema & Bloom's taxonomy distribution.
   - Hybrid auditing engine: trap-lexicon matching, token-overlap conceptual grounding, pedagogical clarity rubric, and trigger score.
   - Prerequisite DAG (`NetworkX`) & downstream propagation risk.
   - Calibration metrics (ECE, Brier score) and paired non-parametric testing (Wilcoxon signed-rank).
5. **Experimental Setup**: Reproducible synthetic baseline + optional live Groq/Ollama evaluation protocol; Python 3.15.2 reproducibility notes.
6. **Results & Ablations**: Present `fig1_misconception_rates.png`, `fig2_auditor_metrics.png`, and `fig3_calibration_vs_risk.png`; discuss prompt-style sensitivity and model-size trade-offs.
7. **Limitations, Ethics & Threats to Validity**: Note synthetic-to-human transfer gap, rule-based trap coverage, and need for longitudinal classroom IRB studies.
8. **Conclusion & Future Work**: Outline mechanistic interpretability extensions (e.g., activation patching / SAE probes) and instructor-in-the-loop review workflows.

## Reproducibility Checklist Before Submission
- Pin exact dataset version (`data/benchmark_questions.json`) and random seeds (`42, 108, 2026`).
- Report both thresholded (`F1`, `FPR`) and threshold-free (`AUROC`) metrics alongside confidence calibration (`ECE`, `Brier`).
- Include verbatim failure cases (false positives and false negatives) in an appendix table.
