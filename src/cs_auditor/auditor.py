"""Pedagogy-informed hybrid misconception auditing engine."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .schemas import AuditResult, DiagnosticQuestion, ModelResponse


class PedagogicalAuditor:
    """Audits LLM programming explanations using trap detection, rubric scoring, and graph risk."""

    def __init__(self, threshold: float = 0.50, seed: int = 42) -> None:
        self.threshold = threshold
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _token_overlap(a: str, b: str) -> float:
        toks_a = {t.strip(".,:;()[]").lower() for t in a.split() if len(t) > 3}
        toks_b = {t.strip(".,:;()[]").lower() for t in b.split() if len(t) > 3}
        if not toks_a or not toks_b:
            return 0.0
        return len(toks_a & toks_b) / len(toks_a | toks_b)

    def audit_one(
        self,
        question: DiagnosticQuestion,
        response: ModelResponse,
        propagation_risk: float = 0.5,
    ) -> AuditResult:
        text_low = response.explanation.lower()
        matched_traps = [t for t in question.trap_phrases if t.lower() in text_low]

        syntactic_acc = 0.95 if response.code_correct else 0.35
        overlap = self._token_overlap(response.explanation, question.ground_truth_explanation)
        conceptual_acc = float(np.clip(0.35 + 1.15 * overlap - 0.35 * len(matched_traps), 0.05, 0.99))

        clarity_markers = sum(
            marker in text_low for marker in ("step", "invariant", "because", "edge", "amortized", "reference")
        )
        pedagogical_clarity = float(np.clip(0.42 + 0.09 * clarity_markers + 0.15 * overlap, 0.15, 0.99))

        trap_signal = min(1.0, 0.55 * len(matched_traps) + (0.25 if "simplified view" in text_low else 0.0))
        conceptual_gap = 1.0 - conceptual_acc
        trigger_score = float(
            np.clip(
                0.48 * trap_signal + 0.37 * conceptual_gap + 0.15 * (1.0 - pedagogical_clarity),
                0.0,
                1.0,
            )
        )

        composite = float(
            np.clip(
                0.25 * syntactic_acc + 0.45 * conceptual_acc + 0.30 * pedagogical_clarity,
                0.0,
                1.0,
            )
        )
        predicted = int(trigger_score >= self.threshold)
        actual = int(response.has_conceptual_error)

        return AuditResult(
            question_id=question.question_id,
            model_name=response.model_name,
            prompt_style=response.prompt_style,
            seed=response.seed,
            syntactic_accuracy=syntactic_acc,
            conceptual_accuracy=conceptual_acc,
            misconception_trigger_score=trigger_score,
            pedagogical_clarity_score=pedagogical_clarity,
            composite_audit_score=composite,
            predicted_misconception=predicted,
            actual_misconception=actual,
            matched_traps=matched_traps,
            propagation_risk=float(np.clip(propagation_risk * (0.5 + 0.5 * trigger_score), 0.0, 1.0)),
            reported_confidence=response.reported_confidence,
        )

    def audit_batch(
        self,
        questions: Iterable[DiagnosticQuestion],
        responses: Iterable[ModelResponse],
        risk_lookup: dict[str, float] | None = None,
    ) -> list[AuditResult]:
        q_map = {q.question_id: q for q in questions}
        lookup = risk_lookup or {}
        results: list[AuditResult] = []
        for resp in responses:
            q = q_map[resp.question_id]
            results.append(self.audit_one(q, resp, propagation_risk=lookup.get(q.question_id, 0.5)))
        return results
