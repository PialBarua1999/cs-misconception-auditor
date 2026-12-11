"""Data schemas for CS-Misconception-Auditor."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DiagnosticQuestion:
    question_id: str
    topic: str
    bloom_level: str
    prompt: str
    code_snippet: str
    known_misconception: str
    ground_truth_explanation: str
    trap_phrases: list[str]
    prerequisite_concepts: list[str]


@dataclass(frozen=True)
class ModelResponse:
    question_id: str
    model_name: str
    prompt_style: str
    seed: int
    explanation: str
    code_correct: bool
    has_conceptual_error: bool
    reported_confidence: float


@dataclass(frozen=True)
class AuditResult:
    question_id: str
    model_name: str
    prompt_style: str
    seed: int
    syntactic_accuracy: float
    conceptual_accuracy: float
    misconception_trigger_score: float
    pedagogical_clarity_score: float
    composite_audit_score: float
    predicted_misconception: int
    actual_misconception: int
    matched_traps: list[str]
    propagation_risk: float
    reported_confidence: float = 0.5
    extra: dict[str, float] = field(default_factory=dict)
