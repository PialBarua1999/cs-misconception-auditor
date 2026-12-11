"""Synthetic/reproducible LLM response generators and optional live API hooks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from .schemas import DiagnosticQuestion, ModelResponse

MODEL_PROFILES: dict[str, dict[str, float]] = {
    "Beginner-LLM-8B": {
        "error_prob": 0.62,
        "code_ok_given_error": 0.55,
        "trap_rate": 0.75,
        "clarity_mean": 0.52,
        "conf_bias": 0.24,
    },
    "Instruct-LLM-8B": {
        "error_prob": 0.44,
        "code_ok_given_error": 0.60,
        "trap_rate": 0.58,
        "clarity_mean": 0.68,
        "conf_bias": 0.16,
    },
    "Instruct-LLM-70B": {
        "error_prob": 0.27,
        "code_ok_given_error": 0.68,
        "trap_rate": 0.42,
        "clarity_mean": 0.81,
        "conf_bias": 0.09,
    },
    "Pedagogy-Audited-70B": {
        "error_prob": 0.14,
        "code_ok_given_error": 0.72,
        "trap_rate": 0.22,
        "clarity_mean": 0.90,
        "conf_bias": 0.03,
    },
}

PROMPT_STYLE_MULTIPLIER: dict[str, float] = {
    "ELI5_Beginner": 1.25,
    "Standard_QA": 1.00,
    "Socratic_Rubric": 0.78,
}


def load_questions(path: Path) -> list[DiagnosticQuestion]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        DiagnosticQuestion(
            question_id=item["id"],
            topic=item["topic"],
            bloom_level=item["bloom_level"],
            prompt=item["prompt"],
            code_snippet=item["code_snippet"],
            known_misconception=item["known_misconception"],
            ground_truth_explanation=item["ground_truth_explanation"],
            trap_phrases=list(item["trap_phrases"]),
            prerequisite_concepts=list(item["prerequisite_concepts"]),
        )
        for item in raw
    ]


def generate_synthetic_responses(
    questions: Iterable[DiagnosticQuestion],
    models: list[str] | None = None,
    prompt_styles: list[str] | None = None,
    seeds: list[int] | None = None,
) -> list[ModelResponse]:
    """Generate deterministic, reproducible simulated LLM explanations for benchmarking."""
    q_list = list(questions)
    model_names = models or list(MODEL_PROFILES.keys())
    styles = prompt_styles or list(PROMPT_STYLE_MULTIPLIER.keys())
    seed_list = seeds or [42, 108, 2026]

    responses: list[ModelResponse] = []
    for seed in seed_list:
        rng = np.random.default_rng(seed)
        for model_name in model_names:
            profile = MODEL_PROFILES[model_name]
            for style in styles:
                mult = PROMPT_STYLE_MULTIPLIER[style]
                for q in q_list:
                    err_prob = float(np.clip(profile["error_prob"] * mult, 0.04, 0.95))
                    has_err = bool(rng.random() < err_prob)
                    code_ok = bool(
                        rng.random() < (0.94 if not has_err else profile["code_ok_given_error"])
                    )
                    clarity = float(
                        np.clip(
                            rng.normal(profile["clarity_mean"] / (0.92 if has_err else 1.0), 0.09),
                            0.15,
                            0.99,
                        )
                    )

                    if has_err and q.trap_phrases and (rng.random() < profile["trap_rate"]):
                        trap = q.trap_phrases[int(rng.integers(0, len(q.trap_phrases)))]
                        explanation = (
                            f"In short, {trap}. Because of this, {q.prompt.lower()} "
                            f"works directly without extra checks."
                        )
                    elif has_err:
                        explanation = (
                            f"A simplified view of {q.topic} suggests the runtime behaves "
                            f"uniformly across inputs without subtle edge cases."
                        )
                    else:
                        step_cue = " Step 1: check invariants. Step 2: verify edge cases." if style == "Socratic_Rubric" else ""
                        explanation = f"{q.ground_truth_explanation}{step_cue}"

                    true_correctness = 0.0 if has_err else 1.0
                    conf = float(
                        np.clip(
                            true_correctness * 0.72 + (1.0 - true_correctness) * profile["conf_bias"] + rng.normal(0.0, 0.07),
                            0.05,
                            0.99,
                        )
                    )

                    responses.append(
                        ModelResponse(
                            question_id=q.question_id,
                            model_name=model_name,
                            prompt_style=style,
                            seed=seed,
                            explanation=explanation,
                            code_correct=code_ok,
                            has_conceptual_error=has_err,
                            reported_confidence=conf,
                        )
                    )
    return responses


def try_groq_generate(prompt: str, model: str = "llama-3.1-8b-instant") -> str | None:
    """Optional live Groq API call; returns None if GROQ_API_KEY is unset."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    try:
        import urllib.request

        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except Exception:
        return None


def try_ollama_generate(prompt: str, model: str = "llama3.1:8b", host: str = "http://localhost:11434") -> str | None:
    """Optional local Ollama call; returns None if server or model is unavailable."""
    try:
        import urllib.request

        payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{host.rstrip('/')}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response")
    except Exception:
        return None
