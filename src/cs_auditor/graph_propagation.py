"""Graph-theoretic prerequisite modeling and misconception propagation risk."""

from __future__ import annotations

from collections import defaultdict

from .schemas import DiagnosticQuestion


class _FallbackDiGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, str]] = {}
        self.edges: list[tuple[str, str, float]] = []

    def add_node(self, node: str, **attrs: str) -> None:
        self.nodes[node] = attrs

    def __contains__(self, node: str) -> bool:
        return node in self.nodes

    def add_edge(self, u: str, v: str, weight: float = 1.0) -> None:
        self.edges.append((u, v, weight))

    def out_degree(self, weight: str = "weight") -> dict[str, float]:
        deg: dict[str, float] = defaultdict(float)
        for u, _, w in self.edges:
            deg[u] += w
        return dict(deg)


def build_prerequisite_graph(questions: list[DiagnosticQuestion]):
    """Build a directed prerequisite DAG connecting CS concepts and diagnostic questions."""
    try:
        import networkx as nx  # type: ignore

        graph = nx.DiGraph()
    except ImportError:
        graph = _FallbackDiGraph()

    for q in questions:
        graph.add_node(q.question_id, kind="question", topic=q.topic, bloom=q.bloom_level)
        for prereq in q.prerequisite_concepts:
            prereq_node = f"CONCEPT:{prereq}"
            graph.add_node(prereq_node, kind="concept", label=prereq)
            graph.add_edge(prereq_node, q.question_id, weight=1.0)

    cross_edges = [
        ("CONCEPT:Object Identity", "CONCEPT:Variable Binding", 0.85),
        ("CONCEPT:Variable Binding", "CONCEPT:Lexical Scoping", 0.70),
        ("CONCEPT:Memory Allocation", "CONCEPT:Reference Counting", 0.80),
        ("CONCEPT:Reference Counting", "CONCEPT:Reachability Graphs", 0.75),
        ("CONCEPT:Call Stack", "CONCEPT:Recursion Trees", 0.80),
        ("CONCEPT:Asymptotic Analysis", "CONCEPT:Growth Functions", 0.85),
        ("CONCEPT:Instruction Interleaving", "CONCEPT:Memory Barriers", 0.90),
    ]
    for u, v, w in cross_edges:
        if u in graph and v in graph:
            graph.add_edge(u, v, weight=w)
    return graph


def compute_propagation_risk(questions: list[DiagnosticQuestion]) -> dict[str, float]:
    """Compute normalized downstream propagation risk for each diagnostic question."""
    graph = build_prerequisite_graph(questions)
    raw_deg = graph.out_degree(weight="weight")
    out_deg = dict(raw_deg) if not isinstance(raw_deg, dict) else raw_deg
    max_deg = max(out_deg.values()) if out_deg else 1.0
    max_deg = max(max_deg, 1e-9)

    risk_map: dict[str, float] = {}
    for q in questions:
        prereq_scores = [out_deg.get(f"CONCEPT:{c}", 0.0) / max_deg for c in q.prerequisite_concepts]
        base = sum(prereq_scores) / len(prereq_scores) if prereq_scores else 0.35
        bloom_weight = {"Understand": 0.85, "Apply": 0.95, "Analyze": 1.05, "Evaluate": 1.15}.get(
            q.bloom_level, 1.0
        )
        risk_map[q.question_id] = float(min(1.0, base * bloom_weight))
    return risk_map
