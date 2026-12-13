"""RAG retrieval evaluation on domain and out-of-scope benchmark questions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.rag.retriever import (
    DEFAULT_MIN_SIMILARITY,
    build_or_load_knowledge_base,
    retrieve_evidence,
)
from src.rag.vector_store import FaissVectorStore


@dataclass(frozen=True)
class RagEvalCase:
    question: str
    in_scope: bool
    expected_source: str | None = None
    expected_section_keyword: str | None = None


RAG_BENCHMARK_CASES: tuple[RagEvalCase, ...] = (
    RagEvalCase(
        question="What should engineers inspect when air temperature rises and temperature difference drops?",
        in_scope=True,
        expected_source="illustrative_milling_maintenance_manual.txt",
        expected_section_keyword="Thermal Stress",
    ),
    RagEvalCase(
        question="Which checks apply to high torque at low rotational speed or high mechanical power?",
        in_scope=True,
        expected_source="illustrative_milling_maintenance_manual.txt",
        expected_section_keyword="Rotational Speed, Torque",
    ),
    RagEvalCase(
        question="How should cutting tool wear and overstrain be inspected?",
        in_scope=True,
        expected_source="illustrative_milling_maintenance_manual.txt",
        expected_section_keyword="Cutting Tool Wear",
    ),
    RagEvalCase(
        question="How do Type L, M, and H machine quality variants differ in inspection priority?",
        in_scope=True,
        expected_source="illustrative_milling_maintenance_manual.txt",
        expected_section_keyword="Quality Variants",
    ),
    RagEvalCase(
        question="What is the difference between an Isolation Forest anomaly flag and a high ML failure risk?",
        in_scope=True,
        expected_source="illustrative_milling_maintenance_manual.txt",
        expected_section_keyword="Interpreting ML Risk",
    ),
    RagEvalCase(
        question="How should engineers prioritize multiple flagged machines during a shift?",
        in_scope=True,
        expected_source="illustrative_sensor_triage_checklist.txt",
        expected_section_keyword="Prioritizing Investigation",
    ),
    RagEvalCase(
        question="What is the exact torque specification for Boeing 737 landing gear hydraulic bolts?",
        in_scope=False,
    ),
    RagEvalCase(
        question="How do I bake sourdough bread at 230 degrees Celsius?",
        in_scope=False,
    ),
)


def evaluate_rag_retrieval(
    store: FaissVectorStore,
    top_k: int = 3,
    min_score: float = DEFAULT_MIN_SIMILARITY,
) -> dict[str, Any]:
    """Evaluate retrieval Hit@k, MRR, and out-of-scope rejection on benchmark cases."""
    in_scope_cases = [c for c in RAG_BENCHMARK_CASES if c.in_scope]
    oos_cases = [c for c in RAG_BENCHMARK_CASES if not c.in_scope]

    hits_at_k = 0
    reciprocal_ranks: list[float] = []
    case_details: list[dict[str, Any]] = []

    for case in in_scope_cases:
        res = retrieve_evidence(case.question, store=store, top_k=top_k, min_score=min_score)
        matched_rank: int | None = None
        for rank, item in enumerate(res["results"], start=1):
            source_ok = (case.expected_source is None) or (item["source"] == case.expected_source)
            section_ok = (case.expected_section_keyword is None) or (
                case.expected_section_keyword.lower() in item["section"].lower()
            )
            if source_ok and section_ok:
                matched_rank = rank
                break

        if matched_rank is not None:
            hits_at_k += 1
            reciprocal_ranks.append(1.0 / matched_rank)
        else:
            reciprocal_ranks.append(0.0)

        case_details.append(
            {
                "question": case.question,
                "in_scope": True,
                "expected_source": case.expected_source,
                "expected_section_keyword": case.expected_section_keyword,
                "matched_rank": matched_rank,
                "top_score": res["top_score"],
                "top_retrieved": (
                    f"{res['results'][0]['source']} :: {res['results'][0]['section']}"
                    if res["results"]
                    else None
                ),
            }
        )

    oos_rejected = 0
    for case in oos_cases:
        res = retrieve_evidence(case.question, store=store, top_k=top_k, min_score=min_score)
        rejected = not res["has_relevant_evidence"]
        if rejected:
            oos_rejected += 1
        case_details.append(
            {
                "question": case.question,
                "in_scope": False,
                "correctly_rejected": rejected,
                "top_score": res["top_score"],
                "n_results_above_threshold": len(res["results"]),
            }
        )

    n_in = len(in_scope_cases)
    n_oos = len(oos_cases)
    return {
        "top_k": top_k,
        "min_score_threshold": min_score,
        "total_chunks_indexed": len(store.chunks),
        "in_scope_total": n_in,
        "in_scope_hits_at_k": hits_at_k,
        "hit_rate_at_k": round(hits_at_k / n_in, 4) if n_in else 0.0,
        "mrr": round(sum(reciprocal_ranks) / n_in, 4) if n_in else 0.0,
        "out_of_scope_total": n_oos,
        "out_of_scope_rejected": oos_rejected,
        "out_of_scope_rejection_rate": round(oos_rejected / n_oos, 4) if n_oos else 0.0,
        "details": case_details,
    }


if __name__ == "__main__":
    kb = build_or_load_knowledge_base(force_rebuild=True)
    report = evaluate_rag_retrieval(kb, top_k=3, min_score=DEFAULT_MIN_SIMILARITY)
    print(json.dumps(report, indent=2))
