"""Grounded AI Maintenance Copilot orchestrating RAG retrieval and LLM synthesis."""

from __future__ import annotations

from typing import Any

from src.llm.client import BaseLLMClient, create_llm_client
from src.llm.prompts import COPILOT_SYSTEM_PROMPT, build_copilot_user_prompt
from src.rag.retriever import (
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    format_citation_label,
    retrieve_evidence,
)
from src.rag.vector_store import FaissVectorStore


def build_retrieval_query(question: str, machine_prediction: dict[str, Any]) -> str:
    """Augment short user questions with top contributing sensors for targeted retrieval."""
    top_feats = [
        f["feature"] for f in machine_prediction.get("top_contributing_features", [])[:3]
    ]
    anomaly_term = "anomaly" if machine_prediction.get("anomaly", {}).get("is_anomaly") else ""
    q_lower = question.lower()
    # Keep off-topic questions pure so out-of-scope gating works accurately
    domain_hints = (
        "machine",
        "risk",
        "sensor",
        "check",
        "maintenance",
        "inspect",
        "wear",
        "torque",
        "temp",
        "speed",
        "rpm",
        "anomaly",
        "report",
        "priorit",
        "investigat",
        "fail",
    )
    if any(hint in q_lower for hint in domain_hints):
        context_suffix = " ".join([*top_feats, anomaly_term]).strip()
        return f"{question.strip()} {context_suffix}".strip()
    return question.strip()


class MaintenanceCopilot:
    """RAG + ML grounded conversational copilot for maintenance engineers."""

    def __init__(
        self,
        vector_store: FaissVectorStore,
        llm_client: BaseLLMClient | None = None,
        preferred_provider: str | None = None,
    ) -> None:
        self.vector_store = vector_store
        self._llm_client = llm_client
        self._preferred_provider = preferred_provider

    def _get_client(self) -> BaseLLMClient:
        if self._llm_client is None:
            self._llm_client = create_llm_client(self._preferred_provider)
        return self._llm_client

    def answer_question(
        self,
        question: str,
        machine_prediction: dict[str, Any],
        fleet_top_risk: list[dict[str, Any]] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SIMILARITY,
    ) -> dict[str, Any]:
        """Retrieve relevant docs and generate a grounded engineering response."""
        cleaned_q = question.strip()
        if not cleaned_q:
            raise ValueError("Question cannot be empty.")

        retrieval_query = build_retrieval_query(cleaned_q, machine_prediction)
        retrieval = retrieve_evidence(
            query=retrieval_query,
            store=self.vector_store,
            top_k=top_k,
            min_score=min_score,
        )

        user_prompt = build_copilot_user_prompt(
            question=cleaned_q,
            machine_prediction=machine_prediction,
            retrieval_result=retrieval,
            fleet_top_risk=fleet_top_risk,
            conversation_history=conversation_history,
        )

        client = self._get_client()
        answer_text = client.generate(
            system_prompt=COPILOT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.2,
        )

        citations = [
            {
                "label": format_citation_label(hit),
                "source": hit["source"],
                "section": hit["section"],
                "page": hit["page"],
                "score": hit["score"],
                "is_illustrative": hit["is_illustrative"],
            }
            for hit in retrieval["results"]
        ]

        return {
            "question": cleaned_q,
            "answer": answer_text,
            "citations": citations,
            "has_relevant_evidence": retrieval["has_relevant_evidence"],
            "retrieval_note": retrieval["note"],
            "retrieved_chunks": retrieval["results"],
            "provider": client.provider_name,
            "model": client.model_name,
        }
