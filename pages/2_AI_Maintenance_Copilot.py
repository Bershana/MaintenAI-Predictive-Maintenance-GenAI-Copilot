"""AI Maintenance Copilot page — RAG-grounded conversational engineering assistant."""

from __future__ import annotations

import streamlit as st

from src.config import get_gemini_api_key, get_groq_api_key
from src.llm.client import LLMConfigurationError, LLMInvocationError
from src.llm.copilot import MaintenanceCopilot
from src.ui.state import (
    apply_industrial_theme,
    get_cached_knowledge_base,
    get_machine_prediction,
    get_top_priority_fleet_summary,
    render_sidebar_machine_selector,
)

st.set_page_config(page_title="AI Maintenance Copilot | MaintenAI", page_icon="🤖", layout="wide")
apply_industrial_theme()

selected_udi = render_sidebar_machine_selector()
pred = get_machine_prediction(selected_udi)
kb = get_cached_knowledge_base()
fleet_priority = get_top_priority_fleet_summary(limit=10)

st.title("AI Maintenance Copilot")
st.caption(
    f"Grounded in actual ML predictions for **{pred['machine_id']} (UDI {pred['udi']})**, "
    "Isolation Forest anomaly scores, fleet triage rankings, and FAISS-retrieved documentation."
)

# --- LLM Provider & Key Status (no secrets ever displayed) ---
gemini_ready = get_gemini_api_key() is not None
groq_ready = get_groq_api_key() is not None

col_cfg1, col_cfg2, col_cfg3 = st.columns([1.2, 1.2, 1.6])
with col_cfg1:
    preferred_provider = st.selectbox(
        "LLM Provider",
        options=["auto", "gemini", "groq"],
        index=0,
        help="'auto' uses GEMINI_API_KEY first if configured, otherwise GROQ_API_KEY.",
    )
with col_cfg2:
    st.markdown("**API Configuration Status**")
    st.caption(
        f"Gemini (`GEMINI_API_KEY`): {'Configured' if gemini_ready else 'Not set'} | "
        f"Groq (`GROQ_API_KEY`): {'Configured' if groq_ready else 'Not set'}"
    )
with col_cfg3:
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state["copilot_messages"] = []

if not gemini_ready and not groq_ready:
    st.error(
        "**LLM API Not Configured:** Set `GEMINI_API_KEY` or `GROQ_API_KEY` in a `.env` file "
        "in the project root (see `.env.example`) and restart Streamlit. MaintenAI never "
        "substitutes fake or mock LLM responses."
    )

# --- Active Machine Context Strip ---
with st.expander(
    f"Active Machine Context Supplied to Copilot — {pred['machine_id']} "
    f"({pred['risk_category']} Risk Estimate: {pred['failure_probability']:.1%})",
    expanded=False,
):
    c1, c2 = st.columns(2)
    c1.json(pred["sensor_readings"])
    c2.json(
        {
            "failure_probability_estimate": pred["failure_probability"],
            "risk_category": pred["risk_category"],
            "anomaly": pred["anomaly"],
            "top_contributing_features": pred["top_contributing_features"][:4],
        }
    )

# --- Suggested Quick Questions ---
st.markdown("**Quick Engineering Questions:**")
quick_questions = [
    "Why was this machine flagged as high risk?",
    "Which sensor readings influenced the prediction?",
    "What maintenance checks are described in the retrieved documentation?",
    "Which machines should engineers investigate first?",
    "Summarise unusual sensor behaviour for this machine.",
]
q_cols = st.columns(len(quick_questions))
queued_prompt: str | None = None
for idx, q_text in enumerate(quick_questions):
    if q_cols[idx].button(q_text, key=f"quick_q_{idx}", use_container_width=True):
        queued_prompt = q_text

if "copilot_messages" not in st.session_state:
    st.session_state["copilot_messages"] = []

for msg in st.session_state["copilot_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander(f"Retrieved Documentation Citations ({len(msg['citations'])})"):
                for cit in msg["citations"]:
                    st.markdown(f"- `{cit['label']}` (similarity: `{cit['score']:.4f}`)")

user_input = st.chat_input("Ask about this machine's risk, sensors, anomalies, or maintenance checks...")
active_question = queued_prompt or user_input

if active_question:
    st.session_state["copilot_messages"].append({"role": "user", "content": active_question})
    with st.chat_message("user"):
        st.markdown(active_question)

    with st.chat_message("assistant"):
        copilot = MaintenanceCopilot(vector_store=kb, preferred_provider=preferred_provider)
        try:
            with st.spinner("Retrieving documentation and querying LLM..."):
                result = copilot.answer_question(
                    question=active_question,
                    machine_prediction=pred,
                    fleet_top_risk=fleet_priority,
                    conversation_history=st.session_state["copilot_messages"][:-1],
                )
            st.markdown(result["answer"])
            st.caption(
                f"Provider: `{result['provider']}` (`{result['model']}`) | {result['retrieval_note']}"
            )
            if result["citations"]:
                with st.expander(f"Retrieved Documentation Citations ({len(result['citations'])})"):
                    for cit in result["citations"]:
                        st.markdown(f"- `{cit['label']}` (similarity: `{cit['score']:.4f}`)")
            st.session_state["copilot_messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "citations": result["citations"],
                }
            )
        except (LLMConfigurationError, LLMInvocationError) as exc:
            st.error(f"Copilot Unavailable: {exc}")
