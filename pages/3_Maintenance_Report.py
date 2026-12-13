"""Maintenance Report page — structured investigation report preview and download."""

from __future__ import annotations

import streamlit as st

from src.llm.client import LLMConfigurationError, LLMInvocationError
from src.reporting.report_generator import (
    generate_structured_report,
    render_report_json,
    render_report_markdown,
)
from src.ui.state import (
    apply_industrial_theme,
    get_cached_knowledge_base,
    get_machine_prediction,
    render_sidebar_machine_selector,
)

st.set_page_config(page_title="Maintenance Report | MaintenAI", page_icon="📄", layout="wide")
apply_industrial_theme()

selected_udi = render_sidebar_machine_selector()
pred = get_machine_prediction(selected_udi)
kb = get_cached_knowledge_base()

st.title(f"Structured Maintenance Report — {pred['machine_id']} (UDI {pred['udi']})")
st.caption(
    "Generates an auditable investigation report combining ML risk estimates, contributing "
    "sensor sensitivities, Isolation Forest anomaly checks, retrieved documentation, and limitations."
)

col1, col2 = st.columns([1.5, 1.0])
with col1:
    include_llm = st.checkbox(
        "Include AI Copilot Narrative Summary (requires GEMINI_API_KEY or GROQ_API_KEY)",
        value=False,
    )
with col2:
    provider = st.selectbox("LLM Provider (if AI summary enabled)", ["auto", "gemini", "groq"])

if st.button("Generate Investigation Report", type="primary"):
    try:
        with st.spinner("Building structured maintenance investigation report..."):
            report = generate_structured_report(
                machine_prediction=pred,
                vector_store=kb,
                use_llm=include_llm,
                preferred_provider=provider,
            )
        st.session_state["latest_report"] = report
        st.session_state["latest_report_udi"] = selected_udi
    except (LLMConfigurationError, LLMInvocationError) as exc:
        st.error(f"Could not generate AI summary: {exc}")

report = st.session_state.get("latest_report")
if report and st.session_state.get("latest_report_udi") == selected_udi:
    md_text = render_report_markdown(report)
    json_text = render_report_json(report)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label="Download Report (Markdown .md)",
        data=md_text.encode("utf-8"),
        file_name=f"maintenai_report_{pred['machine_id']}_udi{pred['udi']}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    dl2.download_button(
        label="Download Report (JSON .json)",
        data=json_text.encode("utf-8"),
        file_name=f"maintenai_report_{pred['machine_id']}_udi{pred['udi']}.json",
        mime="application/json",
        use_container_width=True,
    )

    st.divider()
    st.markdown(md_text)
else:
    st.info(
        "Click **Generate Investigation Report** above to assemble and preview the downloadable "
        "investigation report for the currently selected machine."
    )
