"""MaintenAI — Predictive Maintenance & GenAI Copilot (Overview Dashboard)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui.state import (
    apply_industrial_theme,
    get_cached_models,
    get_scored_fleet_df,
    render_sidebar_machine_selector,
)

st.set_page_config(
    page_title="MaintenAI — Predictive Maintenance Copilot",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_industrial_theme()
selected_udi = render_sidebar_machine_selector()

scored_df = get_scored_fleet_df()
_, _, artifacts = get_cached_models()

selected_model_info = artifacts["selected_model"]
selected_model_name = selected_model_info["name"]
operating_threshold = float(selected_model_info["operating_threshold"])
test_tuned_metrics = next(
    row
    for row in artifacts["test_comparison_tuned_threshold"]
    if row["model"] == selected_model_name
)

st.title("MaintenAI — Predictive Maintenance & GenAI Copilot")
st.caption(
    "Decision-support dashboard combining ML failure-risk estimation, Isolation Forest "
    "anomaly detection, and RAG-grounded maintenance documentation. "
    "Note: AI4I 2020 is a synthetic benchmark dataset."
)

st.info(
    "**Human-in-the-Loop Notice:** MaintenAI assists maintenance engineers in prioritizing "
    "investigations; predicted risks are statistical model estimates, not confirmed failures "
    "or autonomous diagnostic commands."
)

# --- Top KPI Strip (100% computed from scored fleet & evaluation artifacts) ---
n_machines = int(len(scored_df))
n_high_risk = int((scored_df["risk_category"] == "High").sum())
n_medium_risk = int((scored_df["risk_category"] == "Medium").sum())
n_anomalies = int(scored_df["is_anomaly"].sum())

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Machines Analysed", f"{n_machines:,}")
kpi2.metric(
    "High-Risk Predictions (Model Est.)",
    f"{n_high_risk:,}",
    delta=f"{n_high_risk / n_machines:.1%} of fleet (thr ≥ {operating_threshold:.2f})",
    delta_color="off",
)
kpi3.metric(
    "Detected Sensor Anomalies",
    f"{n_anomalies:,}",
    delta=f"{n_anomalies / n_machines:.1%} unusual behaviour",
    delta_color="off",
)
kpi4.metric(
    f"Model ({selected_model_name.upper()}) Test PR-AUC",
    f"{test_tuned_metrics['pr_auc']:.3f}",
    delta=f"ROC-AUC {test_tuned_metrics['roc_auc']:.3f} | Recall {test_tuned_metrics['recall']:.1%}",
    delta_color="off",
)

st.divider()

# --- Row 1: Failure-Risk Distribution & Sensor Operating Envelope ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Failure-Risk Distribution (Model Estimates)")
    risk_counts = (
        scored_df["risk_category"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
        .reset_index()
    )
    risk_counts.columns = ["Risk Category", "Machine Count"]
    fig_risk = px.bar(
        risk_counts,
        x="Risk Category",
        y="Machine Count",
        color="Risk Category",
        color_discrete_map={"High": "#dc2626", "Medium": "#d97706", "Low": "#16a34a"},
        text="Machine Count",
    )
    fig_risk.update_layout(showlegend=False, height=360, margin=dict(t=20, b=20))
    st.plotly_chart(fig_risk, use_container_width=True)
    st.caption(
        f"Risk tiers: High ≥ {operating_threshold:.2f} | Medium {max(0.10, round(operating_threshold * 0.5, 2)):.2f}–{operating_threshold:.2f} | Low < {max(0.10, round(operating_threshold * 0.5, 2)):.2f}. "
        f"Medium-risk count: {n_medium_risk:,}."
    )

with col_right:
    st.subheader("Torque vs. Rotational Speed by Risk Category")
    sample_plot = scored_df.sample(n=min(2500, len(scored_df)), random_state=42)
    fig_scatter = px.scatter(
        sample_plot,
        x="Rotational speed [rpm]",
        y="Torque [Nm]",
        color="risk_category",
        symbol="is_anomaly",
        hover_data=["Product ID", "UDI", "Tool wear [min]", "predicted_failure_prob"],
        color_discrete_map={"High": "#dc2626", "Medium": "#d97706", "Low": "#2563eb"},
        opacity=0.72,
    )
    fig_scatter.update_layout(height=360, margin=dict(t=20, b=20))
    st.plotly_chart(fig_scatter, use_container_width=True)

# --- Row 2: Sensor Trends Across Machine Sequence (Rolling Window) ---
st.subheader("Sensor Trends Across Machine Sequence (50-Unit Rolling Mean)")
trend_df = scored_df.sort_values("UDI").copy()
trend_df["Torque Rolling Mean [Nm]"] = trend_df["Torque [Nm]"].rolling(50, min_periods=1).mean()
trend_df["Tool Wear Rolling Mean [min]"] = trend_df["Tool wear [min]"].rolling(50, min_periods=1).mean()
trend_df["Temp Diff [K]"] = (
    trend_df["Process temperature [K]"] - trend_df["Air temperature [K]"]
)
trend_df["Temp Diff Rolling Mean [K]"] = trend_df["Temp Diff [K]"].rolling(50, min_periods=1).mean()

trend_metric = st.selectbox(
    "Select sensor trend to inspect",
    [
        "Torque Rolling Mean [Nm]",
        "Tool Wear Rolling Mean [min]",
        "Temp Diff Rolling Mean [K]",
    ],
)
fig_trend = px.line(
    trend_df.iloc[::10],
    x="UDI",
    y=trend_metric,
    color="Type",
    title=f"{trend_metric} by Machine Type",
)
fig_trend.update_layout(height=320, margin=dict(t=40, b=20))
st.plotly_chart(fig_trend, use_container_width=True)

# --- Row 3: Prioritized Investigation Queue & Model Summary ---
col_queue, col_model = st.columns([1.6, 1.0])

with col_queue:
    st.subheader("Top Investigation Priority Queue")
    queue_df = (
        scored_df.sort_values(
            by=["predicted_failure_prob", "is_anomaly", "anomaly_score"],
            ascending=[False, False, False],
        )
        .head(15)[
            [
                "UDI",
                "Product ID",
                "Type",
                "Torque [Nm]",
                "Rotational speed [rpm]",
                "Tool wear [min]",
                "predicted_failure_prob",
                "risk_category",
                "is_anomaly",
                "anomaly_score",
            ]
        ]
        .reset_index(drop=True)
    )
    st.dataframe(queue_df, use_container_width=True, height=340)

with col_model:
    st.subheader("Model Performance Summary")
    st.markdown(f"**Selected Pipeline:** `{selected_model_name}`")
    st.markdown(f"**Operating Threshold:** `{operating_threshold:.2f}`")
    st.markdown(
        f"- **Held-out PR-AUC:** `{test_tuned_metrics['pr_auc']:.4f}`\n"
        f"- **Held-out ROC-AUC:** `{test_tuned_metrics['roc_auc']:.4f}`\n"
        f"- **Recall (at {operating_threshold:.2f}):** `{test_tuned_metrics['recall']:.4f}`\n"
        f"- **Precision (at {operating_threshold:.2f}):** `{test_tuned_metrics['precision']:.4f}`\n"
        f"- **F1-Score (at {operating_threshold:.2f}):** `{test_tuned_metrics['f1']:.4f}`"
    )
    st.caption(selected_model_info["rationale"])
    st.info(
        f"Currently selected machine in sidebar: **UDI {selected_udi}**. "
        "Open **Machine Risk Analysis**, **AI Maintenance Copilot**, or **Maintenance Report** "
        "from the sidebar navigation."
    )
