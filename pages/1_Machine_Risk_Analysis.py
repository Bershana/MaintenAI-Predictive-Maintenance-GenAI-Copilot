"""Machine Risk Analysis page — single-machine inspection, ML risk, explainability & anomaly."""

from __future__ import annotations

import math

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui.state import (
    apply_industrial_theme,
    get_machine_prediction,
    render_sidebar_machine_selector,
)

st.set_page_config(page_title="Machine Risk Analysis | MaintenAI", page_icon="🔍", layout="wide")
apply_industrial_theme()

selected_udi = render_sidebar_machine_selector()
pred = get_machine_prediction(selected_udi)

sensors = pred["sensor_readings"]
anomaly = pred["anomaly"]
risk_tier = pred["risk_category"]
prob = pred["failure_probability"]

st.title(f"Machine Risk Analysis — {pred['machine_id']} (UDI {pred['udi']})")
st.caption(
    f"Selected ML Pipeline: `{pred['model_name']}` | Operating Threshold: `{pred['operating_threshold']:.2f}`"
)

# --- Top Status Banner ---
badge_class = {
    "High": "risk-badge-high",
    "Medium": "risk-badge-medium",
    "Low": "risk-badge-low",
}.get(risk_tier, "risk-badge-low")

st.markdown(
    f'<span class="{badge_class}">Model Risk Estimate: {risk_tier} ({prob:.1%})</span>',
    unsafe_allow_html=True,
)
st.warning(
    "**Model Estimate Disclaimer:** Failure probabilities are statistical model estimates from "
    "synthetic AI4I 2020 patterns—never treat a model prediction or anomaly score as a confirmed failure."
)

# --- KPI Metrics & Risk Gauge ---
col_gauge, col_anom = st.columns([1.2, 1.0])

with col_gauge:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(prob * 100.0, 2),
            number={"suffix": "%"},
            title={"text": "Predicted Failure Probability (Model Estimate)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#dc2626" if risk_tier == "High" else "#d97706" if risk_tier == "Medium" else "#16a34a"},
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 3},
                    "thickness": 0.75,
                    "value": pred["operating_threshold"] * 100.0,
                },
            },
        )
    )
    fig_gauge.update_layout(height=270, margin=dict(t=45, b=10, l=20, r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_anom:
    st.subheader("Isolation Forest Anomaly Check")
    a1, a2 = st.columns(2)
    a1.metric("Anomaly Flag", "Unusual Behaviour" if anomaly["is_anomaly"] else "Within Normal Envelope")
    a2.metric("Anomaly Score", f"{anomaly['anomaly_score']:.4f}")
    st.caption(f"Decision Score: `{anomaly['decision_score']:.4f}` (values ≤ 0 trigger anomaly flag)")
    st.info(anomaly["disclaimer"])

st.divider()

# --- Observed Sensor Readings & Engineered Physical Features ---
st.subheader("Observed Sensor Readings & Derived Physical Features")
air_k = float(sensors["Air temperature [K]"])
proc_k = float(sensors["Process temperature [K]"])
rpm = float(sensors["Rotational speed [rpm]"])
torque = float(sensors["Torque [Nm]"])
wear = float(sensors["Tool wear [min]"])

temp_diff = proc_k - air_k
power_w = torque * rpm * (2.0 * math.pi / 60.0)
wear_torque = wear * torque

s1, s2, s3, s4, s5, s6 = st.columns(6)
s1.metric("Machine Type", str(sensors["Type"]))
s2.metric("Air Temp [K]", f"{air_k:.1f}")
s3.metric("Process Temp [K]", f"{proc_k:.1f}")
s4.metric("Rotational Speed", f"{rpm:.0f} rpm")
s5.metric("Torque", f"{torque:.1f} Nm")
s6.metric("Tool Wear", f"{wear:.0f} min")

e1, e2, e3 = st.columns(3)
e1.metric("Thermal Gradient (Proc - Air)", f"{temp_diff:.2f} K")
e2.metric("Mechanical Shaft Power", f"{power_w:,.1f} W")
e3.metric("Wear × Torque Interaction", f"{wear_torque:,.1f} min·Nm")

st.divider()

# --- Local Feature Contributions ---
st.subheader("Contributing Sensor Features (Baseline-Substitution Sensitivity)")
contrib_df = pred["all_feature_contributions"]

fig_contrib = px.bar(
    contrib_df,
    x="probability_impact",
    y="feature",
    orientation="h",
    color="probability_impact",
    color_continuous_scale=["#2563eb", "#94a3b8", "#dc2626"],
    labels={"probability_impact": "Impact on Predicted Probability vs. Baseline", "feature": "Input Feature"},
)
fig_contrib.update_layout(height=340, margin=dict(t=20, b=20), yaxis={"categoryorder": "total ascending"})
st.plotly_chart(fig_contrib, use_container_width=True)

st.dataframe(contrib_df, use_container_width=True)

with st.expander("Model & Explainability Limitations (Important)"):
    for lim in pred["model_limitations"]:
        st.markdown(f"- {lim}")
