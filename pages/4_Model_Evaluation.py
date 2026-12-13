"""Model Evaluation page — model comparison, confusion matrices, explainability, and anomalies."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui.state import apply_industrial_theme, get_cached_models

st.set_page_config(page_title="Model Evaluation | MaintenAI", page_icon="📊", layout="wide")
apply_industrial_theme()

_, _, artifacts = get_cached_models()
selected_info = artifacts["selected_model"]

st.title("Model Evaluation, Explainability & Anomaly Summary")
st.caption(
    f"Evaluated on held-out stratified test split: {artifacts['dataset']['test_rows']:,} machines "
    f"({artifacts['dataset']['test_positives']} actual failures, "
    f"{artifacts['dataset']['eda_summary']['failure_rate']:.2%} dataset failure rate)."
)

st.success(f"**Selected Final Model:** {selected_info['rationale']}")
st.info(f"**Manufacturing FP vs. FN Trade-off:** {selected_info['fp_fn_context']}")

# --- Model Comparison Tabs (Default 0.50 vs CV-Selected Threshold vs 5-Fold CV) ---
tab_tuned, tab_default, tab_cv = st.tabs(
    ["Held-Out Test (CV-Selected Thresholds)", "Held-Out Test (Default 0.50)", "5-Fold Training CV"]
)

with tab_tuned:
    tuned_df = pd.DataFrame(artifacts["test_comparison_tuned_threshold"])
    st.dataframe(tuned_df, use_container_width=True)
    melted = tuned_df.melt(
        id_vars=["model"],
        value_vars=["precision", "recall", "f1", "roc_auc", "pr_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fig_comp = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="model",
        barmode="group",
        range_y=[0, 1.05],
        title="Held-Out Test Performance at Operating Thresholds",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

with tab_default:
    default_df = pd.DataFrame(artifacts["test_comparison_default_0_50"])
    st.dataframe(default_df, use_container_width=True)

with tab_cv:
    cv_df = pd.DataFrame(artifacts["cv_comparison"])
    st.dataframe(cv_df, use_container_width=True)

st.divider()

# --- Confusion Matrix & Threshold Sweep ---
col_cm, col_sweep = st.columns(2)

model_names = [row["model"] for row in artifacts["test_comparison_tuned_threshold"]]
chosen_model = st.selectbox(
    "Inspect Confusion Matrix & Threshold Sweep for Model",
    options=model_names,
    index=model_names.index(selected_info["name"]),
)

thr_detail = artifacts["threshold_analysis"][chosen_model]
test_detail = thr_detail["test_metrics_at_selected"]
cm = test_detail["confusion_matrix"]

with col_cm:
    st.subheader(
        f"Confusion Matrix — {chosen_model} (Threshold {thr_detail['selected_threshold']:.2f})"
    )
    z_matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=["Predicted Normal (0)", "Predicted Failure (1)"],
            y=["Actual Normal (0)", "Actual Failure (1)"],
            text=[[str(cm["tn"]), str(cm["fp"])], [str(cm["fn"]), str(cm["tp"])]],
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig_cm.update_layout(height=340, margin=dict(t=20, b=20))
    st.plotly_chart(fig_cm, use_container_width=True)
    with st.expander("Full Classification Report (Held-Out Test)"):
        st.code(test_detail["classification_report_text"])

with col_sweep:
    st.subheader(f"CV Precision / Recall / F1 vs. Threshold — {chosen_model}")
    sweep_df = pd.DataFrame(thr_detail["threshold_sweep_cv"])
    fig_sweep = px.line(
        sweep_df,
        x="threshold",
        y=["precision", "recall", "f1"],
        markers=True,
        range_y=[0, 1.05],
    )
    fig_sweep.add_vline(x=thr_detail["selected_threshold"], line_dash="dash", line_color="#94a3b8")
    fig_sweep.update_layout(height=340, margin=dict(t=20, b=20))
    st.plotly_chart(fig_sweep, use_container_width=True)

st.divider()

# --- Permutation Feature Importance & Isolation Forest Summary ---
col_imp, col_anom = st.columns([1.25, 1.0])

with col_imp:
    st.subheader(f"Global Permutation Feature Importance ({selected_info['name']})")
    imp_df = pd.DataFrame(artifacts["permutation_importance"]).sort_values(
        "importance_mean", ascending=True
    )
    fig_imp = px.bar(
        imp_df,
        x="importance_mean",
        y="feature",
        error_x="importance_std",
        orientation="h",
        labels={
            "importance_mean": "Mean PR-AUC Drop on Permutation",
            "feature": "Transformed Feature",
        },
    )
    fig_imp.update_layout(height=420, margin=dict(t=20, b=20))
    st.plotly_chart(fig_imp, use_container_width=True)
    with st.expander("Model & Interpretability Limitations"):
        for lim in artifacts["model_limitations"]:
            st.markdown(f"- {lim}")

with col_anom:
    st.subheader("Isolation Forest Anomaly Detection Summary")
    anom_test = artifacts["anomaly_summary"]["test_set"]
    anom_full = artifacts["anomaly_summary"]["full_dataset"]
    st.markdown("**Held-Out Test Set (2,000 rows):**")
    st.json(
        {
            "anomalies_flagged": anom_test["anomalies_flagged"],
            "anomaly_rate": anom_test["anomaly_rate"],
            "anomalies_with_confirmed_failure": anom_test["anomalies_with_confirmed_failure"],
            "anomalies_without_failure": anom_test["anomalies_without_failure"],
            "failures_not_flagged_as_anomaly": anom_test["failures_not_flagged_as_anomaly"],
        }
    )
    st.markdown("**Full Dataset (10,000 rows):**")
    st.json(
        {
            "anomalies_flagged": anom_full["anomalies_flagged"],
            "anomaly_rate": anom_full["anomaly_rate"],
            "anomalies_with_confirmed_failure": anom_full["anomalies_with_confirmed_failure"],
            "anomalies_without_failure": anom_full["anomalies_without_failure"],
            "failures_not_flagged_as_anomaly": anom_full["failures_not_flagged_as_anomaly"],
        }
    )
    st.warning(artifacts["anomaly_summary"]["disclaimer"])
