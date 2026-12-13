# MaintenAI — Predictive Maintenance & GenAI Copilot

An end-to-end applied Machine Learning, Anomaly Detection, Retrieval-Augmented Generation (RAG), and Generative AI engineering decision-support application built for industrial predictive maintenance.

> **Important Scope & Disclaimer:** MaintenAI is a two-day MVP portfolio application built on the **synthetic** AI4I 2020 benchmark dataset and **illustrative/synthetic** maintenance reference documents. It is intended solely to assist human maintenance engineers with investigation prioritization and documentation lookup—it does **not** autonomously diagnose or repair equipment and is **not** deployed for production industrial use.

---

## 1. Business Problem

Manufacturing operations suffer costly unplanned downtime, secondary mechanical damage, and safety risks when rotating or milling equipment fails unexpectedly. Maintenance engineers need to:

1. Estimate which machines carry elevated failure risk before breakdowns occur.
2. Detect unusual multi-sensor operating patterns that deviate from historical baselines.
3. Understand which sensor readings drive an elevated risk estimate.
4. Consult relevant maintenance reference documentation quickly.
5. Prioritize inspection queues and generate auditable investigation reports.

MaintenAI pairs classical supervised ML, unsupervised anomaly detection, and grounded RAG + LLM synthesis into a single human-in-the-loop workflow.

---

## 2. Project Overview

- **Supervised Failure Prediction**: Compares Logistic Regression, Random Forest, and XGBoost on pre-failure sensor telemetry and physical engineered features using stratified splits and PR-AUC / Recall-focused evaluation.
- **Unsupervised Anomaly Detection**: Runs Isolation Forest to flag unusual operating envelopes while explicitly separating statistical anomalies from confirmed failures.
- **Explainability**: Combines global Permutation Feature Importance with per-machine baseline-substitution sensitivity and explicit non-causality disclaimers.
- **RAG Knowledge Base**: Ingests `.txt` and `.pdf` maintenance manuals, splits them into section- and page-tagged chunks, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and indexes them in FAISS (`IndexFlatIP`) with similarity-threshold gating.
- **Grounded GenAI Copilot & Structured Reports**: Integrates Google **Gemini API** (default per spec, via `google-genai`) and optional **Groq API** (`GROQ_API_KEY`) to answer engineer questions and draft investigation reports strictly grounded in model outputs and retrieved citations. If no API key is configured, the app displays an explicit configuration error rather than fabricating responses.

---

## 3. Architecture

```mermaid
flowchart LR
    A["AI4I 2020 CSV (Synthetic Telemetry)"] --> B["Data Loader & Schema Validator"]
    B --> C["Leakage Guard (Drops UDI, Product ID, TWF/HDF/PWF/OSF/RNF)"]
    C --> D["FeatureEngineer + ColumnTransformer Pipeline"]
    D --> E["XGBoost Failure Classifier (Saved Joblib)"]
    D --> F["Isolation Forest Anomaly Detector (Saved Joblib)"]
    E --> G["Model Evaluation & Permutation Importance"]
    H["Maintenance Docs (.txt / .pdf)"] --> I["Section & Page Chunker"]
    I --> J["SentenceTransformers Embeddings + FAISS Index"]
    E --> K["Streamlit Multi-Page UI & Report Generator"]
    F --> K
    J --> L["RAG Retriever (Similarity Threshold Gate)"]
    L --> M["Grounded LLM Copilot (Gemini / Groq API)"]
    E --> M
    F --> M
    M --> K
    L --> K
```

### Repository Structure

```text
maintenai/
├── app.py                              # Overview dashboard (Streamlit entry point)
├── requirements.txt                    # Python dependencies
├── README.md
├── .env.example                        # Environment variable template
├── .gitignore
├── data/
│   └── raw/ai4i2020.csv                # Downloaded UCI AI4I 2020 synthetic dataset
├── docs/
│   ├── illustrative_milling_maintenance_manual.txt
│   └── illustrative_sensor_triage_checklist.txt
├── models/                             # Persisted joblib pipelines, eval JSON, FAISS index (git-ignored)
├── notebooks/
│   └── 01_eda_and_modeling_walkthrough.ipynb
├── pages/
│   ├── 1_Machine_Risk_Analysis.py      # Individual machine prediction, sensitivity & anomaly view
│   ├── 2_AI_Maintenance_Copilot.py     # RAG-grounded conversational copilot
│   ├── 3_Maintenance_Report.py         # Structured report preview & MD/JSON download
│   └── 4_Model_Evaluation.py           # Model comparison, confusion matrices & explainability
├── src/
│   ├── config.py                       # Paths, schema constants, leakage list, LLM provider config
│   ├── logging_config.py               # Secret-redacting structured logger
│   ├── data/                           # Dataset download, validation, EDA
│   ├── features/                       # Scikit-learn FeatureEngineer transformer
│   ├── preprocessing/                  # Leakage-guarded split & ColumnTransformer pipeline
│   ├── models/                         # Training, CV, persistence, and inference helpers
│   ├── evaluation/                     # Imbalanced metrics, CV threshold tuning, permutation importance
│   ├── anomaly/                        # Isolation Forest pipeline & failure-vs-anomaly audit
│   ├── rag/                            # PDF/TXT ingestion, FAISS store, retrieval & benchmark eval
│   ├── llm/                            # Gemini & Groq clients, grounded prompts, MaintenanceCopilot
│   ├── reporting/                      # Structured Markdown & JSON investigation reports
│   └── ui/                             # Cached Streamlit loaders, theme & shared sidebar selector
└── tests/                              # Pytest suite (23 unit & integration tests)
```

---

## 4. Dataset Description and Source

- **Source**: [AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository ID 601)](https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv).
- **Synthetic Disclosure**: **AI4I 2020 is a synthetic dataset** modeled after an industrial milling process.
- **Scale & Quality**: `10,000` rows × `14` columns, `0` missing values, `0` duplicate rows, `0` duplicate `UDI` or `Product ID` values.
- **Target Imbalance**: `Machine failure` = `1` in `339` rows (`3.39%`), `0` in `9,661` rows (`96.61%`), an imbalance ratio of `28.5:1`.
- **Machine `Type` Breakdown**: `L`: `6,000` (`235` failures, `3.92%`), `M`: `2,997` (`83` failures, `2.77%`), `H`: `1,003` (`21` failures, `2.09%`).
- **Strict Data-Leakage Prevention**: Columns `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` record post-hoc failure mode flags (`TWF=46`, `HDF=115`, `PWF=95`, `OSF=98`, `RNF=19`; plus `9` failures with zero mode flags and `18` non-failures with a mode flag > 0). Both identifiers (`UDI`, `Product ID`) and all five failure-mode columns are strictly excluded via [`extract_features_and_target`](src/preprocessing/pipeline.py) and [`FeatureEngineer`](src/features/engineering.py).

---

## 5. Data Preprocessing

Implemented in [`src/preprocessing/pipeline.py`](src/preprocessing/pipeline.py):

- **Stratified Split**: 80/20 stratified `train_test_split` (`random_state=42`) yielding `8,000` training rows (`271` failures) and `2,000` held-out test rows (`68` failures).
- **Unified Training & Inference Pipeline**: All preprocessing steps sit inside a single scikit-learn `Pipeline` bundled with the final estimator so inference uses the exact same transformations and fitted statistics as training:
  - Numeric sensors & engineered features (`9` columns): `SimpleImputer(strategy="median")` + `StandardScaler()` (essential for Logistic Regression; tree ensembles are scale-invariant).
  - Categorical `Type` (`L`, `M`, `H`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(categories=[["L", "M", "H"]], handle_unknown="ignore")`, producing `12` total transformed features.

---

## 6. Feature Engineering

Implemented in [`src/features/engineering.py`](src/features/engineering.py) (`FeatureEngineer` transformer) strictly from pre-failure sensor readings:

| Engineered Feature | Formula | Physical Maintenance Rationale |
| :--- | :--- | :--- |
| `temp_diff_k` | `Process temperature [K] - Air temperature [K]` | Thermal dissipation gradient; compressed gradients indicate cooling stress. |
| `power_w` | `Torque [Nm] * Rotational speed [rpm] * (2 * pi / 60)` | Mechanical shaft power in Watts ($P = \tau \omega$). |
| `torque_speed_ratio` | `Torque [Nm] / max(Rotational speed [rpm], 1e-6)` | Load-to-speed stress indicator at low RPM / high torque. |
| `tool_wear_torque_product` | `Tool wear [min] * Torque [Nm]` | Combined cumulative wear and mechanical cutting load proxy. |

---

## 7. Model Comparison and Actual Results

All models used class-imbalance handling (`class_weight="balanced"` for Logistic Regression, `class_weight="balanced_subsample"` for Random Forest, and `scale_pos_weight` computed from the training split for XGBoost). Operating thresholds were chosen via 5-fold out-of-fold CV on `X_train` (maximizing Recall subject to CV Precision $\ge 0.70$) so the test set remained completely unseen during threshold tuning.

### 5-Fold Stratified Cross-Validation (Training Split: 8,000 rows, 271 positives)

| Model | Precision (mean ± std) | Recall (mean ± std) | F1 (mean ± std) | ROC-AUC (mean ± std) | PR-AUC (mean ± std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.938 ± 0.017 | 0.786 ± 0.045 | 0.855 ± 0.028 | 0.980 ± 0.012 | 0.889 ± 0.024 |
| **XGBoost** | 0.832 ± 0.036 | 0.830 ± 0.036 | 0.830 ± 0.026 | 0.979 ± 0.010 | 0.876 ± 0.022 |
| **Logistic Regression** | 0.161 ± 0.007 | 0.838 ± 0.048 | 0.270 ± 0.010 | 0.923 ± 0.013 | 0.444 ± 0.040 |

### Held-Out Test Set (2,000 rows, 68 failures) — Default (`0.50`) vs. CV-Selected Thresholds

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Confusion Matrix (TP / FP / FN / TN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | `0.50` | 0.8485 | 0.8235 | 0.8358 | **0.9836** | **0.8878** | 56 / 10 / 12 / 1922 |
| **XGBoost (Selected)** | `0.25` | 0.6591 | 0.8529 | 0.7436 | **0.9836** | **0.8878** | 58 / 30 / 10 / 1902 |
| **Random Forest** | `0.50` | 0.9298 | 0.7794 | 0.8480 | 0.9797 | 0.8692 | 53 / 4 / 15 / 1928 |
| **Random Forest** | `0.30` | 0.7284 | 0.8676 | 0.7919 | 0.9797 | 0.8692 | 59 / 22 / 9 / 1910 |
| **Logistic Regression** | `0.50` | 0.1824 | 0.8824 | 0.3023 | 0.9385 | 0.4178 | 60 / 269 / 8 / 1663 |
| **Logistic Regression** | `0.60` | 0.2253 | 0.8382 | 0.3551 | 0.9385 | 0.4178 | 57 / 196 / 11 / 1736 |

- **Selected Model**: **XGBoost** (highest held-out `PR-AUC = 0.8878` and `ROC-AUC = 0.9836`), persisted with operating threshold `0.25` (`Recall = 0.8529`, catching `58` of `68` test failures).
- **False Positives vs. False Negatives in Manufacturing**: Missing an actual failure (**FN**) risks unplanned downtime, secondary damage, and safety incidents, whereas a false alarm (**FP**) incurs planned inspection labor. Lowering XGBoost's threshold from `0.50` to `0.25` catches `2` additional test failures at the cost of `20` extra inspection flags.

### Top Permutation Feature Importances (XGBoost on Held-Out Test Set, PR-AUC Drop)

1. `Rotational speed [rpm]`: `0.3307 ± 0.0377`
2. `temp_diff_k` *(engineered)*: `0.2681 ± 0.0270`
3. `tool_wear_torque_product` *(engineered)*: `0.1465 ± 0.0092`
4. `power_w` *(engineered)*: `0.1356 ± 0.0101`
5. `Tool wear [min]`: `0.0500 ± 0.0051`
6. `torque_speed_ratio` *(engineered)*: `0.0250 ± 0.0064`

*Note: Permutation importance measures model reliance, not physical root-cause causality.*

---

## 8. Anomaly Detection Methodology

Implemented in [`src/anomaly/detector.py`](src/anomaly/detector.py) using `IsolationForest(n_estimators=250, contamination=0.05, random_state=42)` chained with the shared preprocessing pipeline:

- **Held-Out Test Set (`2,000` rows)**: Flagged `99` anomalies (`4.95%`). Only `26` coincided with confirmed failures (`precision = 0.2626`), while `73` anomalies had **no failure**, and `42` failures did not trigger an anomaly flag.
- **Full Dataset (`10,000` rows)**: Flagged `499` anomalies (`4.99%`) — `130` with confirmed failure and `369` without failure.
- **Interpretation**: An anomaly flag indicates unusual multi-sensor operating behaviour relative to historical baselines; it does **not** automatically indicate impending failure.

---

## 9. RAG Pipeline

Implemented in `src/rag/` ([ingestion.py](src/rag/ingestion.py), [vector_store.py](src/rag/vector_store.py), [retriever.py](src/rag/retriever.py), [evaluator.py](src/rag/evaluator.py)):

- **Illustrative Documentation**: `docs/` contains two clearly labelled **illustrative/synthetic** reference documents (`illustrative_milling_maintenance_manual.txt` and `illustrative_sensor_triage_checklist.txt`), not manufacturer-approved manuals. Users can also add `.pdf` or `.txt` manuals to `docs/` and rebuild the index.
- **Chunking & Indexing**: Preserves section headers and 1-based PDF page numbers, embeds chunks via `sentence-transformers/all-MiniLM-L6-v2` (384-d L2-normalized vectors), and searches via `faiss.IndexFlatIP` with `min_score_threshold = 0.35`.
- **Measured RAG Retrieval Evaluation (`top_k=3`, `17` indexed chunks)**:
  - **In-Scope Hit@3**: `6 / 6` (`1.0000`)
  - **Mean Reciprocal Rank (MRR)**: `1.0000` (top similarity scores `0.5694`–`0.8270`)
  - **Out-of-Scope Rejection Rate**: `2 / 2` (`1.0000`; unrelated queries scored `0.2709` and `0.1971` < `0.35` and were cleanly flagged as insufficient evidence)

---

## 10. LLM Integration

Implemented in `src/llm/` ([client.py](src/llm/client.py), [prompts.py](src/llm/prompts.py), [copilot.py](src/llm/copilot.py)) and `src/reporting/report_generator.py`:

- **Providers**: Supports **Google Gemini API** (`GEMINI_API_KEY`, `gemini-2.5-flash` via `google-genai`) by default, and **Groq API** (`GROQ_API_KEY`, `llama-3.3-70b-versatile`) when `LLM_PROVIDER=groq` or `auto` with `GROQ_API_KEY`.
- **Strict Grounding**: System prompts enforce separation of model estimates vs. confirmed failures, verbatim `[source | section]` citations, illustrative-manual disclosures, and explicit refusal when retrieved evidence is insufficient.
- **Failure Handling**: Missing API keys raise `LLMConfigurationError` in code and show a clear error banner in Streamlit—no mock responses are ever substituted.

---

## 11. Application Screenshots & Capture Instructions

To capture portfolio screenshots of the running dashboard:

1. Start the application: `streamlit run app.py`
2. Open `http://localhost:8501` in a browser and capture:
   - **Overview Dashboard**: Fleet KPIs (`10,000` machines, `403` high-risk estimates, `499` anomalies), risk distribution, and priority queue.
   - **Machine Risk Analysis**: Select a high-risk machine (e.g., `L48676`, `UDI 1497`) to show the probability gauge, sensor metrics, local sensitivity bar chart, and Isolation Forest anomaly card.
   - **AI Maintenance Copilot**: With `GEMINI_API_KEY` or `GROQ_API_KEY` configured in `.env`, click one of the quick questions and expand the retrieved documentation citations.
   - **Maintenance Report**: Generate a structured report and preview the Markdown output alongside the `.md` / `.json` download buttons.
   - **Model Evaluation**: Show the model comparison bar chart, confusion matrix heatmap, permutation importance chart, and anomaly breakdown.

---

## 12. Installation Instructions

```bash
git clone <your-repo-url>
cd maintenai

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 13. Environment Variable Configuration

Copy `.env.example` to `.env` and add your API key (never commit `.env`):

```env
# Supported providers: auto | gemini | groq
LLM_PROVIDER=auto

# Option 1: Google Gemini API
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash

# Option 2: Groq API
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

LOG_LEVEL=INFO
```

---

## 14. How to Run the Application

1. **Train, evaluate, and persist ML + Isolation Forest models** (downloads AI4I 2020 if absent):
   ```bash
   python -m src.models.train_pipeline
   ```
2. **Build the FAISS knowledge base and run RAG retrieval evaluation**:
   ```bash
   python -m src.rag.evaluator
   ```
3. **Launch the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

---

## 15. Testing Instructions

Run the full automated `pytest` suite covering data validation, leakage prevention, preprocessing, model training/inference consistency, Isolation Forest anomaly detection, TXT/PDF chunking, FAISS retrieval, RAG benchmark evaluation, secret redaction, grounded prompting, and structured report generation:

```bash
pytest -v
```

---

## 16. Limitations and Future Improvements

- **Synthetic Data**: AI4I 2020 is a synthetic dataset (`10,000` independent-style rows without true multi-machine longitudinal time-series), so models trained on it must not be deployed to physical factory equipment without domain re-training and calibration.
- **Illustrative Documentation**: Included maintenance manuals are synthetic references, not OEM-certified procedures.
- **Non-Causal Explainability**: Permutation importance and local sensitivity quantify model reliance, not physical causality.
- **No Live LLM Grounding Eval Executed Without Key**: Retrieval precision and prompt grounding constraints are tested automatically, while live LLM response quality should be evaluated once a live `GEMINI_API_KEY` or `GROQ_API_KEY` is supplied in `.env`.
- **Future Improvements**: True time-series rolling telemetry windows, probability calibration (Platt/isotonic scaling), SHAP explanations, automated data/concept drift checks, and CMMS work-order feedback integration.
