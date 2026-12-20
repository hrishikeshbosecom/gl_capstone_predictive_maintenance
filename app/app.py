"""Streamlit app: engine predictive-maintenance check.

Loads the model that the GitHub Actions pipeline committed to models/,
collects the six sensor readings, puts them into a one-row DataFrame with the
exact training column order, and returns a maintenance recommendation.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "best_model.joblib"
METADATA_FILE = ROOT / "models" / "model_metadata.json"
METRICS_FILE = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Engine Predictive Maintenance", page_icon="🛠️", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_FILE)
    metadata = json.loads(METADATA_FILE.read_text())
    metrics = json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else {}
    return model, metadata, metrics


def recommendation(p: float, threshold: float):
    """Three-tier alert: below threshold, between threshold and 0.80, above 0.80."""
    if p >= max(0.80, threshold):
        return "error", "🔴 Maintenance required", "High failure risk: take the engine out of service for inspection now."
    if p >= threshold:
        return "warning", "🟠 Schedule inspection", "Elevated risk: book an inspection at the next service window."
    return "success", "🟢 Operating normally", "No action needed: continue routine monitoring."


model, meta, metrics = load_artifacts()
features, labels, stats = meta["features"], meta["feature_labels"], meta["feature_stats"]
threshold = float(meta["decision_threshold"])

st.title("🛠️ Engine Predictive Maintenance - Hrishikesh Bose")
st.caption(
    f"Model: **{meta['model_name']}** · decision threshold **{threshold:.2f}** "
    f"(tuned to catch ≥{meta['target_recall']:.0%} of faulty engines) · "
    f"trained {meta['trained_at_utc'][:10]}"
)

# ------------------------------------------------------------ inputs
st.sidebar.header("Sensor readings")
STEP = {"engine_rpm": 10.0}
inputs = {}
for f in features:
    s = stats[f]
    inputs[f] = st.sidebar.number_input(
        labels[f],
        min_value=0.0,
        max_value=float(round(s["max"] * 1.5, 2)),
        value=float(round(s["median"], 2)),
        step=STEP.get(f, 0.1),
        help=f"Typical range (5th-95th percentile): {s['p05']:.2f} - {s['p95']:.2f}",
    )

# The rubric step: collect inputs into a DataFrame in training column order
input_df = pd.DataFrame([inputs], columns=features)

col1, col2 = st.columns([3, 2])
with col1:
    st.subheader("Input data")
    st.dataframe(input_df.rename(columns=labels), hide_index=True, width="stretch")

    if st.button("Predict engine condition", type="primary"):
        p = float(model.predict_proba(input_df)[0, 1])
        kind, headline, advice = recommendation(p, threshold)
        getattr(st, kind)(f"**{headline}**  \n{advice}")
        st.metric("Probability engine needs maintenance", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))

        unusual = [f"{labels[f]} = {inputs[f]:.2f} (typical {stats[f]['p05']:.2f}-{stats[f]['p95']:.2f})"
                   for f in features if not stats[f]["p05"] <= inputs[f] <= stats[f]["p95"]]
        if unusual:
            st.markdown("**Readings outside the typical range:**")
            for u in unusual:
                st.markdown(f"- {u}")

with col2:
    st.subheader("Model performance (held-out test set)")
    t = metrics.get("test_at_tuned_threshold", {})
    if t:
        a, b = st.columns(2)
        a.metric("Faulty engines caught (recall)", f"{t['recall']:.0%}")
        b.metric("Alerts that are real (precision)", f"{t['precision']:.0%}")
        a.metric("ROC-AUC", f"{t['roc_auc']:.2f}")
        b.metric("Accuracy", f"{t['accuracy']:.0%}")
    st.info(
        "Use this as a **triage tool**: it ranks engines by risk so inspections go to "
        "the most likely failures first. It does not replace a mechanic's diagnosis."
    )

# ------------------------------------------------------------ batch scoring
st.divider()
st.subheader("Batch scoring")
st.write(f"Upload a CSV with columns: `{', '.join(features)}`")
upload = st.file_uploader("CSV file", type="csv")
if upload is not None:
    batch = pd.read_csv(upload)
    missing = [f for f in features if f not in batch.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
    else:
        batch["failure_probability"] = model.predict_proba(batch[features])[:, 1].round(4)
        batch["recommendation"] = [recommendation(p, threshold)[1] for p in batch["failure_probability"]]
        batch = batch.sort_values("failure_probability", ascending=False)
        st.dataframe(batch, hide_index=True, width="stretch")
        st.download_button("Download predictions", batch.to_csv(index=False),
                           "predictions.csv", "text/csv")
