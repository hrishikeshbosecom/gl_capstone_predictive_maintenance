# gl_capstone_predictive_maintenance

[![ML Pipeline](https://github.com/hrishikeshbosecom/gl_capstone_predictive_maintenance/actions/workflows/pipeline.yml/badge.svg)](https://github.com/hrishikeshbosecom/gl_capstone_predictive_maintenance/actions/workflows/pipeline.yml)

Great Learning capstone 3: **engine predictive maintenance**. The model classifies whether an engine
**needs maintenance (1)** or is **operating normally (0)** from six sensor readings (RPM, lub oil
pressure and temperature, fuel pressure, coolant pressure and temperature). GitHub Actions trains and
tracks it automatically, and it is served through a Streamlit app.

**Live app:** _Streamlit Community Cloud link goes here_

## Pipeline

```mermaid
flowchart LR
    A[data/engine_data.csv] --> R[1. register_data.py<br/>schema validation + data card]
    R --> P[2. prepare_data.py<br/>clean + stratified split]
    P -- train-test-split artifact --> T[3. train.py<br/>6 models tuned, MLflow tracking]
    T -- model-bundle artifact --> Q[4. pytest<br/>schema, model, app smoke test]
    Q --> D[5. commit model to main]
    D --> S[Streamlit Community Cloud<br/>auto-redeploys app]
```

Every push to `main` (except model, report, notebook and docs changes) runs the full pipeline. The
final job commits the retrained model, metrics and reports back to `main` with `[skip ci]`.

## Repository layout

| Path | Purpose |
|---|---|
| `data/engine_data.csv` | Registered raw dataset (19,535 rows) |
| `data/data_card.json` | Registration record: schema, row count, SHA-256 hash |
| `src/config.py` | Paths, schema, seed, threshold policy, cost assumptions |
| `src/register_data.py` | Validates expected columns and dtypes, prints a summary |
| `src/prepare_data.py` | Cleans the data and writes the train/test split to `data/processed/` |
| `src/train.py` | Tunes Decision Tree, Bagging, Random Forest, AdaBoost, Gradient Boosting and XGBoost; logs every trial to MLflow; saves the best model |
| `src/evaluate.py` | Metrics, decision-threshold tuning, report figures |
| `models/` | `best_model.joblib`, `model_metadata.json`, `metrics.json` (committed by CI) |
| `reports/` | Model comparison, full tuning log, threshold sweep, figures |
| `app/app.py` | Streamlit app |
| `notebooks/PdM_Notebook.ipynb` | Executed notebook (EDA plus a walkthrough of every pipeline step) |
| `tests/` | Pytest suite that CI runs before committing a model |
| `.github/workflows/pipeline.yml` | The automated workflow |

## Current results (held-out test set)

| | Always predict "faulty" | Best model (XGBoost) @ tuned threshold |
|---|---|---|
| ROC-AUC | 0.50 | 0.70 |
| Recall (faulty engines caught) | 1.00 | 0.91 |
| Precision (alerts that are real) | 0.63 | 0.67 |
| Healthy engines correctly cleared | 0% | 24% |

The six snapshot sensors carry limited signal: all tuned ensembles plateau at about 0.70 ROC-AUC.
The model is best used to rank engines by risk for inspection. See `models/metrics.json` for full
metrics and the cost analysis.

## Run locally

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate   # or python3.12 -m venv .venv
pip install -r requirements-pipeline.txt
python src/register_data.py
python src/prepare_data.py
python src/train.py              # ~3-6 min; MLflow store in mlruns/
pytest -v tests/
streamlit run app/app.py
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse experiments
```

Export the notebook for submission:

```bash
pip install jupyter   # notebook tooling is not needed by CI
jupyter nbconvert --to html notebooks/PdM_Notebook.ipynb
```

## Deploying the app

On [share.streamlit.io](https://share.streamlit.io), choose **Create app → From GitHub**, then:
- repository `hrishikeshbosecom/gl_capstone_predictive_maintenance`
- branch `main`
- main file `app/app.py`
- **Advanced settings → Python 3.12**

`requirements.txt` at the repo root pins the same library versions that train the model.
