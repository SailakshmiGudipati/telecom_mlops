"""FastAPI application serving the Telecom Churn prediction model and MLOps dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
EDA_REPORT_PATH = PROJECT_ROOT / "artifacts" / "eda_report.json"
PIPELINE_RUN_PATH = PROJECT_ROOT / "artifacts" / "pipeline_run.json"
PLOTS_DIR = PROJECT_ROOT / "artifacts" / "plots"


class CustomerFeatures(BaseModel):
    """Input schema for single-customer churn prediction."""

    tenure_months: int = Field(..., ge=0, le=120, examples=[6])
    monthly_charges: float = Field(..., ge=0.0, le=500.0, examples=[89.5])
    support_calls: int = Field(..., ge=0, le=50, examples=[3])
    contract: Literal["monthly", "one_year", "two_year"] = Field(..., examples=["monthly"])
    internet: Literal["none", "dsl", "fiber"] = Field(..., examples=["fiber"])
    payment: Literal["check", "bank_transfer", "card"] = Field(..., examples=["check"])


class PredictionResponse(BaseModel):
    """Output schema for churn prediction."""

    churn_prediction: Literal["yes", "no"]
    churn_probability: float
    retention_probability: float
    risk_level: Literal["low", "medium", "high"]
    model_used: str


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _get_model():
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Trained model artifact not found. Run the training pipeline first.",
        )
    return joblib.load(MODEL_PATH)


app = FastAPI(
    title="Telecom Customer Churn Prediction API",
    description=(
        "End-to-end MLOps service with EDA, MLflow tracking, "
        "pipeline orchestration, and FastAPI deployment."
    ),
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health and active model metadata."""
    metadata = _load_json(METADATA_PATH)
    return {
        "status": "healthy",
        "model_loaded": MODEL_PATH.exists(),
        "best_model_type": metadata.get("best_model_type", "unknown"),
        "best_metrics": metadata.get("best_metrics", {}),
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return EDA summary, MLflow comparison, and pipeline execution details."""
    return {
        "eda": _load_json(EDA_REPORT_PATH),
        "mlflow": _load_json(METADATA_PATH),
        "pipeline": _load_json(PIPELINE_RUN_PATH),
    }


@app.get("/plots/{plot_name}")
def get_plot(plot_name: str) -> FileResponse:
    """Serve generated EDA and confusion matrix plot images."""
    safe_name = Path(plot_name).name
    target = PLOTS_DIR / safe_name
    if not target.exists() or target.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Plot not found")
    return FileResponse(target, media_type="image/png")


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerFeatures) -> PredictionResponse:
    """Predict whether a telecom customer is likely to churn."""
    model = _get_model()
    metadata = _load_json(METADATA_PATH)

    input_df = pd.DataFrame([customer.model_dump()])
    pred_class = int(model.predict(input_df)[0])
    churn_prob = float(model.predict_proba(input_df)[0][1])
    retention_prob = float(1.0 - churn_prob)

    if churn_prob >= 0.65:
        risk = "high"
    elif churn_prob >= 0.35:
        risk = "medium"
    else:
        risk = "low"

    return PredictionResponse(
        churn_prediction="yes" if pred_class == 1 else "no",
        churn_probability=round(churn_prob, 4),
        retention_probability=round(retention_prob, 4),
        risk_level=risk,
        model_used=metadata.get("best_model_type", type(model).__name__),
    )


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    """Render an interactive MLOps dashboard and live churn predictor UI."""
    eda = _load_json(EDA_REPORT_PATH)
    mlflow_data = _load_json(METADATA_PATH)
    pipeline = _load_json(PIPELINE_RUN_PATH)

    shape = eda.get("shape", {"rows": "-", "columns": "-"})
    churn_pct = eda.get("churn_percentages", {})
    models_compared = mlflow_data.get("models_compared", [])
    best_model_type = mlflow_data.get("best_model_type", "Not trained yet")
    components = pipeline.get("components", [])

    model_rows_html = ""
    for m in models_compared:
        is_best = m.get("model_key") == mlflow_data.get("best_model_key")
        badge = (
            '<span class="badge best">SELECTED</span>'
            if is_best
            else '<span class="badge">CANDIDATE</span>'
        )
        model_rows_html += f"""
        <tr>
            <td><strong>{m.get('model_type')}</strong> {badge}</td>
            <td>{m.get('accuracy', 0):.4f}</td>
            <td>{m.get('precision', 0):.4f}</td>
            <td>{m.get('recall', 0):.4f}</td>
            <td>{m.get('f1_score', 0):.4f}</td>
            <td>{m.get('roc_auc', 0):.4f}</td>
            <td><code>{m.get('confusion_matrix')}</code></td>
        </tr>
        """

    comp_rows_html = ""
    for c in components:
        comp_rows_html += f"""
        <div class="step-card">
            <div class="step-status">{c.get('status', 'DONE')}</div>
            <div class="step-name">{c.get('name', '').replace('_', ' ').title()}</div>
            <div class="step-time">{c.get('duration_seconds', 0):.3f}s</div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Telecom Churn MLOps Dashboard</title>
<style>
  :root {{
    --bg: #0f172a;
    --card: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --good: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: Inter, Segoe UI, system-ui, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 60px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; margin-bottom: 24px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
  }}
  h1 {{ margin: 0; font-size: 1.7rem; }}
  .subtitle {{ color: var(--muted); margin-top: 4px; font-size: 0.95rem; }}
  .nav-links a {{
    color: var(--bg); background: var(--accent); text-decoration: none;
    padding: 8px 14px; border-radius: 8px; font-weight: 600; font-size: 0.9rem; margin-left: 8px;
  }}
  .nav-links a.secondary {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px; margin-bottom: 24px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }}
  .kpi-label {{
    color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em;
  }}
  .kpi-value {{ font-size: 1.45rem; font-weight: 700; margin-top: 6px; color: var(--accent); }}
  .grid-2 {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 20px; margin-bottom: 24px;
  }}
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 20px; margin-bottom: 24px;
  }}
  .card h2 {{ margin-top: 0; font-size: 1.15rem; margin-bottom: 14px; }}
  label {{ display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 4px; }}
  input, select {{
    width: 100%; padding: 9px 11px; border-radius: 8px; border: 1px solid var(--border);
    background: #0f172a; color: var(--text); margin-bottom: 12px; font-size: 0.95rem;
  }}
  .form-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  button {{
    width: 100%; padding: 11px; border: none; border-radius: 8px;
    background: var(--accent); color: #0f172a; font-weight: 700; font-size: 1rem; cursor: pointer;
  }}
  button:hover {{ opacity: 0.92; }}
  .result-box {{
    margin-top: 14px; padding: 14px; border-radius: 10px; background: #0f172a;
    border: 1px solid var(--border); display: none;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.72rem;
    background: #334155; color: #e2e8f0; margin-left: 6px;
  }}
  .badge.best {{ background: #14532d; color: #86efac; }}
  .plots-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px;
  }}
  .plots-grid img {{
    width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #fff;
  }}
  .steps-row {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px;
  }}
  .step-card {{
    background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }}
  .step-status {{ color: var(--good); font-size: 0.75rem; font-weight: 700; }}
  .step-name {{ font-weight: 600; margin-top: 4px; }}
  .step-time {{ color: var(--muted); font-size: 0.85rem; margin-top: 2px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Telecom Customer Churn MLOps Platform</h1>
      <div class="subtitle">
        EDA &bull; MLflow Tracking &bull; Pipeline Orchestration &bull; FastAPI Serving
      </div>
    </div>
    <div class="nav-links">
      <a href="/docs">Swagger API Docs</a>
      <a class="secondary" href="/health">Health JSON</a>
      <a class="secondary" href="/metrics">Metrics JSON</a>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Dataset Shape</div>
      <div class="kpi-value">{shape.get('rows')} &times; {shape.get('columns')}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Missing / Duplicates</div>
      <div class="kpi-value">{eda.get('total_missing', 0)} / {eda.get('duplicate_records', 0)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Churn Rate (Yes)</div>
      <div class="kpi-value">{churn_pct.get('yes', 0)}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Selected Model</div>
      <div class="kpi-value" style="font-size:1.1rem;">{best_model_type}</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Live Churn Prediction (FastAPI <code>POST /predict</code>)</h2>
      <form id="predictForm">
        <div class="form-grid">
          <div>
            <label for="tenure_months">Tenure (Months)</label>
            <input type="number" id="tenure_months" value="6" min="0" max="120" required />
          </div>
          <div>
            <label for="monthly_charges">Monthly Charges ($)</label>
            <input type="number" id="monthly_charges" value="89.5" step="0.01" min="0" required />
          </div>
          <div>
            <label for="support_calls">Support Calls</label>
            <input type="number" id="support_calls" value="3" min="0" max="50" required />
          </div>
          <div>
            <label for="contract">Contract Type</label>
            <select id="contract">
              <option value="monthly" selected>monthly</option>
              <option value="one_year">one_year</option>
              <option value="two_year">two_year</option>
            </select>
          </div>
          <div>
            <label for="internet">Internet Service</label>
            <select id="internet">
              <option value="fiber" selected>fiber</option>
              <option value="dsl">dsl</option>
              <option value="none">none</option>
            </select>
          </div>
          <div>
            <label for="payment">Payment Method</label>
            <select id="payment">
              <option value="check" selected>check</option>
              <option value="bank_transfer">bank_transfer</option>
              <option value="card">card</option>
            </select>
          </div>
        </div>
        <button type="submit">Predict Customer Churn</button>
      </form>
      <div id="resultBox" class="result-box"></div>
    </div>

    <div class="card">
      <h2>Orchestration Pipeline Execution</h2>
      <p style="color:var(--muted); margin-top:0;">
        Orchestrator: <strong>{pipeline.get('orchestrator', 'Pipeline Runner')}</strong>
        &bull; Total Time: <strong>{pipeline.get('total_duration_seconds', 0):.3f}s</strong>
      </p>
      <div class="steps-row">
        {comp_rows_html}
      </div>
    </div>
  </div>

  <div class="card">
    <h2>MLflow Experiment Comparison (<code>telecom-churn-prediction</code>)</h2>
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>Accuracy</th>
          <th>Precision</th>
          <th>Recall</th>
          <th>F1-Score</th>
          <th>ROC-AUC</th>
          <th>Confusion Matrix [[TN, FP], [FN, TP]]</th>
        </tr>
      </thead>
      <tbody>
        {model_rows_html}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>EDA &amp; Evaluation Visualizations</h2>
    <div class="plots-grid">
      <div><img src="/plots/churn_distribution.png" alt="Churn Distribution" /></div>
      <div>
        <img src="/plots/customer_details_vs_churn.png" alt="Customer Details vs Churn" />
      </div>
      <div>
        <img
          src="/plots/confusion_matrix_logistic_regression.png"
          alt="Logistic Regression Confusion Matrix"
        />
      </div>
      <div>
        <img
          src="/plots/confusion_matrix_random_forest.png"
          alt="Random Forest Confusion Matrix"
        />
      </div>
    </div>
  </div>
</div>

<script>
document.getElementById('predictForm').addEventListener('submit', async (e) => {{
  e.preventDefault();
  const payload = {{
    tenure_months: Number(document.getElementById('tenure_months').value),
    monthly_charges: Number(document.getElementById('monthly_charges').value),
    support_calls: Number(document.getElementById('support_calls').value),
    contract: document.getElementById('contract').value,
    internet: document.getElementById('internet').value,
    payment: document.getElementById('payment').value
  }};
  const res = await fetch('/predict', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(payload)
  }});
  const data = await res.json();
  const box = document.getElementById('resultBox');
  box.style.display = 'block';
  const color = data.churn_prediction === 'yes' ? '#ef4444' : '#22c55e';
  box.innerHTML = `
    <div style="font-size:1.1rem; font-weight:700; color:${{color}};">
      Predicted Churn: ${{data.churn_prediction.toUpperCase()}} (${{data.risk_level}} risk)
    </div>
    <div style="margin-top:6px; color:#cbd5e1;">
      Churn Probability: <strong>${{(data.churn_probability * 100).toFixed(2)}}%</strong> |
      Retention Probability: <strong>${{(data.retention_probability * 100).toFixed(2)}}%</strong> |
      Model: <code>${{data.model_used}}</code>
    </div>
  `;
}});
</script>
</body>
</html>
"""
