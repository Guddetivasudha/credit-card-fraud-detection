# Real-Time Credit Card Fraud Detection & Risk Scoring

![tests](https://github.com/Guddetivasudha/credit-card-fraud-detection/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

This project is an end-to-end card fraud system. It builds customer velocity, spending-deviation and terminal-risk features with **SQL window functions**, trains and compares **Logistic Regression, XGBoost and LightGBM**, picks a cost-based alert threshold, and serves the model through a **FastAPI** scoring service with SHAP reason codes. The service scores a transaction in **19 ms at p95**. The data is a realistic **simulation** (see [Data](#data)), so the numbers show the method works rather than any bank's real fraud rate.

## Results

The test set is an unseen month: days 121-149, 284,593 transactions, 1.06% fraud. The threshold was chosen on the validation period only.

| Model | Features | PR-AUC | ROC-AUC | Recall at 1% FPR | Card precision@100 |
|---|---|---|---|---|---|
| Logistic Regression | raw fields (4) | 0.204 | 0.556 | 21.1% | 17.0% |
| XGBoost | raw fields (4) | 0.161 | 0.701 | 27.3% | 17.0% |
| Logistic Regression | engineered (23) | 0.737 | 0.920 | 79.0% | 54.8% |
| XGBoost | engineered (23) | 0.807 | 0.922 | 81.5% | 56.7% |
| **LightGBM (selected)** | engineered (23) | **0.807** | **0.920** | **81.2%** | **56.9%** |

At the operating point, the selected LightGBM model:

- catches **79.7% of fraudulent transactions and 91.3% of fraud dollars**
- has a **false positive rate of 0.44%**, with 66% of alerts being real fraud (about 126 alerts a day)
- raises PR-AUC about 4x over the raw-field baseline (0.204 to 0.807) thanks to the engineered features. At the same 79.7% recall, precision goes from 1.1% to 66.2%.

Recall by fraud pattern: **card testing 92.6%**, **account takeover 90.2%**, **compromised terminal 69.4%**. Compromised terminals are the hardest pattern because fraud labels arrive 7 days late (see "Label delay" below).

| Precision-recall on the test month | Top fraud signals (mean \|SHAP\|) |
|---|---|
| ![PR curves](reports/figures/pr_curves.png) | ![SHAP](reports/figures/shap_importance.png) |

**Serving** (`reports/latency.json`): I replayed 2,000 unseen transactions through the API.

- Server-side latency is **12.8 ms at p50 and 19.4 ms at p95**. End-to-end latency is 27.3 ms at p95, measured in-process on a laptop CPU.
- API probabilities match the offline pipeline to within **5e-7**, so training and serving compute the same features.

## Data

Public card datasets either hide customer and terminal IDs (the Kaggle/ULB dataset is PCA-anonymised) or can't be redistributed. Without those IDs you can't build velocity features. `src/fraud/simulate.py` therefore generates **1.47M transactions** for 5,000 customers and 10,000 terminals over 150 days. It follows the transaction simulator from the [Fraud Detection Handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/) (Le Borgne et al., ULB and Worldline) and injects three fraud patterns:

| Pattern | What happens | Signal that catches it |
|---|---|---|
| Compromised terminal | every payment at a skimmed terminal is fraud for 28 days | terminal fraud rate (delayed labels) |
| Account takeover | a third of a customer's payments become 5x larger for 14 days | amount vs the customer's 7/30-day average |
| Card testing | 5-15 tiny payments within an hour, then a large cash-out | small-payment count and velocity in the last hour |

The results above come from this simulation. They show the method works, but they are not a claim about any real bank's fraud rate.

## How it works

```
simulate.py ──► SQLite ──► features.sql (window functions) ──► train.py ──► model + threshold
                                                                   │
online.py (same features, per request) ◄──── feature store ◄───────┘
        │
     api.py  POST /score  → probability, approve/review, top-3 SHAP reasons
             POST /label  → confirmed fraud feeds the terminal risk features
```

**Features (23)**, computed in [`features.sql`](src/fraud/features.sql):

- Velocity: customer transaction counts over the last 1 hour, 1 day, 7 days and 30 days; small-payment count and amount sum in the last hour; seconds since the previous transaction.
- Spending deviation: average amount over 1, 7 and 30 days; amount-to-average ratios; z-score against the customer's 30-day history.
- Terminal risk: transaction count and fraud rate over 1, 7 and 30 days.
- Context: amount, hour, weekend and night flags.

**Label delay.** Chargebacks arrive days after the payment. Terminal fraud rates therefore only use transactions at least 7 days old, and there is a 7-day gap between validation and test. A unit test flips recent labels and checks that the features don't change.

**Training/serving parity.** `online.py` recomputes every feature for a single request from a rolling per-customer and per-terminal history. `tests/test_features.py` checks that it matches the SQL output for every transaction.

**Threshold.** The threshold minimises expected cost, where cost = missed fraud amount + $5 for each alert an analyst reviews. It is chosen on the validation period and then frozen for the test.

**Split.** The first 30 days only warm up the feature windows. Training covers days 30-99, validation days 100-113, a 7-day gap follows, and the test covers days 121-149.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows PowerShell: $env:PYTHONPATH="src"

python -m fraud.train                 # simulate, build SQL features, train, evaluate (several minutes)
python -m fraud.benchmark_api         # latency + parity check
uvicorn fraud.api:app --app-dir src   # serve on http://127.0.0.1:8000/docs
pytest -q
```

The example below is a real card-testing cash-out from the test month. The card made six tiny payments in the previous hour, then this one at 9.6x its usual amount:

```bash
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" \
  -d '{"transaction_id": 1424113, "customer_id": 1526, "terminal_id": 7110, "amount": 406.43,
       "timestamp": "2025-05-26T08:07:07Z"}'
```

```json
{
  "transaction_id": 1424113,
  "fraud_probability": 0.991025,
  "decision": "review",
  "threshold": 0.0504,
  "reasons": [
    {"feature": "cust_small_tx_count_1h", "value": 6.0,    "contribution": 5.73},
    {"feature": "amount_to_avg_30d",      "value": 9.59,   "contribution": 3.37},
    {"feature": "cust_amount_sum_1h",     "value": 422.73, "contribution": 0.69}
  ],
  "model": "LightGBM (engineered)",
  "latency_ms": 27.7
}
```

Docker: `docker build -t card-fraud-api .` then `docker run -p 8000:8000 card-fraud-api`. Run `train.py` first so that `models/` exists.

## Project layout

```
src/fraud/
  simulate.py        transaction simulator with three fraud patterns
  features.sql       SQL window-function features
  features.py        SQLite loading + derived features
  online.py          online feature store used by the API
  modeling.py        models, SHAP reason codes, model bundle
  evaluate.py        PR-AUC, recall at FPR, card precision@k, cost-based threshold
  train.py           end-to-end pipeline
  api.py             FastAPI service
  benchmark_api.py   latency and parity benchmark
tests/               feature parity, label leakage, API contract
reports/             metrics.json, latency.json, figures
```

## Next steps

- Graph features linking cards that share terminals, to catch compromised terminals before their labels arrive.
- Drift monitoring (PSI on inputs and scores) with a retraining trigger.
- Replace the in-memory feature store with Redis so the API can run more than one replica.
