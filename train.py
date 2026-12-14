"""End-to-end pipeline: simulate -> SQL features -> train and compare models -> pick threshold -> evaluate.

    python -m fraud.train            (run from the src/ folder, or with PYTHONPATH=src)
"""
from __future__ import annotations

import json
import pickle
import time

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from .config import (ALL_FEATURES, BASE_FEATURES, DATA_DIR, DAY, FIGURE_DIR, MODEL_DIR, REPORT_DIR,
                     START_TS)
from .evaluate import choose_threshold, summarize
from .features import build_features
from .modeling import (contributions, fit, lightgbm_model, logistic_regression, predict_proba, save_bundle,
                       xgboost_model)
from .online import OnlineFeatureStore
from .simulate import simulate

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Day ranges [start, end). The first 30 days only warm up the 30-day windows; the 7-day gap between
# validation and test mirrors the label delay, so the test period is truly unseen.
SPLITS = {"train": (30, 100), "val": (100, 114), "test": (121, 150)}

EXPERIMENTS = {
    "Logistic Regression (raw fields)": (logistic_regression, BASE_FEATURES),
    "XGBoost (raw fields)": (xgboost_model, BASE_FEATURES),
    "Logistic Regression (engineered)": (logistic_regression, ALL_FEATURES),
    "LightGBM (engineered)": (lightgbm_model, ALL_FEATURES),
    "XGBoost (engineered)": (xgboost_model, ALL_FEATURES),
}
SCENARIOS = {1: "compromised_terminal", 2: "account_takeover", 3: "card_testing"}


def load_transactions() -> pd.DataFrame:
    path = DATA_DIR / "transactions.csv.gz"
    if path.exists():
        return pd.read_csv(path)
    print("Simulating transactions ...")
    tx = simulate()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tx.to_csv(path, index=False)
    return tx


def load_features(tx: pd.DataFrame) -> pd.DataFrame:
    path = DATA_DIR / "features.pkl"
    if path.exists():
        return pd.read_pickle(path)
    print("Building SQL features ...")
    t0 = time.perf_counter()
    df = build_features(tx, DATA_DIR / "transactions.db")
    print(f"  {len(df):,} rows x {len(ALL_FEATURES)} features in {time.perf_counter() - t0:.0f}s")
    df.to_pickle(path)
    return df


def precision_at_recall(y: np.ndarray, score: np.ndarray, recall: float) -> float:
    p, r, _ = precision_recall_curve(y, score)
    return float(p[r >= recall].max())


def plot_pr_curves(curves: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, (y, s) in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=f"{name} (PR-AUC {average_precision_score(y, s):.3f})", lw=1.6)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_title("Precision-recall on the unseen test month")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_shap_importance(model, X: pd.DataFrame, path) -> list[dict]:
    mean_abs = np.abs(contributions(model, X)[:, :-1]).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:15]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh([X.columns[i] for i in order][::-1], mean_abs[order][::-1], color="#2b6cb0")
    ax.set_xlabel("Mean |SHAP value| (impact on log-odds of fraud)")
    ax.set_title("Top fraud signals")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [{"feature": X.columns[i], "mean_abs_shap": float(mean_abs[i])} for i in order]


def main() -> None:
    for d in (DATA_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    tx = load_transactions()
    df = load_features(tx)
    df["day"] = (df["ts"] - START_TS) // DAY
    parts = {k: df[(df["day"] >= a) & (df["day"] < b)].reset_index(drop=True) for k, (a, b) in SPLITS.items()}
    tr, va, te = parts["train"], parts["val"], parts["test"]
    print({k: f"{len(v):,} rows, {v['is_fraud'].mean():.2%} fraud" for k, v in parts.items()})

    results, fitted, curves = {}, {}, {}
    for name, (factory, feats) in EXPERIMENTS.items():
        t0 = time.perf_counter()
        model = fit(factory(), tr[feats], tr["is_fraud"].to_numpy(), va[feats], va["is_fraud"].to_numpy())
        s_val = predict_proba(model, va[feats])
        threshold = choose_threshold(va["is_fraud"].to_numpy(), s_val, va["amount"].to_numpy())
        s_test = predict_proba(model, te[feats])
        results[name] = {
            "n_features": len(feats),
            "val_pr_auc": float(average_precision_score(va["is_fraud"], s_val)),
            "test": summarize(te["is_fraud"].to_numpy(), s_test, threshold, te["amount"].to_numpy(),
                              te["day"].to_numpy(), te["customer_id"].to_numpy()),
            "train_seconds": round(time.perf_counter() - t0, 1),
        }
        fitted[name] = (model, feats, threshold, s_test)
        curves[name] = (te["is_fraud"].to_numpy(), s_test)
        t = results[name]["test"]
        print(f"{name:34s} PR-AUC {t['pr_auc']:.3f}  ROC-AUC {t['roc_auc']:.3f}  "
              f"recall@1%FPR {t['recall_at_1pct_fpr']:.3f}  op {t['operating_point']}")

    tree_models = [n for n in EXPERIMENTS if "engineered" in n and "Logistic" not in n]
    best = max(tree_models, key=lambda n: results[n]["val_pr_auc"])
    model, feats, threshold, s_test = fitted[best]
    y_te = te["is_fraud"].to_numpy()
    op = results[best]["test"]["operating_point"]

    per_scenario = {}
    alert = s_test >= threshold
    for code, label in SCENARIOS.items():
        mask = te["fraud_scenario"].to_numpy() == code
        per_scenario[label] = {"test_cases": int(mask.sum()), "recall": float(alert[mask].mean())}

    baseline = "Logistic Regression (raw fields)"
    raw_models = [n for n in EXPERIMENTS if "raw fields" in n]
    best_raw = max(raw_models, key=lambda n: results[n]["test"]["pr_auc"])
    comparison = {
        "best_model": best,
        "best_raw_fields_model": best_raw,
        "pr_auc_lift_vs_best_raw_fields_model": results[best]["test"]["pr_auc"] / results[best_raw]["test"]["pr_auc"] - 1,
        "precision_at_best_recall": {
            name: precision_at_recall(y_te, fitted[name][3], op["recall"]) for name in EXPERIMENTS
        },
        "baseline_model": baseline,
    }
    comparison["precision_lift_vs_baseline_at_same_recall"] = (
        comparison["precision_at_best_recall"][best] - comparison["precision_at_best_recall"][baseline])

    importance = plot_shap_importance(model, te[feats].sample(20_000, random_state=0),
                                      FIGURE_DIR / "shap_importance.png")
    plot_pr_curves(curves, FIGURE_DIR / "pr_curves.png")

    save_bundle(MODEL_DIR / "fraud_model.joblib", model, feats, threshold, best, results[best]["test"])
    store = OnlineFeatureStore.from_transactions(tx)
    with open(MODEL_DIR / "feature_store.pkl", "wb") as f:
        pickle.dump(store, f)

    report = {
        "data": {k: {"rows": len(v), "fraud_rate": float(v["is_fraud"].mean()), "days": SPLITS[k]}
                 for k, v in parts.items()},
        "models": results,
        "best_model": best,
        "best_operating_point": op,
        "recall_by_fraud_scenario": per_scenario,
        "comparison": comparison,
        "top_features": importance,
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"best": best, "operating_point": op, "per_scenario": per_scenario,
                      "comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
