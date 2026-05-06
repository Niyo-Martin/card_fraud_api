"""
train.py
=========
Trains 3 fraud-detection models and saves the best one.

Models compared:
  1. Logistic Regression     
  2. Random Forest             
  3. XGBoost                   

Class imbalance is handled via class_weight='balanced' (or scale_pos_weight
for XGBoost) — no synthetic data, no SMOTE.

Selection metric: ROC-AUC (industry standard for imbalanced classification).

Run:
    python train.py
"""

import os
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from xgboost import XGBClassifier

from preprocessing import prepare_training_data, MODEL_FEATURES


# CONFIG
DATA_DIR = "data"
TRAIN_FILE = os.path.join(DATA_DIR, "fraudTrain.csv")
TEST_FILE = os.path.join(DATA_DIR, "fraudTest.csv")

MODELS_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
REPORT_PATH = os.path.join(MODELS_DIR, "training_report.json")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_names.json")

RANDOM_STATE = 42


# MODEL DEFINITIONS
def get_models(scale_pos_weight):
  
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,  # XGBoost's class-weight equivalent
            eval_metric="auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# ----------------------------------------------------------------------
# EVALUATION
# ----------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, name):
    """Evaluate a model on test set → return metrics dict."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred)),
    }

    cm = confusion_matrix(y_test, y_pred)
    metrics["confusion_matrix"] = {
        "true_negatives": int(cm[0, 0]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_positives": int(cm[1, 1]),
    }

    print(f"\n--- {name} Results ---")
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"  F1-Score  : {metrics['f1']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  Confusion : TN={cm[0,0]:,}  FP={cm[0,1]:,}  "
          f"FN={cm[1,0]:,}  TP={cm[1,1]:,}")

    return metrics


# ----------------------------------------------------------------------
# MAIN PIPELINE
# ----------------------------------------------------------------------
def main():
    print("=" * 60)
    print("FRAUD DETECTION - MODEL TRAINING PIPELINE")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    os.makedirs(MODELS_DIR, exist_ok=True)

    # --- Load training data ---
    if not os.path.exists(TRAIN_FILE):
        raise FileNotFoundError(f"{TRAIN_FILE} not found")
    if not os.path.exists(TEST_FILE):
        raise FileNotFoundError(f"{TEST_FILE} not found")

    X_train, y_train, _ = prepare_training_data(TRAIN_FILE)
    X_test, y_test, _ = prepare_training_data(TEST_FILE)

    # --- Scale features (Logistic Regression needs it; trees don't but it's harmless) ---
    print("\n[INFO] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[OK] Scaler saved → {SCALER_PATH}")

    # --- Compute class imbalance ratio for XGBoost ---
    n_negative = (y_train == 0).sum()
    n_positive = (y_train == 1).sum()
    scale_pos_weight = n_negative / n_positive
    print(f"\n[INFO] Class imbalance: {n_negative:,} normal vs {n_positive:,} fraud "
          f"(ratio = {scale_pos_weight:.1f}:1)")

    # --- Train all models ---
    models = get_models(scale_pos_weight)
    results = {}

    for name, model in models.items():
        print(f"\n{'=' * 60}")
        print(f"Training {name}...")
        print('=' * 60)
        start = time.time()

        # Tree-based models don't need scaled features, but using scaled
        # everywhere keeps the pipeline simple and consistent.
        model.fit(X_train_scaled, y_train)

        train_time = time.time() - start
        print(f"[OK] Trained in {train_time:.1f}s")

        metrics = evaluate_model(model, X_test_scaled, y_test, name)
        metrics["train_time_seconds"] = round(train_time, 1)
        results[name] = {"model": model, "metrics": metrics}

    # --- Pick best model by ROC-AUC ---
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (ranked by ROC-AUC)")
    print("=" * 60)

    ranked = sorted(
        results.items(),
        key=lambda x: x[1]["metrics"]["roc_auc"],
        reverse=True,
    )

    print(f"\n{'Model':<25} {'ROC-AUC':<10} {'F1':<10} {'Precision':<12} {'Recall':<10}")
    print("-" * 70)
    for name, data in ranked:
        m = data["metrics"]
        print(f"{name:<25} {m['roc_auc']:<10.4f} {m['f1']:<10.4f} "
              f"{m['precision']:<12.4f} {m['recall']:<10.4f}")

    best_name, best_data = ranked[0]
    best_model = best_data["model"]

    print(f"\n[WINNER] {best_name} (ROC-AUC = {best_data['metrics']['roc_auc']:.4f})")

    # --- Save best model + report ---
    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"[OK] Best model saved → {BEST_MODEL_PATH}")

    # Save feature names for predict.py
    with open(FEATURES_PATH, "w") as f:
        json.dump(MODEL_FEATURES, f, indent=2)
    print(f"[OK] Feature names saved → {FEATURES_PATH}")

    # Save full report
    report = {
        "timestamp": datetime.now().isoformat(),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fraud_rate_train": float(y_train.mean()),
        "fraud_rate_test": float(y_test.mean()),
        "best_model": best_name,
        "results": {
            name: data["metrics"] for name, data in results.items()
        },
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Training report saved → {REPORT_PATH}")

    print("\n" + "=" * 60)
    print(f"TRAINING COMPLETE - {best_name} is ready for predict.py")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()