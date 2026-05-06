"""
predict.py
==========
Real-time fraud-detection scoring engine.

Loads the trained model + scaler + customer profiles, accepts a transaction
input, and returns:
  1. Decision        → APPROVED or DECLINED
  2. Fraud probability
  3. Plain-English explanations (powered by SHAP)

This file is import-safe — app.py will import `score_transaction()` from here.
Run directly to see a demo prediction:
    python predict.py
"""

import os
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import shap

from preprocessing import engineer_features, MODEL_FEATURES


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
MODELS_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_names.json")
PROFILES_FILE = "customer_profiles.json"

# Decision threshold — probability above which we DECLINE
# Using 0.5 as default; can be tuned for business needs
DECISION_THRESHOLD = 0.5

# Pretty labels for the UI
CATEGORY_LABELS = {
    "misc_net": "Online Misc",
    "grocery_pos": "Grocery (in-store)",
    "entertainment": "Entertainment",
    "gas_transport": "Gas / Transport",
    "misc_pos": "Misc (in-store)",
    "grocery_net": "Grocery (online)",
    "shopping_net": "Shopping (online)",
    "shopping_pos": "Shopping (in-store)",
    "food_dining": "Food & Dining",
    "personal_care": "Personal Care",
    "health_fitness": "Health & Fitness",
    "travel": "Travel",
    "kids_pets": "Kids & Pets",
    "home": "Home",
}


# ----------------------------------------------------------------------
# ARTIFACT LOADER (cached on first call)
# ----------------------------------------------------------------------
_artifacts = {}


def load_artifacts():
    """Lazy-load model + scaler + profiles + SHAP explainer.
    Called automatically by score_transaction()."""

    if _artifacts:
        return _artifacts

    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(
            f"{BEST_MODEL_PATH} not found. Run `python train.py` first."
        )

    print("[INFO] Loading model artifacts...")
    _artifacts["model"] = joblib.load(BEST_MODEL_PATH)
    _artifacts["scaler"] = joblib.load(SCALER_PATH)
    with open(FEATURES_PATH) as f:
        _artifacts["feature_names"] = json.load(f)
    with open(PROFILES_FILE) as f:
        _artifacts["profiles"] = json.load(f)

    # SHAP explainer for the loaded model.
    # TreeExplainer works for XGBoost / RandomForest; LinearExplainer for LR.
    model = _artifacts["model"]
    model_type = type(model).__name__
    if model_type in ("XGBClassifier", "RandomForestClassifier"):
        _artifacts["explainer"] = shap.TreeExplainer(model)
    else:
        # Fallback: KernelExplainer (slower, but always works)
        # We need a small background sample for non-tree models
        _artifacts["explainer"] = None  # We'll handle LR with coefficients

    print(f"[OK] Loaded {model_type} + {len(_artifacts['profiles'])} customer profiles")
    return _artifacts


# ----------------------------------------------------------------------
# TRANSACTION SCORING
# ----------------------------------------------------------------------
def lookup_customer(cc_num):
    """Look up a customer profile by card number.
    Returns the profile dict, or None if card is invalid."""
    artifacts = load_artifacts()
    profiles = artifacts["profiles"]
    return profiles.get(str(cc_num))


def score_transaction(cc_num, amount, category, transaction_time=None):
    """Score a transaction in real time.

    Parameters
    ----------
    cc_num : str or int
        Credit card number (must exist in customer_profiles.json)
    amount : float
        Transaction amount
    category : str
        One of the 14 known categories (e.g. 'travel', 'grocery_pos')
    transaction_time : datetime or None
        Defaults to datetime.now() — captures hour & day automatically.

    Returns
    -------
    dict with keys:
        decision         : 'APPROVED' or 'DECLINED'
        fraud_probability: float 0.0–1.0
        confidence       : float 0.0–1.0
        risk_level       : 'Low', 'Medium', 'High'
        customer_name    : str (e.g. 'Jennifer B.')
        card_last4       : str (e.g. '1234')
        explanations     : list of dicts with feature, impact, message
        error            : str if something failed (else None)
    """

    # --- Validate card ---
    customer = lookup_customer(cc_num)
    if customer is None:
        return {
            "decision": "DECLINED",
            "fraud_probability": None,
            "confidence": None,
            "risk_level": "Invalid",
            "customer_name": None,
            "card_last4": str(cc_num)[-4:] if len(str(cc_num)) >= 4 else "????",
            "explanations": [],
            "error": "Invalid card number — not on file with the bank.",
        }

    # --- Auto-capture timestamp ---
    if transaction_time is None:
        transaction_time = datetime.now()

    # --- Build a single-row DataFrame matching the training schema ---
    row = {
        "trans_date_trans_time": transaction_time,
        "cc_num": int(cc_num),
        "category": category,
        "amt": float(amount),
        "gender": customer["gender"],
        "lat": customer["lat"],
        "long": customer["long"],
        "city_pop": customer["city_pop"],
        "dob": customer["dob"],
        # Merchant lat/long: we don't have a real merchant in this demo,
        # so we use the customer's location as a baseline (distance = 0).
        # In production, this would come from the merchant terminal/GPS.
        "merch_lat": customer["lat"],
        "merch_long": customer["long"],
    }
    df = pd.DataFrame([row])

    # --- Engineer features (same logic as training) ---
    df_features = engineer_features(df)

    artifacts = load_artifacts()
    feature_names = artifacts["feature_names"]
    X = df_features[feature_names]  # keep as DataFrame to preserve feature names

    # --- Scale features (same scaler as training) ---
    X_scaled = artifacts["scaler"].transform(X)

    # --- Predict ---
    model = artifacts["model"]
    fraud_proba = float(model.predict_proba(X_scaled)[0, 1])
    decision = "DECLINED" if fraud_proba >= DECISION_THRESHOLD else "APPROVED"
    confidence = fraud_proba if decision == "DECLINED" else 1.0 - fraud_proba

    # --- Risk level (for UI display) ---
    if fraud_proba >= 0.7:
        risk = "High"
    elif fraud_proba >= 0.4:
        risk = "Medium"
    else:
        risk = "Low"

    # --- Explainability ---
    explanations = explain_prediction(X_scaled, df_features, fraud_proba)

    return {
        "decision": decision,
        "fraud_probability": round(fraud_proba, 4),
        "confidence": round(confidence, 4),
        "risk_level": risk,
        "customer_name": f"{customer['first']} {customer['last'][0]}.",
        "card_last4": str(cc_num)[-4:],
        "explanations": explanations,
        "error": None,
    }


# ----------------------------------------------------------------------
# SHAP EXPLAINABILITY
# ----------------------------------------------------------------------
def explain_prediction(X_scaled, df_features, fraud_proba):
    """Use SHAP to compute feature contributions, then translate them into
    plain-English bullet points for the UI."""

    artifacts = load_artifacts()
    explainer = artifacts["explainer"]

    if explainer is None:
        # Logistic Regression fallback — use coefficients as approximate impact
        return _explain_with_coefficients(X_scaled, df_features)

    # SHAP values: how much each feature pushed the prediction toward fraud
    shap_values = explainer.shap_values(X_scaled)
    # For XGBoost binary classifier, shap_values is a 2D array (1 row, n_features)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # take the positive class
    contributions = shap_values[0]  # first (and only) row

    feature_names = artifacts["feature_names"]
    raw_row = df_features.iloc[0]

    # Sort features by absolute impact (most influential first)
    impacts = sorted(
        zip(feature_names, contributions),
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    # Translate top 4 into human-readable messages
    explanations = []
    for feat_name, impact in impacts[:4]:
        message = _humanise_feature(feat_name, raw_row, impact)
        if message:
            explanations.append({
                "feature": feat_name,
                "impact": float(impact),  # positive = pushes toward fraud
                "direction": "fraud" if impact > 0 else "safe",
                "message": message,
            })

    return explanations


def _humanise_feature(feature_name, raw_row, impact):
    """Convert a SHAP contribution into a plain-English sentence."""
    direction_word = "increased" if impact > 0 else "lowered"

    if feature_name == "amt":
        amt = raw_row["amt"]
        return f"Transaction amount of ${amt:,.2f} {direction_word} fraud risk"

    if feature_name == "amount_log":
        amt = raw_row["amt"]
        if impact > 0:
            return f"Amount of ${amt:,.2f} is unusually large for typical patterns"
        return f"Amount of ${amt:,.2f} is in line with normal patterns"

    if feature_name == "category_encoded":
        cat = CATEGORY_LABELS.get(raw_row["category"], raw_row["category"])
        return f"Category '{cat}' {direction_word} fraud risk"

    if feature_name == "hour":
        hr = int(raw_row["hour"])
        ampm = "AM" if hr < 12 else "PM"
        hr12 = hr if 1 <= hr <= 12 else (hr - 12 if hr > 12 else 12)
        return f"Transaction at {hr12}:00 {ampm} {direction_word} fraud risk"

    if feature_name == "is_night":
        if raw_row["is_night"] == 1:
            return "Transaction occurred at night (12 AM–5 AM) — elevated risk"
        return "Daytime transaction — lower risk"

    if feature_name == "is_weekend":
        if raw_row["is_weekend"] == 1:
            return f"Weekend transaction {direction_word} fraud risk"
        return f"Weekday transaction {direction_word} fraud risk"

    if feature_name == "day_of_week":
        days = ["Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"]
        day = days[int(raw_row["day_of_week"])]
        return f"{day} transaction pattern {direction_word} fraud risk"

    if feature_name == "age":
        age = int(raw_row["age"])
        return f"Customer age ({age}) {direction_word} fraud risk"

    if feature_name == "gender_encoded":
        return f"Customer profile {direction_word} fraud risk"

    if feature_name == "city_pop":
        pop = int(raw_row["city_pop"])
        return f"City population ({pop:,}) {direction_word} fraud risk"

    if feature_name == "distance_km":
        d = float(raw_row["distance_km"])
        return f"Distance from home ({d:.0f} km) {direction_word} fraud risk"

    return None


def _explain_with_coefficients(X_scaled, df_features):
    """Fallback explanation for LogisticRegression (no SHAP needed)."""
    artifacts = load_artifacts()
    model = artifacts["model"]
    feature_names = artifacts["feature_names"]
    raw_row = df_features.iloc[0]

    # Each feature's contribution = coefficient * scaled value
    coefs = model.coef_[0]
    contributions = coefs * X_scaled[0]

    impacts = sorted(
        zip(feature_names, contributions),
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    explanations = []
    for feat_name, impact in impacts[:4]:
        message = _humanise_feature(feat_name, raw_row, impact)
        if message:
            explanations.append({
                "feature": feat_name,
                "impact": float(impact),
                "direction": "fraud" if impact > 0 else "safe",
                "message": message,
            })
    return explanations


# ----------------------------------------------------------------------
# DEMO RUN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("PREDICT.PY DEMO")
    print("=" * 60)

    # Pick the first card from the profiles file for the demo
    with open(PROFILES_FILE) as f:
        profiles = json.load(f)
    sample_card = list(profiles.keys())[0]
    customer = profiles[sample_card]

    print(f"\nDemo customer: {customer['first']} {customer['last']} "
          f"(card ending **{sample_card[-4:]})")

    # --- Demo 1: small normal grocery purchase ---
    print("\n" + "-" * 60)
    print("DEMO 1: $45.00 grocery purchase")
    print("-" * 60)
    result = score_transaction(sample_card, 45.00, "grocery_pos")
    _print_result(result) if False else None
    for k, v in result.items():
        if k == "explanations":
            print(f"{k}:")
            for e in v:
                print(f"  • [{e['direction'].upper()}] {e['message']} "
                      f"(impact={e['impact']:+.3f})")
        else:
            print(f"{k}: {v}")

    # --- Demo 2: very large travel purchase ---
    print("\n" + "-" * 60)
    print("DEMO 2: $1,500 travel purchase")
    print("-" * 60)
    result = score_transaction(sample_card, 1500.00, "travel")
    for k, v in result.items():
        if k == "explanations":
            print(f"{k}:")
            for e in v:
                print(f"  • [{e['direction'].upper()}] {e['message']} "
                      f"(impact={e['impact']:+.3f})")
        else:
            print(f"{k}: {v}")

    # --- Demo 3: invalid card ---
    print("\n" + "-" * 60)
    print("DEMO 3: Invalid card number")
    print("-" * 60)
    result = score_transaction("0000000000000000", 100.00, "shopping_net")
    for k, v in result.items():
        print(f"{k}: {v}")

    print("\n" + "=" * 60)
    print("PREDICT DEMO COMPLETE")
    print("=" * 60)