

import os
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd


# CONFIG
DATA_DIR = "data"
TRAIN_FILE = os.path.join(DATA_DIR, "fraudTrain.csv")
TEST_FILE = os.path.join(DATA_DIR, "fraudTest.csv")
PROFILES_FILE = "customer_profiles.json"

# Final list of features we feed to the ML model
MODEL_FEATURES = [
    "amt",
    "category_encoded",
    "hour",
    "day_of_week",
    "age",
    "gender_encoded",
    "city_pop",
    "distance_km",
    "is_night",
    "is_weekend",
    "amount_log",
]

# Mapping for categorical variables (consistent across train/test/predict)
CATEGORY_MAP = {
    "misc_net": 0, "grocery_pos": 1, "entertainment": 2, "gas_transport": 3,
    "misc_pos": 4, "grocery_net": 5, "shopping_net": 6, "shopping_pos": 7,
    "food_dining": 8, "personal_care": 9, "health_fitness": 10, "travel": 11,
    "kids_pets": 12, "home": 13,
}

GENDER_MAP = {"M": 0, "F": 1}


# ----------------------------------------------------------------------
# FEATURE ENGINEERING HELPERS
# ----------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in km between two GPS points."""
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def calculate_age(dob, transaction_date):
    """Calculate age in years from date-of-birth and transaction date."""
    dob = pd.to_datetime(dob)
    transaction_date = pd.to_datetime(transaction_date)
    age = (transaction_date - dob).dt.days / 365.25
    return age.astype(int)


# ----------------------------------------------------------------------
# MAIN PREPROCESSING
# ----------------------------------------------------------------------
def engineer_features(df):
    """Take raw dataframe → engineered features dataframe.
    Used for both training data and live prediction inputs."""

    df = df.copy()

    # Parse timestamp
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])

    # Time-based features (from transaction timestamp)
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek  # 0=Mon, 6=Sun
    df["is_night"] = ((df["hour"] >= 0) & (df["hour"] <= 5)).astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Age (derived from dob + transaction date)
    df["age"] = calculate_age(df["dob"], df["trans_date_trans_time"])

    # Distance between customer and merchant
    df["distance_km"] = haversine_km(
        df["lat"], df["long"], df["merch_lat"], df["merch_long"]
    )

    # Amount features
    df["amount_log"] = np.log1p(df["amt"])  # log(1 + amt) handles zeros

    # Encode categoricals
    df["category_encoded"] = df["category"].map(CATEGORY_MAP)
    df["gender_encoded"] = df["gender"].map(GENDER_MAP)

    return df


def extract_customer_profiles(df, output_file=PROFILES_FILE):
    """Extract one row per unique customer (cc_num) → save as JSON.
    This becomes our 'mock bank database' for the checkout app."""

    customers = df.drop_duplicates(subset=["cc_num"])[
        ["cc_num", "first", "last", "gender", "dob",
         "city", "state", "lat", "long", "city_pop"]
    ].copy()

    # Convert cc_num to string (for JSON keys)
    customers["cc_num"] = customers["cc_num"].astype(str)

    # Build dict keyed by card number
    profiles = {}
    for _, row in customers.iterrows():
        profiles[row["cc_num"]] = {
            "first": row["first"],
            "last": row["last"],
            "gender": row["gender"],
            "dob": str(row["dob"]),
            "city": row["city"],
            "state": row["state"],
            "lat": float(row["lat"]),
            "long": float(row["long"]),
            "city_pop": int(row["city_pop"]),
        }

    with open(output_file, "w") as f:
        json.dump(profiles, f, indent=2)

    print(f"[OK] Saved {len(profiles)} customer profiles → {output_file}")
    return profiles


def prepare_training_data(csv_path):
    """Load CSV → engineer features → return (X, y)."""

    print(f"[INFO] Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"[OK] Loaded {len(df):,} rows")

    print("[INFO] Engineering features...")
    df = engineer_features(df)

    X = df[MODEL_FEATURES].copy()
    y = df["is_fraud"].copy()

    # Sanity check — no missing values allowed at this stage
    assert X.isnull().sum().sum() == 0, "Missing values found in features!"
    assert y.isnull().sum() == 0, "Missing values found in target!"

    print(f"[OK] Features ready: shape={X.shape}, fraud rate={y.mean()*100:.4f}%")
    return X, y, df


# RUN AS SCRIPT — for testing/verification
if __name__ == "__main__":
    print("=" * 60)
    print("PREPROCESSING TEST RUN")
    print("=" * 60)

    if not os.path.exists(TRAIN_FILE):
        print(f"[ERROR] {TRAIN_FILE} not found!")
        print(f"        Place fraudTrain.csv in the '{DATA_DIR}/' folder.")
        exit(1)

    # Step 1: Prepare training features
    X, y, df = prepare_training_data(TRAIN_FILE)

    print("\n=== FEATURE PREVIEW ===")
    print(X.head())

    print("\n=== FEATURE STATS ===")
    print(X.describe().round(2))

    # Step 2: Extract customer profiles
    print("\n[INFO] Extracting customer profiles...")
    profiles = extract_customer_profiles(df)

    # Step 3: Show a sample profile
    sample_card = list(profiles.keys())[0]
    print(f"\n=== SAMPLE PROFILE ({sample_card}) ===")
    print(json.dumps(profiles[sample_card], indent=2))

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE - ready for train.py")
    print("=" * 60)