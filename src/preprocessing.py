"""
Data preprocessing pipeline for Medicaid analytics.
Handles feature engineering, encoding, and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from typing import Tuple


def load_and_clean(filepath: str) -> pd.DataFrame:
    """Load dataset and perform basic cleaning."""
    df = pd.read_csv(filepath)
    df = df.drop_duplicates(subset=["patient_id"])
    df = df.dropna(subset=["total_annual_cost", "readmission_30d"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from raw Medicaid data."""
    df = df.copy()

    # Cost per enrollment month
    df["cost_per_month"] = df["total_annual_cost"] / (df["enrollment_months"] + 1)

    # ER utilization rate
    df["er_rate"] = df["er_visits"] / (df["outpatient_visits"] + 1)

    # Age groups
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 5, 17, 40, 64],
        labels=["infant", "child", "adult", "senior"],
    )

    # High ER user flag
    df["high_er_user"] = (df["er_visits"] >= 3).astype(int)

    # Inpatient flag
    df["had_inpatient"] = (df["inpatient_days"] > 0).astype(int)

    # Pharmacy cost ratio
    df["pharmacy_ratio"] = df["pharmacy_cost"] / (df["total_annual_cost"] + 1)

    # Preventive care compliance binary
    df["preventive_compliant"] = (df["preventive_care_score"] == 2).astype(int)

    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical variables."""
    df = df.copy()
    cat_cols = ["gender", "race", "state", "age_group"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


def prepare_features(
    df: pd.DataFrame,
    target: str = "readmission_30d",
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple:
    """
    Full preprocessing pipeline.

    Args:
        df: Raw DataFrame.
        target: Target column name.
        test_size: Fraction for test set.
        seed: Random seed.

    Returns:
        X_train, X_test, y_train, y_test, feature_names, scaler
    """
    df = engineer_features(df)
    df = encode_categorical(df)

    drop_cols = [
        "patient_id",
        "readmission_30d",
        "high_cost_patient",
    ]
    feature_cols = [c for c in df.columns if c not in drop_cols and df[c].dtype != object]

    X = df[feature_cols].fillna(0)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler
