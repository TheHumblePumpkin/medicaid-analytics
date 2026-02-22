"""
Synthetic Medicaid dataset generator for demonstration purposes.
Generates realistic Medicaid-like patient and claims data.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random


def generate_medicaid_dataset(n_patients: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic Medicaid dataset with patient demographics,
    claims history, and health outcomes.

    Args:
        n_patients: Number of patient records to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame containing synthetic Medicaid data.
    """
    np.random.seed(seed)
    random.seed(seed)

    # Demographics
    ages = np.random.choice(
        range(0, 65),
        size=n_patients,
        p=np.array([0.25] + [0.75 / 64] * 64),
    )
    genders = np.random.choice(["Male", "Female"], size=n_patients, p=[0.48, 0.52])
    races = np.random.choice(
        ["White", "Black", "Hispanic", "Asian", "Other"],
        size=n_patients,
        p=[0.40, 0.25, 0.25, 0.06, 0.04],
    )
    states = np.random.choice(
        ["CA", "TX", "FL", "NY", "PA", "OH", "GA", "NC", "MI", "IL"],
        size=n_patients,
    )

    # Chronic conditions (binary flags)
    diabetes = np.random.binomial(1, 0.15, n_patients)
    hypertension = np.random.binomial(1, 0.22, n_patients)
    asthma = np.random.binomial(1, 0.10, n_patients)
    mental_health = np.random.binomial(1, 0.18, n_patients)
    substance_use = np.random.binomial(1, 0.08, n_patients)

    # Comorbidity score (0-5)
    comorbidity_score = diabetes + hypertension + asthma + mental_health + substance_use

    # Utilization metrics (influenced by comorbidities and age)
    base_visits = np.random.poisson(3, n_patients)
    age_factor = (ages / 65) * 2
    comorb_factor = comorbidity_score * 1.5

    outpatient_visits = np.clip(base_visits + age_factor.astype(int) + comorb_factor.astype(int), 0, 30).astype(int)
    er_visits = np.clip(np.random.poisson(0.5 + comorbidity_score * 0.3, n_patients), 0, 10).astype(int)
    inpatient_days = np.clip(np.random.poisson(comorbidity_score * 0.8, n_patients), 0, 30).astype(int)

    # Cost calculation (dollars)
    outpatient_cost = outpatient_visits * np.random.uniform(150, 350, n_patients)
    er_cost = er_visits * np.random.uniform(800, 2500, n_patients)
    inpatient_cost = inpatient_days * np.random.uniform(1200, 3000, n_patients)
    pharmacy_cost = np.random.exponential(200 + comorbidity_score * 150, n_patients)

    total_cost = outpatient_cost + er_cost + inpatient_cost + pharmacy_cost

    # Preventive care (0=none, 1=partial, 2=complete)
    preventive_care = np.random.choice([0, 1, 2], size=n_patients, p=[0.25, 0.35, 0.40])

    # Care gaps (missed appointments)
    care_gaps = np.clip(
        np.random.poisson(2 - preventive_care * 0.5, n_patients), 0, 8
    ).astype(int)

    # Readmission within 30 days (target variable)
    readmit_prob = (
        0.05
        + 0.04 * (comorbidity_score >= 2).astype(int)
        + 0.06 * (er_visits >= 2).astype(int)
        + 0.03 * (inpatient_days >= 5).astype(int)
        + 0.05 * mental_health
        + 0.04 * substance_use
        - 0.03 * (preventive_care == 2).astype(int)
    )
    readmission_30d = np.random.binomial(1, np.clip(readmit_prob, 0, 1), n_patients)

    # High-cost patient flag (target for cost prediction)
    high_cost = (total_cost > np.percentile(total_cost, 80)).astype(int)

    # Enrollment duration (months)
    enrollment_months = np.random.choice(range(1, 37), size=n_patients)

    df = pd.DataFrame({
        "patient_id": [f"MCD{str(i).zfill(6)}" for i in range(1, n_patients + 1)],
        "age": ages,
        "gender": genders,
        "race": races,
        "state": states,
        "enrollment_months": enrollment_months,
        "diabetes": diabetes,
        "hypertension": hypertension,
        "asthma": asthma,
        "mental_health_dx": mental_health,
        "substance_use_dx": substance_use,
        "comorbidity_score": comorbidity_score,
        "preventive_care_score": preventive_care,
        "care_gaps": care_gaps,
        "outpatient_visits": outpatient_visits,
        "er_visits": er_visits,
        "inpatient_days": inpatient_days,
        "outpatient_cost": outpatient_cost.round(2),
        "er_cost": er_cost.round(2),
        "inpatient_cost": inpatient_cost.round(2),
        "pharmacy_cost": pharmacy_cost.round(2),
        "total_annual_cost": total_cost.round(2),
        "high_cost_patient": high_cost,
        "readmission_30d": readmission_30d,
    })

    return df


if __name__ == "__main__":
    df = generate_medicaid_dataset()
    df.to_csv("data/medicaid_synthetic.csv", index=False)
    print(f"Generated {len(df)} patient records.")
    print(df.describe())
