"""
Exploratory Data Analysis for Medicaid dataset.
Generates summary statistics and visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def summary_statistics(df: pd.DataFrame) -> None:
    """Print key dataset statistics."""
    print("=" * 60)
    print(f"Dataset Shape: {df.shape}")
    print(f"Patients: {df['patient_id'].nunique()}")
    print(f"\nReadmission Rate: {df['readmission_30d'].mean():.2%}")
    print(f"High-Cost Patients: {df['high_cost_patient'].mean():.2%}")
    print(f"\nMean Total Annual Cost: ${df['total_annual_cost'].mean():,.2f}")
    print(f"Median Total Annual Cost: ${df['total_annual_cost'].median():,.2f}")
    print("=" * 60)


def plot_cost_distribution(df: pd.DataFrame, save_path: str = None):
    """Plot distribution of annual Medicaid costs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df["total_annual_cost"], bins=60, color="steelblue", edgecolor="white")
    axes[0].set_title("Distribution of Total Annual Cost")
    axes[0].set_xlabel("Cost ($)")
    axes[0].set_ylabel("Count")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    cost_by_comorb = df.groupby("comorbidity_score")["total_annual_cost"].median()
    axes[1].bar(cost_by_comorb.index, cost_by_comorb.values, color="coral", edgecolor="white")
    axes[1].set_title("Median Cost by Comorbidity Score")
    axes[1].set_xlabel("Comorbidity Score")
    axes[1].set_ylabel("Median Annual Cost ($)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_utilization_by_condition(df: pd.DataFrame, save_path: str = None):
    """Compare ER visits and inpatient days across chronic conditions."""
    conditions = ["diabetes", "hypertension", "asthma", "mental_health_dx", "substance_use_dx"]
    labels = ["Diabetes", "Hypertension", "Asthma", "Mental Health", "Substance Use"]

    er_means = [df[df[c] == 1]["er_visits"].mean() for c in conditions]
    ip_means = [df[df[c] == 1]["inpatient_days"].mean() for c in conditions]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, er_means, width, label="ER Visits", color="steelblue")
    ax.bar(x + width / 2, ip_means, width, label="Inpatient Days", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Mean Count")
    ax.set_title("Mean Utilization by Chronic Condition")
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_readmission_heatmap(df: pd.DataFrame, save_path: str = None):
    """Heatmap of readmission rates across ER visits and comorbidity score."""
    pivot = df.pivot_table(
        values="readmission_30d",
        index="comorbidity_score",
        columns=pd.cut(df["er_visits"], bins=[-1, 0, 1, 2, 10], labels=["0", "1", "2", "3+"]),
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2%",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Readmission Rate"},
    )
    ax.set_title("30-Day Readmission Rate\nby Comorbidity Score & ER Visits")
    ax.set_xlabel("ER Visits Bucket")
    ax.set_ylabel("Comorbidity Score")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame, save_path: str = None):
    """Correlation matrix for numeric features."""
    numeric_cols = [
        "age", "comorbidity_score", "outpatient_visits", "er_visits",
        "inpatient_days", "total_annual_cost", "care_gaps",
        "preventive_care_score", "readmission_30d", "high_cost_patient",
    ]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, square=True, ax=ax, linewidths=0.5,
    )
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
