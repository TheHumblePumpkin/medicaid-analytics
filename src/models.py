"""
Predictive models for Medicaid analytics.
Includes Logistic Regression, Random Forest, and XGBoost classifiers
for readmission and high-cost patient prediction.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    average_precision_score,
)
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List


def train_models(X_train, y_train) -> Dict[str, Any]:
    """
    Train multiple classifiers.

    Args:
        X_train: Training features (scaled).
        y_train: Training labels.

    Returns:
        Dictionary of fitted model objects.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=0.1, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42,
        ),
    }

    fitted = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        fitted[name] = model

    return fitted


def evaluate_models(
    models: Dict[str, Any],
    X_test,
    y_test,
    feature_names: List[str] = None,
) -> pd.DataFrame:
    """
    Evaluate all models and print metrics.

    Args:
        models: Dict of fitted models.
        X_test: Test features.
        y_test: True labels.
        feature_names: Feature names for importance plots.

    Returns:
        Summary DataFrame of model metrics.
    """
    results = []

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        report = classification_report(y_test, y_pred, output_dict=True)

        results.append({
            "Model": name,
            "ROC-AUC": round(auc, 4),
            "Avg Precision": round(ap, 4),
            "F1 (macro)": round(report["macro avg"]["f1-score"], 4),
            "Precision": round(report["1"]["precision"], 4),
            "Recall": round(report["1"]["recall"], 4),
        })

        print(f"\n{'='*50}")
        print(f"Model: {name}")
        print(f"ROC-AUC: {auc:.4f}  |  Avg Precision: {ap:.4f}")
        print(classification_report(y_test, y_pred))

    return pd.DataFrame(results)


def plot_roc_curves(models: Dict[str, Any], X_test, y_test, save_path: str = None):
    """Plot ROC curves for all models."""
    plt.figure(figsize=(8, 6))

    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", lw=2)

    plt.plot([0, 1], [0, 1], "k--", label="Random", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Medicaid Readmission Prediction")
    plt.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_feature_importance(
    model, feature_names: List[str], top_n: int = 15, save_path: str = None
):
    """Plot top N feature importances for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        print("Model does not support feature importances.")
        return

    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    top.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Top {top_n} Feature Importances")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(model, X_test, y_test, model_name: str, save_path: str = None):
    """Plot confusion matrix heatmap."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Readmit", "Readmit"],
        yticklabels=["No Readmit", "Readmit"],
        ax=ax,
    )
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
