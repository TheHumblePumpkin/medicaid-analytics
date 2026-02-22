"""
Main pipeline: Medicaid Data Analytics
Run this script to reproduce all results from the paper.

Usage:
    python src/main.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from data_generator import generate_medicaid_dataset
from preprocessing import load_and_clean, prepare_features
from models import train_models, evaluate_models, plot_roc_curves, plot_feature_importance
from eda import summary_statistics, plot_cost_distribution, plot_utilization_by_condition, plot_readmission_heatmap, plot_correlation_matrix


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # 1. Generate / Load data
    print("Generating synthetic Medicaid dataset...")
    df = generate_medicaid_dataset(n_patients=5000)
    df.to_csv("data/medicaid_synthetic.csv", index=False)

    # 2. EDA
    print("\nRunning Exploratory Data Analysis...")
    summary_statistics(df)
    plot_cost_distribution(df, save_path="outputs/cost_distribution.png")
    plot_utilization_by_condition(df, save_path="outputs/utilization_by_condition.png")
    plot_readmission_heatmap(df, save_path="outputs/readmission_heatmap.png")
    plot_correlation_matrix(df, save_path="outputs/correlation_matrix.png")

    # 3. Preprocessing
    print("\nPreprocessing data...")
    X_train, X_test, y_train, y_test, feature_names, scaler = prepare_features(
        df, target="readmission_30d"
    )
    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    print(f"Readmission prevalence (train): {y_train.mean():.2%}")

    # 4. Train models
    print("\nTraining models...")
    models = train_models(X_train, y_train)

    # 5. Evaluate
    print("\nEvaluating models...")
    results_df = evaluate_models(models, X_test, y_test, feature_names)
    print("\nModel Comparison:")
    print(results_df.to_string(index=False))
    results_df.to_csv("outputs/model_results.csv", index=False)

    # 6. Plots
    plot_roc_curves(models, X_test, y_test, save_path="outputs/roc_curves.png")
    best_model = models["Random Forest"]
    plot_feature_importance(
        best_model, feature_names, top_n=15,
        save_path="outputs/feature_importance.png"
    )

    print("\nDone. All outputs saved to outputs/")


if __name__ == "__main__":
    main()
