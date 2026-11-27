"""
Evaluation & In-Depth Model Comparison Module
Project: House Price Prediction Web Application Using Machine Learning

Calculates MAE, MSE, RMSE, and R2 across models, generates diagnostic plots,
and serializes a metrics benchmark for the Streamlit dashboard.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models_trainer import get_candidate_models, build_full_pipeline
from src.split_data import get_train_test_split

PLOTS_DIR = "eda_plots"
os.makedirs(PLOTS_DIR, exist_ok=True)
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def evaluate_and_compare():
    print("=" * 70)
    print("STAGE 8: COMPREHENSIVE REGRESSION EVALUATION & BENCHMARKING")
    print("=" * 70)
    
    X_train, X_test, y_train, y_test = get_train_test_split()
    models = get_candidate_models()
    
    records = []
    predictions_dict = {}
    fitted_pipelines = {}
    
    for name, model_inst in models.items():
        pipe = build_full_pipeline(model_inst)
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe
        
        y_pred = pipe.predict(X_test)
        predictions_dict[name] = y_pred
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        records.append({
            "Model": name,
            "MAE (INR)": mae,
            "MSE (INR^2)": mse,
            "RMSE (INR)": rmse,
            "R2 Score": r2
        })
        
    metrics_df = pd.DataFrame(records).sort_values(by="R2 Score", ascending=False).reset_index(drop=True)
    
    # Save CSV for Streamlit consumption
    metrics_csv_path = os.path.join(MODELS_DIR, "model_comparison.csv")
    metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"[Saved benchmark] {metrics_csv_path}")
    
    # Print formatted comparison table
    print("\n--- MODEL PERFORMANCE COMPARISON TABLE ---")
    formatted_df = metrics_df.copy()
    formatted_df["MAE (INR)"] = formatted_df["MAE (INR)"].apply(lambda x: f"INR {x:,.0f}")
    formatted_df["MSE (INR^2)"] = formatted_df["MSE (INR^2)"].apply(lambda x: f"{x:,.2e}")
    formatted_df["RMSE (INR)"] = formatted_df["RMSE (INR)"].apply(lambda x: f"INR {x:,.0f}")
    formatted_df["R2 Score"] = formatted_df["R2 Score"].apply(lambda x: f"{x:.4f}")
    print(formatted_df.to_string(index=False))
    
    # Plot 1: Model Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(ax=axes[0], data=metrics_df, x="R2 Score", y="Model", hue="Model", palette="Blues_r", legend=False)
    axes[0].set_title("Model Comparison: R² Score (Higher is Better)", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("R² Score")
    for i, v in enumerate(metrics_df["R2 Score"]):
        axes[0].text(v * 0.5, i, f"{v:.4f}", color="white", fontweight="bold", va="center")
        
    sns.barplot(ax=axes[1], data=metrics_df, x="RMSE (INR)", y="Model", hue="Model", palette="Reds_r", legend=False)
    axes[1].set_title("Model Comparison: RMSE in INR (Lower is Better)", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("RMSE (INR)")
    for i, v in enumerate(metrics_df["RMSE (INR)"]):
        axes[1].text(v * 0.1, i, f"INR {v/1e5:.1f}L", color="white", fontweight="bold", va="center")
        
    plt.tight_layout()
    chart1_path = os.path.join(PLOTS_DIR, "08_model_comparison_metrics.png")
    plt.savefig(chart1_path, dpi=300)
    plt.close()
    print(f"[Saved chart] {chart1_path}")
    
    # Plot 2: Actual vs Predicted for Best Model (Linear Regression)
    best_model_name = metrics_df.iloc[0]["Model"]
    best_preds = predictions_dict[best_model_name]
    
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test / 1e5, best_preds / 1e5, alpha=0.6, color="#2b5c8f", edgecolors="k", label="Test Properties")
    max_val = max(y_test.max(), best_preds.max()) / 1e5
    min_val = min(y_test.min(), best_preds.min()) / 1e5
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label="Ideal Prediction (y = x)")
    plt.title(f"Actual vs. Predicted Prices: {best_model_name}", fontsize=14, fontweight='bold')
    plt.xlabel("Actual Price (INR Lakhs)", fontsize=11)
    plt.ylabel("Predicted Price (INR Lakhs)", fontsize=11)
    plt.legend()
    chart2_path = os.path.join(PLOTS_DIR, "09_actual_vs_predicted.png")
    plt.savefig(chart2_path, dpi=300)
    plt.close()
    print(f"[Saved chart] {chart2_path}")
    
    # Plot 3: Residuals Distribution for Best Model
    residuals = y_test - best_preds
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals / 1e5, kde=True, color="#27ae60", bins=25)
    plt.axvline(0, color="red", linestyle="--", label="Zero Residual")
    plt.title(f"Residuals Distribution (Errors): {best_model_name}", fontsize=14, fontweight='bold')
    plt.xlabel("Prediction Error: Actual - Predicted (INR Lakhs)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.legend()
    chart3_path = os.path.join(PLOTS_DIR, "10_residuals_distribution.png")
    plt.savefig(chart3_path, dpi=300)
    plt.close()
    print(f"[Saved chart] {chart3_path}")
    
    print(f"\nBest Performing Model Identified: [{best_model_name}] with R2 = {metrics_df.iloc[0]['R2 Score']:.4f}")
    return metrics_df, fitted_pipelines

if __name__ == "__main__":
    evaluate_and_compare()
