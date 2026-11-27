"""
Hyperparameter Tuning & Model Improvement Module
Project: House Price Prediction Web Application Using Machine Learning

Performs 5-Fold GridSearchCV on candidate models to optimize hyperparameters,
comparing baseline performance against tuned configurations.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models_trainer import build_full_pipeline, NUMERICAL_FEATURES, CATEGORICAL_FEATURES
from src.split_data import get_train_test_split

def tune_models():
    print("=" * 70)
    print("STAGE 9: HYPERPARAMETER TUNING VIA 5-FOLD GRID SEARCH")
    print("=" * 70)
    
    X_train, X_test, y_train, y_test = get_train_test_split()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # ---------------------------------------------------------
    # 1. Tuning Ridge Regression (L2 Regularization Penalty)
    # ---------------------------------------------------------
    print("\n[1/2] Tuning Regularized Linear Model (Ridge Regression)...")
    ridge_pipe = build_full_pipeline(Ridge(random_state=42))
    
    ridge_param_grid = {
        'regressor__alpha': [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]
    }
    
    ridge_grid = GridSearchCV(
        estimator=ridge_pipe,
        param_grid=ridge_param_grid,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1
    )
    ridge_grid.fit(X_train, y_train)
    
    best_ridge_pipe = ridge_grid.best_estimator_
    best_alpha = ridge_grid.best_params_['regressor__alpha']
    print(f"      Best Ridge Hyperparameter: alpha = {best_alpha}")
    
    # ---------------------------------------------------------
    # 2. Tuning Gradient Boosting Regressor (Ensemble Architecture)
    # ---------------------------------------------------------
    print("\n[2/2] Tuning Ensemble Model (Gradient Boosting Regressor)...")
    gb_pipe = build_full_pipeline(GradientBoostingRegressor(random_state=42))
    
    gb_param_grid = {
        'regressor__n_estimators': [50, 80, 120],
        'regressor__learning_rate': [0.03, 0.05, 0.1],
        'regressor__max_depth': [2, 3],
        'regressor__subsample': [0.8, 1.0]
    }
    
    gb_grid = GridSearchCV(
        estimator=gb_pipe,
        param_grid=gb_param_grid,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1
    )
    gb_grid.fit(X_train, y_train)
    
    best_gb_pipe = gb_grid.best_estimator_
    best_gb_params = gb_grid.best_params_
    print(f"      Best Gradient Boosting Hyperparameters: {best_gb_params}")
    
    # ---------------------------------------------------------
    # 3. Comparing Baseline vs. Tuned Models on Unseen Test Set
    # ---------------------------------------------------------
    print("\n" + "=" * 70)
    print("BASELINE VS. TUNED COMPARISON ON HELD-OUT TEST DATA")
    print("=" * 70)
    
    # Baseline Linear Regression
    lr_base = build_full_pipeline(LinearRegression())
    lr_base.fit(X_train, y_train)
    pred_lr_base = lr_base.predict(X_test)
    
    # Baseline Ridge (alpha=1.0)
    ridge_base = build_full_pipeline(Ridge(alpha=1.0, random_state=42))
    ridge_base.fit(X_train, y_train)
    pred_ridge_base = ridge_base.predict(X_test)
    
    # Tuned Ridge (optimal alpha)
    pred_ridge_tuned = best_ridge_pipe.predict(X_test)
    
    # Baseline Gradient Boosting
    gb_base = build_full_pipeline(GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42))
    gb_base.fit(X_train, y_train)
    pred_gb_base = gb_base.predict(X_test)
    
    # Tuned Gradient Boosting
    pred_gb_tuned = best_gb_pipe.predict(X_test)
    
    comparison_data = [
        {
            "Configuration": "Baseline Linear Regression",
            "Test R2": r2_score(y_test, pred_lr_base),
            "Test MAE (INR)": mean_absolute_error(y_test, pred_lr_base),
            "Test RMSE (INR)": np.sqrt(mean_squared_error(y_test, pred_lr_base))
        },
        {
            "Configuration": "Baseline Ridge (alpha=1.0)",
            "Test R2": r2_score(y_test, pred_ridge_base),
            "Test MAE (INR)": mean_absolute_error(y_test, pred_ridge_base),
            "Test RMSE (INR)": np.sqrt(mean_squared_error(y_test, pred_ridge_base))
        },
        {
            "Configuration": f"Tuned Ridge (alpha={best_alpha})",
            "Test R2": r2_score(y_test, pred_ridge_tuned),
            "Test MAE (INR)": mean_absolute_error(y_test, pred_ridge_tuned),
            "Test RMSE (INR)": np.sqrt(mean_squared_error(y_test, pred_ridge_tuned))
        },
        {
            "Configuration": "Baseline Gradient Boosting",
            "Test R2": r2_score(y_test, pred_gb_base),
            "Test MAE (INR)": mean_absolute_error(y_test, pred_gb_base),
            "Test RMSE (INR)": np.sqrt(mean_squared_error(y_test, pred_gb_base))
        },
        {
            "Configuration": "Tuned Gradient Boosting",
            "Test R2": r2_score(y_test, pred_gb_tuned),
            "Test MAE (INR)": mean_absolute_error(y_test, pred_gb_tuned),
            "Test RMSE (INR)": np.sqrt(mean_squared_error(y_test, pred_gb_tuned))
        }
    ]
    
    comp_df = pd.DataFrame(comparison_data)
    display_df = comp_df.copy()
    display_df["Test R2"] = display_df["Test R2"].apply(lambda x: f"{x:.4f}")
    display_df["Test MAE (INR)"] = display_df["Test MAE (INR)"].apply(lambda x: f"INR {x:,.0f}")
    display_df["Test RMSE (INR)"] = display_df["Test RMSE (INR)"].apply(lambda x: f"INR {x:,.0f}")
    
    print(display_df.to_string(index=False))
    
    # Save the best overall pipeline
    return best_ridge_pipe, comp_df

if __name__ == "__main__":
    tune_models()
