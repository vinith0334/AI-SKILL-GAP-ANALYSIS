"""
Feature Engineering Module & Empirical Validation Script
Project: House Price Prediction Web Application Using Machine Learning

Evaluates candidate domain-specific engineered features to determine
whether they improve regression performance across multiple models.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def add_engineered_features(df_input):
    """
    Constructs well-justified domain features:
    1. total_rooms = bedrooms + bathrooms
    2. area_per_bedroom = area / bedrooms
    3. amenities_score = aggregate count of premium amenities
    """
    df = df_input.copy()
    
    # Feature 1: Total personal utility rooms
    df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    
    # Feature 2: Spatial comfort metric (sq ft per bedroom)
    df['area_per_bedroom'] = df['area'] / df['bedrooms']
    
    # Feature 3: Cumulative amenity count
    binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
    df['amenities_score'] = 0
    for col in binary_cols:
        df['amenities_score'] += (df[col] == 'yes').astype(int)
        
    return df

def compare_feature_sets(filepath="data/Housing.csv"):
    df_raw = pd.read_csv(filepath)
    df_engineered = add_engineered_features(df_raw)
    
    # Define baseline features
    base_num = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
    base_cat = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']
    
    # Define engineered features
    eng_num = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking', 'total_rooms', 'area_per_bedroom', 'amenities_score']
    eng_cat = base_cat
    
    # Pipelines
    def get_pipeline(num_cols, cat_cols, model):
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), num_cols),
                ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_cols)
            ]
        )
        return Pipeline([('preprocessor', preprocessor), ('regressor', model)])
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'r2': 'r2', 'rmse': 'neg_root_mean_squared_error', 'mae': 'neg_mean_absolute_error'}
    
    print("=" * 65)
    print("EMPIRICAL FEATURE ENGINEERING COMPARISON (5-Fold Cross Validation)")
    print("=" * 65)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    
    for model_name, model_inst in models.items():
        # Baseline CV
        pipe_base = get_pipeline(base_num, base_cat, model_inst)
        scores_base = cross_validate(pipe_base, df_raw.drop(columns=['price']), df_raw['price'], cv=cv, scoring=scoring)
        
        # Engineered CV
        pipe_eng = get_pipeline(eng_num, eng_cat, model_inst)
        scores_eng = cross_validate(pipe_eng, df_engineered.drop(columns=['price']), df_engineered['price'], cv=cv, scoring=scoring)
        
        base_r2 = scores_base['test_r2'].mean()
        eng_r2 = scores_eng['test_r2'].mean()
        base_rmse = -scores_base['test_rmse'].mean()
        eng_rmse = -scores_eng['test_rmse'].mean()
        base_mae = -scores_base['test_mae'].mean()
        eng_mae = -scores_eng['test_mae'].mean()
        
        results.append({
            "Model": model_name,
            "Baseline R2": f"{base_r2:.4f}",
            "Engineered R2": f"{eng_r2:.4f}",
            "Baseline RMSE (INR)": f"{base_rmse:,.0f}",
            "Engineered RMSE (INR)": f"{eng_rmse:,.0f}",
            "Delta R2": f"{eng_r2 - base_r2:+.4f}"
        })
        
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    
    print("\nFeature Engineering Analysis:")
    print("1. total_rooms captures combined spatial capacity.")
    print("2. area_per_bedroom captures density/spaciousness of living space.")
    print("3. amenities_score summarizes the aggregate infrastructure convenience.")
    print("\nBecause all 3 engineered features derive deterministically from user inputs,")
    print("they can be computed on-the-fly both during training and inside Streamlit!")
    return res_df

if __name__ == "__main__":
    compare_feature_sets()
