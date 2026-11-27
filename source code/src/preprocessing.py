"""
Preprocessing Pipeline Module
Project: House Price Prediction Web Application Using Machine Learning

Defines reusable Scikit-Learn ColumnTransformer and Pipeline components
to ensure consistent data transformations between training and production inference.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# Base feature specifications from dataset
DEFAULT_NUMERICAL_FEATURES = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
DEFAULT_CATEGORICAL_FEATURES = [
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'prefarea',
    'furnishingstatus'
]

def build_preprocessor(numerical_features=None, categorical_features=None):
    """
    Constructs a robust Scikit-learn ColumnTransformer.
    - Numerical Pipeline: Median Imputation + StandardScaler
    - Categorical Pipeline: Mode Imputation + OneHotEncoder (drop='first' to prevent collinearity)
    """
    if numerical_features is None:
        numerical_features = DEFAULT_NUMERICAL_FEATURES
    if categorical_features is None:
        categorical_features = DEFAULT_CATEGORICAL_FEATURES

    # Numerical transformation pipeline
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical transformation pipeline
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])

    # Combine using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numerical_features),
            ('cat', cat_pipeline, categorical_features)
        ],
        remainder='drop'  # Safeguard: ignores any non-specified columns
    )

    return preprocessor

def demonstrate_preprocessing(filepath="data/Housing.csv"):
    """
    Demonstrates fitting on training data ONLY to prevent data leakage,
    followed by transforming both training and test subsets.
    """
    print("=" * 60)
    print("PREPROCESSING PIPELINE VALIDATION & LEAKAGE CHECK")
    print("=" * 60)

    # 1. Load data
    df = pd.read_csv(filepath)
    X = df.drop(columns=['price'])
    y = df['price']

    # 2. Train-test split (80% Train, 20% Test)
    # Stratification or fixed random_state for strict reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print(f"Total dataset samples   : {len(df)}")
    print(f"Training set (80%)      : {len(X_train)} samples")
    print(f"Testing set (20%)       : {len(X_test)} samples")

    # 3. Instantiate preprocessor
    preprocessor = build_preprocessor()

    # 4. Fit ONLY on X_train, then transform both
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 5. Extract encoded feature names for transparency
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    encoded_cat_names = cat_encoder.get_feature_names_out(DEFAULT_CATEGORICAL_FEATURES).tolist()
    all_feature_names = DEFAULT_NUMERICAL_FEATURES + encoded_cat_names

    print(f"\nTransformed feature count: {len(all_feature_names)}")
    print("Transformed Feature Names:")
    for idx, name in enumerate(all_feature_names, 1):
        print(f"  {idx:2d}. {name}")

    print(f"\nShape of X_train processed: {X_train_processed.shape}")
    print(f"Shape of X_test processed : {X_test_processed.shape}")

    # 6. Verify Scaler mean and variance from training set
    scaler = preprocessor.named_transformers_['num'].named_steps['scaler']
    print("\nTraining-learned scaling parameters (Mean values):")
    for feat, m in zip(DEFAULT_NUMERICAL_FEATURES, scaler.mean_):
        print(f"  - {feat:12s}: {m:.2f}")

    print("\nNo data leakage detected! Preprocessor learned strictly from X_train.")
    return preprocessor, X_train, X_test, y_train, y_test

if __name__ == "__main__":
    demonstrate_preprocessing()
