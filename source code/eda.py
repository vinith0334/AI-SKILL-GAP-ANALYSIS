"""
Exploratory Data Analysis (EDA) & Data Understanding Script
Project: House Price Prediction Web Application Using Machine Learning
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configure visual style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'figure.autolayout': True})

PLOTS_DIR = "eda_plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

def load_data(filepath="data/Housing.csv"):
    df = pd.read_csv(filepath)
    return df

def perform_data_understanding(df):
    print("=" * 60)
    print("SECTION 1: DATA UNDERSTANDING & STRUCTURAL AUDIT")
    print("=" * 60)
    
    print(f"\n1. Dimensions: {df.shape[0]} rows, {df.shape[1]} columns")
    
    print("\n2. Dataset Information (df.info()):")
    df.info()
    
    print("\n3. Missing Values Check (df.isnull().sum()):")
    null_counts = df.isnull().sum()
    print(null_counts)
    
    print(f"\n4. Duplicate Records Check: {df.duplicated().sum()} duplicate rows found.")
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\n5. Numerical Features ({len(numerical_cols)}): {numerical_cols}")
    print(f"6. Categorical Features ({len(categorical_cols)}): {categorical_cols}")
    
    print("\n7. Statistical Summary of Numerical Features (df.describe()):")
    print(df.describe().T.to_string())
    
    print("\n8. Categorical Value Distributions:")
    for col in categorical_cols:
        counts = df[col].value_counts().to_dict()
        print(f"   - {col:18s}: {counts}")

def perform_eda_visualizations(df):
    print("\n" + "=" * 60)
    print("SECTION 2: GENERATING PRESENTATION-READY EDA VISUALIZATIONS")
    print("=" * 60)
    
    # 1. Target Price Distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(df['price'] / 1e5, kde=True, color="#2b5c8f", bins=30)
    median_val = df['price'].median() / 1e5
    mean_val = df['price'].mean() / 1e5
    plt.axvline(mean_val, color='red', linestyle='--', label=f'Mean: ₹{mean_val:.2f}L')
    plt.axvline(median_val, color='green', linestyle='-', label=f'Median: ₹{median_val:.2f}L')
    plt.title("Distribution of House Prices (in ₹ Lakhs)", fontsize=14, fontweight='bold')
    plt.xlabel("Price (₹ Lakhs)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.legend()
    save_path = os.path.join(PLOTS_DIR, "01_price_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] {save_path}")

    # 2. Correlation Heatmap of Numerical Features
    num_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(8, 6))
    corr = num_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, cbar=True, square=True)
    plt.title("Correlation Heatmap (Numerical Features)", fontsize=14, fontweight='bold')
    save_path = os.path.join(PLOTS_DIR, "02_correlation_heatmap.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] {save_path}")

    # 3. Price vs Area with Regression Trendline
    plt.figure(figsize=(9, 5))
    sns.regplot(x=df['area'], y=df['price'] / 1e5, scatter_kws={'alpha': 0.5, 'color': '#2b5c8f'}, line_kws={'color': '#e74c3c'})
    plt.title("House Price vs. Area (sq ft)", fontsize=14, fontweight='bold')
    plt.xlabel("Area (Square Feet)", fontsize=11)
    plt.ylabel("Price (₹ Lakhs)", fontsize=11)
    save_path = os.path.join(PLOTS_DIR, "03_price_vs_area.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] {save_path}")

    # 4. Price vs Bedrooms and Bathrooms
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(ax=axes[0], x='bedrooms', y=df['price'] / 1e5, data=df, hue='bedrooms', palette='Blues', legend=False)
    axes[0].set_title("Price vs. Bedrooms", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Bedrooms", fontsize=11)
    axes[0].set_ylabel("Price (₹ Lakhs)", fontsize=11)

    sns.boxplot(ax=axes[1], x='bathrooms', y=df['price'] / 1e5, data=df, hue='bathrooms', palette='Greens', legend=False)
    axes[1].set_title("Price vs. Bathrooms", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Bathrooms", fontsize=11)
    axes[1].set_ylabel("Price (₹ Lakhs)", fontsize=11)
    save_path = os.path.join(PLOTS_DIR, "04_price_by_bedrooms_bathrooms.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] {save_path}")

    # 5. Price Distribution by Furnishing Status
    plt.figure(figsize=(8, 5))
    order = ['unfurnished', 'semi-furnished', 'furnished']
    sns.boxplot(x='furnishingstatus', y=df['price'] / 1e5, data=df, order=order, hue='furnishingstatus', palette='Set2', legend=False)
    plt.title("Price Distribution by Furnishing Status", fontsize=14, fontweight='bold')
    plt.xlabel("Furnishing Status", fontsize=11)
    plt.ylabel("Price (₹ Lakhs)", fontsize=11)
    save_path = os.path.join(PLOTS_DIR, "05_price_by_furnishing_status.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] {save_path}")

    # 6. Key Binary Amenities vs Price
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    amenities = [('airconditioning', 'Air Conditioning'), ('prefarea', 'Preferred Area'),
                 ('mainroad', 'Main Road Access'), ('basement', 'Basement')]
    
    for ax, (col, title) in zip(axes.flatten(), amenities):
        sns.boxplot(ax=ax, x=col, y=df['price'] / 1e5, data=df, hue=col, palette='Pastel1', legend=False)
        ax.set_title(f"Price Impact of {title}", fontsize=12, fontweight='bold')
        ax.set_xlabel(title, fontsize=10)
        ax.set_ylabel("Price (₹ Lakhs)", fontsize=10)
        
    save_path = os.path.join(PLOTS_DIR, "06_amenities_impact_boxplots.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] {save_path}")

    # 7. Boxplots for Numerical Features (Outlier Inspection)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    num_features = ['area', 'bedrooms', 'bathrooms']
    for ax, col in zip(axes, num_features):
        sns.boxplot(ax=ax, y=df[col], color='#85c1e9')
        ax.set_title(f"Outlier Spread: {col.capitalize()}", fontsize=12, fontweight='bold')
        ax.set_ylabel(col.capitalize(), fontsize=10)
    save_path = os.path.join(PLOTS_DIR, "07_numerical_outliers.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[Saved] {save_path}")
    
    print("\nAll 7 presentation-quality EDA figures generated successfully!")

if __name__ == "__main__":
    housing_df = load_data()
    perform_data_understanding(housing_df)
    perform_eda_visualizations(housing_df)
