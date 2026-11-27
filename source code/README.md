# 🏠 House Price Prediction Web Application Using Machine Learning

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.14-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn%201.9-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit%201.65-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, production-grade Machine Learning academic project designed for residential real estate price estimation. The system features rigorous exploratory data analysis, anti-leakage preprocessing pipelines, multi-algorithm benchmarking, model persistence, and an interactive Streamlit web dashboard.

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Objectives](#-objectives)
4. [Key Features](#-key-features)
5. [Technologies & Libraries Used](#-technologies--libraries-used)
6. [Dataset Description](#-dataset-description)
7. [System Workflow & Flowchart](#-system-workflow--flowchart)
8. [Data Preprocessing Pipeline](#-data-preprocessing-pipeline)
9. [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
10. [Machine Learning Algorithms Benchmarked](#-machine-learning-algorithms-benchmarked)
11. [Model Evaluation & Comparative Analysis](#-model-evaluation--comparative-analysis)
12. [Champion Model Selection](#-champion-model-selection)
13. [System Architecture](#-system-architecture)
14. [Project Folder Structure](#-project-folder-structure)
15. [Installation & How to Run](#-installation--how-to-run)
16. [Web Application Interface](#-web-application-interface)
17. [Future Enhancements](#-future-enhancements)
18. [Conclusion](#-conclusion)

---

## 📌 1. Project Overview
Estimating property market value is a complex regression challenge influenced by spatial dimensions, structural configurations, location desirability, and modern amenities. This project delivers a transparent, data-driven machine learning system that automates residential valuation, providing homebuyers, real estate appraisers, and financial institutions with accurate, instantaneous predictions accompanied by statistical confidence intervals.

---

## 🎯 2. Problem Statement
Traditional real estate appraisal relies heavily on subjective manual estimates and fragmented local agent insights. This leads to inconsistent valuations, information asymmetry, and extended transaction cycles. A scalable, automated, and explainable computational model is needed to determine equitable property valuations grounded strictly in verifiable architectural and environmental parameters.

---

## 🚀 3. Objectives
1. Acquire and audit an authentic housing price benchmark dataset.
2. Conduct statistical exploratory data analysis to uncover valuation drivers.
3. Build a leak-free preprocessing and feature engineering pipeline using Scikit-Learn.
4. Train and benchmark five diverse regression algorithms.
5. Rigorously evaluate models using MAE, MSE, RMSE, and $R^2$ scores on held-out test data.
6. Serialize the production pipeline with Joblib.
7. Deploy an interactive, presentation-ready Streamlit web application.

---

## ✨ 4. Key Features
- **1-Click Property Presets**: Instant loading of realistic scenarios (Suburban Home, Executive Villa, Starter Flat).
- **Dual Output Valuation**: Displayed in readable Indian units (₹ Lakhs / ₹ Crores) with exact rupee precision.
- **Statistical Valuation Bands**: Expected range computed from $\pm 1$ Test RMSE.
- **Dynamic Sensitivity Analysis ("What-If?")**: Real-time marginal price impact of adding AC, parking spots, or furnishing.
- **Embedded Visual Analytics Gallery**: 10 high-resolution diagnostic charts built into the web UI.
- **Viva Preparation Suite**: In-app collapsible examiner Q&A covering core ML concepts.

---

## 🛠️ 5. Technologies & Libraries Used
- **Language**: Python 3.14 (fully compatible with 3.10+)
- **Data Manipulation**: `pandas` (v3.0.6), `numpy` (v2.5.3)
- **Machine Learning**: `scikit-learn` (v1.9.1)
- **Model Serialization**: `joblib` (v1.6.0)
- **Data Visualization**: `matplotlib` (v3.11.2), `seaborn` (v0.13.2)
- **Web Application**: `streamlit` (v1.65.0)

---

## 📊 6. Dataset Description
The model is trained on the authentic **Housing Prices Dataset** ([`data/Housing.csv`](file:///c:/Users/vinith/Desktop/ML%20PROJECT%20PBL/data/Housing.csv)):
- **Total Records**: 545 residential properties.
- **Target Variable**: `price` (Continuous integer in INR).
- **Numerical Features (5)**: `area`, `bedrooms`, `bathrooms`, `stories`, `parking`.
- **Binary Categorical Features (6)**: `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`.
- **Ordinal Categorical Feature (1)**: `furnishingstatus` (`unfurnished`, `semi-furnished`, `furnished`).
- **Data Quality**: 0 missing values, 0 duplicate records.

---

## 🔄 7. System Workflow & Flowchart

```text
Start
  ↓
Load Housing Dataset (545 rows)
  ↓
Exploratory Data Analysis (7 figures)
  ↓
Feature Engineering (total_rooms, area_per_bedroom, amenities_score)
  ↓
Train-Test Split (80% Train, 20% Test, random_state=42)
  ↓
Fit ColumnTransformer on X_train (StandardScaler + OneHotEncoder)
  ↓
Train Multiple Models (Linear, Ridge, Decision Tree, Random Forest, Gradient Boosting)
  ↓
Evaluate Out-of-Sample Performance (MAE, RMSE, R²)
  ↓
Hyperparameter Tuning (GridSearchCV 5-Fold)
  ↓
Select Best Model (Multiple Linear Regression, R² = 0.6544)
  ↓
Serialize Full Pipeline (models/house_price_model.pkl)
  ↓
Launch Streamlit Web App (app.py)
  ↓
User Inputs Property Attributes
  ↓
Real-Time Prediction & Sensitivity Breakdown
  ↓
End
```

---

## ⚙️ 8. Data Preprocessing Pipeline
To guarantee **zero data leakage**, all transformers are fitted strictly on `X_train` (436 samples):
1. **Numerical Pipeline**:
   - `SimpleImputer(strategy='median')`: Imputes potential missing values.
   - `StandardScaler()`: Normalizes features to $\mu = 0, \sigma = 1$.
2. **Categorical Pipeline**:
   - `SimpleImputer(strategy='most_frequent')`: Imputes mode category.
   - `OneHotEncoder(drop='first', handle_unknown='ignore')`: Prevents the Dummy Variable Trap.
3. **Pipeline Integration**: Bundled into a unified Scikit-Learn `ColumnTransformer`.

---

## 📈 9. Exploratory Data Analysis (EDA)
Key findings from EDA charts in `eda_plots/`:
1. **Price Distribution**: Moderately right-skewed with median ₹43.40L and mean ₹47.67L.
2. **Area Correlation**: Plot area exhibits the strongest positive correlation with price ($r = 0.53$).
3. **Bathroom Premium**: Bathrooms show a substantial correlation ($r = 0.52$), more impactful than additional bedrooms ($r = 0.37$).
4. **Amenities Impact**: Central AC and preferred neighborhood location command the highest valuation shift.

---

## 🤖 10. Machine Learning Algorithms Benchmarked
Five diverse regressors were trained on identical training folds:
1. **Multiple Linear Regression (OLS)**
2. **Ridge Regression (L2 Regularization)**
3. **Decision Tree Regressor (CART)**
4. **Random Forest Regressor (Bagging Ensemble)**
5. **Gradient Boosting Regressor (Boosting Ensemble)**

---

## 📊 11. Model Evaluation & Comparative Analysis

All metrics below reflect **actual, un-fabricated test performance** on the 109 held-out test houses:

| Model | MAE (Mean Absolute Error) | MSE (Mean Squared Error) | RMSE (Root Mean Squared Error) | $R^2$ Score | Overfitting Gap ($\text{Train } R^2 - \text{Test } R^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | **₹9,68,362** | **$1.75 \times 10^{12}$** | **₹13,21,640** | **0.6544** | **+0.0332 (Stable)** |
| **Ridge Regression** | ₹9,68,405 | $1.75 \times 10^{12}$ | ₹13,22,325 | 0.6541 | +0.0335 (Stable) |
| **Gradient Boosting** | ₹9,90,588 | $1.91 \times 10^{12}$ | ₹13,80,219 | 0.6231 | +0.2367 (Mild Overfit) |
| **Random Forest** | ₹10,12,842 | $1.94 \times 10^{12}$ | ₹13,93,060 | 0.6161 | +0.3079 (Overfit) |
| **Decision Tree** | ₹11,23,483 | $2.39 \times 10^{12}$ | ₹15,45,243 | 0.5276 | +0.2418 (High Variance) |

---

## 🏆 12. Champion Model Selection
**Multiple Linear Regression** was chosen as the champion production estimator:
- **Highest Test $R^2$ (0.6544)**: Captures 65.44% of price variance on unseen homes.
- **Lowest Test RMSE (₹13,21,640)**: Tightest error dispersion.
- **Superior Generalization**: Unlike Random Forest (which memorized the training set with Train $R^2 = 0.9240$), Linear Regression maintained a minimal generalization gap of only **0.0332**.

---

## 🏛️ 13. System Architecture

```text
User Web Browser (Streamlit Frontend)
                 │
                 ▼
     [app.py - Input Form & Presets]
                 │
                 ▼
┌──────────────────────────────────────────────────────────┐
│              Backend Scikit-Learn Pipeline               │
│                                                          │
│  1. FunctionTransformer: add_engineered_features         │
│  2. ColumnTransformer: StandardScaler + OneHotEncoder    │
│  3. LinearRegression: y = wX + b                         │
└──────────────────────────────────────────────────────────┘
                 │
                 ▼
     Real-Time Valuation Display & What-If Analysis
```

---

## 📁 14. Project Folder Structure

```text
ML PROJECT PBL/
│
├── .venv/                      # Isolated Virtual Environment
├── data/
│   └── Housing.csv             # Cleaned housing dataset (545 rows)
├── eda_plots/                  # 10 Generated presentation-quality charts (.png)
├── models/
│   ├── house_price_model.pkl   # Serialized end-to-end Pipeline
│   ├── preprocessor.pkl        # Standalone fitted preprocessor
│   ├── model_metadata.json     # JSON training records & metrics
│   └── model_comparison.csv   # Out-of-sample benchmark metrics table
├── notebooks/
│   └── house_price_prediction.ipynb # Interactive exploration notebook
├── src/
│   ├── feature_engineering.py  # Domain feature engineering module
│   ├── preprocessing.py        # ColumnTransformer definition
│   ├── split_data.py           # Train-test partition audit
│   ├── models_trainer.py       # Multi-model training engine
│   ├── evaluate_models.py      # Benchmark calculation & plots
│   └── hyperparameter_tuning.py# GridSearchCV tuning module
├── train.py                    # Root Backend training script
├── eda.py                      # Standalone EDA generator script
├── app.py                      # Production Streamlit Web Dashboard
├── test_suite.py               # Automated integration test suite
├── PROJECT_REPORT.md           # 16-Chapter University Academic Report
├── requirements.txt            # Project dependencies list
├── .gitignore                  # Git ignore definitions
└── README.md                   # Complete documentation
```

---

## 💻 15. Installation & How to Run

### Step 1: Clone or Open Workspace
```bash
cd "ML PROJECT PBL"
```

### Step 2: Activate Virtual Environment
```powershell
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Run Backend Training
```powershell
python train.py
```

### Step 5: Launch Streamlit Web Application
```powershell
streamlit run app.py
```
Access the application in your browser at `http://localhost:8501`.

### Step 6: Run Automated Integration Tests
```powershell
python test_suite.py
```

---

## 🖼️ 16. Web Application Modules
1. **🏠 House Price Predictor**: Interactive sliders, 1-click presets, dynamic confidence range ($\pm 1$ RMSE), and What-If marginal value analysis.
2. **📊 Dataset & EDA Insights**: Interactive tabular preview, statistical distributions, and embedded charts.
3. **📈 Model Performance Benchmark**: Comparative metrics table, R² vs RMSE plots, actual vs predicted scatter plots.
4. **🧠 How the Prediction Works**: Architecture diagram and mathematical formulation.
5. **ℹ️ Viva Reference & Q&A**: Five core viva questions with examiner-ready explanations.

---

## 🔮 17. Future Enhancements
- **Geospatial Mapping**: Integration of real latitude/longitude coordinates with Folium/Leaflet.
- **Time-Series Macro Factors**: Incorporating prevailing bank interest rates and inflation indices.
- **Image Valuation**: Multimodal neural networks evaluating property facade and interior photos.
- **Cloud Deployment**: Containerization with Docker and deployment on Streamlit Community Cloud or AWS ECS.

---

## 🏁 18. Conclusion
This project successfully demonstrates an end-to-end machine learning engineering workflow for real estate valuation. By coupling robust feature engineering and leak-free preprocessing with multiple regression algorithms, the resulting system achieves an $R^2$ of **0.6544** on unseen test data and delivers an intuitive, presentation-ready web application for real-time inference.
