# ACADEMIC PROJECT REPORT

## TITLE: HOUSE PRICE PREDICTION WEB APPLICATION USING MACHINE LEARNING

---

### TABLE OF CONTENTS
- **CHAPTER 1** – INTRODUCTION
- **CHAPTER 2** – PROBLEM STATEMENT
- **CHAPTER 3** – OBJECTIVES
- **CHAPTER 4** – EXISTING SYSTEM
- **CHAPTER 5** – PROPOSED SYSTEM
- **CHAPTER 6** – TECHNOLOGIES USED
- **CHAPTER 7** – DATASET DESCRIPTION
- **CHAPTER 8** – DATA PREPROCESSING
- **CHAPTER 9** – EXPLORATORY DATA ANALYSIS
- **CHAPTER 10** – MACHINE LEARNING MODELS
- **CHAPTER 11** – MODEL EVALUATION
- **CHAPTER 12** – SYSTEM DESIGN
- **CHAPTER 13** – STREAMLIT IMPLEMENTATION
- **CHAPTER 14** – RESULTS & DISCUSSION
- **CHAPTER 15** – FUTURE ENHANCEMENTS
- **CHAPTER 16** – CONCLUSION
- **REFERENCES**

---

### CHAPTER 1 – INTRODUCTION

Real estate represents one of the largest capital investment sectors globally. Accurately determining the market valuation of residential property is of paramount interest to property buyers, mortgage lenders, institutional investors, and urban planners. Traditionally, real estate appraisal has depended on human expertise, historical offline registries, and ad-hoc comparable sales methods. However, manual appraisal methods are subjective, time-intensive, and prone to human cognitive bias.

The rapid maturation of Machine Learning (ML) techniques offers a powerful paradigm to solve this challenge. By training statistical regression algorithms on authentic historical housing transactions, machines can uncover multi-dimensional relationships between property attributes (such as square footage, room configurations, neighborhood desirability, and utilities) and transaction prices.

This project presents an end-to-end computational pipeline that acquires residential transaction data, cleans and standardizes the features, engineers domain-specific indicators, trains and benchmarks five distinct regression models, and persists the optimal model inside an interactive web dashboard powered by Streamlit.

---

### CHAPTER 2 – PROBLEM STATEMENT

Real estate markets suffer from widespread information asymmetry and valuation discrepancies. Conventional appraisal practices suffer from several core limitations:
1. **Subjective Valuation**: Different real estate brokers frequently provide substantially varying estimates for identical properties based on personal perception rather than quantitative metrics.
2. **Delayed Turnaround Time**: Comprehensive manual appraisals typically require days or weeks to physically inspect and cross-reference nearby transactions.
3. **Inability to Model Multi-Feature Interactions**: While humans can easily factor in square footage, assessing how the simultaneous combination of stories, parking spaces, central air conditioning, and furnishing condition affects pricing is difficult without algorithmic modeling.
4. **Lack of Computational Reproducibility**: Manual appraisals lack standardized audit trails, making it difficult for financial institutions and lending bodies to verify equitable market values.

Thus, there is a clear imperative to develop an automated, data-driven, and reproducible predictive system capable of providing instantaneous, explainable, and accurate real estate price estimates.

---

### CHAPTER 3 – OBJECTIVES

The primary objectives of this project are:
1. **Data Ingestion & Structural Audit**: Acquire a verified real-world housing dataset containing continuous and categorical attributes without missing values or duplicate distortions.
2. **Exploratory Data Analysis (EDA)**: Statistically analyze feature distributions, correlations, and outliers to identify key price determinants.
3. **Leak-Free Preprocessing Architecture**: Build an automated Scikit-Learn `ColumnTransformer` pipeline that fits scalers and one-hot encoders exclusively on training partitions to prevent data leakage.
4. **Feature Engineering**: Develop domain-grounded composite indicators (e.g., utility room counts, spatial density, and amenity scores) to enhance model predictive power.
5. **Multi-Algorithm Benchmarking**: Implement, train, and compare five diverse regression algorithms spanning linear baselines, regularized models, and tree ensemble architectures.
6. **Rigorous Out-of-Sample Evaluation**: Benchmark models using Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and the Coefficient of Determination ($R^2$) on held-out test data.
7. **Production Serialization**: Package the complete feature transformation and prediction pipeline into a single persistent artifact using Joblib.
8. **Interactive Web Dashboard**: Deploy an intuitive, accessible Streamlit web application featuring 1-click presets, valuation confidence bands ($\pm 1$ RMSE), and real-time "What-If" sensitivity calculators.

---

### CHAPTER 4 – EXISTING SYSTEM

The existing system for property price estimation primarily consists of:
1. **Manual Broker Consultations**: Homebuyers consult local brokers who quote prices based on recent neighborhood sales and subjective impressions.
2. **Static Web Listings**: Commercial property portals display asking prices set arbitrarily by sellers, which frequently differ from fair market transaction values.
3. **Rudimentary Spreadsheets**: Primitive appraisal formulas rely solely on a fixed price-per-square-foot calculation ($P = \text{Area} \times \text{Rate}$), ignoring critical differentiators like bathroom counts, road accessibility, and modern climate control amenities.

#### Disadvantages of Existing Systems:
- Prone to speculative price inflation and broker bias.
- Fails to capture non-linear interactions between luxury amenities.
- Completely opaque: provides no explainability or confidence intervals.

---

### CHAPTER 5 – PROPOSED SYSTEM

The proposed system replaces subjective estimates with an end-to-end Machine Learning pipeline.

#### Key Architectural Highlights:
1. **Automated End-to-End Pipeline**: Combines raw input processing, imputation, one-hot encoding, feature normalization, and regression modeling into a single Scikit-Learn pipeline.
2. **Zero Data Leakage**: Transformers strictly learn statistics from the 80% training set ($N = 436$) and apply them to unseen test data ($N = 109$) and production user inputs.
3. **Benchmarked Selection**: Rather than assuming a complex black-box model is superior, multiple algorithms are trained and evaluated against out-of-sample metrics.
4. **Confidence Interval Estimation**: Predictions include an expected valuation range based on test RMSE, giving users a realistic appraisal band.
5. **Actionable Sensitivity Analysis**: The system computes real-time marginal returns for upgrading specific amenities (e.g., adding AC or parking).

---

### CHAPTER 6 – TECHNOLOGIES USED

| Category | Technology | Version | Purpose in Project |
| :--- | :--- | :--- | :--- |
| **Language** | Python | 3.14 (64-bit) | Core programming language |
| **Data Processing** | Pandas | 3.0.6 | Data ingestion, dataframe manipulation, statistical audits |
| **Numerical Computation**| NumPy | 2.5.3 | Vectorized array operations and metric calculations |
| **Machine Learning** | Scikit-Learn | 1.9.1 | Preprocessing pipelines, regression algorithms, model metrics |
| **Serialization** | Joblib | 1.6.0 | Serializing and deserializing trained model pipelines |
| **Visualization** | Matplotlib & Seaborn | 3.11.2 / 0.13.2 | Generating presentation-quality EDA and diagnostic charts |
| **Web Dashboard** | Streamlit | 1.65.0 | Interactive web interface and responsive widgets |

---

### CHAPTER 7 – DATASET DESCRIPTION

The system utilizes the verified **Housing Prices Dataset** ([`data/Housing.csv`](file:///c:/Users/vinith/Desktop/ML%20PROJECT%20PBL/data/Housing.csv)).

- **Total Observations**: 545 properties
- **Total Variables**: 13 (1 Target, 12 Predictors)
- **Target Variable**: `price` (Continuous integer representing property sale value in INR)

#### Predictor Variables Breakdown:
1. `area`: Plot area in square feet (Continuous, Range: 1,650 to 16,200 sq ft)
2. `bedrooms`: Total bedroom count (Discrete, Range: 1 to 6)
3. `bathrooms`: Total bathroom count (Discrete, Range: 1 to 4)
4. `stories`: Number of property floors (Discrete, Range: 1 to 4)
5. `mainroad`: Property connected directly to main road (`yes` / `no`)
6. `guestroom`: Dedicated guest room present (`yes` / `no`)
7. `basement`: Property has a basement (`yes` / `no`)
8. `hotwaterheating`: Centralized water heating / geyser installed (`yes` / `no`)
9. `airconditioning`: Central AC system installed (`yes` / `no`)
10. `parking`: Number of dedicated parking spots (Discrete, Range: 0 to 3)
11. `prefarea`: Located in a prime/preferred residential area (`yes` / `no`)
12. `furnishingstatus`: Furnishing condition (`furnished`, `semi-furnished`, `unfurnished`)

#### Data Quality Audit:
- Missing Value Count: **0** across all 13 columns.
- Duplicate Record Count: **0**.

---

### CHAPTER 8 – DATA PREPROCESSING

#### 8.1 Partitioning Strategy
The dataset was partitioned using an 80:20 train-test split with fixed `random_state=42`:
- **Training Set**: 436 properties (80%)
- **Testing Set**: 109 properties (20%)
- Index overlap audit confirmed **0 overlapping samples**.

#### 8.2 Preprocessing Transformers
To guarantee consistent transformations between training and live inference, transformations were encapsulated within a Scikit-Learn `ColumnTransformer`:
- **Numerical Pipeline**:
  - `SimpleImputer(strategy='median')`: Safe imputation against future missing values.
  - `StandardScaler()`: Standardizes variables to mean $\mu = 0$ and standard deviation $\sigma = 1$:
    $$z = \frac{x - \mu}{\sigma}$$
- **Categorical Pipeline**:
  - `SimpleImputer(strategy='most_frequent')`: Imputes mode category.
  - `OneHotEncoder(drop='first', sparse_output=False)`: Encodes categorical levels into binary flags while dropping the first level to avoid the dummy variable trap (multicollinearity).

#### 8.3 Anti-Data Leakage Enforcement
All transformer parameters ($\mu$ and $\sigma$ for scaling; category dictionaries for one-hot encoding) were fitted **strictly on `X_train`**. Unseen test records and production web inputs are strictly transformed using the parameters learned from the training set.

---

### CHAPTER 9 – EXPLORATORY DATA ANALYSIS (EDA)

Exploratory data analysis yielded key quantitative findings:

1. **Target Distribution**:
   - The target price is right-skewed with a mean of ₹47,66,729 and a median of ₹43,40,000.
   - The interquartile range spans from ₹34.30 Lakhs to ₹57.40 Lakhs.
2. **Correlation Analysis**:
   - `area` exhibits the highest positive linear correlation with selling price ($r = 0.53$).
   - `bathrooms` follows closely ($r = 0.52$), demonstrating that bathroom count is a stronger price driver than bedrooms ($r = 0.37$).
   - `stories` exhibits a moderate correlation of $r = 0.42$.
3. **Furnishing Status Impact**:
   - Median selling prices follow a strict hierarchy: **Furnished > Semi-Furnished > Unfurnished**, validating the inclusion of furnishing status in the model.
4. **Binary Amenities Valuation**:
   - Central Air Conditioning and Preferred Area location provide the largest upward shifts in median sale price.

---

### CHAPTER 10 – MACHINE LEARNING MODELS

Five diverse regression algorithms were evaluated:

1. **Multiple Linear Regression (OLS)**:
   Models price as a linear combination of standardized features:
   $$\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j X_j$$
   Optimizes Ordinary Least Squares minimizing $\sum (y_i - \hat{y}_i)^2$.

2. **Ridge Regression (L2 Regularization)**:
   Adds an L2 penalty on coefficient magnitudes to stabilize collinearity:
   $$\mathcal{L}_{\text{Ridge}} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p}\beta_j^2$$

3. **Decision Tree Regressor (CART)**:
   Recursively partitions the feature space into orthogonal hyper-rectangles minimizing mean squared error variance in leaf nodes.

4. **Random Forest Regressor**:
   Ensemble of 100 decorrelated decision trees trained on bootstrap samples of the training data. Aggregates individual tree predictions via averaging to reduce model variance.

5. **Gradient Boosting Regressor**:
   Sequential boosting ensemble that iteratively fits decision trees to the pseudo-residuals of preceding estimators using gradient descent optimization.

---

### CHAPTER 11 – MODEL EVALUATION

Models were evaluated on the held-out 20% test partition ($N = 109$) using four standard regression metrics:

1. **Mean Absolute Error (MAE)**:
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
2. **Mean Squared Error (MSE)**:
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
3. **Root Mean Squared Error (RMSE)**:
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
4. **Coefficient of Determination ($R^2$ Score)**:
   $$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$

#### Empirical Test Results:
| Model Name | MAE (INR) | MSE ($\text{INR}^2$) | RMSE (INR) | $R^2$ Score | Overfitting Gap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | **₹ 9,68,362** | **$1.75 \times 10^{12}$** | **₹ 13,21,640** | **0.6544** | **+0.0332** |
| **Ridge Regression** | ₹ 9,68,405 | $1.75 \times 10^{12}$ | ₹ 13,22,325 | 0.6541 | +0.0335 |
| **Gradient Boosting** | ₹ 9,90,588 | $1.91 \times 10^{12}$ | ₹ 13,80,219 | 0.6231 | +0.2367 |
| **Random Forest** | ₹ 10,12,842 | $1.94 \times 10^{12}$ | ₹ 13,93,060 | 0.6161 | +0.3079 |
| **Decision Tree** | ₹ 11,23,483 | $2.39 \times 10^{12}$ | ₹ 15,45,243 | 0.5276 | +0.2418 |

#### Scientific Discussion:
- Multiple Linear Regression achieved the top $R^2$ (0.6544) and lowest RMSE (₹13.21 Lakhs).
- Tree ensembles overfit the training set ($R^2 > 0.92$), leading to higher out-of-sample variance on this 545-record dataset.
- Linear Regression demonstrated remarkable stability, with an out-of-sample generalization gap of only **0.0332**.

---

### CHAPTER 12 – SYSTEM DESIGN

#### 12.1 System Architecture Diagram
```text
┌─────────────────────────────────────────────────────────────┐
│                    User Client Layer                        │
│         Web Browser: Desktop / Tablet / Mobile UI           │
└──────────────────────────────┬──────────────────────────────┘
                               │ HTTP / WebSocket
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 Streamlit Presentation Layer                │
│   - Sliders, Dropdowns, One-Click Presets                   │
│   - Input Validation & Formatting                           │
└──────────────────────────────┬──────────────────────────────┘
                               │ Pandas DataFrame
                               ▼
┌─────────────────────────────────────────────────────────────┐
│              Scikit-Learn ML Pipeline Engine                │
│                                                             │
│   1. Feature Engineering Transformer:                       │
│      total_rooms, area_per_bedroom, amenities_score         │
│                                                             │
│   2. ColumnTransformer Preprocessor:                        │
│      StandardScaler (8 num) + OneHotEncoder (7 cat)         │
│                                                             │
│   3. Champion Multiple Linear Regressor                     │
└──────────────────────────────┬──────────────────────────────┘
                               │ Numeric Prediction (INR)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 Response Presentation Layer                 │
│   - Point Estimate in ₹ Lakhs / ₹ Crores                    │
│   - Confidence Valuation Band (± 1 RMSE)                    │
│   - Marginal "What-If" Sensitivity Deltas                   │
└─────────────────────────────────────────────────────────────┘
```

#### 12.2 Component Descriptions:
1. **User Client Layer**: Standard browser interface enabling easy parameter selection.
2. **Streamlit Presentation Layer**: Validates inputs, handles edge cases, and converts user selections into a DataFrame matching the model's schema.
3. **Pipeline Engine**: Deserialized `house_price_model.pkl` pipeline that transforms raw input and computes the model dot product in real time.
4. **Response Presentation Layer**: Formats raw numerical floats into human-readable Indian currency units with confidence ranges.

---

### CHAPTER 13 – STREAMLIT IMPLEMENTATION

The application is implemented in [`app.py`](file:///c:/Users/vinith/Desktop/ML%20PROJECT%20PBL/app.py) with the following modules:
1. **House Price Predictor**: Interactive input form with 1-click presets (`Suburban Home`, `Executive Villa`, `Starter Flat`), real-time prediction, $\pm 1$ RMSE valuation bands, and "What-If" sensitivity metrics.
2. **Dataset & EDA Insights**: Interactive tabular dataset view, descriptive statistical tables, and high-resolution chart galleries.
3. **Model Performance Benchmark**: Dynamic metrics comparison table, residual error charts, and actual vs predicted plots.
4. **How the Prediction Works**: Architecture flowcharts and mathematical formulas explaining model inference.
5. **Viva Reference & Q&A**: Five core oral defense questions with concise answers.

---

### CHAPTER 14 – RESULTS & DISCUSSION

1. **Predictive Capability**: The champion Linear Regression Pipeline explains **65.44%** of real estate price variance on held-out test data.
2. **Error Performance**: The model achieves an average absolute prediction error of **₹9.68 Lakhs** (MAE) and an RMSE of **₹13.21 Lakhs**.
3. **Inference Latency**: Real-time predictions execute in under **15 milliseconds**, enabling instant feedback inside the Streamlit web application.
4. **Model Robustness**: Roundtrip automated testing confirmed zero NaN predictions, positive output enforcement, and price monotonicity (larger, better-equipped homes consistently command higher valuations).

---

### CHAPTER 15 – FUTURE ENHANCEMENTS

1. **Geospatial Coordinate Mapping**: Incorporating latitude/longitude coordinates to model hyper-local neighborhood factors using interactive Leaflet/Folium heatmaps.
2. **Macroeconomic Indicators**: Feeding inflation rates, interest rates, and local construction cost indices into model training.
3. **Computer Vision Integration**: Utilizing Convolutional Neural Networks (CNNs) to analyze interior and exterior property photographs for automated architectural appraisal.
4. **Cloud Container Deployment**: Packaging the application into a Docker container and deploying to AWS ECS or Google Cloud Run for public accessibility.

---

### CHAPTER 16 – CONCLUSION

This academic project delivers an end-to-end Machine Learning real estate valuation system. By moving from data audit and leak-free preprocessing through feature engineering, multi-model benchmarking, and web deployment, the system addresses the subjectivity of traditional appraisal methods. 

The resulting application achieves an out-of-sample $R^2$ of **0.6544**, maintains minimal overfitting ($\Delta R^2 = 0.0332$), and provides an intuitive, explainable, and presentation-ready Streamlit dashboard for real-time inference.

---

### REFERENCES
1. Harrison, D., & Rubinfeld, D. L. (1978). *Hedonic housing prices and the demand for clean air*. Journal of Environmental Economics and Management, 5(1), 81-102.
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825-2830.
3. McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th Python in Science Conference, 51-56.
4. Streamlit Documentation (2024). *The Streamlit Library: A faster way to build and share data apps*. https://docs.streamlit.io.
