# Global Carbon Emissions & Energy Transition: End-to-End Machine Learning Pipeline

An enterprise-grade, fully reproducible Data Science and Machine Learning project analyzing global power sector greenhouse gas emissions, fuel generation sources, and grid carbon intensity across **220 sovereign countries** from **2000 to 2024**.

---

## 📌 Project Highlights
- **100% Python-Native & Modular**: Clean separation across specialized script modules for loading, EDA, preprocessing, feature engineering, regression, classification, diagnostics, and reporting.
- **Zero Power BI Dependency**: Visualizations, metrics dashboards, and executive reports are generated automatically using `matplotlib`, `seaborn`, Markdown, and standalone responsive HTML.
- **Dual Machine Learning Formulation**:
  1. **Continuous Regression**: Predicting absolute annual greenhouse gas emissions (`greenhouse_gas_emissions`, MtCO2e) with regularized linear models, Random Forest, and HistGradientBoosting ($R^2 > 0.99$).
  2. **Risk Classification**: Classifying sovereign power grids into High-Carbon Intensity ($\ge 450 \text{ gCO}_2/\text{kWh}$) vs. Low/Moderate Intensity with **ROC-AUC = 0.9976** and **97.0% Accuracy**.
- **Out-of-Time Temporal Generalization**: Tested on unseen post-2020 data (2020–2024) after training on 2000–2019 to prevent lookahead data leakage and ensure real-world forecasting robustness.

---

## 📁 Repository Structure

```text
CSE 235/
│
├── Global commsion data set.csv            # Raw Global Emissions & Energy Dataset (23,232 rows, 130 cols)
│
├── 📊 PART 1: ALL DATA ANALYTICS & EDA:
│   ├── 01_Data_Analytics.ipynb            # Jupyter Notebook: Data profiling, hygiene, & all 12 EDA plots embedded
│   
│
├── 🤖 PART 2: ALL MACHINE LEARNING & DIAGNOSTICS:
│   ├── 02_Machine_Learning.ipynb          # Jupyter Notebook: Regression, classification, & all 6 ML plots embedded
│  
│
├── 🌐 STREAMLIT INTERACTIVE DASHBOARD:
│   └── app.py                             # Full-featured Streamlit interactive web platform (Plotly + ML Simulator)
│
├── 📁 outputs/                             # Generated pipeline artifacts
│   ├── plots/                             # All 15 high-resolution (300 DPI) publication-grade figures
│   ├── models/                            # Serialized .joblib models (Ridge, Lasso, RF, HistGB, Scaler)
│   ├── data/                              # Cleaned, partitioned train/test CSV feature sets
│   ├── metrics/                           # Performance benchmark summaries (CSV & JSON)
│   └── reports/                           # Executive Markdown report & interactive HTML dashboard
│
├── 📁 extra/                              # Auxiliary sub-step files & builder utilities
│   ├── 01_data_loading_inspection.ipynb / .py
│   ├── 02_eda_visualization.ipynb / .py
│   ├── 03_data_preprocessing.ipynb / .py
│   ├── 04_feature_engineering.ipynb / .py
│   ├── 05_train_regression.ipynb / .py
│   ├── 06_train_classification.ipynb / .py
│   ├── 07_model_evaluation_diagnostics.ipynb / .py
│   ├── 08_generate_insights_report.ipynb / .py
│   └── Global_Emissions_EDA_and_ML_Pipeline.ipynb
│
├── config.py                              # Centralized configuration schema
├── utils.py                               # Reusable utility functions
└── README.md                              # Full architectural documentation
```

---

## 🚀 How to Run

### Option 1: Interactive Streamlit Web Dashboard (Recommended)
Launch the modern, responsive web application featuring live scenario forecasting, country-level deep dives, interactive Plotly charts, and model risk evaluators:
```powershell
python -m streamlit run app.py
```
*(or `streamlit run app.py` if your Scripts directory is on PATH)*
*Access the local dashboard in your browser at: [http://localhost:8501](http://localhost:8501/)*

### Option 2: Jupyter Notebooks (Visual & Interactive)
- Open [`01_Data_Analytics.ipynb`](file:///c:/Users/Lenovo/OneDrive/Desktop/CSE%20235/01_Data_Analytics.ipynb) to inspect all data ingestion, profiling, cleaning, feature engineering, and view all **12 analytical visualizations pre-rendered** (with direct matplotlib/seaborn dataset code).
- Open [`02_Machine_Learning.ipynb`](file:///c:/Users/Lenovo/OneDrive/Desktop/CSE%20235/02_Machine_Learning.ipynb) to inspect regression modeling, classification modeling, cross-validation tables, and view all **6 diagnostic visualizations pre-rendered** (with direct model evaluation code).

### Option 3: Standalone Python Scripts (Terminal Execution)
Run Part 1 (Data Analytics):
```powershell
python 01_Data_Analytics.py
```
Run Part 2 (Machine Learning):
```powershell
python 02_Machine_Learning.py
```

---

## 🔬 Step-by-Step Breakdown

### 1. `01_data_loading_inspection.py`
- Inspects dataset dimensions ($23,232 \times 130$).
- Segregates **220 sovereign countries** (with ISO-3 codes) from **94 regional/organizational aggregates** (e.g., ASEAN, Africa EIA) to prevent double counting.
- Audits missingness across all 130 columns and exports `missing_values_audit.csv` and `data_profile_summary.json`.

### 2. `02_eda_visualization.py`
Generates 9 in-depth visual analyses saved in `outputs/plots/`:
- `01_missing_data_profile.png`: Completeness rates for essential power variables.
- `02_global_emissions_trajectory.png`: Global annual power sector GHG trajectory (2000–2024), highlighting the 2008 financial crisis and 2020 COVID shock.
- `03_top20_emitting_countries.png`: Top 20 emitting nations (China, USA, India, etc.).
- `04_electricity_generation_by_source_stacked.png`: Global electricity generation fuel mix evolution (Coal, Gas, Oil, Hydro, Nuclear, Wind, Solar, Bioenergy).
- `05_carbon_intensity_distribution.png`: Density distribution of grid carbon intensity with policy benchmark lines.
- `06_correlation_heatmap.png`: Pearson correlation matrix across generation and emissions.
- `07_fossil_vs_emissions_scatter.png`: Log-log scatter plot of fossil electricity generation vs. emissions colored by renewable share.
- `08_renewable_share_vs_carbon_intensity.png`: Empirical decarbonization curve showing rapid drop in carbon intensity as renewable penetration exceeds 40%.
- `09_per_capita_emissions_vs_electricity.png`: Per-capita consumption vs. carbon footprint across major economies.

### 3. `03_data_preprocessing.py`
- Filters sovereign country observations (5,150 country-year records).
- Applies **domain-specific imputation**: missing fuel generation values are imputed with `0.0` (absence of generation), while macro demand features use country-level longitudinal ffill/bfill followed by global median.
- Partitions the dataset using a **temporal out-of-time split**:
  - **Train Set (2000–2019)**: 4,250 records (82.5%)
  - **Test Set (2020–2024)**: 900 records (17.5%)

### 4. `04_feature_engineering.py`
Constructs 12 domain-specific indicators, bringing the total feature count to 55:
- `renewable_to_fossil_ratio`: Clean energy relative to fossil fuel generation.
- `clean_power_share`: Total non-emitting share (Renewables + Nuclear).
- `solar_wind_share`: Variable renewable energy (VRE) penetration.
- `coal_to_gas_ratio`: Carbon-heavy coal vs. lower-emission natural gas.
- `net_import_share`: Net electricity import dependency.
- Log transforms for right-skewed scale features (`log_population`, `log_fossil_elec`, `log_elec_generation`).
- Fits a leakage-free `RobustScaler` on training features and evaluates feature predictive capacity via **Mutual Information**.

### 5. `05_train_regression.py`
Trains 5 regression models on power sector emissions (`greenhouse_gas_emissions` in MtCO2e):
1. **Dummy Baseline** (Mean strategy)
2. **Ridge Regression** ($L_2$ regularized linear)
3. **Lasso Regression** ($L_1$ regularized linear)
4. **Random Forest Regressor** (100 estimators, max depth 16)
5. **HistGradientBoosting Regressor** (Modern histogram gradient boosting)

### 6. `06_train_classification.py`
Trains 4 classification models to predict whether a national grid is carbon-intensive ($\ge 450 \text{ gCO}_2/\text{kWh}$):
1. **Dummy Baseline** (Most frequent class)
2. **Logistic Regression** ($L_2$ regularized)
3. **Random Forest Classifier** (100 estimators, max depth 12)
4. **HistGradientBoosting Classifier** (150 iterations, learning rate 0.08)

### 7. `07_model_evaluation_diagnostics.py`
Generates 6 advanced diagnostic plots:
- `10_regression_actual_vs_predicted.png`: Calibration plot showing predictions across 4 orders of magnitude against the ideal line ($y = x$).
- `11_regression_residual_diagnostics.png`: 4-way diagnostic panel (Homoscedasticity, Normality KDE, Normal Q-Q plot, and Absolute Error Dispersion).
- `12_regression_feature_importance.png`: Top 15 regression feature importances.
- `13_classification_confusion_matrices.png`: Side-by-side confusion matrices on unseen test data.
- `14_classification_roc_and_pr_curves.png`: ROC and Precision-Recall diagnostic curves across all classifiers.
- `15_cross_validation_model_comparison.png`: Generalization bar charts comparing 5-Fold CV against Out-of-Time Test scores.

### 8. `08_generate_insights_report.py`
- Compiles `outputs/reports/Executive_EDA_and_ML_Report.md`.
- Builds a standalone, interactive, responsive HTML dashboard `outputs/reports/interactive_dashboard.html` that can be viewed in any web browser without server setup or Power BI.

---

## 📊 Benchmark Results

### Regression Models (Target: `greenhouse_gas_emissions` in MtCO2e)
*Evaluated on the Out-of-Time Test Set (2020–2024)*

| Model | 5-Fold CV $R^2$ | Test $R^2$ | Test RMSE (MtCO2e) | Test MAE (MtCO2e) | Test MedAE (MtCO2e) |
|---|---|---|---|---|---|
| **Ridge Regression (Champion)** | **0.9997** | **0.9996** | **8.27** | **3.46** | 1.05 |
| **Lasso Regression** | 0.9996 | 0.9992 | 11.78 | 3.70 | 0.48 |
| **Random Forest** | 0.9978 | 0.9711 | 71.77 | 10.25 | **0.16** |
| **Hist Gradient Boosting** | 0.9837 | 0.9065 | 129.04 | 20.39 | 0.50 |
| **Dummy Baseline** | -0.0032 | -0.0034 | 422.77 | 99.60 | 51.05 |

### Classification Models (Target: `high_carbon_intensity` $\ge 450 \text{ gCO}_2/\text{kWh}$)
*Evaluated on the Out-of-Time Test Set (2020–2024)*

| Model | 5-Fold CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Hist Gradient Boosting (Champion)** | **0.9991** | **97.00%** | **0.9833** | **0.9612** | **0.9721** | **0.9976** |
| **Random Forest** | 0.9988 | 96.78% | 0.9812 | 0.9592 | 0.9701 | 0.9949 |
| **Logistic Regression** | 0.9947 | 94.89% | 0.9644 | 0.9408 | 0.9525 | 0.9880 |
| **Dummy Baseline** | 0.5000 | 54.44% | 0.5444 | 1.0000 | 0.7050 | 0.5000 |

---

## 🔑 Key Empirical Takeaways
1. **Fossil Electricity Combustion Dictates Emissions**: Mutual information ranking reveals `fossil_electricity` (score 3.06) and `electricity_generation` (2.23) as the dominant drivers of absolute emissions, confirming a near-deterministic stoichiometric relationship.
2. **Decarbonization Tipping Point**: Grid carbon intensity drops steeply below 200 gCO2/kWh once renewable electricity penetration crosses 40%.
3. **Temporal Robustness**: The models generalize with near zero degradation on out-of-time test data (2020–2024), demonstrating exceptional stability through pandemic-related disruptions and recent renewable surges.

