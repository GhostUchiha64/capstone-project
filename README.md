# Credit Card Fraud Detection: Multi-Level Anomaly Detection with ML & DL

**DATA 994 Capstone Project** | Siddartha Bandi | University of North Dakota

---

![PR Curves — All Models](plots/plot_15_pr_curves_all_models.png)

---

## Overview

This capstone project presents a comprehensive comparative analysis of classical Machine Learning and Deep Learning models for detecting credit card fraud. The core challenge is extreme class imbalance (~578:1 legitimate-to-fraud ratio), addressed through SMOTE rebalancing and a novel **multi-level risk classification framework** (Low / Medium / High Risk) that goes beyond binary fraud detection.

The project spans three research phases: Exploratory Data Analysis, supervised/unsupervised ML modeling, and deep learning with hyperparameter optimization.

---

## Key Results

![Model Comparison](plots/plot_22_level2_comparison.png)

### Model Performance (AUPRC)

| Model | Baseline AUPRC | Optimized AUPRC | Improvement |
|-------|---------------|----------------|-------------|
| **XGBoost** | 0.8479 | **0.8687** | +2.45% |
| Random Forest | 0.8643 | 0.8636 | -0.08% |
| LSTM | 0.8021 | 0.8133 | +1.40% |
| Autoencoder | 0.4606 | 0.4606 | 0.00% |
| Isolation Forest | 0.2089 | 0.2693 | +28.90% |

### Multi-Level Risk Distribution (% of Fraud Transactions)

| Model | Low Risk | Medium Risk | High Risk |
|-------|----------|-------------|-----------|
| Random Forest | 2% | 1% | **95%** |
| XGBoost | 1% | 2% | **95%** |
| Isolation Forest | 3% | 1% | **94%** |
| Autoencoder | 2% | 1% | **95%** |
| LSTM | 1% | 3% | **94%** |

### Key Findings
- **XGBoost** achieved the best overall performance after tuning (AUPRC = 0.8687)
- All supervised/deep learning models correctly classified **94–95% of fraud transactions as High Risk**
- SMOTE significantly improved supervised model recall without sacrificing precision
- Isolation Forest showed the largest relative improvement (+28.9%) from hyperparameter tuning

---

## Methodology

### Phase 1 — Exploratory Data Analysis
- Class distribution analysis (fraud rate: ~0.172%)
- Transaction amount comparison (Mann-Whitney U test)
- Temporal pattern analysis across transaction timestamps
- Correlation heatmap and KDE feature separability plots
- Outlier analysis using IQR method

### Phase 2 — Machine Learning Models
- **SMOTE** (Synthetic Minority Oversampling Technique) to address 578:1 class imbalance
- **Supervised Models:** Random Forest, XGBoost
- **Unsupervised Models:** Isolation Forest
- Evaluation metric: **AUPRC** (Area Under Precision-Recall Curve) — preferred over AUC-ROC for imbalanced datasets

### Phase 3 — Deep Learning Models
- **Autoencoder** — unsupervised anomaly detection via reconstruction error
- **LSTM** — sequential pattern modeling on transaction time-series
- **Hyperparameter tuning** via grid search for all five models
- **Multi-level risk stratification:** each model outputs Low / Medium / High risk scores

![EDA Dashboard](plots/plot_08_eda_dashboard.png)

---

## Data

| Dataset | Source | Size |
|---------|--------|------|
| [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | Kaggle (ULB Machine Learning Group) | ~144 MB, 284,807 transactions |

**Features:** 30 columns — `Time`, `Amount`, 28 anonymized PCA components (`V1`–`V28`), and binary `Class` label (0 = Legitimate, 1 = Fraudulent).

The raw dataset is not included in this repository due to its size. Download it from Kaggle before running:

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud --unzip
mv creditcard.csv data/
```

Or manually: download `creditcard.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the `data/` folder.

---

## Repository Structure

```
Multi-Level-Anomaly-Detection-in-Financial-Transactions/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── hyperparameter_tuning_results.csv   # Model tuning comparison results
│   └── level2_risk_distribution.csv        # Multi-level risk output per model
├── src/
│   ├── DATA994.ipynb                        # Main Jupyter Notebook
│   └── data994.py                           # Python script version
├── plots/                                   # 22 generated visualization plots
│   ├── plot_01_class_distribution.png
│   ├── plot_08_eda_dashboard.png
│   ├── plot_15_pr_curves_all_models.png
│   ├── plot_22_level2_comparison.png
│   └── ... (22 total)
├── models/                                  # Saved model artifacts (gitignored)
└── reports/
    ├── proposal.pdf
    ├── paper-1.pdf
    ├── paper-2.pdf
    └── paper-3.pdf
```

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/BandiSiddartha/Multi-Level-Anomaly-Detection-in-Financial-Transactions
cd Multi-Level-Anomaly-Detection-in-Financial-Transactions

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset (requires a Kaggle account and API token)
kaggle datasets download -d mlg-ulb/creditcardfraud --unzip
mv creditcard.csv data/

# 4. Run the script
python src/data994.py

# Or open the notebook
jupyter notebook src/DATA994.ipynb
```

---

## Technologies Used

| Category | Tools |
|----------|-------|
| Language | Python 3.x |
| Data Processing | Pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |
| ML Models | scikit-learn (Random Forest, Isolation Forest), XGBoost |
| DL Models | TensorFlow/Keras (Autoencoder, LSTM) |
| Imbalance Handling | imbalanced-learn (SMOTE) |

---

## License

MIT License — Copyright (c) 2026 Siddartha Bandi. See [LICENSE](LICENSE).

---

## Author

**Siddartha Bandi**  
DATA 994 — Capstone Project  
University of North Dakota
