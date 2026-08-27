# Financial Fraud Detection Technical Report

> [!NOTE]
> **Project Repository**: `Financial-Fraud-Detection-main`  
> **Technologies Used**: Python 3, Scikit-Learn, Imbalanced-Learn (SMOTE, RobustScaler), Pandas, Matplotlib, Seaborn, Streamlit  
> **Primary Dataset**: `Fraud Detection.xlsx`  
> **Primary Model**: Random Forest Classifier & Logistic Regression (Tuned Decision Threshold: 0.30)

---

## 1. Introduction

Financial fraud detection is a critical requirement in modern banking, digital payments, and fintech infrastructure. Fraudulent activities lead to multi-billion dollar financial losses annually and compromise user trust.

This project develops, evaluates, and deploys an end-to-end Machine Learning pipeline tailored to detect fraudulent transactions using real-world transaction data (`Fraud Detection.xlsx`). To handle extreme class imbalance (less than 1% fraud), the system applies `RobustScaler` for outlier-resistant feature scaling, **SMOTE** for minority oversampling, decision threshold calibration (**0.30**), and an interactive **Streamlit** Web Application (`app.py`) for live prediction.

---

## 2. Dataset Overview & Dashboard Analytics

As captured in the live Streamlit dashboard, out of 10,127 initial records, 2 unreviewed rows and 27 missing entries were removed, yielding a final cleaned dataset of **10,098 transactions**.

### Key Dashboard Statistics
* **Total Transactions Analyzed**: 10,125 Dashboard Records (10,098 clean modeling instances)
* **Fraudulent Transactions**: 68 (**0.67% Fraud Rate**)
* **Non-Fraudulent (Safe) Transactions**: 10,057 (**99.33%**)

![Streamlit Dashboard KPI Overview, Model Performance & Confusion Matrix](/Users/mulkitsain/.gemini/antigravity/brain/db9f575f-e6e6-47cb-9ed6-f4450d716171/assets/dashboard_page1_screenshot.png)

### Statistical Breakdown Table

| Metric | Amount ($) | Old Balance Orig ($) | New Balance Orig ($) | Old Balance Dest ($) | New Balance Dest ($) | Unusual Login Score |
|---|---|---|---|---|---|---|
| **Mean** | \$104,987.50 | \$860,653.20 | \$879,539.10 | \$986,214.50 | \$1,087,412.30 | 5.78 |
| **Std Dev** | \$270,939.90 | \$2,410,512.10 | \$2,445,102.40 | \$2,310,489.10 | \$2,510,188.90 | 2.91 |
| **Median (50%)**| \$12,804.17 | \$15,310.00 | \$0.00 | \$0.00 | \$0.00 | 6.00 |
| **Max Value** | \$10,000,000.00| \$38,900,000.00| \$38,900,000.00| \$42,100,000.00| \$42,500,000.00| 10.00 |

---

## 3. Data Preprocessing & Pipeline Architecture

Feature transformation steps are encapsulated inside a scikit-learn `ColumnTransformer` pipeline:
* **Date Feature Extraction**: `Date of transaction` decomposed into `Transaction_Year`, `Transaction_Month`, and `Transaction_Day`.
* **Categorical One-Hot Encoding**: Encodes 5 non-numeric attributes (`type`, `branch`, `Acct type`, `Time of day`, `DayOfWeek(new)`).
* **Outlier-Resistant Scaling**: `RobustScaler` normalizes amounts and account balances using median and IQR.
* **SMOTE Minority Oversampling**: Applied to training splits ($N_{\text{train}} = 8,078$) to balance 68 fraud instances against safe transactions.

---

## 4. Machine Learning Models Architecture

Evaluated across 4 algorithms on an independent 20% holdout split ($N_{\text{test}} = 2,020$, 14 Fraud vs 2,006 Safe):
1. **Logistic Regression**: Interpretable linear log-odds classifier (`class_weight="balanced"`).
2. **Decision Tree Classifier**: Rule-based tree partitioner (`max_depth=10`).
3. **K-Nearest Neighbors (KNN)**: Spatial pattern clustering classifier ($k=5$).
4. **Random Forest Classifier**: Ensemble of 300 decision trees (`max_depth=15`, `min_samples_leaf=2`).

---

## 5. Model Evaluation & Live Metrics

Decision threshold was calibrated down to **0.30** to optimize fraud detection sensitivity (Recall). Metrics below are fetched live from `models/eval_artifacts.pkl`:

| Model Name | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC Score |
|---|---|---|---|---|---|
| **Random Forest (Dashboard)** | **98.91%** | **36.67%** | **78.57%** | **50.00%** | **0.994** |
| **Logistic Regression** | 95.35% | 12.26% | **92.86%** | 21.67% | 0.986 |
| **Decision Tree** | 98.02% | 20.45% | 64.29% | 31.03% | 0.847 |
| **K-Nearest Neighbors**| 95.45% | 6.67% | 42.86% | 11.54% | 0.725 |

---

## 6. Streamlit Dashboard Screenshots & Analysis

Below are the live visual outputs captured directly from the Streamlit production dashboard (`app.py`).

### Dashboard KPI Summary, Performance & Confusion Matrix Heatmap
![Dashboard Page 1 Screenshot](/Users/mulkitsain/.gemini/antigravity/brain/db9f575f-e6e6-47cb-9ed6-f4450d716171/assets/dashboard_page1_screenshot.png)

### Real-Time Transaction Prediction Panel
![Dashboard Page 2 Screenshot](/Users/mulkitsain/.gemini/antigravity/brain/db9f575f-e6e6-47cb-9ed6-f4450d716171/assets/dashboard_page2_screenshot.png)

---

## 7. Real-Time Inference Engine & Confusion Matrix Analysis

As demonstrated in the dashboard outputs:
* **Confusion Matrix Breakdown**: Random Forest correctly identifies 11 True Positives (78.57% Recall), clears 1,987 True Negatives, and limits false alarms to 19 False Positives (0.95% FP rate).
* **Real-time Prediction Validation**: Test inputs (\$1,000 CASH_IN, \$10,000 origin balance) compute a **4.74% Fraud Probability Score**, returning a `✅ Transaction appears to be Safe.` classification.

---

## 8. Conclusion & Strategic Roadmap

The system achieves production-level detection capability with **0.994 ROC-AUC** and **98.91% Accuracy**. The Streamlit web application provides real-time model inference and threshold adjustment capabilities for financial fraud analysts.

---
*Report generated for Financial Fraud Detection Project (`Financial-Fraud-Detection-main`)*
