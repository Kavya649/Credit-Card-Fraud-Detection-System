# 🛡️ Credit Card Fraud Detection System

An end-to-end machine learning web application that detects fraudulent credit card transactions using multiple ML models, SMOTE-based class balancing, and feature selection — built with Python and Streamlit.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4+-orange?style=flat-square&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## 📌 Project Overview

Credit card fraud causes billions of dollars in losses every year. Manual review is too slow and inconsistent. This project builds an automated fraud detection system that:

- Trains **5 ML models** simultaneously and compares their performance
- Handles severe **class imbalance** (only 0.17% fraud in real data) using SMOTE
- Applies **cost-sensitive learning** — penalizes missing fraud more than false alarms
- Explains **why** each transaction was flagged using feature contribution analysis
- Exports results as **PDF and Excel reports** for audit and compliance use

---

## 🚀 Features

| Feature | Description |
|---|---|
| 📊 Dashboard | KPI cards, class distribution before/after SMOTE, confusion matrix |
| 🔍 Single Transaction | Enter transaction details and get instant fraud verdict with explanation |
| 📁 Batch Prediction | Upload a CSV and detect fraud across thousands of rows at once |
| 📈 Model Comparison | Side-by-side ROC curves, metrics table, and feature importance charts |
| 🧠 Prediction Explanation | Feature contribution breakdown — why the model predicted fraud |
| 📄 PDF Export | Per-transaction audit report with verdict, probability, and metrics |
| 📊 Excel Export | Full model comparison report with classification reports per sheet |

---

## 🤖 Models Used

| Model | Type | Key Strength |
|---|---|---|
| Logistic Regression | Linear | Interpretable, fast, good baseline |
| Random Forest | Ensemble | Handles nonlinear patterns, feature importance |
| SVM (RBF kernel) | Kernel | Effective in high-dimensional PCA space |
| KNN (k=5) | Distance-based | Captures local fraud clusters |
| XGBoost | Gradient Boosting | Best overall AUC, corrects errors sequentially |

---

## 🧪 ML Pipeline

```
Raw Data (V1–V28, Amount, Time, Class)
        ↓
StandardScaler  →  Normalize all features to mean=0, std=1
        ↓
SelectKBest     →  Keep top K features by ANOVA F-score
        ↓
Train/Test Split  →  80/20, stratified by class
        ↓
SMOTE           →  Balance fraud:legit ratio on training set only
        ↓
Train 5 Models  →  All with class_weight="balanced" (cost-sensitive)
        ↓
Evaluate        →  Recall, F1, ROC-AUC, Confusion Matrix
```

---

## 📂 Project Structure

```
credit_card_fraud_detection/
│
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── creditcard.csv          # Dataset (download from Kaggle — see below)
```

---

## 📦 Dataset

This project uses the **Kaggle Credit Card Fraud Detection** dataset.

- 284,807 transactions, 492 fraud cases (0.17% fraud rate)
- Features V1–V28 are PCA-transformed for privacy
- Amount and Time are the only original features

**Download:** [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Place the downloaded `creditcard.csv` in the project root folder.

> **Note:** If you do not have the dataset, the app will automatically generate a synthetic dataset that mirrors the Kaggle structure.

---

## ⚙️ Installation & Setup

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — (Optional) Add the dataset

Download `creditcard.csv` from Kaggle and place it in the project folder.

### Step 4 — Run the app

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`

---

## 📊 Evaluation Metrics

We prioritize **Recall** and **ROC-AUC** over accuracy for fraud detection:

| Metric | Why it matters |
|---|---|
| **Recall** | % of real fraud cases caught — most critical metric |
| **ROC-AUC** | Overall model separation quality across all thresholds |
| **F1-Score** | Balance between precision and recall |
| **Precision** | % of fraud alerts that are actually fraud |
| ~~Accuracy~~ | Misleading — 99.83% accuracy by always predicting "legit" |

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Web Framework:** Streamlit
- **ML Models:** Scikit-learn, XGBoost
- **Class Balancing:** Imbalanced-learn (SMOTE)
- **Visualization:** Matplotlib, Seaborn
- **Report Export:** ReportLab (PDF), OpenPyXL (Excel)

---

## 🖥️ Screenshots

### Dashboard
<img width="1873" height="873" alt="image" src="https://github.com/user-attachments/assets/f410f47c-24b8-4d7b-ae58-161b4ca8f3a6" />

### Single Transaction
<img width="1535" height="762" alt="image" src="https://github.com/user-attachments/assets/8b61e981-0376-429f-ab29-e472501b2581" />

### Batch Prediction
<img width="1864" height="762" alt="image" src="https://github.com/user-attachments/assets/51af777e-4e2a-41f0-a180-94bf1f200be8" />

### Model Comparison
<img width="1856" height="860" alt="image" src="https://github.com/user-attachments/assets/3eca8d84-0d42-4a14-aff0-916d16fb2a58" />





---

## 🔍 Key Challenges Solved

- **Class imbalance** — SMOTE synthetically generates fraud samples to balance training data
- **Feature scale bias** — StandardScaler ensures Amount does not dominate V1–V28 features
- **Black-box predictions** — Feature contribution chart explains every prediction
- **Asymmetric error cost** — Cost-sensitive learning penalizes missing fraud more than false alarms
- **Overfitting on noise** — SelectKBest removes statistically weak features

---

## 📄 License

This project is licensed under the MIT License — feel free to use, modify, and distribute.

---

## 🙋 Author

**Kavya**
- GitHub: [@YOUR_USERNAME](https://github.com/Kavya649)

---

## ⭐ If you found this project useful, please give it a star!
