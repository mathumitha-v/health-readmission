# health-readmission
# 🏥 Patient 30-Day Readmission Risk Prediction

An end-to-end machine learning pipeline that predicts whether a hospital patient will be **readmitted within 30 days** of discharge — a key quality metric in healthcare and a major target for Medicare/Medicaid penalty reduction.

---

## 📌 Problem Statement

Hospital readmissions within 30 days cost the U.S. healthcare system ~$26 billion annually. Early identification of high-risk patients allows care teams to intervene with targeted follow-up, discharge planning, and community health resources.

**Task:** Binary classification — will this patient be readmitted within 30 days?  
**Dataset:** 5,000 synthetic patient records (structure mirrors UCI Diabetes + MIMIC-III)  
**Best AUC:** 0.744 (Logistic Regression)

---

## 🗂️ Project Structure

```
health-readmission/
├── data/
│   └── patient_records.csv          # 5,000 synthetic patient records
├── notebooks/
│   └── readmission_notebook.ipynb   # Step-by-step interactive walkthrough
├── src/
│   └── pipeline.py                  # Full ML pipeline module
├── models/
│   ├── scaler.pkl
│   ├── Logistic_Regression.pkl
│   ├── Random_Forest.pkl
│   └── Gradient_Boosting.pkl
├── reports/
│   └── figures/
│       ├── 01_eda.png               # EDA overview (6 panels)
│       ├── 02_correlation.png       # Feature correlation matrix
│       ├── 03_model_comparison.png  # AUC / F1 / Recall / Brier bar charts
│       ├── 04_roc_pr.png            # ROC & Precision-Recall curves
│       ├── 05_confusion_matrices.png
│       ├── 06_feature_importance.png # Permutation importance
│       ├── 07_calibration.png       # Probability calibration curves
│       └── 08_risk_stratification.png # Patients bucketed into 5 risk tiers
├── tests/
│   └── test_pipeline.py             # 15 pytest unit tests
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/patient-readmission-risk.git
cd patient-readmission-risk
pip install -r requirements.txt

# Run full pipeline (generates data, trains models, saves all charts)
python src/pipeline.py

# Or explore interactively
jupyter notebook notebooks/readmission_notebook.ipynb

# Run tests
pytest tests/ -v
```

---

## 🔬 Features Used

| Feature | Type | Description |
|---|---|---|
| `age` | Numeric | Patient age |
| `gender` | Categorical | Male / Female |
| `n_diagnoses` | Numeric | Number of diagnoses at admission |
| `n_procedures` | Numeric | Procedures performed |
| `n_medications` | Numeric | Number of medications prescribed |
| `length_of_stay` | Numeric | Inpatient days |
| `n_er_visits` | Numeric | ER visits in the past year |
| `n_prev_admissions` | Numeric | Prior hospital admissions |
| `hba1c_result` | Categorical | Normal / Abnormal / Not measured |
| `insulin` | Categorical | Insulin change at discharge |
| `discharge_disposition` | Categorical | Home / SNF / AMA / Transfer… |
| `primary_diagnosis` | Categorical | Primary DRG category |
| `comorbidity_score` | Numeric | Composite risk score |

---

## 📊 Models & Results

| Model | CV AUC | Test AUC | F1 | Recall | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.691 | **0.744** | 0.548 | 0.524 | 0.186 |
| Random Forest | 0.684 | 0.731 | 0.501 | 0.448 | 0.192 |
| Gradient Boosting | 0.671 | 0.717 | 0.521 | 0.509 | 0.192 |

Decision threshold set to **0.40** (lower than default 0.50) to prioritise recall — in clinical settings catching at-risk patients (reducing false negatives) outweighs false alarm cost.

---

## 🔑 Key Clinical Findings

| Finding | Clinical Implication |
|---|---|
| **Prior admissions** is the strongest single predictor | Flag repeat-admission patients at triage |
| **AMA discharge** roughly doubles readmission risk | Stronger social-work intervention before self-discharge |
| **Abnormal HbA1c** raises risk by ~8 percentage points | Glycaemic control programme at discharge |
| **Risk tier 'Very High' (>50% predicted)** actual rate ~55% | Targeted case management, 24h follow-up call |
| Logistic Regression outperforms tree models | Feature relationships are predominantly linear at this scale |

---
## 🛠️ Tech Stack

`pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `scipy` · `joblib` · `pytest`

---
## ⚠️ Disclaimer

This project uses **synthetic data** for educational purposes. It is not validated for clinical use. Any real clinical deployment would require IRB approval, prospective validation, and regulatory compliance (HIPAA, FDA SaMD guidelines).

---

## 📄 License

MIT
