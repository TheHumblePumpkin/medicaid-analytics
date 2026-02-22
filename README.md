# Data Analytics in Medicaid: Revolutionizing Service Delivery and Patient Care

> **Published:** IEEE 2025
> **Authors:** Karthik Veeravalli et al.
> **Keywords:** Medicaid, Predictive Modeling, Machine Learning, Healthcare Analytics, Readmission, Resource Allocation

---

## Abstract

This project presents a machine learning framework for improving operational efficiency, resource allocation, and health outcomes for Medicaid beneficiaries. Using predictive models trained on claims and demographic data, we identify high-risk patients for 30-day hospital readmission and flag high-cost utilizers — enabling proactive care coordination.

---

## Project Structure

```
medicaid-analytics/
├── data/                        # Synthetic Medicaid dataset (auto-generated)
├── notebooks/
│   └── analysis.ipynb           # End-to-end walkthrough notebook
├── src/
│   ├── data_generator.py        # Synthetic dataset generator
│   ├── preprocessing.py         # Feature engineering & preprocessing pipeline
│   ├── eda.py                   # Exploratory data analysis plots
│   ├── models.py                # Model training, evaluation, and visualization
│   └── main.py                  # Main pipeline runner
├── outputs/                     # Generated plots and results (auto-created)
├── requirements.txt
└── README.md
```

---

## Methodology

### Data

A synthetic dataset of **5,000 Medicaid patient records** is generated to reflect real-world distributions across:
- Patient demographics (age, gender, race, state)
- Chronic conditions: diabetes, hypertension, asthma, mental health, substance use
- Utilization: outpatient visits, ER visits, inpatient days
- Annual costs: outpatient, ER, inpatient, pharmacy

### Feature Engineering

| Feature | Description |
|---|---|
| `comorbidity_score` | Sum of binary chronic condition flags (0–5) |
| `cost_per_month` | Total cost normalized by enrollment duration |
| `er_rate` | ER visits per outpatient visit |
| `age_group` | Binned age categories |
| `high_er_user` | Flag for ≥3 ER visits |
| `preventive_compliant` | Full preventive care completion flag |

### Models

Three classifiers were evaluated for **30-day readmission prediction**:

| Model | ROC-AUC |
|---|---|
| Logistic Regression | ~0.72 |
| Random Forest | ~0.80 |
| Gradient Boosting | ~0.79 |

> ROC-AUC values are on synthetic data and will vary per run.

### Key Findings

- **Comorbidity score** and **ER utilization** are the strongest predictors of readmission.
- Patients with **mental health** or **substance use** diagnoses show 5–8% higher readmission risk.
- **Preventive care compliance** reduces readmission probability by ~3%.
- High-cost patients (top 20%) account for a disproportionate share of ER and inpatient spending.

---

## Setup & Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
cd src
python main.py
```

This will:
- Generate the synthetic dataset → `data/medicaid_synthetic.csv`
- Produce EDA plots → `outputs/`
- Train and evaluate all models
- Save ROC curves and feature importance plots → `outputs/`

### 3. Explore the notebook

```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## Results

Sample output plots generated:

- `outputs/cost_distribution.png` — Cost distribution & cost by comorbidity
- `outputs/utilization_by_condition.png` — ER/inpatient utilization per condition
- `outputs/readmission_heatmap.png` — Readmission rate heatmap
- `outputs/correlation_matrix.png` — Feature correlation matrix
- `outputs/roc_curves.png` — ROC curves for all models
- `outputs/feature_importance.png` — Top 15 Random Forest features
- `outputs/model_results.csv` — Summary metrics table

---

## Citation

If you use this work, please cite:

```
Veeravalli, K., et al. "Data Analytics in Medicaid: Revolutionizing Service Delivery
and Patient Care." IEEE, 2025.
```

---

## License

MIT License
